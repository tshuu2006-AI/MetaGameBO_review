"""Linear-time excess-loss weighting; no KDE or quantile computation."""
import math

import numpy as np
import torch
from dataclasses import dataclass


def kl_dro_weights(losses, local_losses, step, total_steps, t_start=2.0, t_end=0.25):
    if total_steps < 1 or not (math.isfinite(t_start) and math.isfinite(t_end)
                               and t_start > 0 and t_end > 0):
        raise ValueError("positive finite temperatures and horizon required")
    with torch.no_grad():
        local = torch.as_tensor(local_losses, device=losses.device, dtype=losses.dtype)
        if losses.ndim != 1 or losses.numel() == 0 or local.shape != losses.shape:
            raise ValueError("losses and baselines must have matching nonempty (M,) shapes")
        delta = losses.detach() - local.detach()
        if not torch.isfinite(delta).all():
            raise ValueError("nonfinite task loss or baseline")
        std = delta.std(unbiased=False)
        z = (delta - delta.mean()) / (std + 1e-8) if len(delta) > 1 and std >= 1e-8 else torch.zeros_like(delta)
        t = min(max(step, 0), total_steps)
        temperature = t_end + (t_start - t_end) * (1 + math.cos(math.pi * t / total_steps)) / 2
        return torch.softmax(z / temperature, dim=0).detach()


class KLDROTasks:
    def __init__(self, t_start=2.0, t_end=0.25):
        self.t_start, self.t_end = t_start, t_end
        self.local_losses = None

    def weights(self, losses, step, total):
        p = kl_dro_weights(losses, self.local_losses, step, total, self.t_start, self.t_end)
        temperature = self.t_end + (self.t_start-self.t_end) * (1+math.cos(math.pi*min(max(step,0),total)/total))/2
        self.diagnostics = dict(scheduled_temperature=temperature, effective_temperature=temperature,
                                fallback=None, **weight_diagnostics(p))
        return p

    def select(self, losses):
        return np.arange(len(losses))


@dataclass
class WeightingConfig:
    score_mode: str = "excess_loss"
    normalize: bool = True
    scale_floor: float = 0.05
    z_clip: float | None = 3.0
    epsilon: float = 1e-8
    uniform_mix: float = 0.2
    t_start: float = 2.0
    t_end: float = 0.75
    temperature_max: float = 100.0
    ess_ratio: float = 0.5
    small_task_ess_ratio: float = 0.75
    adaptive_ess: bool = True
    bisection_max_iterations: int = 50
    ess_tolerance: float = 1e-6

    def __post_init__(self):
        if self.score_mode not in ("raw_loss", "excess_loss"):
            raise ValueError("unknown score_mode")
        positive = (self.epsilon, self.t_start, self.t_end, self.temperature_max, self.ess_tolerance)
        if not all(math.isfinite(x) and x > 0 for x in positive):
            raise ValueError("temperatures, epsilon and tolerance must be positive finite")
        if not math.isfinite(self.scale_floor) or self.scale_floor < 0:
            raise ValueError("invalid scale_floor")
        if self.z_clip is not None and (not math.isfinite(self.z_clip) or self.z_clip <= 0):
            raise ValueError("z_clip must be positive or None")
        if not 0 <= self.uniform_mix <= 1 or not 0 <= self.ess_ratio <= 1 or not 0 <= self.small_task_ess_ratio <= 1:
            raise ValueError("mix and ESS ratios must be in [0,1]")
        if self.temperature_max < max(self.t_start, self.t_end) or self.bisection_max_iterations < 1:
            raise ValueError("invalid search bounds")


def effective_sample_size(p):
    return float(p.square().sum().reciprocal())


def weight_diagnostics(p):
    m = len(p)
    entropy = float(-(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum())
    return dict(ess=effective_sample_size(p), normalized_ess=effective_sample_size(p) / m,
                entropy=entropy, normalized_entropy=entropy / math.log(m) if m > 1 else 1.0,
                max_weight=float(p.max()), min_weight=float(p.min()), kl_uniform=max(0., math.log(m) - entropy))


def ess_constrained_weights(scores, scheduled, cfg):
    """Smallest feasible T >= scheduled; uniform fallback if T_max is infeasible.

    For fixed scores, sum(q(T)^2) decreases with T. For uniform mixing,
    sum(p^2)=(1-lambda)^2 sum(q^2)+(2 lambda-lambda^2)/M, so ESS increases.
    """
    m = len(scores)
    ratio = max(cfg.ess_ratio, cfg.small_task_ess_ratio) if m <= 5 else cfg.ess_ratio
    target = max(1., ratio * m)
    if cfg.adaptive_ess and m >= 2:
        target = max(1. + max(1e-6, 10 * cfg.ess_tolerance), target)
    target = min(float(m), target)

    def weights(t):
        # Center before dividing, preventing positive overflow in low-temperature logits.
        logits = (scores - scores.max()) / t
        return (1 - cfg.uniform_mix) * torch.softmax(logits, 0) + cfg.uniform_mix / m

    p = weights(scheduled)
    info = dict(scheduled_temperature=scheduled, effective_temperature=scheduled,
                ess_target=target, fallback=None, search_iterations=0)
    if not cfg.adaptive_ess or effective_sample_size(p) + cfg.ess_tolerance >= target or m == 1:
        return p.detach(), info
    lo, hi = scheduled, scheduled
    while hi < cfg.temperature_max:
        hi = min(cfg.temperature_max, 2 * hi)
        if effective_sample_size(weights(hi)) + cfg.ess_tolerance >= target:
            break
        lo = hi
    if effective_sample_size(weights(hi)) + cfg.ess_tolerance < target:
        info.update(effective_temperature=hi, fallback="temperature_max_infeasible_uniform")
        return torch.full_like(scores, 1 / m), info
    for iteration in range(cfg.bisection_max_iterations):
        mid = lo + (hi - lo) / 2
        if effective_sample_size(weights(mid)) + cfg.ess_tolerance >= target:
            hi = mid
        else:
            lo = mid
        if hi - lo <= cfg.ess_tolerance * max(1., hi):
            break
    info.update(effective_temperature=hi, search_iterations=iteration + 1)
    return weights(hi).detach(), info


class ESSKLDROTasks:
    def __init__(self, cfg=None):
        self.cfg = cfg or WeightingConfig()
        self.local_losses = None
        self.diagnostics = {}

    @property
    def needs_baseline(self):
        return self.cfg.score_mode == "excess_loss"

    def select(self, losses):
        return np.arange(len(losses))

    @torch.no_grad()
    def weights(self, losses, step, total):
        if losses.ndim != 1 or len(losses) == 0 or not torch.isfinite(losses).all():
            raise ValueError("task_weights: expected finite nonempty (M,) losses")
        c = self.cfg
        if total < 1:
            raise ValueError("positive horizon required")
        base = torch.zeros_like(losses) if not self.needs_baseline else torch.as_tensor(self.local_losses, dtype=losses.dtype, device=losses.device)
        if base.shape != losses.shape or not torch.isfinite(base).all():
            raise ValueError("task_weights: invalid local baseline")
        excess = losses.detach() - base.detach()
        if not torch.isfinite(excess).all():
            raise ValueError("task_weights: excess subtraction overflow")
        # Scale before moment computation to avoid overflow for finite extreme inputs.
        magnitude = excess.abs().max().clamp_min(1.)
        unit = excess / magnitude
        centered = (unit - unit.mean())
        if c.normalize and c.scale_floor == 0:
            # Explicit zero floor recovers V1's std+epsilon and degenerate guard.
            std = excess.std(unbiased=False)
            if not torch.isfinite(std):
                raise ValueError("task_weights: legacy standard deviation overflow")
            z = (excess-excess.mean())/(std+c.epsilon) if len(excess)>1 and std>=c.epsilon else torch.zeros_like(excess)
        elif c.normalize:
            divisor = torch.maximum(unit.std(unbiased=False), losses.new_tensor(c.scale_floor) / magnitude)
            z = centered / divisor.clamp_min(c.epsilon / magnitude)
        else:
            z = centered * magnitude
        if c.z_clip is not None:
            z = z.clamp(-c.z_clip, c.z_clip)
        if not torch.isfinite(z).all():
            raise ValueError("task_weights: score normalization overflow")
        scheduled = c.t_end + (c.t_start - c.t_end) * (1 + math.cos(math.pi * min(max(step, 0), total) / total)) / 2
        p, info = ess_constrained_weights(z, scheduled, c)
        self.diagnostics = dict(**info, **weight_diagnostics(p), raw_losses=losses.tolist(),
                                local_losses=base.tolist(), excess_losses=excess.tolist(),
                                scores=z.tolist(), task_weights=p.tolist())
        return p.detach()


def ablation_config(variant):
    """A/B use external CVaR/ERM selectors; C..I use these explicit policies."""
    if variant not in "ABCDEFGHI":
        raise ValueError("unknown ablation")
    c = WeightingConfig()
    if variant in "CDE":
        c.uniform_mix, c.adaptive_ess, c.z_clip, c.scale_floor, c.t_end = 0., False, None, 0., 0.25
    if variant in "CD":
        c.normalize, c.t_end = False, c.t_start  # fixed-temperature unstandardized scores
    if variant == "C":
        c.score_mode = "raw_loss"
    if variant in "FH":
        c.uniform_mix = 0.
    if variant in "FG":
        c.adaptive_ess = False
    return c
