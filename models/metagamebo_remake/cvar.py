"""KDE-free empirical and Softplus-smoothed CVaR task weighting.

The selectors in this module only implement the task-level leader.  They keep
the existing sample-level follower and deliberately do not fit local models.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _validate(losses: torch.Tensor, alpha: float, tau: float | None = None) -> torch.Tensor:
    if not isinstance(losses, torch.Tensor):
        losses = torch.as_tensor(losses, dtype=torch.float64)
    if losses.ndim != 1 or losses.numel() == 0:
        raise ValueError("CVaR losses must be a nonempty one-dimensional tensor")
    if not torch.is_floating_point(losses):
        losses = losses.to(torch.float64)
    if not bool(torch.isfinite(losses).all()):
        raise ValueError("CVaR losses must all be finite")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and strictly between 0 and 1")
    if tau is not None and (not math.isfinite(tau) or tau <= 0.0):
        raise ValueError("tau must be finite and strictly positive")
    return losses


def _weight_diagnostics(weights: torch.Tensor, losses: torch.Tensor, alpha: float) -> Dict[str, float]:
    eps = torch.finfo(weights.dtype).tiny
    entropy = -(weights * weights.clamp_min(eps).log()).sum()
    ess = weights.sum().square() / weights.square().sum()
    m = weights.numel()
    tail_mass = m * (1.0 - alpha)
    order = torch.argsort(losses, descending=True)
    whole = int(math.floor(tail_mass))
    frac = tail_mass - whole
    mass = weights[order[:whole]].sum() if whole else weights.new_zeros(())
    if frac > 0.0 and whole < m:
        mass = mass + frac * weights[order[whole]]
    return {
        "ess": float(ess),
        "normalized_ess": float(ess / m),
        "task_entropy": float(entropy),
        "max_weight": float(weights.max()),
        "min_weight": float(weights.min()),
        "top_20pct_mass": float(mass),
    }


@torch.no_grad()
def empirical_cvar_weights(losses: torch.Tensor, alpha: float = 0.8) -> Tuple[torch.Tensor, Dict]:
    """Return a symmetric dual optimizer of empirical CVaR.

    Tasks strictly above the boundary receive the CVaR cap, tasks below it
    receive zero, and the remaining probability mass is divided equally among
    all losses tied at the boundary.  This implements fractional tail mass
    without an arbitrary index-based tie break.
    """
    losses = _validate(losses, alpha).detach()
    m = losses.numel()
    beta = 1.0 - alpha
    tail_mass = m * beta
    cap = 1.0 / tail_mass
    sorted_losses = torch.sort(losses, descending=True).values
    boundary_index = min(int(math.floor(tail_mass)), m - 1)
    boundary = sorted_losses[boundary_index]
    above = losses > boundary
    tied = losses == boundary
    weights = torch.zeros_like(losses)
    weights[above] = cap
    remaining = 1.0 - float(above.sum()) * cap
    weights[tied] = remaining / int(tied.sum())
    tol = 64 * torch.finfo(weights.dtype).eps
    if bool((weights < -tol).any()) or bool((weights > cap + tol).any()) or not torch.allclose(
        weights.sum(), weights.new_tensor(1.0), rtol=0.0, atol=tol
    ):
        raise FloatingPointError("empirical CVaR produced infeasible task weights")
    value = torch.dot(weights, losses)
    diagnostics = {
        **_weight_diagnostics(weights, losses, alpha),
        "xi": float(boundary),
        "cvar_cap": cap,
        "tail_mass": tail_mass,
        "threshold_residual": 0.0,
        "solver_iterations": 0,
        "smooth_cvar": None,
        "empirical_cvar": float(value),
        "numerical_failure_count": 0,
        "task_weights": weights.tolist(),
        "raw_losses": losses.tolist(),
    }
    return weights.detach(), diagnostics


@torch.no_grad()
def smooth_cvar_weights(
    losses: torch.Tensor,
    alpha: float = 0.8,
    tau: float = 0.025,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> Tuple[torch.Tensor, Dict]:
    """Solve the Smooth-CVaR threshold equation and return its task weights.

    Bisection stays on the input device.  The loop count is determined from the
    initial bracket and tolerance, avoiding a CPU/GPU synchronization at every
    iteration.
    """
    losses = _validate(losses, alpha, tau).detach()
    if not math.isfinite(tolerance) or tolerance <= 0.0 or max_iterations < 1:
        raise ValueError("tolerance and max_iterations must be positive")
    m = losses.numel()
    beta = 1.0 - alpha
    target = losses.new_tensor(m * beta)
    cap = 1.0 / (m * beta)
    # This margin brackets even extreme alpha values while sigmoid remains stable.
    margin = max(40.0, abs(math.log(alpha / beta)) + 10.0)
    lo = losses.min() - margin * tau
    hi = losses.max() + margin * tau
    initial_width = float(hi - lo)  # one intentional synchronization
    # Convert the requested equation-residual tolerance to a conservative xi
    # tolerance using |d sum(p)/d xi| <= 1 / (4 tau beta).
    xi_tolerance = max(4.0 * tau * beta * tolerance, torch.finfo(losses.dtype).eps * max(initial_width, 1.0))
    required = max(1, int(math.ceil(math.log2(max(initial_width / xi_tolerance, 1.0)))))
    iterations = min(required, max_iterations)
    for _ in range(iterations):
        mid = lo + (hi - lo) / 2.0
        total = torch.sigmoid((losses - mid) / tau).sum()
        move_right = total > target
        lo = torch.where(move_right, mid, lo)
        hi = torch.where(move_right, hi, mid)
    xi = lo + (hi - lo) / 2.0
    activations = torch.sigmoid((losses - xi) / tau)
    weights = activations / (m * beta)
    residual = weights.sum() - 1.0
    atol = max(tolerance, 128 * torch.finfo(weights.dtype).eps)
    if not torch.allclose(weights.sum(), weights.new_tensor(1.0), rtol=0.0, atol=atol):
        raise FloatingPointError(f"Smooth CVaR threshold residual is too large: {float(residual)}")
    if bool((weights < 0).any()) or bool((weights > cap + atol).any()):
        raise FloatingPointError("Smooth CVaR produced weights outside its risk envelope")
    smooth_value = xi + F.softplus((losses - xi) / tau).sum() * tau / (m * beta)
    diagnostics = {
        **_weight_diagnostics(weights, losses, alpha),
        "xi": float(xi),
        "cvar_cap": cap,
        "tail_mass": m * beta,
        "threshold_residual": float(residual),
        "solver_iterations": iterations,
        "smooth_cvar": float(smooth_value),
        "numerical_failure_count": 0,
        "task_weights": weights.tolist(),
        "raw_losses": losses.tolist(),
    }
    return weights.detach(), diagnostics


def smooth_cvar_value(
    losses: torch.Tensor,
    alpha: float = 0.8,
    tau: float = 0.025,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> torch.Tensor:
    """Minimized Smooth-CVaR value, differentiable with respect to ``losses``.

    The minimizing threshold is solved from detached losses.  The envelope
    theorem then gives the exact analytical gradient (the Smooth-CVaR weights)
    without differentiating through bisection.
    """
    losses = _validate(losses, alpha, tau)
    _, info = smooth_cvar_weights(
        losses.detach(), alpha, tau, tolerance=tolerance, max_iterations=max_iterations
    )
    xi = losses.new_tensor(info["xi"])
    return xi + F.softplus((losses - xi) / tau).sum() * tau / (losses.numel() * (1.0 - alpha))


class EmpiricalCVaRTasks:
    """KDE-free empirical CVaR task-level leader (J1 reference)."""

    needs_baseline = False

    def __init__(self, alpha: float = 0.8):
        _validate(torch.zeros(1, dtype=torch.float64), alpha)
        self.alpha = alpha
        self.xi = None
        self.diagnostics: Dict = {}

    def select(self, task_losses: np.ndarray) -> np.ndarray:
        weights, _ = empirical_cvar_weights(torch.as_tensor(task_losses, dtype=torch.float64), self.alpha)
        return torch.nonzero(weights > 0, as_tuple=False).flatten().cpu().numpy()

    def weights(self, losses: torch.Tensor, step: int, total: int) -> torch.Tensor:
        weights, self.diagnostics = empirical_cvar_weights(losses.detach(), self.alpha)
        self.xi = self.diagnostics["xi"]
        return weights


class SmoothCVaRTasks:
    """Softplus-smoothed CVaR task-level leader (J2)."""

    needs_baseline = False

    def __init__(
        self,
        alpha: float = 0.8,
        tau: float = 0.025,
        tolerance: float = 1e-12,
        max_iterations: int = 100,
    ):
        _validate(torch.zeros(1, dtype=torch.float64), alpha, tau)
        if tolerance <= 0 or max_iterations < 1:
            raise ValueError("tolerance and max_iterations must be positive")
        self.alpha, self.tau = alpha, tau
        self.tolerance, self.max_iterations = tolerance, max_iterations
        self.xi = None
        self.diagnostics: Dict = {}

    def select(self, task_losses: np.ndarray) -> np.ndarray:
        values = np.asarray(task_losses)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("SmoothCVaRTasks expects finite one-dimensional losses")
        return np.arange(len(values))

    def weights(self, losses: torch.Tensor, step: int, total: int) -> torch.Tensor:
        weights, self.diagnostics = smooth_cvar_weights(
            losses.detach(), self.alpha, self.tau,
            tolerance=self.tolerance, max_iterations=self.max_iterations,
        )
        self.xi = self.diagnostics["xi"]
        return weights
