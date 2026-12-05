"""Task-priority scores for the existing hard CVaR-KDE Leader."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import torch

from models.malibo.training import per_task_loss
from models.metagamebo_remake.game import CVaRTasks


def empirical_tail_weights(losses, alpha):
    """One maximizing CVaR weight vector, splitting boundary mass across ties."""
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 1 or not losses.size or not np.isfinite(losses).all() or not 0 < alpha < 1:
        raise ValueError("Expected finite task losses and alpha in (0, 1)")
    mass = len(losses) * (1 - alpha)
    nearest = round(mass)
    if nearest and math.isclose(mass, nearest, abs_tol=1e-12, rel_tol=0):
        mass = float(nearest)
    boundary = np.partition(losses, len(losses) - math.ceil(mass))[-math.ceil(mass)]
    above = losses > boundary
    tied = losses == boundary
    weights = above.astype(float)
    weights[tied] = (mass - above.sum()) / tied.sum()
    return weights / mass


@torch.no_grad()
def last_layer_task_gradients(phi, logits, labels, weights, task_ids, counts):
    """Rows are gradients for mean.weight followed by mean.bias, in task ID order."""
    residual = (logits.sigmoid() - labels) * weights
    rows = torch.cat((residual[:, None] * phi, residual[:, None]), dim=1)
    sums = rows.new_zeros((len(counts), rows.shape[1])).index_add_(0, task_ids, rows)
    return sums[1:] / counts[1:, None].clamp_min(1)


@torch.no_grad()
def dual_alignment(gradients, losses, alpha, eps=1e-12):
    tail_weights = gradients.new_tensor(empirical_tail_weights(losses, alpha))
    references = torch.stack((gradients.mean(0), tail_weights @ gradients))
    dots = gradients @ references.T
    denom = gradients.norm(dim=1)[:, None] * references.norm(dim=1)
    return (dots / (denom + eps)).clamp(-1, 1)


class GradientUtilityCVaRTasks(CVaRTasks):
    """Evaluate gradient utility periodically using only Leader training rows."""

    def __init__(self, alpha=0.8, kappa=0.5, alignment_interval=10, warmup=50,
                 difficulty="raw", beta=0.9):
        super().__init__(alpha)
        if not 0 < alpha < 1 or not 0 <= kappa <= 1 or not 0 <= beta < 1:
            raise ValueError("alpha must be in (0, 1), kappa in [0, 1], and beta in [0, 1)")
        if (not isinstance(alignment_interval, int) or alignment_interval < 1
                or not isinstance(warmup, int) or warmup < 0):
            raise ValueError("alignment_interval must be positive and warmup nonnegative")
        if difficulty not in ("raw", "ema"):
            raise ValueError("difficulty must be raw or ema")
        self.kappa, self.interval, self.warmup = kappa, alignment_interval, warmup
        self.difficulty, self.beta = difficulty, beta
        self.iteration = 0
        self.alignment = self.refreshed_at = self.ema = self.counts = None
        self.alignment_seconds = 0.0
        self.alignment_updates = 0
        self.last_diagnostics = {}

    def observe_losses(self, net, X, labels, weights, task_ids, n_tasks):
        """Collect features from the unchanged loss forward on refresh steps."""
        if (self.kappa == 0 or self.iteration < self.warmup
                or (self.iteration - self.warmup) % self.interval):
            return per_task_loss(net, X, labels, weights, task_ids, n_tasks)

        def capture_features(_layer, inputs, _output):
            nonlocal phi
            phi = inputs[0]

        def capture_gradients(logits, lab, w, tid, counts):
            nonlocal gradients, started
            started = perf_counter()
            gradients = last_layer_task_gradients(phi, logits, lab, w, tid, counts)

        phi = gradients = started = None
        hook = net.mean.register_forward_hook(capture_features)
        try:
            losses = per_task_loss(net, X, labels, weights, task_ids, n_tasks,
                                   observe_logits=capture_gradients)
        finally:
            hook.remove()
        self.alignment = dual_alignment(gradients, losses, self.alpha).cpu().numpy()
        self.alignment_seconds += perf_counter() - started
        self.alignment_updates += 1
        self.refreshed_at = self.iteration
        return losses

    def select(self, task_losses):
        losses = np.asarray(task_losses)
        if self.difficulty == "ema" and self.kappa:
            self.ema = (losses.copy() if self.ema is None else
                        self.beta * self.ema + (1 - self.beta) * losses)
        scores = losses
        alignment = self.alignment
        if alignment is not None:
            difficulty = self.ema if self.difficulty == "ema" else losses
            scores = difficulty * (1 + self.kappa * alignment.min(axis=1))
        hard = super().select(scores)
        if self.counts is None:
            self.counts = np.zeros(len(losses), dtype=int)
        self.counts[hard] += 1
        # Null cache age denotes warm-up or the kappa=0 equivalence path.
        avg, tail = alignment.T if alignment is not None else np.zeros((2, len(losses)))
        conflict = (avg < 0) | (tail < 0)
        self.last_diagnostics = {
            "iteration": self.iteration, "raw_task_losses": losses, "priority_scores": scores,
            "alignment_avg": avg, "alignment_tail": tail, "alignment_min": np.minimum(avg, tail),
            "positive_both_percent": 100 * float(((avg > 0) & (tail > 0)).mean()),
            "conflict_percent": 100 * float(conflict.mean()),
            "selected_conflict_percent": 100 * float(conflict[hard].mean()),
            "cache_age": None if self.refreshed_at is None else self.iteration - self.refreshed_at,
            "kde_threshold": self.xi, "selected_task_ids": hard, "n_selected": len(hard),
            "selection_counts": self.counts.copy(), "alignment_seconds": self.alignment_seconds,
            "alignment_updates": self.alignment_updates,
        }
        self.iteration += 1
        return hard
