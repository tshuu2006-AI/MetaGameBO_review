"""Metrics shared by the paired k-DPP experiments and their public tables."""

import math
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from experiments.kdpp_author_forrester import ALPHA
from models.base import cvar


def summarize(pairs, metrics):
    """The seed is the unit of replication. Negative deltas favor RBF."""
    critical_value = t.ppf(0.975, len(pairs) - 1)
    summary = {}
    rows = []
    for metric in metrics:
        diagonal = [pair["diagonal"][metric] for pair in pairs.values()]
        rbf = [pair["rbf"][metric] for pair in pairs.values()]
        deltas = [b - a for a, b in zip(diagonal, rbf)]
        delta = mean(deltas)
        half_width = critical_value * stdev(deltas) / math.sqrt(len(pairs))
        summary[metric] = {
            "diagonal_mean": mean(diagonal),
            "rbf_mean": mean(rbf),
            "delta_mean": delta,
            "relative_delta_percent": 100 * delta / mean(diagonal) if mean(diagonal) else None,
            "ci95_low": delta - half_width,
            "ci95_high": delta + half_width,
            "rbf_wins": sum(value < 0 for value in deltas),
            "ties": sum(value == 0 for value in deltas),
        }
        rows.extend(
            {"seed": seed, "metric": metric, "diagonal": a, "rbf": b, "rbf_minus_diagonal": d}
            for seed, a, b, d in zip(pairs, diagonal, rbf, deltas)
        )
    return summary, rows


def fixed_scores(capture, weights):
    idx = capture["validation"]
    ids = capture["task"][idx]
    logits = capture["logits"]
    bce = np.logaddexp(0, logits) - capture["label"][idx] * logits
    counts = np.bincount(ids)[1:]
    losses = np.bincount(ids, weights=bce * weights[idx])[1:] / counts
    if not np.isfinite(losses).all():
        raise ValueError("Missing task-level score in author validation split")
    return {"average_loss": float(losses.mean()), "cvar_0_8": cvar(losses, ALPHA)}, losses
