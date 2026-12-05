"""Controlled-protocol empirical tail risk, with fractional tail mass."""
import numpy as np


def empirical_cvar(values, alpha=0.8):
    v = np.asarray(values, dtype=float).reshape(-1)
    if len(v) == 0 or not np.isfinite(v).all() or not 0 <= alpha < 1:
        raise ValueError("CVaR requires finite nonempty losses and 0 <= alpha < 1")
    v = np.sort(v)[::-1]
    mass = len(v) * (1 - alpha)
    count = int(np.floor(mass))
    return float((v[:count].sum() + (mass - count) * v[min(count, len(v)-1)]) / mass)
