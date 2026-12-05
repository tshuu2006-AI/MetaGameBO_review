"""The hierarchical game of MetaGameBO (paper Algorithm 1), as selectors for
``models.malibo.training.meta_train``.

* Leader (task level, ``CVaRTasks``): each step, the per-task losses L_i give
  xi = KDE alpha-quantile, and the gradient step uses T_hard = {i : L_i >= xi}.
* Follower (sample level, ``KDPPSamples``): per selected task, a subset
  S ~ k-DPP(diag(w_t)) (or a quality-diversity kernel), the gradient on S is
  weighted by w_t (optionally w_t / q_i), then Eq. (6):
  w_{t+1,i} = w_{t,i} exp(eta_s (l_i - mean l) / q_i).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import norm

from models.malibo.meta_net import DT
from models.metagamebo_remake.kdpp import KDPP, DiagonalKDPP


def kde_quantile(values: np.ndarray, alpha: float) -> float:
    """Alpha-quantile of a Gaussian KDE of the values (paper: "estimate xi with KDE").

    Args:
        values: Task losses (NaNs dropped).
        alpha: Quantile level.

    Returns:
        The quantile xi; the minimum if there are fewer than 2 values or they are all equal.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2 or v.std() == 0:
        return float(v.min())
    h = 1.06 * v.std() * len(v) ** (-1 / 5)  # Silverman's bandwidth
    # invert the KDE CDF on a grid over the observed range
    grid = np.linspace(v.min(), v.max(), 1000)
    mat = (grid[:, None] - v[None, :]) / h
    cdf = norm.cdf(mat).mean(1)
    return float(grid[np.argmin(np.abs(cdf - alpha))])


class CVaRTasks:
    """Leader: train on the tasks whose loss is above the KDE alpha-quantile.

    Args:
        alpha: Confidence level (0.8 -> about the worst 20% of tasks).
    """

    def __init__(self, alpha: float = 0.8):
        self.alpha = alpha
        self.xi = None  # last threshold, logged by the training loop

    def select(self, task_losses: np.ndarray) -> np.ndarray:
        """Select the tasks with ``L_i >= xi``.

        Args:
            task_losses: Loss per task, shape (M,).

        Returns:
            Indices of the hard tasks (the worst task alone if none passes the threshold).
        """
        self.xi = kde_quantile(task_losses, self.alpha)
        hard = np.flatnonzero(task_losses >= self.xi)
        return hard if len(hard) else np.array([int(np.nanargmax(task_losses))])


class TaskPriorityEstimator:
    """Stateful O(M) task-priority statistics with stable task identifiers.

    The estimator never draws random numbers and stores detached NumPy values,
    so selection is outside autograd.  Missing task IDs are simply left
    unchanged until they are observed again.
    """

    MODES = ("raw", "ema", "noise_aware")

    def __init__(self, beta: float = 0.9, beta_v: float = 0.9,
                 gamma: float = 0.5, eps: float = 1e-8):
        for name, value in (("beta", beta), ("beta_v", beta_v)):
            if not np.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if not np.isfinite(gamma) or gamma < 0.0:
            raise ValueError("gamma must be finite and non-negative")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")
        self.beta = float(beta)
        self.beta_v = float(beta_v)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        """Discard all state; a new seed therefore starts independently."""
        self._ids = []
        self._index = {}
        self._raw = np.empty(0, dtype=float)
        self._ema = np.empty(0, dtype=float)
        self._variance = np.empty(0, dtype=float)

    @staticmethod
    def _numpy(values) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        return np.asarray(values)

    def update(self, task_ids, raw_losses) -> None:
        """Update observed tasks, using the previous EMA in the residual."""
        ids = self._numpy(task_ids).reshape(-1)
        losses = self._numpy(raw_losses).astype(float, copy=False).reshape(-1)
        if len(ids) != len(losses) or len(ids) == 0:
            raise ValueError("task_ids and raw_losses must be non-empty and have equal length")
        keys = [x.item() if hasattr(x, "item") else x for x in ids]
        if len(set(keys)) != len(keys):
            raise ValueError("task_ids must be unique within an update")
        if not np.isfinite(losses).all():
            raise ValueError("raw_losses must contain only finite values")

        for key, loss in zip(keys, losses):
            if key not in self._index:
                self._index[key] = len(self._ids)
                self._ids.append(key)
                self._raw = np.append(self._raw, loss)
                self._ema = np.append(self._ema, loss)
                self._variance = np.append(self._variance, 0.0)
                continue
            i = self._index[key]
            previous = self._ema[i]
            residual = loss - previous
            self._raw[i] = loss
            self._variance[i] = (self.beta_v * self._variance[i]
                                 + (1.0 - self.beta_v) * residual * residual)
            self._ema[i] = self.beta * previous + (1.0 - self.beta) * loss

    def _indices(self, task_ids=None) -> np.ndarray:
        if task_ids is None:
            return np.arange(len(self._ids), dtype=int)
        ids = self._numpy(task_ids).reshape(-1)
        keys = [x.item() if hasattr(x, "item") else x for x in ids]
        try:
            return np.asarray([self._index[key] for key in keys], dtype=int)
        except KeyError as error:
            raise KeyError(f"unobserved task ID {error.args[0]!r}") from error

    def get_scores(self, mode: str = "noise_aware", task_ids=None) -> np.ndarray:
        """Return scores in requested ID order (insertion order by default)."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        idx = self._indices(task_ids)
        if mode == "raw":
            return self._raw[idx].copy()
        if mode == "ema":
            return self._ema[idx].copy()
        instability = np.sqrt(np.maximum(self._variance[idx], 0.0) + self.eps)
        return self._ema[idx] - self.gamma * instability

    def get_state(self, task_ids=None) -> dict:
        """Return detached diagnostic arrays in requested ID order."""
        idx = self._indices(task_ids)
        return {
            "task_ids": [self._ids[i] for i in idx],
            "raw_losses": self._raw[idx].copy(),
            "ema_difficulty": self._ema[idx].copy(),
            "variance": self._variance[idx].copy(),
            "instability": np.sqrt(np.maximum(self._variance[idx], 0.0) + self.eps),
        }


class NoiseAwareCVaRTasks:
    """CVaR-KDE leader whose only change is the supplied priority score.

    All task losses are observed on every Remake training iteration.  The
    original raw selector remains active for the first ``warmup`` iterations;
    the state is nevertheless updated during warm-up.
    """

    def __init__(self, alpha: float = 0.8, mode: str = "noise_aware",
                 beta: float = 0.9, beta_v: float = 0.9, gamma: float = 0.5,
                 eps: float = 1e-8, warmup: int = 50):
        if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be finite and in (0, 1)")
        if mode not in TaskPriorityEstimator.MODES:
            raise ValueError(f"mode must be one of {TaskPriorityEstimator.MODES}")
        if not isinstance(warmup, (int, np.integer)) or warmup < 0:
            raise ValueError("warmup must be a non-negative integer")
        self.alpha = float(alpha)
        self.mode = mode
        self.warmup = int(warmup)
        self.estimator = TaskPriorityEstimator(beta, beta_v, gamma, eps)
        self.reset()

    @staticmethod
    def _hard(values: np.ndarray, alpha: float):
        xi = kde_quantile(values, alpha)
        hard = np.flatnonzero(values >= xi)
        if not len(hard):
            hard = np.array([int(np.nanargmax(values))])
        return hard, xi

    def reset(self) -> None:
        self.estimator.reset()
        self.iteration = 0
        self.xi = None
        self.raw_xi = None
        self.selection_counts = None
        self.previous_hard = None
        self.last_diagnostics = {}

    def select(self, task_losses: np.ndarray) -> np.ndarray:
        losses = np.asarray(task_losses, dtype=float).reshape(-1)
        if len(losses) == 0 or not np.isfinite(losses).all():
            raise ValueError("task_losses must be a non-empty finite vector")
        task_ids = np.arange(len(losses))
        self.estimator.update(task_ids, losses)
        active_mode = "raw" if self.mode == "raw" or self.iteration < self.warmup else self.mode
        scores = self.estimator.get_scores(active_mode, task_ids)
        hard, self.xi = self._hard(scores, self.alpha)
        raw_hard, self.raw_xi = self._hard(losses, self.alpha)
        if self.selection_counts is None:
            self.selection_counts = np.zeros(len(losses), dtype=int)
        self.selection_counts[hard] += 1
        previous = set() if self.previous_hard is None else set(self.previous_hard.tolist())
        current, raw = set(hard.tolist()), set(raw_hard.tolist())
        union = previous | current
        state = self.estimator.get_state(task_ids)
        removed = sorted(raw - current)
        replacements = sorted(current - raw)
        def changed_details(indices):
            return [{
                "task_id": int(i),
                "raw_loss": float(losses[i]),
                "ema_difficulty": float(state["ema_difficulty"][i]),
                "instability": float(state["instability"][i]),
                "priority_score": float(scores[i]),
            } for i in indices]
        self.last_diagnostics = {
            "iteration": self.iteration,
            "active_priority_mode": active_mode,
            "raw_task_losses": losses.copy(),
            "ema_difficulty": state["ema_difficulty"],
            "instability": state["instability"],
            "priority_scores": scores.copy(),
            "kde_threshold": float(self.xi),
            "raw_kde_threshold": float(self.raw_xi),
            "selected_task_ids": hard.copy(),
            "raw_selected_task_ids": raw_hard.copy(),
            "n_selected": int(len(hard)),
            "selection_frequency": self.selection_counts.copy(),
            "jaccard_previous": 1.0 if self.previous_hard is None else len(previous & current) / len(union),
            "removed_task_ids": np.asarray(removed, dtype=int),
            "replacement_task_ids": np.asarray(replacements, dtype=int),
            "removed_tasks": changed_details(removed),
            "replacement_tasks": changed_details(replacements),
            "n_removed": len(removed),
            "n_replacements": len(replacements),
            "selected_raw_loss_mean": float(losses[hard].mean()),
            "selected_instability_mean": float(state["instability"][hard].mean()),
        }
        self.previous_hard = hard.copy()
        self.iteration += 1
        return hard


class KDPPSamples:
    """Follower: k-DPP subsets per task with the multiplicative weight update of Eq. (6).

    Args:
        frac: Subset size k as a fraction of each task's samples.
        eta: Sample-weight learning rate eta_s.
        is_grad: Weight the gradient by ``w_i / q_i`` (unbiased for the full
            weighted loss) instead of ``w_i``.
        kernel: ``"diag"`` (paper, L = diag(w)) or ``"qd"`` (quality-diversity,
            L = diag(sqrt w) S_rbf diag(sqrt w); not in the paper).
    """

    def __init__(self, frac: float = 0.4, eta: float = 0.1, is_grad: bool = True, kernel: str = "diag"):
        if kernel not in ("diag", "qd"):
            raise ValueError(f"unknown kernel {kernel!r}")
        self.frac, self.eta, self.is_grad, self.kernel = frac, eta, is_grad, kernel

    def init(self, W_util: torch.Tensor, slices: list, X: torch.Tensor, rng) -> None:
        """Start from the utility weights; keep the task slices, inputs and generator.

        Args:
            W_util: Eq. (3) weights of the training samples, tensor (n,) (updated in place).
            slices: Per task, the indices of its samples in the training arrays.
            X: Training inputs, tensor (n, d) (used by the ``"qd"`` kernel).
            rng: Numpy random generator of the k-DPP draws.
        """
        self.W, self.slices, self.X, self.rng = W_util, slices, X, rng

    @property
    def weights(self) -> torch.Tensor:
        """Current sample weights w_t.

        Returns:
            Tensor of shape (n,).
        """
        return self.W

    def select(self, hard: np.ndarray):
        """Draw a k-DPP subset of every selected task and compute its gradient weights.

        Args:
            hard: Indices of the tasks selected by the leader.

        Returns:
            ``(idx, weights)``: sample indices and gradient weights normalised to mean 1.
        """
        idx_l, q_l = [], []
        for i in hard:
            sl = self.slices[i]
            wt = self.W[sl].numpy()
            k = max(1, int(self.frac * len(sl)))
            d = DiagonalKDPP(wt, k) if self.kernel == "diag" else KDPP.quality_diversity(wt, self.X[sl].numpy(), k)
            S = d.sample(self.rng)
            idx_l.append(sl[S]); q_l.append(d.marginals()[S])  # q_i = P(i in S)
        # kept for ``update``: subset size per task and inclusion probabilities
        self._sizes = [len(s) for s in idx_l]
        self._q = np.concatenate(q_l)
        idx = np.concatenate(idx_l)
        gw = self.W[idx]
        if self.is_grad:
            gw = gw / torch.as_tensor(np.maximum(self._q, 1e-3), dtype=DT)
        return idx, gw / gw.mean()

    def update(self, hard, idx, per_sample_loss) -> None:
        """Multiplicative weight update of Eq. (6) with the correction 1/q_i; weights stay mean-1 per task.

        Args:
            hard: Indices of the selected tasks.
            idx: Indices of the samples used in the step (from ``select``).
            per_sample_loss: Unweighted BCE of those samples.
        """
        upd = np.zeros_like(per_sample_loss)
        pos = 0
        for n in self._sizes:  # centre the losses within each task
            li = per_sample_loss[pos:pos + n]
            upd[pos:pos + n] = li - li.mean()
            pos += n
        expo = np.clip(self.eta * upd / np.maximum(self._q, 1e-3), -5, 5)  # clipped for stability
        idx_t = torch.as_tensor(idx)
        with torch.no_grad():
            self.W[idx_t] = self.W[idx_t] * torch.tensor(np.exp(expo), dtype=DT)
            for i in hard:
                sl = self.slices[i]
                self.W[sl] = torch.clamp(self.W[sl] / self.W[sl].mean(), 1e-3, 1e3)
