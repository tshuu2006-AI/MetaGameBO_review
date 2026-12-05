import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from models.metrics import empirical_cvar
from models.malibo.training import MetaTrainConfig, meta_train
from models.metagamebo_remake.cvar import (
    EmpiricalCVaRTasks,
    SmoothCVaRTasks,
    empirical_cvar_weights,
    smooth_cvar_value,
    smooth_cvar_weights,
)
from models.metagamebo_remake.game import KDPPSamples


torch.set_num_threads(1)


class SmoothCVaRMathTests(unittest.TestCase):
    def check_feasible(self, losses, alpha=0.8, tau=0.025):
        x = torch.as_tensor(losses, dtype=torch.float64)
        p, info = smooth_cvar_weights(x, alpha, tau)
        cap = 1 / (len(x) * (1 - alpha))
        self.assertFalse(p.requires_grad)
        self.assertTrue(bool(torch.isfinite(p).all()))
        self.assertTrue(bool((p >= 0).all()))
        self.assertLessEqual(float(p.max()), cap + 1e-12)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=11)
        self.assertLessEqual(abs(info["threshold_residual"]), 1e-11)
        self.assertGreaterEqual(info["ess"] + 1e-10, len(x) * (1 - alpha))
        order = torch.argsort(x)
        self.assertTrue(bool((torch.diff(p[order]) >= -1e-13).all()))
        return p, info

    def test_sizes_uniform_distinct_negative_and_ties(self):
        for m in (1, 2, 3, 200):
            with self.subTest(m=m):
                self.check_feasible(torch.linspace(-2, 3, m))
                p, _ = self.check_feasible(torch.full((m,), -3.0))
                torch.testing.assert_close(p, torch.full_like(p, 1 / m), rtol=1e-11, atol=1e-13)
        p, _ = self.check_feasible([-2, -1, -1, 0, 4])
        self.assertAlmostEqual(float(p[1]), float(p[2]), places=14)

    def test_small_and_large_tau_and_numerical_stability(self):
        self.check_feasible([-1000, -1, 0, 1, 1000], tau=1e-6)
        p, _ = self.check_feasible([-4, 0, 7], tau=100.0)
        self.assertLess(float(p.max() - p.min()), 0.04)

    def test_200_task_cap(self):
        p, info = self.check_feasible(torch.arange(200), alpha=0.8)
        self.assertLessEqual(float(p.max()), 0.025 + 1e-12)
        self.assertAlmostEqual(info["cvar_cap"], 0.025)

    def test_invalid_inputs(self):
        good = torch.tensor([0.0, 1.0], dtype=torch.float64)
        for alpha in (-0.1, 0.0, 1.0, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                smooth_cvar_weights(good, alpha, 0.1)
        for tau in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                smooth_cvar_weights(good, 0.8, tau)
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                smooth_cvar_weights(torch.tensor([0.0, bad]), 0.8, 0.1)
        with self.assertRaises(ValueError):
            smooth_cvar_weights(torch.empty(0), 0.8, 0.1)

    def test_risk_converges_and_obeys_error_bound(self):
        x = torch.tensor([-1.0, 0.2, 0.3, 2.0, 4.0], dtype=torch.float64)
        hard = empirical_cvar(x.numpy(), 0.7)
        errors = []
        for tau in (0.5, 0.1, 0.02, 0.002):
            value = float(smooth_cvar_value(x, 0.7, tau))
            error = value - hard
            self.assertGreaterEqual(error, -1e-12)
            self.assertLessEqual(error, tau * math.log(2) / 0.3 + 1e-10)
            errors.append(error)
        self.assertLess(errors[-1], errors[0])
        self.assertLess(errors[-1], 1e-3)

    def test_analytical_weights_match_autograd_and_finite_difference(self):
        x = torch.tensor([-0.5, 0.1, 0.7, 2.0], dtype=torch.float64, requires_grad=True)
        p, _ = smooth_cvar_weights(x.detach(), 0.6, 0.15)
        value = smooth_cvar_value(x, 0.6, 0.15)
        value.backward()
        torch.testing.assert_close(x.grad, p, rtol=1e-10, atol=1e-12)
        eps = 1e-6
        finite = []
        for i in range(len(x)):
            plus, minus = x.detach().clone(), x.detach().clone()
            plus[i] += eps
            minus[i] -= eps
            finite.append((smooth_cvar_value(plus, 0.6, 0.15) - smooth_cvar_value(minus, 0.6, 0.15)) / (2 * eps))
        torch.testing.assert_close(torch.stack(finite), p, rtol=2e-7, atol=2e-8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cpu_gpu_consistency(self):
        x = torch.linspace(-3, 5, 200, dtype=torch.float64)
        cpu, ci = smooth_cvar_weights(x, 0.8, 0.025)
        gpu, gi = smooth_cvar_weights(x.cuda(), 0.8, 0.025)
        torch.testing.assert_close(cpu, gpu.cpu(), rtol=1e-12, atol=1e-13)
        self.assertAlmostEqual(ci["xi"], gi["xi"], places=11)


class EmpiricalCVaRTests(unittest.TestCase):
    def test_fractional_tail(self):
        p, info = empirical_cvar_weights(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), 0.5)
        torch.testing.assert_close(p, torch.tensor([0.0, 1 / 3, 2 / 3], dtype=p.dtype))
        self.assertAlmostEqual(info["empirical_cvar"], (3 + 0.5 * 2) / 1.5)

    def test_ties_are_symmetric(self):
        p, _ = empirical_cvar_weights(torch.tensor([0.0, 1.0, 1.0, 1.0]), 0.5)
        torch.testing.assert_close(p[1:], torch.full((3,), 1 / 3, dtype=p.dtype))
        self.assertEqual(float(p[0]), 0.0)
        p, _ = empirical_cvar_weights(torch.ones(3), 0.8)
        torch.testing.assert_close(p, torch.full_like(p, 1 / 3))

    def test_forrester_shape_reference(self):
        losses = torch.arange(200, dtype=torch.float64)
        p, _ = empirical_cvar_weights(losses, 0.8)
        self.assertEqual(int((p > 0).sum()), 40)
        torch.testing.assert_close(p[-40:], torch.full((40,), 0.025, dtype=p.dtype))
        self.assertEqual(float(p[:-40].sum()), 0.0)


class SmoothCVaRIntegrationTests(unittest.TestCase):
    def test_unchanged_follower_smoke(self):
        x = np.linspace(0, 1, 8).reshape(-1, 1)
        tasks = [SimpleNamespace(X=x, y=(x[:, 0] - shift) ** 2) for shift in (0.2, 0.8, 0.5)]
        cfg = MetaTrainConfig(
            iters=3,
            protocol="controlled",
            split_mode="observation",
            device="cpu",
            grad_clip=1.0,
            net=dict(hidden=4, num_layers=2, num_features=2),
        )
        _, log = meta_train(tasks, cfg, SmoothCVaRTasks(0.8, 0.025), KDPPSamples(), log_every=1)
        self.assertEqual(len(log.diagnostics), 3)
        self.assertEqual(log.final["local_model_time"], 0.0)
        self.assertIn("threshold_residual", log.diagnostics[-1])
        self.assertAlmostEqual(sum(log.diagnostics[-1]["task_weights"]), 1.0, places=11)
        # Optional empirical selector uses the identical follower interface.
        _, empirical_log = meta_train(tasks, cfg, EmpiricalCVaRTasks(0.8), KDPPSamples(), log_every=1)
        self.assertEqual(len(empirical_log.diagnostics), 3)


if __name__ == "__main__":
    unittest.main()
