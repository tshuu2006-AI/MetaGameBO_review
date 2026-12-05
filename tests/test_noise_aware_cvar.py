import unittest
from types import SimpleNamespace

import numpy as np
import torch

from models.malibo.training import MetaTrainConfig, meta_train
from models.metagamebo_remake.game import (
    CVaRTasks,
    KDPPSamples,
    NoiseAwareCVaRTasks,
    TaskPriorityEstimator,
)


torch.set_num_threads(1)


class TaskPriorityEstimatorTests(unittest.TestCase):
    def test_constant_persistent_and_single_task_sequences(self):
        estimator = TaskPriorityEstimator(beta=0.9, beta_v=0.9, gamma=0.5)
        for _ in range(20):
            estimator.update(["low", "high"], [1.0, 4.0])
        state = estimator.get_state(["low", "high"])
        np.testing.assert_allclose(state["ema_difficulty"], [1.0, 4.0])
        np.testing.assert_allclose(state["variance"], [0.0, 0.0])
        self.assertGreater(estimator.get_scores()[1], estimator.get_scores()[0])
        one = TaskPriorityEstimator()
        one.update([7], [2.5])
        np.testing.assert_allclose(one.get_scores("ema"), [2.5])

    def test_temporary_spike_is_suppressed_relative_to_persistent_difficulty(self):
        estimator = TaskPriorityEstimator(beta=0.9, beta_v=0.9, gamma=0.5)
        for _ in range(20):
            estimator.update([0, 1], [3.0, 1.0])
        estimator.update([0, 1], [3.0, 10.0])
        raw = estimator.get_scores("raw")
        score = estimator.get_scores("noise_aware")
        self.assertGreater(raw[1], raw[0])
        self.assertGreater(score[0], score[1])

    def test_equal_ema_with_different_instability_penalizes_unstable_task(self):
        estimator = TaskPriorityEstimator(beta=0.5, beta_v=0.0, gamma=1.0)
        estimator.update([0, 1], [2.0, 2.0])
        estimator.update([0, 1], [2.0, 4.0])
        estimator.update([0, 1], [2.0, 1.0])  # both EMA values are now 2
        state = estimator.get_state()
        self.assertAlmostEqual(state["ema_difficulty"][0], state["ema_difficulty"][1])
        self.assertLess(estimator.get_scores()[1], estimator.get_scores()[0])

    def test_monotone_decrease_has_ema_lag_and_can_be_penalized(self):
        estimator = TaskPriorityEstimator(beta=0.9, beta_v=0.9, gamma=1.0)
        for value in np.linspace(10.0, 1.0, 20):
            estimator.update([0], [value])
        state = estimator.get_state()
        self.assertGreater(state["ema_difficulty"][0], state["raw_losses"][0])
        # Counterexample: rapid genuine learning also looks unstable and lowers priority.
        self.assertLess(estimator.get_scores("noise_aware")[0], estimator.get_scores("ema")[0])

    def test_missing_observations_and_stable_id_mapping(self):
        estimator = TaskPriorityEstimator(beta=0.5, beta_v=0.5, gamma=0.0)
        estimator.update([20, 10], [2.0, 1.0])
        estimator.update([10], [3.0])
        np.testing.assert_allclose(estimator.get_scores("ema", [20, 10]), [2.0, 2.0])
        np.testing.assert_allclose(estimator.get_scores("raw", [10, 20]), [3.0, 2.0])

    def test_reset_is_seed_independent(self):
        estimator = TaskPriorityEstimator()
        estimator.update([0], [9.0])
        estimator.reset()
        estimator.update([0], [1.0])
        np.testing.assert_allclose(estimator.get_scores("ema"), [1.0])

    def test_gamma_zero_and_beta_zero_equivalences(self):
        n1 = TaskPriorityEstimator(beta=0.9, beta_v=0.9, gamma=0.0)
        raw = TaskPriorityEstimator(beta=0.0, beta_v=0.9, gamma=0.0)
        for values in ([1.0, 3.0], [2.0, 1.0], [4.0, 2.0]):
            n1.update([0, 1], values)
            raw.update([0, 1], values)
        np.testing.assert_array_equal(n1.get_scores("noise_aware"), n1.get_scores("ema"))
        np.testing.assert_array_equal(raw.get_scores("noise_aware"), raw.get_scores("raw"))

    def test_independent_noise_stationary_variance(self):
        beta, sigma = 0.9, 2.0
        rng = np.random.default_rng(123)
        estimator = TaskPriorityEstimator(beta=beta, gamma=0.0)
        ema = []
        for t, value in enumerate(5.0 + rng.normal(0.0, sigma, 40000)):
            estimator.update([0], [value])
            if t >= 2000:
                ema.append(estimator.get_scores("ema")[0])
        expected = (1.0 - beta) / (1.0 + beta) * sigma ** 2
        self.assertAlmostEqual(np.var(ema), expected, delta=0.025)
        self.assertLess(np.var(ema), sigma ** 2 * 0.08)

    def test_invalid_parameters_and_inputs(self):
        for kwargs in ({"beta": -0.1}, {"beta": 1.0}, {"beta_v": float("nan")},
                       {"gamma": -1.0}, {"eps": 0.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TaskPriorityEstimator(**kwargs)
        estimator = TaskPriorityEstimator()
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                estimator.update([0], [bad])
        with self.assertRaises(ValueError):
            estimator.update([0, 0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            estimator.get_scores("unknown")
        with self.assertRaises(KeyError):
            estimator.get_scores("raw", [99])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cpu_gpu_input_consistency(self):
        cpu, gpu = TaskPriorityEstimator(), TaskPriorityEstimator()
        for values in ([1.0, 4.0], [2.0, 3.0], [5.0, 1.0]):
            cpu.update(torch.tensor([0, 1]), torch.tensor(values, dtype=torch.float64))
            gpu.update(torch.tensor([0, 1], device="cuda"),
                       torch.tensor(values, dtype=torch.float64, device="cuda"))
        np.testing.assert_array_equal(cpu.get_scores(), gpu.get_scores())


class NoiseAwareSelectorTests(unittest.TestCase):
    def test_ties_and_single_task_fallback(self):
        selector = NoiseAwareCVaRTasks(mode="ema", warmup=0)
        np.testing.assert_array_equal(selector.select(np.ones(5)), np.arange(5))
        np.testing.assert_array_equal(NoiseAwareCVaRTasks().select(np.array([2.0])), [0])

    def test_warmup_uses_raw_but_updates_statistics(self):
        selector = NoiseAwareCVaRTasks(mode="ema", warmup=2)
        selector.select(np.array([1.0, 3.0]))
        self.assertEqual(selector.last_diagnostics["active_priority_mode"], "raw")
        selector.select(np.array([4.0, 1.0]))
        self.assertEqual(selector.last_diagnostics["active_priority_mode"], "raw")
        selector.select(np.array([4.0, 1.0]))
        self.assertEqual(selector.last_diagnostics["active_priority_mode"], "ema")

    def test_raw_selection_exactly_matches_original_for_many_vectors(self):
        rng = np.random.default_rng(7)
        original = CVaRTasks(0.8)
        modified = NoiseAwareCVaRTasks(0.8, mode="raw", warmup=50)
        for _ in range(100):
            losses = rng.normal(size=200)
            np.testing.assert_array_equal(original.select(losses), modified.select(losses))
            self.assertEqual(original.xi, modified.xi)


class BaselineEquivalenceIntegrationTests(unittest.TestCase):
    def test_raw_pipeline_matches_original_through_iteration_50(self):
        x = np.linspace(0, 1, 10).reshape(-1, 1)
        tasks = [SimpleNamespace(X=x, y=(x[:, 0] - shift) ** 2)
                 for shift in (0.15, 0.45, 0.8, 0.95)]
        cfg = MetaTrainConfig(iters=50, seed=12,
                              net=dict(hidden=4, num_layers=2, num_features=2))
        snapshots = [[], []]

        def callback(which):
            def record(s):
                snapshots[which].append((s.it, s.task_losses.copy(), s.hard.copy(), s.xi,
                                         s.sample_weights.copy()))
            return record

        net_a, log_a = meta_train(tasks, cfg, CVaRTasks(0.8), KDPPSamples(),
                                  callback=callback(0), callback_every=1, log_every=1)
        net_b, log_b = meta_train(tasks, cfg, NoiseAwareCVaRTasks(0.8, "raw"), KDPPSamples(),
                                  callback=callback(1), callback_every=1, log_every=1)
        for checkpoint in (0, 9, 49):
            a, b = snapshots[0][checkpoint], snapshots[1][checkpoint]
            self.assertEqual(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            np.testing.assert_array_equal(a[2], b[2])
            self.assertEqual(a[3], b[3])
            np.testing.assert_array_equal(a[4], b[4])
            step_a, step_b = log_a.step_diagnostics[checkpoint], log_b.step_diagnostics[checkpoint]
            self.assertEqual(step_a, step_b)
        for key, tensor in net_a.state_dict().items():
            torch.testing.assert_close(tensor, net_b.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(log_a.final, log_b.final)


if __name__ == "__main__":
    unittest.main()
