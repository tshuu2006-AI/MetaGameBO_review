import unittest

import numpy as np
import torch

from benchmarks.forrester import make_meta_tasks
from models.malibo.meta_net import DT, MetaNet
from models.malibo.training import MetaTrainConfig, meta_train, prepare_meta_data
from models.metagamebo_remake.game import CVaRTasks, KDPPSamples
from models.metagamebo_remake.gradient_utility import (
    GradientUtilityCVaRTasks, dual_alignment, empirical_tail_weights, last_layer_task_gradients,
)


def gradient_check(tasks, step=0):
    """Compare the analytical head with autograd, and measure proxy agreement."""
    cfg = MetaTrainConfig(seed=4, iters=step, net={"hidden": 8, "num_features": 5, "num_layers": 3})
    if step:
        net, _ = meta_train(tasks, cfg, CVaRTasks(), KDPPSamples())
    else:
        torch.manual_seed(cfg.seed)
        net = MetaNet(num_tasks=len(tasks), **cfg.net).to(DT).eval()
    md = prepare_meta_data(tasks, seed=cfg.seed)
    train = ~md.is_val
    x, labels, weights = (torch.as_tensor(a[train], dtype=DT) for a in (md.X, md.lab, md.w))
    ids = torch.as_tensor(md.tid[train], dtype=torch.long)
    counts = torch.bincount(ids, minlength=len(tasks)+1)
    phi, _ = net.features(x)
    logits = net(x, ids)
    sample_losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    task_losses = torch.stack([(sample_losses[ids == i] * weights[ids == i]).mean()
                               for i in range(1, len(tasks)+1)])
    proxy = last_layer_task_gradients(phi, logits, labels, weights, ids, counts)
    exact, full = [], []
    params = tuple(net.parameters())
    for loss in task_losses:
        grads = torch.autograd.grad(loss, params, retain_graph=True)
        full.append(torch.cat([g.flatten() for g in grads]))
        exact.append(torch.cat([g.flatten() for p, g in zip(params, grads)
                                if p is net.mean.weight or p is net.mean.bias]))
    torch.testing.assert_close(proxy, torch.stack(exact), rtol=1e-12, atol=1e-13)
    losses = task_losses.detach().numpy()
    return (dual_alignment(proxy, losses, .8).numpy(),
            dual_alignment(torch.stack(full), losses, .8).numpy())


class GradientUtilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fractional_tail_and_ties(self):
        np.testing.assert_allclose(empirical_tail_weights([1, 2, 3], .5), [0, 1/3, 2/3])
        np.testing.assert_allclose(empirical_tail_weights([0, 1, 1, 4], .5), [0, .25, .25, .5])
        weights = empirical_tail_weights(np.arange(200), .8)
        np.testing.assert_array_equal(weights[:160], 0)
        np.testing.assert_allclose(weights[160:], 1/40)
        np.testing.assert_allclose(empirical_tail_weights([2, 2], .99), [.5, .5])

    def test_zero_and_conflict(self):
        g = torch.tensor([[1, 0], [-2, 0], [0, 0]], dtype=DT)
        a = dual_alignment(g, [3, 2, 1], .8)
        torch.testing.assert_close(a[2], torch.zeros(2, dtype=DT))
        self.assertLess(a[0, 0], 0)
        self.assertGreater(a[0, 1], 0)
        torch.testing.assert_close(dual_alignment(torch.zeros_like(g), [3, 2, 1], .8),
                                   torch.zeros_like(a))

    def test_extreme_logits_bias_and_weighted_row_mean(self):
        phi = torch.tensor([[2], [3], [4]], dtype=DT)
        logits = torch.tensor([-1000, 1000, 0], dtype=DT)
        labels = torch.tensor([0, 0, 1], dtype=DT)
        weights = torch.tensor([5, 3, 2], dtype=DT)
        result = last_layer_task_gradients(phi, logits, labels, weights, torch.tensor([1, 1, 2]),
                                           torch.tensor([0, 2, 1]))
        torch.testing.assert_close(result, torch.tensor([[4.5, 1.5], [-4, -1]], dtype=DT))

    def test_autograd_synthetic_and_forrester(self):
        from models.base import Task
        x = np.linspace(0, 1, 12)[:, None]
        gradient_check([Task(X=x, y=(x[:, 0]-offset)**2) for offset in (.2, .4, .8)])
        for step in (0, 10):
            proxy, full = gradient_check(make_meta_tasks(12, 32, 0), step)
            self.assertTrue(np.isfinite(proxy).all() and np.isfinite(full).all())
            self.assertTrue((np.abs(proxy) <= 1).all())

    def test_warmup_refresh_and_cache(self):
        selector = GradientUtilityCVaRTasks(kappa=.5, warmup=2, alignment_interval=2)
        _, log = meta_train(make_meta_tasks(6, 12, 1), MetaTrainConfig(iters=6), selector,
                            KDPPSamples(), log_every=1)
        self.assertEqual([d["cache_age"] for d in log.diagnostics], [None, None, 0, 1, 0, 1])
        self.assertEqual(selector.alignment_updates, 2)
        for d in log.diagnostics:
            raw, score = np.array(d["raw_task_losses"]), np.array(d["priority_scores"])
            np.testing.assert_allclose(score, raw * (1 + .5 * np.array(d["alignment_min"])))
            self.assertTrue((score >= .5 * raw).all() and (score <= 1.5 * raw).all())
            np.testing.assert_array_equal(d["selected_task_ids"], CVaRTasks().select(score))

    def test_kappa_zero_exact_including_follower_and_parameters(self):
        class TracedFollower(KDPPSamples):
            def __init__(self):
                super().__init__()
                self.steps = []

            def update(self, hard, idx, per_sample_loss):
                super().update(hard, idx, per_sample_loss)
                self.steps.append((hard.copy(), idx.copy(), self.weights.clone()))

        tasks = make_meta_tasks(8, 16, 3)
        cfg = MetaTrainConfig(seed=3, iters=50, net={"hidden": 8, "num_features": 5, "num_layers": 3})
        snapshots = [[], []]
        followers = [TracedFollower(), TracedFollower()]
        runs = []
        for i, selector in enumerate((CVaRTasks(), GradientUtilityCVaRTasks(kappa=0, warmup=0))):
            def capture(s):
                snapshots[i].append((s.task_losses, s.hard, s.xi,
                                     [p.detach().clone() for p in s.net.parameters()]))
            runs.append(meta_train(tasks, cfg, selector, followers[i], callback=capture, log_every=1))
        for i in (0, 9, 49):
            for a, b in zip(snapshots[0][i][:3], snapshots[1][i][:3]):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(snapshots[0][i][3], snapshots[1][i][3]):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            for a, b in zip(followers[0].steps[i], followers[1].steps[i]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(runs[0][1].step_diagnostics[i], runs[1][1].step_diagnostics[i])
            d = runs[1][1].diagnostics[i]
            self.assertEqual(d["priority_scores"], d["raw_task_losses"])
            self.assertIsNone(d["cache_age"])
            if i + 1 < cfg.iters:
                for a, b in zip(snapshots[0][i + 1][3], snapshots[1][i + 1][3]):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
        for a, b in zip(runs[0][0].parameters(), runs[1][0].parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertEqual(runs[0][1].final, runs[1][1].final)


if __name__ == "__main__":
    unittest.main()
