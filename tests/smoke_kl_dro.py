"""Tiny CPU verification, no benchmark downloads or expensive fits."""
from types import SimpleNamespace
import numpy as np
import torch

from models.metagamebo_remake.task_weighting import kl_dro_weights


def smoke_training(selector="kl_dro", t_start=2.0, t_end=0.25):
    from models.malibo.training import MetaTrainConfig, meta_train
    from models.metagamebo_remake.task_weighting import KLDROTasks
    from models.metagamebo_remake.game import CVaRTasks, KDPPSamples
    torch.set_num_threads(1)
    x = np.linspace(0, 1, 8).reshape(-1, 1)
    tasks = [SimpleNamespace(X=x, y=(x[:, 0] - shift)**2) for shift in (0.2, 0.8)]
    cfg = MetaTrainConfig(iters=1, local_max_iters=2, local_patience=1, device="cpu",
                          net=dict(hidden=4, num_layers=2, num_features=2))
    ts = KLDROTasks(t_start, t_end) if selector == "kl_dro" else CVaRTasks()
    net, log = meta_train(tasks, cfg, ts, KDPPSamples())
    assert np.isfinite(log.final["train_avg"])
    assert len(log.task_entropy) == 1
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_weights():
    theta = torch.tensor([1.5, 2.0], dtype=torch.float64, requires_grad=True)
    losses = theta.square()
    local = torch.tensor([0.5, 1.0], dtype=torch.float64)
    p = kl_dro_weights(losses, local, 3, 10)
    assert not p.requires_grad and (p > 0).all() and (p < 1).all()
    torch.testing.assert_close(p.sum(), torch.tensor(1., dtype=p.dtype))
    noise = torch.tensor([12., 97.], dtype=p.dtype)
    torch.testing.assert_close(p, kl_dro_weights(losses + noise, local + noise, 3, 10))
    (p * losses).sum().backward()
    torch.testing.assert_close(theta.grad, p * 2 * theta.detach())
    for l in (torch.tensor([2.]), torch.tensor([2., 2.])):
        torch.testing.assert_close(kl_dro_weights(l, torch.zeros_like(l), 0, 1), torch.full_like(l, 1 / len(l)))
    smoke_training()
    smoke_training("cvar_kde")


if __name__ == "__main__":
    test_weights()
    print("KL-DRO checks passed")
