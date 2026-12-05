"""Numerical diagnostics and atomic training state; no invalid-value replacement."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


def finite(value, operation, seed, iteration, task=None):
    good = torch.isfinite(value) if isinstance(value, torch.Tensor) else np.isfinite(value)
    if not bool(good.all()):
        bad = (~good).nonzero().tolist() if isinstance(good, torch.Tensor) else np.argwhere(~good).tolist()
        raise FloatingPointError(f"seed={seed} iteration={iteration} task={task} operation={operation} nonfinite_indices={bad[:10]}")


def checked_step(loss, net, optimizer, cfg, iteration, task=None):
    finite(loss, "loss_before_backward", cfg.seed, iteration, task)
    optimizer.zero_grad()
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            finite(p.grad, f"gradient:{name}", cfg.seed, iteration, task)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip or float("inf"), error_if_nonfinite=True)
    optimizer.step()
    for name, p in net.named_parameters():
        finite(p, f"parameter_after_step:{name}", cfg.seed, iteration, task)
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                finite(value, f"optimizer:{name}", cfg.seed, iteration, task)
    return float(norm)


def atomic_torch_save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def fingerprint(md, cfg, selector=None, follower=None):
    settings = asdict(cfg)
    for name in ("checkpoint_path", "baseline_cache_dir", "stop_requested", "checkpoint_seconds"):
        settings.pop(name, None)
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for source in (Path(__file__), Path(__file__).with_name("training.py"), Path(__file__).with_name("meta_net.py")):
        h.update(source.read_bytes())
    for a in (md.X, md.lab, md.w, md.tid, md.src, md.is_val):
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    if selector is not None:
        h.update(type(selector).__name__.encode())
        h.update(json.dumps(asdict(selector.cfg) if hasattr(selector, "cfg") else
                            {k: v for k, v in vars(selector).items() if isinstance(v, (float, int, str))}, sort_keys=True).encode())
    if follower is not None:
        h.update(type(follower).__name__.encode())
        h.update(json.dumps({k:v for k,v in vars(follower).items() if isinstance(v,(float,int,str))},sort_keys=True).encode())
    return h.hexdigest()


class TrainingInterrupted(RuntimeError):
    pass
