"""Frozen experiment presets, not a new task policy."""
from dataclasses import asdict
import hashlib
import inspect
import json
from functools import lru_cache
from pathlib import Path

import torch

from models.malibo.meta_net import MetaNet, DT
from models.malibo.training import MetaTrainConfig, prepare_episode_data
from models.metagamebo_remake.model import GameConfig
from models.metagamebo_remake.task_weighting import ablation_config

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"A": "remake_cvar_kde", "E": "kl_dro_v1", "I20": "kl_dro_v2",
            "I21": "kl_dro_v2_1", "C": "raw_loss_kl_dro", "D": "excess_loss_kl_dro"}
LABELS = {"A": "MetaGameBO Remake CVaR-KDE", "E": "MetaGameBO KL-DRO V1",
          "I20": "MetaGameBO KL-DRO V2", "I21": "MetaGameBO KL-DRO V2.1",
          "C": "MetaGameBO Raw-loss KL-DRO", "D": "MetaGameBO Excess-loss KL-DRO"}


def policy(variant):
    c = ablation_config("I" if variant in ("I20", "I21") else variant)
    if variant == "I21":
        c.t_end, c.uniform_mix = 0.25, 0.05
    return c


def network_defaults():
    return {k: p.default for k,p in inspect.signature(MetaNet).parameters.items()
            if k not in ("input_dim", "num_tasks")}


def sources():
    names = ["models/malibo/training.py", "models/malibo/runtime.py", "models/malibo/meta_net.py",
             "models/metagamebo_remake/model.py", "models/metagamebo_remake/task_weighting.py",
             "models/metagamebo_remake/game.py", "models/metagamebo_remake/kdpp.py",
             "models/lfbo/weighting.py", "models/metrics.py", "models/base.py", "benchmarks/forrester.py"]
    return {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}


def configuration(variant, protocol, pilot=False, device="auto"):
    cfg, game = MetaTrainConfig(), GameConfig()
    net = network_defaults()
    if pilot:
        net.update(hidden=4, num_layers=2, num_features=2)
    return dict(schema="forrester-10seeds-v1", variant=variant, protocol=protocol,
        split_mode="observation" if protocol=="controlled" else "row",
        cvar_definition="fractional_tail" if protocol=="controlled" else "historical_top_floor",
        n_tasks=3 if pilot else 200, n_per_task=32,
        iters=3 if pilot else cfg.iters, local_max_iters=2 if pilot else cfg.local_max_iters,
        local_patience=1 if pilot else cfg.local_patience, local_tol=cfg.local_tol,
        lr=cfg.lr, gamma=cfg.gamma, weighting=cfg.weighting, val_frac=cfg.val_frac,
        emb_weight=cfg.emb_weight, alpha=cfg.alpha, net=net, dtype=str(DT),
        grad_clip=1.0 if protocol=="controlled" else None,
        follower=dict(frac=game.kdpp_frac, eta=game.eta_s, is_grad=game.is_grad, kernel="diag"),
        leader="cvar_kde" if variant=="A" else "kl_dro" if variant=="E" else "kl_dro_v2",
        policy=None if variant=="A" else asdict(policy(variant)), log_every=1 if pilot else 50,
        stage="meta_training_only", pilot=pilot, requested_device=device, sources=sources())


def identity(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()


def train_config(c, seed, **paths):
    return MetaTrainConfig(seed=seed, iters=c["iters"], lr=c["lr"], gamma=c["gamma"],
        weighting=c["weighting"], emb_weight=c["emb_weight"], alpha=c["alpha"], val_frac=c["val_frac"],
        net=c["net"], protocol=c["protocol"], split_mode=c["split_mode"], grad_clip=c["grad_clip"],
        local_max_iters=c["local_max_iters"], local_patience=c["local_patience"], local_tol=c["local_tol"], **paths)


def game_config(c):
    g=GameConfig(task_selector=c["leader"], weighting=policy(c["variant"]))
    if c["policy"] is not None:
        g.t_start,g.t_end=c["policy"]["t_start"],c["policy"]["t_end"]
    return g


def episode_metadata(tasks, c, seed):
    """Data/split/initialization evidence independent of policy and local-fit work."""
    import numpy as np
    cfg = train_config(c, seed)
    md = prepare_episode_data(tasks,cfg,dro=c["variant"]!="A")
    data_hash, split_hash = hashlib.sha256(), hashlib.sha256()
    for array in (md.X,md.lab,md.w,md.tid,md.src):
        data_hash.update(np.ascontiguousarray(array).tobytes())
    split_hash.update(md.is_val.tobytes())
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(seed)
        net = MetaNet(input_dim=tasks[0].X.shape[1],num_tasks=len(tasks),**c["net"]).to(DT)
        initial=hashlib.sha256()
        for name,tensor in net.state_dict().items():
            initial.update(name.encode());initial.update(tensor.numpy().tobytes())
    overlaps = []
    for i in range(md.n_tasks):
        own=md.tid==i+1
        overlaps.append(len(np.intersect1d(md.src[own & md.is_val],md.src[own & ~md.is_val])))
    return dict(data_sha256=data_hash.hexdigest(),split_sha256=split_hash.hexdigest(),
                initialization_sha256=initial.hexdigest(),original_observations=sum(len(t.y) for t in tasks),
                reweighted_rows=len(md.tid), validation_rows=int(md.is_val.sum()),
                validation_row_fraction=float(md.is_val.mean()),overlapping_observation_ids=sum(overlaps),
                missing_validation_tasks=[i for i in range(md.n_tasks) if not (md.is_val & (md.tid==i+1)).any()])


def same_episode(a,b):
    return all(a.get(k)==b.get(k) for k in ("data_sha256","split_sha256","initialization_sha256"))


@lru_cache(maxsize=256)
def expected_episode(config_json,seed):
    from benchmarks.forrester import make_meta_tasks
    c=json.loads(config_json)
    return episode_metadata(make_meta_tasks(c["n_tasks"],c["n_per_task"],seed),c,seed)
