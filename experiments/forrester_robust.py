"""Controlled Remake-only Forrester ablations; classification and optional BO are separate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import time
import traceback
from dataclasses import asdict

import numpy as np
import torch

from benchmarks.forrester import BOUNDS, make_meta_tasks, sample_tasks
from experiments.common import _atomic_write
from models.malibo.training import MetaTrainConfig
from models.malibo.runtime import TrainingInterrupted
from models.metagamebo_remake.model import GameConfig, MetaGameBORemake
from models.metagamebo_remake.task_weighting import ablation_config
from models.metrics import empirical_cvar


VERSION = "forrester-controlled-v2.1"


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", choices=list("ABCDEFGHI"), default=["A", "E", "I"])
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds 0..N-1")
    ap.add_argument("--seed-values", type=int, nargs="+")
    ap.add_argument("--protocol", choices=["controlled", "historical"], default="controlled")
    ap.add_argument("--output", type=Path, default=Path(os.environ.get("METAGAMEBO_RESULTS", "results")) / "forrester_v2")
    ap.add_argument("--resume", type=Path, help="previous forrester_v2 output folder")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--n-tasks", type=int, default=200)
    ap.add_argument("--n-per-task", type=int, default=32)
    ap.add_argument("--local-max-iters", type=int, default=2000)
    ap.add_argument("--local-patience", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1., help="0 disables clipping")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--checkpoint-seconds", type=float, default=60.)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--pilot", action="store_true", help="8 tasks, 12 observations, 10 meta steps, 20 local steps; NOT a main result")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--bo-budget", type=int, default=0, help="optional target BO evaluations; 0 = classifier metrics only")
    ap.add_argument("--bo-targets", type=int, default=3)
    # None means retain the documented per-variant ablation setting.
    ap.add_argument("--score-mode", choices=["raw_loss", "excess_loss"])
    ap.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--scale-floor", type=float)
    ap.add_argument("--z-clip", type=float, help="0 disables clipping")
    ap.add_argument("--uniform-mix", type=float)
    ap.add_argument("--adaptive-ess", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--ess-ratio", type=float)
    ap.add_argument("--small-task-ess-ratio", type=float)
    ap.add_argument("--temperature-start", type=float)
    ap.add_argument("--temperature-end", type=float)
    ap.add_argument("--temperature-max", type=float)
    ap.add_argument("--bisection-max-iterations", type=int)
    ap.add_argument("--ess-tolerance", type=float)
    return ap


def policy(variant, args):
    c = ablation_config(variant)
    if variant in "ABE":
        return c  # fixed reference policies; overrides apply to modular C/D/F/G/H/I only
    for name in ("score_mode", "normalize", "scale_floor", "z_clip", "uniform_mix", "adaptive_ess", "ess_ratio", "small_task_ess_ratio", "temperature_max", "bisection_max_iterations", "ess_tolerance"):
        value = getattr(args, name)
        if value is not None:
            setattr(c, name, None if name == "z_clip" and value == 0 else value)
    if args.temperature_start is not None:
        c.t_start = args.temperature_start
    if args.temperature_end is not None:
        c.t_end = args.temperature_end
    c.__post_init__()
    return c


def configuration(args, variant):
    c = policy(variant, args)
    return dict(version=VERSION, variant=variant, policy=asdict(c), protocol=args.protocol,
                iters=args.iters, n_tasks=args.n_tasks, n_per_task=args.n_per_task,
                local_max_iters=args.local_max_iters, local_patience=args.local_patience,
                grad_clip=0. if args.protocol == "historical" else args.grad_clip, device=args.device, log_every=args.log_every,
                bo_budget=args.bo_budget, bo_targets=args.bo_targets, pilot=args.pilot,
                network=dict(hidden=16, num_layers=3, num_features=4) if args.pilot else {},
                lr=1e-3, weighting="lfbo", val_frac=0.2, emb_weight=0.1,
                follower=dict(frac=0.4, eta=0.1, is_grad=True, kernel="diag"), source_digest=source_digest())


def source_digest():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for directory in ("models/malibo", "models/metagamebo_remake"):
        for path in sorted((root / directory).glob("*.py")):
            h.update(path.read_bytes())
    for name in ("models/metrics.py", "models/lfbo/weighting.py", "benchmarks/forrester.py", "experiments/forrester_robust.py"):
        h.update((root / name).read_bytes())
    return h.hexdigest()


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def write_json(path, value):
    _atomic_write(Path(path), json.dumps(value, allow_nan=False, indent=2).encode())


def successful(path, config, seed):
    if not path.exists():
        return False
    try:
        r = json.loads(path.read_text())
        metrics_valid = all(isinstance(r.get(k), (int,float)) and np.isfinite(r[k]) for k in ("average_loss", "cvar_0.8", "runtime_seconds"))
        bo_valid = not config.get("bo_budget") or len(r.get("target_bo", {}).get("runs", [])) == config["bo_targets"]
        return r.get("status") == "success" and r.get("config") == config and r.get("seed") == seed and metrics_valid and bo_valid
    except (OSError, ValueError, TypeError):
        return False


def summarize(root, configs, seeds):
    records, rows = [], []
    for variant, config in configs.items():
        good, bad, incomplete = [], [], []
        for seed in seeds:
            p = root / config_id(config) / f"seed{seed}.json"
            r = json.loads(p.read_text()) if p.exists() else dict(status="missing", seed=seed)
            if successful(p, config, seed):
                good.append(r); records.append(r)
            elif r.get("status") == "failed":
                bad.append(seed)
            else:
                incomplete.append(seed)
        row = dict(variant=variant, successful=len(good), failed=len(bad), incomplete=len(incomplete),
                   failed_seeds=bad, incomplete_seeds=incomplete)
        for metric in ("average_loss", "cvar_0.8", "runtime_seconds"):
            values = np.array([r[metric] for r in good])
            row[metric + "_mean"] = float(values.mean()) if len(values) else None
            row[metric + "_se"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
        bo_runs = [run for r in good for run in r.get("target_bo", {}).get("runs", [])]
        row["bo_successful_targets"] = len(bo_runs)
        for metric in ("final_regret", "trajectory_mean", "warm_start"):
            values = np.array([run[metric] for run in bo_runs])
            row["bo_"+metric+"_mean"] = float(values.mean()) if len(values) else None
            row["bo_"+metric+"_se"] = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
        row["bo_final_regret_cvar"] = empirical_cvar([run["final_regret"] for run in bo_runs]) if bo_runs else None
        rows.append(row)
    paired = []
    base = {r["seed"]: r for r in records if r["variant"] == "A"}
    for variant in configs:
        if variant == "A":
            continue
        rs = [r for r in records if r["variant"] == variant and r["seed"] in base]
        for metric in ("average_loss", "cvar_0.8"):
            diff = np.array([r[metric] - base[r["seed"]][metric] for r in rs])
            paired.append(dict(variant=variant, baseline="A", metric=metric, paired_n=len(diff),
                               mean_difference=float(diff.mean()) if len(diff) else None,
                               se_difference=float(diff.std(ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else None))
    write_json(root / "summary.json", dict(results=rows, paired=paired, metric="held-out weighted BCE; NOT BO regret"))
    if rows:
        out = io.StringIO(); writer = csv.DictWriter(out, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        _atomic_write(root / "summary.csv", out.getvalue().encode())
    return rows


def target_bo(opt, args, seed, folder, stopping):
    runs = []
    for i, task in enumerate(sample_tasks(args.bo_targets, seed + 100_000)):
        path = folder / f"seed{seed}_target{i}.json"
        if path.exists():
            runs.append(json.loads(path.read_text())); continue
        if stopping():
            raise TrainingInterrupted("time budget reached before next BO target")
        init = np.random.default_rng([seed, i, 999]).random((min(5, args.bo_budget), 1))
        opt.rng = np.random.default_rng([seed, i, 777])
        h = opt.optimize(task, args.bo_budget, n_init=0, init=init)
        curve = task.normalized_regret(np.asarray(h.y))
        run = dict(target=i, seed=seed, normalized_regret=curve.tolist(), final_regret=float(curve[-1]),
                   trajectory_mean=float(curve.mean()), warm_start=float(curve[len(init)-1]),
                   fixed_budgets={str(k): float(curve[k-1]) for k in (5,10,20,50,100) if k <= len(curve)})
        write_json(path, run); runs.append(run)
    return dict(runs=runs, final_regret_cvar=empirical_cvar([r["final_regret"] for r in runs]))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.pilot:
        args.n_tasks, args.n_per_task, args.iters, args.local_max_iters, args.local_patience = 8, 12, 10, 20, 5
        args.log_every = 1
    if min(args.seeds, args.iters, args.n_tasks, args.n_per_task, args.local_max_iters, args.local_patience, args.log_every, args.bo_targets) < 1 or args.bo_budget < 0 or args.grad_clip < 0:
        raise ValueError("positive experiment sizes required")
    if args.hours is not None and (not np.isfinite(args.hours) or args.hours <= 0):
        raise ValueError("hours must be positive and finite")
    if args.protocol == "historical" and any(v not in ("A", "E") for v in args.variants):
        raise ValueError("historical reproduction is only defined for A and E")
    torch.set_num_threads(1)
    seeds = args.seed_values if args.seed_values is not None else list(range(args.seeds))
    root = args.output; root.mkdir(parents=True, exist_ok=True)
    if args.resume and args.resume.resolve() != root.resolve():
        import shutil
        shutil.copytree(args.resume, root, dirs_exist_ok=True)
    configs = {v: configuration(args, v) for v in args.variants}
    write_json(root / "manifest.json", dict(configurations=configs, seeds=seeds, pilot=args.pilot))
    if args.report_only:
        print(summarize(root, configs, seeds)); return 0
    stop = [False]
    def request_stop(signum, frame):
        stop[0] = True
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    deadline = time.monotonic() + args.hours * 3600 if args.hours else float("inf")
    def stopping():
        return stop[0] or time.monotonic() >= deadline
    for seed in seeds:
        # Seed-first scheduling produces paired pilot results before advancing seeds.
        for variant, config in configs.items():
            folder = root / config_id(config); folder.mkdir(exist_ok=True)
            path = folder / f"seed{seed}.json"
            if successful(path, config, seed):
                print(f"[Forrester] skip successful {variant} seed={seed}", flush=True); continue
            if stopping():
                summarize(root, configs, seeds); return 0
            write_json(folder / "config.json", config)
            cfg = MetaTrainConfig(seed=seed, iters=args.iters, protocol=args.protocol,
                                  grad_clip=args.grad_clip or None, device=args.device,
                                  local_max_iters=args.local_max_iters, local_patience=args.local_patience,
                                  net=config["network"], baseline_cache_dir=str(root / "local_cache"),
                                  checkpoint_path=str(folder / f"seed{seed}.train.pt"),
                                  checkpoint_seconds=args.checkpoint_seconds, stop_requested=stopping)
            selector = "cvar_kde" if variant == "A" else "erm" if variant == "B" else "kl_dro" if variant == "E" else "kl_dro_v2"
            game = GameConfig(task_selector=selector, weighting=policy(variant, args))
            if args.protocol == "historical":
                cfg.grad_clip = None
            opt = MetaGameBORemake(BOUNDS, seed=seed, cfg=cfg, game=game)
            print(f"[Forrester] start variant={variant} seed={seed} config={folder.name}", flush=True)
            start = time.monotonic()
            try:
                # Use the existing adapter and target model unchanged; customize logging only.
                from models.malibo.training import meta_train
                from models.malibo.adapters import BLRAdapter
                opt.net, opt.log = meta_train(make_meta_tasks(args.n_tasks, args.n_per_task, seed), cfg,
                                             *opt._selectors(), log_every=args.log_every)
                opt.adapter = BLRAdapter(opt.net, hessian=opt.hessian)
                final = opt.log.final
                result = dict(status="success", variant=variant, seed=seed, config=config,
                              average_loss=final["val_avg"], **{"cvar_0.8": final["val_cvar"]},
                              training=asdict(opt.log), runtime_seconds=time.monotonic()-start)
                if args.bo_budget:
                    result["target_bo"] = target_bo(opt, args, seed, folder, stopping)
                    result["runtime_seconds"] = time.monotonic()-start
                write_json(path, result)
                print(f"[Forrester] completed {variant} seed={seed} avg={result['average_loss']:.6f} CVaR={result['cvar_0.8']:.6f}", flush=True)
            except Exception as error:
                interrupted = isinstance(error, TrainingInterrupted)
                write_json(path, dict(status="interrupted" if interrupted else "failed", variant=variant,
                                     seed=seed, config=config, error=str(error), traceback=traceback.format_exc(),
                                     runtime_seconds=time.monotonic()-start))
                print(f"[Forrester] {'interrupted' if interrupted else 'FAILED'} {variant} seed={seed}: {error}", flush=True)
            summarize(root, configs, seeds)
    summary = summarize(root, configs, seeds)
    return 1 if any(r["failed"] or r["incomplete"] for r in summary) else 0


if __name__ == "__main__":
    raise SystemExit(main())
