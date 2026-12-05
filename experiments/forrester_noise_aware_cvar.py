"""Forrester-only runner for Stable CVaR (N1) and Noise-Aware CVaR (N2)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmarks.forrester import BOUNDS, make_meta_tasks
from models.malibo.training import MetaTrainConfig, meta_train
from models.metagamebo_remake.model import GameConfig, MetaGameBORemake


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "forrester-noise-aware-cvar-v1"
MODE_FOLDERS = {"raw": "raw_cvar", "ema": "stable_cvar", "noise_aware": "noise_aware_cvar"}
SOURCE_FILES = (
    "benchmarks/forrester.py",
    "models/malibo/training.py",
    "models/metagamebo_remake/game.py",
    "models/metagamebo_remake/model.py",
    "models/metagamebo_remake/kdpp.py",
    "models/lfbo/weighting.py",
)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("raw", "ema", "noise_aware"), required=True)
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--beta-v", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=2, help="run seeds 0..N-1")
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--output", type=Path, default=Path("results/forrester_noise_aware_cvar"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    return ap


def _validate(args) -> None:
    if args.seeds <= 0 or args.iterations <= 0:
        raise ValueError("seeds and iterations must be positive")
    if args.warmup < 0:
        raise ValueError("warmup must be non-negative")
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not 0.0 <= args.beta < 1.0 or not 0.0 <= args.beta_v < 1.0:
        raise ValueError("beta and beta-v must be in [0, 1)")
    if not math.isfinite(args.gamma) or args.gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")


def _hashes() -> dict:
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def configuration(args) -> dict:
    mode_gamma = 0.0 if args.mode == "ema" else args.gamma
    return {
        "schema": SCHEMA,
        "experiment": "N1" if args.mode == "ema" else "N2" if args.mode == "noise_aware" else "equivalence",
        "mode": args.mode,
        "beta": args.beta,
        "beta_v": args.beta_v,
        "gamma": mode_gamma,
        "warmup": args.warmup,
        "alpha_train": args.alpha,
        "alpha_evaluation": args.alpha,
        "seeds": list(range(args.seeds)),
        "iterations": args.iterations,
        "n_source_tasks": 200,
        "observations_per_task": 32,
        "learning_rate": 0.001,
        "logging_interval": 50,
        "bo_budget": 0,
        "dataset": "Forrester only",
        "training_branch": "MetaGameBO Remake hard CVaR-KDE + unchanged k-DPP follower",
        "sources_sha256": _hashes(),
    }


def config_id(config: dict) -> str:
    # The execution plan is not an algorithmic setting: this lets a later
    # --seeds 10 run reuse seeds 0 and 1 completed by the exploratory run.
    identity = dict(config)
    identity.pop("seeds", None)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _mean_se(values) -> tuple[float | None, float | None]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None


def _load_completed(folder: Path, config: dict) -> list[dict]:
    expected = config_id(config)
    completed = []
    for path in sorted((folder / "seed_results").glob("seed*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("status") == "success" and record.get("config_id") == expected:
            completed.append(record)
    return completed


def _baseline_audit(disabled: bool) -> dict:
    if disabled:
        return {"status": "disabled", "paired_comparison": False}
    paths = sorted((ROOT / "reference_results" / "forrester").glob("MetaGameBO__remake__s*.json"))
    return {
        "status": "unverified_legacy_reference",
        "paired_comparison": False,
        "files_found": len(paths),
        "reason": "legacy records lack source hashes and complete configuration metadata; headline values are references only",
        "reported_reference": {"average_loss_mean": 0.6471, "average_loss_se": 0.00447,
                               "cvar_0.8_mean": 0.9167, "cvar_0.8_se": 0.00631},
    }


def _plot_four_panel(records: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    fields = (("avg_task_loss", "Training Average Loss"), ("cvar_task_loss", "Training CVaR0.8"),
              ("val_avg_task_loss", "Held-out Average Loss"), ("val_cvar_task_loss", "Held-out CVaR0.8"))
    for ax, (field, title) in zip(axes.flat, fields):
        for record in records:
            log = record["training"]
            ax.plot(log["iteration"], log[field], alpha=0.7, label=f"seed {record['seed']}")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 1].set_xlabel("Iteration")
    if records:
        axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_diagnostics(records: list[dict], folder: Path, prefix: str) -> None:
    if not records:
        return
    final_rows = [r["training"]["diagnostics"][-1] for r in records if r["training"]["diagnostics"]]
    if not final_rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row in final_rows:
        raw = np.asarray(row["raw_task_losses"])
        axes[0, 0].scatter(raw, row["ema_difficulty"], s=8, alpha=0.5)
        axes[0, 1].scatter(raw, row["priority_scores"], s=8, alpha=0.5)
        axes[1, 0].plot(row["selection_frequency"], alpha=0.7)
    for record in records:
        rows = record["training"]["diagnostics"]
        axes[1, 1].plot([x["iteration"] for x in rows], [x["jaccard_previous"] for x in rows], alpha=0.7)
    axes[0, 0].set(xlabel="Raw loss", ylabel="EMA difficulty", title="Raw loss vs EMA")
    axes[0, 1].set(xlabel="Raw loss", ylabel="Priority score", title="Raw loss vs adjusted score")
    axes[1, 0].set(xlabel="Task ID", ylabel="Selections", title="Task-selection frequency")
    axes[1, 1].set(xlabel="Iteration", ylabel="Jaccard", title="Consecutive-set stability")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_task_selection_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for record in records:
        rows = record["training"]["diagnostics"]
        ax.plot([x["iteration"] for x in rows], [x["n_replacements"] for x in rows],
                label=f"seed {record['seed']}")
    ax.set(xlabel="Iteration", ylabel="Replacement tasks", title="Changes from raw-loss CVaR-KDE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_replacement_tasks.png", dpi=160)
    plt.close(fig)


def aggregate(root: Path, folder: Path, config: dict, baseline: dict) -> dict:
    records = _load_completed(folder, config)
    average = [r["training"]["final"]["val_avg"] for r in records]
    cvar = [r["training"]["final"]["val_cvar"] for r in records]
    runtime = [r["runtime_seconds"] for r in records]
    am, ase = _mean_se(average)
    cm, cse = _mean_se(cvar)
    rm, rse = _mean_se(runtime)
    summary = {
        "schema": SCHEMA,
        "mode": config["mode"],
        "config_id": config_id(config),
        "completed_seeds": [r["seed"] for r in records],
        "missing_seeds": sorted(set(config["seeds"]) - {r["seed"] for r in records}),
        "held_out_average_loss": {"mean": am, "standard_error": ase},
        "held_out_cvar_0.8": {"mean": cm, "standard_error": cse},
        "runtime_seconds": {"mean": rm, "standard_error": rse},
        "baseline_audit": baseline,
        "paired_comparison": None,
    }
    write_json(root / "summary" / f"{MODE_FOLDERS[config['mode']]}_summary.json", summary)
    lines = [f"# {config['experiment']} — {config['mode']}", "",
             f"Completed seeds: {summary['completed_seeds']}.",
             f"Held-out Average Loss: {am} ± {ase} (standard error).",
             f"Held-out CVaR0.8: {cm} ± {cse} (standard error).", "",
             "No paired or relative-improvement claim is emitted unless a baseline carries matching source and protocol metadata."]
    (root / "summary" / f"{MODE_FOLDERS[config['mode']]}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if records:
        _plot_four_panel(records, root / "plots" / f"{MODE_FOLDERS[config['mode']]}_training.png")
        _plot_diagnostics(records, root / "plots", MODE_FOLDERS[config["mode"]])
    return summary


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    _validate(args)
    config = configuration(args)
    run_root = args.output
    folder = run_root / MODE_FOLDERS[args.mode]
    for path in (folder / "seed_results", run_root / "summary", run_root / "plots"):
        path.mkdir(parents=True, exist_ok=True)
    write_json(folder / "experiment_config.json", config)
    baseline = _baseline_audit(args.no_baseline)
    write_json(run_root / "summary" / "baseline_audit.json", baseline)
    if args.dry_run:
        print(json.dumps({"config": config, "config_id": config_id(config), "baseline": baseline}, indent=2))
        aggregate(run_root, folder, config, baseline)
        return 0

    torch.set_num_threads(1)
    for seed in config["seeds"]:
        result_path = folder / "seed_results" / f"seed{seed}.json"
        if result_path.exists():
            try:
                old = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                old = {}
            if old.get("status") == "success" and old.get("config_id") == config_id(config):
                print(f"[skip] completed seed={seed}", flush=True)
                continue
            if not args.resume:
                raise ValueError(f"mismatched/incomplete {result_path}; pass --resume or choose another output")
        tasks = make_meta_tasks(200, 32, seed)
        train_cfg = MetaTrainConfig(iters=args.iterations, lr=0.001, alpha=args.alpha, seed=seed)
        game = GameConfig(alpha_task=args.alpha, priority_mode=args.mode,
                          priority_beta=args.beta, priority_beta_v=args.beta_v,
                          priority_gamma=config["gamma"], priority_warmup=args.warmup)
        model = MetaGameBORemake(BOUNDS, seed=seed, cfg=train_cfg, game=game)
        started = time.monotonic()
        print(f"[run] mode={args.mode} seed={seed} iterations={args.iterations}", flush=True)
        try:
            _, log = meta_train(tasks, train_cfg, *model._selectors(), log_every=50)
            record = {"status": "success", "seed": seed, "config": config,
                      "config_id": config_id(config), "training": asdict(log),
                      "runtime_seconds": time.monotonic() - started}
            write_json(result_path, record)
            print(f"[done] seed={seed} avg={log.final['val_avg']:.6f} CVaR={log.final['val_cvar']:.6f}", flush=True)
        except Exception as error:
            write_json(result_path, {"status": "failed", "seed": seed, "config": config,
                                     "config_id": config_id(config), "error": repr(error),
                                     "runtime_seconds": time.monotonic() - started})
            aggregate(run_root, folder, config, baseline)
            raise
        aggregate(run_root, folder, config, baseline)
    aggregate(run_root, folder, config, baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
