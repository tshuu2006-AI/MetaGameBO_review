"""Train Dual-Metric GU-CVaR on Forrester and report completed seeds."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.stats import t
import torch

from benchmarks.forrester import make_meta_tasks
from models.malibo.training import MetaTrainConfig, meta_train, prepare_meta_data
from models.metagamebo_remake.game import KDPPSamples
from models.metagamebo_remake.gradient_utility import GradientUtilityCVaRTasks


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/forrester_gu_cvar")
PROTOCOL_FILES = (
    "benchmarks/forrester.py", "models/base.py", "models/lfbo/weighting.py",
    "models/malibo/training.py", "models/malibo/meta_net.py",
    "models/metagamebo_remake/game.py", "models/metagamebo_remake/kdpp.py",
)
METRICS = ("val_avg", "val_cvar")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--kappa", type=float, default=0.55)
    ap.add_argument("--alignment-interval", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--gradient-mode", choices=("last_layer",), default="last_layer")
    ap.add_argument("--difficulty", choices=("raw", "ema"), default="raw")
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--baseline", type=Path, help="Read precomputed raw CVaR-KDE JSON records from this directory")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--hours", type=float, help="Wall time limit. An incomplete seed restarts on resume.")
    return ap


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_hash(name):
    # Normalize platform line endings so the same checkout works on Kaggle.
    return hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode()).hexdigest()


def write_json(path, value):
    def safe(obj):
        if isinstance(obj, dict):
            return {key: safe(val) for key, val in obj.items()}
        if isinstance(obj, list):
            return [safe(val) for val in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(safe(value), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def episode_hash(tasks, cfg):
    md = prepare_meta_data(tasks, cfg.gamma, cfg.weighting, cfg.val_frac, cfg.seed)
    digest = hashlib.sha256()
    for array in (md.X, md.lab, md.w, md.tid, md.src, md.is_val):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def protocol(args):
    return {
        "dataset": "Forrester", "n_tasks": 200, "observations_per_task": 32, "bo_budget": 0,
        "optimizer": "Adam", "gradient_clip": None, "log_every": 50, "device": "cpu",
        "split": "pooled LFBO rows", "evaluation_cvar": "historical top floor via models.base.cvar",
        "follower": {"kernel": "diag", "frac": 0.4, "eta": 0.1, "is_grad": True},
        "training": {key: val for key, val in asdict(
            MetaTrainConfig(iters=args.iterations, alpha=args.alpha)).items() if key != "seed"},
        "sources": {name: source_hash(name) for name in PROTOCOL_FILES},
        "versions": {"python": list(sys.version_info[:3]), "torch": str(torch.__version__),
                     "numpy": np.__version__, "scipy": scipy.__version__},
    }


def baseline_audit(args, config, records):
    audit = {"training_scheduled": False, "status": "unavailable", "records": [],
             "historical_headline": {"val_avg": 0.651746, "val_cvar": 0.917201,
                                     "status": "descriptive only, supplied with brief"}}
    if args.no_baseline:
        audit["status"] = "disabled"
        return audit, []
    baseline_dir = args.baseline or ROOT / "results/forrester_10seeds_audit/controlled/remake_cvar_kde"
    candidates = sorted(baseline_dir.glob("seed*.json"))
    audit["path"] = str(baseline_dir)
    paired = []
    for path in candidates:
        try:
            old = read_json(path)
            seed = old["seed"]
            if old.get("status") != "success" or old.get("method") != "raw_cvar_kde":
                legacy = old.get("config", {})
                raise ValueError(f"record does not identify the current raw CVaR-KDE protocol "
                                 f"(split={legacy.get('split_mode')}, CVaR={legacy.get('cvar_definition')}, "
                                 f"gradient_clip={legacy.get('grad_clip')})")
            new = records.get(seed)
            if new is None:
                raise ValueError("no completed GU-CVaR seed with this ID")
            if old.get("protocol") != config["protocol"] or old.get("episode_hash") != new["episode_hash"]:
                raise ValueError("source, training, evaluation, environment or episode metadata differs")
            previous = old["training"]["final"]
            current = new["training"]["final"]
            if not all(np.isfinite(previous[key]) and previous[key] > 0 for key in METRICS):
                raise ValueError("invalid baseline metrics")
            row = {"seed": seed}
            for key in METRICS:
                row[f"{key}_difference"] = current[key] - previous[key]
                row[f"{key}_improvement_percent"] = 100 * (previous[key] - current[key]) / previous[key]
            if any(item["seed"] == seed for item in paired):
                raise ValueError("duplicate baseline seed")
            paired.append(row)
            audit["records"].append({"path": str(path), "status": "matched"})
        except (ValueError, KeyError, TypeError, OSError) as error:
            audit["records"].append({"path": str(path), "status": "rejected", "reason": str(error)})
    if paired:
        audit["status"] = "matched"
        audit["paired_summary"] = {"n": len(paired), "improved_both": sum(
            all(row[f"{key}_difference"] < 0 for key in METRICS) for row in paired)}
        for key in METRICS:
            values = [row[f"{key}_difference"] for row in paired]
            mean, se = mean_se(values)
            half = t.ppf(0.975, len(values) - 1) * se if len(values) >= 3 else None
            audit["paired_summary"][key] = {
                "mean_difference": mean, "standard_error": se, "improved": sum(v < 0 for v in values),
                "mean_improvement_percent": float(np.mean([r[f"{key}_improvement_percent"] for r in paired])),
                "ci95": [mean - half, mean + half] if half is not None else None,
            }
    return audit, paired


def mean_se(values):
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(args, config, records):
    out = args.output / "summary"
    audit, paired = baseline_audit(args, config, records)
    write_json(out / "baseline_compatibility_audit.json", audit)
    paired_fields = ["seed"]
    for key in METRICS:
        paired_fields.extend([f"{key}_difference", f"{key}_improvement_percent"])
    write_csv(out / "forrester_gu_cvar_paired.csv", paired_fields, paired)
    rows = [{"seed": seed, **{key: row["training"]["final"][key] for key in METRICS},
             **{key: row[key] for key in ("runtime_seconds", "alignment_seconds", "follower_seconds")}}
            for seed, row in sorted(records.items())]
    fields = ["seed", *METRICS, "runtime_seconds", "alignment_seconds", "follower_seconds"]
    write_csv(out / "forrester_gu_cvar_per_seed.csv", fields, rows)
    stats = [dict(metric=key, mean=mean, standard_error=se, n=len(rows))
             for key in fields[1:] for mean, se in [mean_se([row[key] for row in rows])]]
    write_csv(out / "forrester_gu_cvar_summary.csv", ["metric", "mean", "standard_error", "n"], stats)
    status = {"completed_seeds": sorted(records), "missing_seeds": sorted(set(range(args.seeds)) - records.keys()),
              "method": "gu_cvar", "config_id": fingerprint(config), "baseline": audit["status"]}
    write_json(args.output / "experiment_status.json", status)
    metrics = [f"| {row['metric']} | {row['mean']} | {row['standard_error']} |" for row in stats]
    (out / "forrester_gu_cvar_benchmark.md").write_text(
        f"# Forrester GU-CVaR\n\nCompleted seeds: {status['completed_seeds']}\n\n"
        "| Metric | Mean | SE |\n|---|---:|---:|\n" + "\n".join(metrics)
        + f"\n\nBaseline compatibility: {audit['status']}. Two-seed results are exploratory.\n",
        encoding="utf-8")
    timing_rows = [f"| {r['seed']} | {r['runtime_seconds']:.3f} | {r['alignment_seconds']:.3f} "
                   f"| {r['follower_seconds']:.3f} | {100*r['alignment_seconds']/r['runtime_seconds']:.2f}% |" for r in rows]
    (out / "forrester_gu_cvar_runtime.md").write_text(
        "# Runtime per seed\n\n| Seed | Total (s) | Alignment (s) | Follower (s) | Alignment share |\n"
        "|---:|---:|---:|---:|---:|\n" + "\n".join(timing_rows) + "\n", encoding="utf-8")


def plot_results(folder, records, alpha):
    if not records:
        return
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    panels = [("avg_task_loss", "train_avg", "Training Average Loss"),
              ("cvar_task_loss", "train_cvar", f"Training CVaR{alpha:g}"),
              ("val_avg_task_loss", "val_avg", "Held-out Average Loss"),
              ("val_cvar_task_loss", "val_cvar", f"Held-out CVaR{alpha:g}")]
    for ax, (series, final, title) in zip(axes.flat, panels):
        for seed, row in sorted(records.items()):
            log = row["training"]
            ax.plot([*log["iteration"], row["protocol"]["training"]["iters"]],
                    [*log[series], log["final"][final]], label=f"seed {seed}")
        ax.set(title=title, xlabel="Adam updates completed")
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.savefig(folder / "forrester_gu_cvar_training_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    a, b, c, d, e, f = axes.flat
    for seed, row in sorted(records.items()):
        label = f"seed {seed}"
        diag = row["training"]["diagnostics"]
        active = [entry for entry in diag if entry["cache_age"] is not None]
        last = diag[-1]
        if active:
            a.scatter(last["alignment_avg"], last["alignment_tail"], alpha=0.5, s=10, label=label)
            x = [entry["iteration"] for entry in active]
            c.plot(x, [entry["selected_conflict_percent"] for entry in active], label=label)
            e.plot(x, [np.mean(entry["alignment_min"]) for entry in active], label=label)
        b.scatter(last["raw_task_losses"], last["priority_scores"], alpha=0.5, s=10, label=label)
        d.plot(last["selection_counts"], alpha=0.7, label=label)
        f.bar(label, row["alignment_seconds"], label="Alignment" if seed == min(records) else None)
        f.bar(label, row["follower_seconds"], bottom=row["alignment_seconds"],
              label="Follower" if seed == min(records) else None)
    for ax, title, x, y in (
        (a, "Final logged alignment", "Average cosine", "Tail cosine"),
        (b, "Difficulty and priority", "Raw loss", "Priority score"),
        (c, "Selected tasks in conflict", "Iteration", "% negative on either objective"),
        (d, "Selection frequency", "Task ID", "Selections"),
        (e, "Dual alignment over training", "Iteration", "Mean minimum cosine"),
        (f, "Measured component times", "Seed", "Seconds"),
    ):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.savefig(folder / "forrester_gu_cvar_gradient_alignment.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    selector_args = dict(alpha=args.alpha, kappa=args.kappa, alignment_interval=args.alignment_interval,
                         warmup=args.warmup, difficulty=args.difficulty, beta=args.beta)
    try:
        GradientUtilityCVaRTasks(**selector_args)
        if args.seeds < 1 or args.iterations < 1:
            raise ValueError("seeds and iterations must be positive")
        if args.hours is not None and (not np.isfinite(args.hours) or args.hours <= 0):
            raise ValueError("hours must be positive and finite")
    except ValueError as error:
        ap.error(str(error))
    config = {"schema": "forrester-gu-cvar-v1", "method": "gu_cvar", "protocol": protocol(args),
              "gradient_mode": args.gradient_mode, "selector": selector_args,
              "leader_source": source_hash("models/metagamebo_remake/gradient_utility.py")}
    ident = fingerprint(config)
    plan = {"config": config, "config_id": ident, "seeds": list(range(args.seeds)),
            "baseline_training": False, "scheduled_methods": ["gu_cvar"], "dataset": "Forrester"}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    output = args.output
    for directory in ("configs", "seed_results", "plots", "summary"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    config_path = output / "configs/experiment_config.json"
    if config_path.exists() and read_json(config_path)["config_id"] != ident:
        ap.error("output directory belongs to a different configuration; use another --output")
    write_json(config_path, plan)
    records = {}
    for seed in range(args.seeds):
        path = output / "seed_results" / f"seed{seed}.json"
        if path.exists():
            old = read_json(path)
            if (old.get("config_id") != ident or old.get("status") != "success"
                    or old.get("seed") != seed or not all(
                        np.isfinite(old["training"]["final"][key]) for key in METRICS)):
                ap.error(f"incompatible or invalid seed record: {path}")
            if not args.resume:
                ap.error(f"result exists at {path}; use --resume or another --output")
            records[seed] = old
    torch.set_num_threads(1)
    deadline = perf_counter() + args.hours * 3600 if args.hours is not None else float("inf")

    def expired():
        return perf_counter() >= deadline

    for seed in range(args.seeds):
        if seed in records:
            print(f"[skip] seed={seed} matching completed result", flush=True)
            continue
        if expired():
            break
        print(f"[run] method=gu_cvar seed={seed} iterations={args.iterations}", flush=True)
        tasks = make_meta_tasks(200, 32, seed)
        cfg = MetaTrainConfig(seed=seed, iters=args.iterations, alpha=args.alpha)
        selector = GradientUtilityCVaRTasks(**selector_args)
        timings = {"follower_seconds": 0.0}
        started = perf_counter()
        try:
            _, log = meta_train(tasks, cfg, selector, KDPPSamples(), log_every=50,
                                stop_requested=expired, timings=timings)
        except TimeoutError as error:
            print(f"[time limit] seed={seed}: {error}", flush=True)
            break
        runtime = perf_counter() - started
        if not all(np.isfinite(log.final[key]) for key in METRICS):
            raise FloatingPointError(f"Nonfinite held-out metrics for seed {seed}")
        row = {"status": "success", "method": "gu_cvar", "seed": seed, "config_id": ident,
               "protocol": config["protocol"], "episode_hash": episode_hash(tasks, cfg),
               "runtime_seconds": runtime, "alignment_seconds": selector.alignment_seconds, **timings,
               "training": asdict(log)}
        write_json(output / "seed_results" / f"seed{seed}.json", row)
        records[seed] = row
        print(f"[done] seed={seed} avg={log.final['val_avg']:.6f} CVaR={log.final['val_cvar']:.6f} "
              f"runtime={runtime:.2f}s", flush=True)
        aggregate(args, config, records)
    aggregate(args, config, records)
    plot_results(output / "plots", records, args.alpha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
