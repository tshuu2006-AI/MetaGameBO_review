"""Forrester-only J2 Smooth-CVaR experiment (J1 empirical CVaR is optional).

This entry point intentionally cannot launch the historical A/E/I20/I21 suite.
It trains only the requested new task-level leader and reuses an existing
CVaR-KDE archive for audited, paired reporting.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import signal
import time
import traceback
import zipfile

import numpy as np
import torch

from benchmarks.forrester import BOUNDS, make_meta_tasks
from experiments.forrester_robust import write_json
from experiments.forrester_suite_config import episode_metadata
from models.malibo.meta_net import DT, MetaNet
from models.malibo.runtime import TrainingInterrupted
from models.malibo.training import MetaTrainConfig, meta_train
from models.metagamebo_remake.model import GameConfig, MetaGameBORemake


ROOT = Path(__file__).resolve().parents[1]
METHOD = "Proposed Smooth CVaR"
BASELINE_METHOD = "Existing MetaGameBO Remake CVaR-KDE"
SHARED_SOURCES = (
    "benchmarks/forrester.py",
    "models/malibo/meta_net.py",
    "models/lfbo/weighting.py",
    "models/metagamebo_remake/kdpp.py",
)


def _default_baseline() -> Path | None:
    candidates = (
        Path("metagamebo_10seeds_results.zip"),
        ROOT / "metagamebo_10seeds_results.zip",
        ROOT / "metagamebo_forrester_10seeds.zip",
    )
    return next((path for path in candidates if path.exists()), None)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=10, help="run seeds 0..N-1")
    ap.add_argument("--seed-values", nargs="+", type=int, help="optional subset of planned seeds")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--tau", type=float, default=0.025)
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--output", type=Path, default=Path("results/forrester_smooth_cvar"))
    ap.add_argument("--resume", action="store_true", help="resume checkpoints and skip valid completed seeds")
    ap.add_argument("--hours", type=float, default=11.0, help="soft wall-clock budget")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the plan without training")
    ap.add_argument("--selector", choices=("smooth", "empirical"), default="smooth")
    ap.add_argument("--protocol", choices=("controlled",), default="controlled")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    baseline = ap.add_mutually_exclusive_group()
    baseline.add_argument("--baseline", type=Path, help="existing CVaR-KDE ZIP or extracted results directory")
    baseline.add_argument("--no-baseline", action="store_true", help="report Smooth CVaR metrics only")
    ap.add_argument("--checkpoint-seconds", type=float, default=60.0)
    ap.add_argument("--solver-tolerance", type=float, default=1e-12)
    ap.add_argument("--solver-iterations", type=int, default=100)
    ap.add_argument("--pilot", action="store_true", help="3 tasks/3 iterations; never a benchmark result")
    return ap


def source_hashes() -> dict:
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SHARED_SOURCES}


def network_defaults() -> dict:
    import inspect
    return {k: p.default for k, p in inspect.signature(MetaNet).parameters.items()
            if k not in ("input_dim", "num_tasks")}


def configuration(args) -> dict:
    if args.seeds < 1 or args.iterations < 1 or args.hours <= 0 or args.checkpoint_seconds <= 0:
        raise ValueError("seeds, iterations, hours, and checkpoint interval must be positive")
    if not 0 < args.alpha < 1 or not math.isfinite(args.alpha):
        raise ValueError("alpha must be finite and strictly between zero and one")
    if args.selector == "smooth" and (args.tau <= 0 or not math.isfinite(args.tau)):
        raise ValueError("tau must be finite and positive")
    net = network_defaults()
    if args.pilot:
        net.update(hidden=4, num_layers=2, num_features=2)
    return {
        "schema": "forrester-smooth-cvar-v1",
        "experiment": "J2-main" if args.selector == "smooth" and args.tau == 0.025 else "J1" if args.selector == "empirical" else "J2-custom",
        "selector": "smooth_cvar" if args.selector == "smooth" else "empirical_cvar",
        "protocol": "controlled",
        "split_mode": "observation",
        "cvar_definition": "fractional_tail",
        "n_tasks": 3 if args.pilot else 200,
        "n_per_task": 32,
        "iters": 3 if args.pilot else args.iterations,
        "lr": 0.001,
        "gamma": 1 / 3,
        "weighting": "lfbo",
        "val_frac": 0.2,
        "emb_weight": 0.1,
        "alpha": args.alpha,
        "evaluation_alpha": 0.8,
        "tau": args.tau if args.selector == "smooth" else None,
        "solver_tolerance": args.solver_tolerance,
        "solver_iterations": args.solver_iterations,
        "local_max_iters": 2000,
        "local_patience": 100,
        "local_tol": 1e-6,
        "net": net,
        "dtype": str(DT),
        "grad_clip": 1.0,
        "follower": {"frac": 0.4, "eta": 0.1, "is_grad": True, "kernel": "diag"},
        "log_every": 1 if args.pilot else 50,
        "bo_budget": 0,
        "local_models": False,
        "excess_loss": False,
        "stage": "meta_training_only",
        "pilot": args.pilot,
        "requested_device": args.device,
        "shared_source_sha256": source_hashes(),
    }


def config_id(config: dict) -> str:
    stable = {k: v for k, v in config.items() if k != "requested_device"}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def train_config(config: dict, seed: int, args, checkpoint: Path, stop_requested) -> MetaTrainConfig:
    return MetaTrainConfig(
        iters=config["iters"], lr=config["lr"], gamma=config["gamma"], weighting=config["weighting"],
        emb_weight=config["emb_weight"], alpha=config["evaluation_alpha"], val_frac=config["val_frac"],
        seed=seed, net=config["net"], device=args.device, protocol="controlled", split_mode="observation",
        grad_clip=config["grad_clip"], checkpoint_path=str(checkpoint),
        checkpoint_seconds=args.checkpoint_seconds, stop_requested=stop_requested,
    )


def game_config(config: dict) -> GameConfig:
    return GameConfig(
        task_selector=config["selector"], alpha_task=config["alpha"],
        smooth_tau=config["tau"] or 0.025,
        smooth_tolerance=config["solver_tolerance"],
        smooth_max_iterations=config["solver_iterations"],
    )


def _json_records(path: Path):
    """Yield ``(origin, parsed_json)`` from a directory, JSON file, or ZIP."""
    if not path.exists():
        return
    if path.is_dir():
        for item in path.rglob("*.json"):
            try:
                yield str(item), json.loads(item.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeDecodeError):
                continue
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith(".json"):
                    continue
                try:
                    yield f"{path}!{name}", json.loads(archive.read(name).decode("utf-8"))
                except (KeyError, ValueError, UnicodeDecodeError):
                    continue
    elif path.suffix.lower() == ".json":
        yield str(path), json.loads(path.read_text(encoding="utf-8"))


def _is_baseline_record(origin: str, record: dict) -> bool:
    c = record.get("config", {})
    text = (origin + " " + str(record.get("variant", "")) + " " + str(record.get("method", ""))).lower()
    return (c.get("leader") == "cvar_kde" or c.get("selector") == "cvar_kde" or
            record.get("variant") == "A" or "remake_cvar_kde" in text) and record.get("status", "success") == "success"


def _baseline_metrics(record: dict):
    training = record.get("training", {})
    final = training.get("final", record.get("final", {}))
    avg = final.get("val_avg", record.get("average_loss", record.get("avg")))
    cvar = final.get("val_cvar", record.get("cvar_0.8", record.get("cvar")))
    seed = record.get("seed")
    if seed is None or avg is None or cvar is None:
        return None
    if not np.isfinite([avg, cvar]).all():
        return None
    return int(seed), float(avg), float(cvar)


def _compatible_metadata(record: dict, config: dict) -> tuple[bool, list[str]]:
    c = record.get("config", {})
    reasons = []
    expected = {
        "protocol": "controlled", "split_mode": "observation", "n_tasks": config["n_tasks"],
        "n_per_task": 32, "iters": config["iters"], "lr": config["lr"],
        "weighting": config["weighting"], "alpha": config["evaluation_alpha"],
        "gamma": config["gamma"], "val_frac": config["val_frac"], "emb_weight": config["emb_weight"],
        "grad_clip": config["grad_clip"], "cvar_definition": config["cvar_definition"],
        "dtype": config["dtype"], "net": config["net"],
    }
    aliases = {"n_tasks": ("n_tasks",), "n_per_task": ("n_per_task",), "iters": ("iters", "iterations")}
    for key, value in expected.items():
        names = aliases.get(key, (key,))
        found = next((c[n] for n in names if n in c), None)
        if found is None:
            reasons.append(f"missing config.{key}")
        elif found != value:
            reasons.append(f"config.{key}={found!r}, expected {value!r}")
    follower = c.get("follower")
    if follower is None:
        reasons.append("missing follower metadata")
    else:
        for key, value in config["follower"].items():
            if follower.get(key) != value:
                reasons.append(f"follower.{key}={follower.get(key)!r}, expected {value!r}")
    old_hashes = c.get("shared_source_sha256", c.get("sources", {}))
    for name, digest in config["shared_source_sha256"].items():
        if name in old_hashes and old_hashes[name] != digest:
            reasons.append(f"shared component digest differs: {name}")
    episode = record.get("episode", {})
    for key in ("data_sha256", "split_sha256", "initialization_sha256"):
        if not episode.get(key):
            reasons.append(f"missing episode.{key}")
    return not reasons, reasons


def load_baseline(path: Path | None, config: dict) -> tuple[dict[int, dict], dict]:
    audit = {"requested_path": str(path) if path else None, "status": "not_supplied", "records": []}
    if path is None:
        return {}, audit
    accepted = {}
    for origin, record in _json_records(path):
        if not isinstance(record, dict) or not _is_baseline_record(origin, record):
            continue
        metric = _baseline_metrics(record)
        if metric is None:
            continue
        compatible, reasons = _compatible_metadata(record, config)
        seed, avg, cvar = metric
        item = {"origin": origin, "seed": seed, "compatible": compatible, "reasons": reasons}
        audit["records"].append(item)
        if compatible and seed not in accepted:
            accepted[seed] = {"seed": seed, "val_avg": avg, "val_cvar": cvar,
                              "runtime_seconds": record.get("runtime_seconds", record.get("time")),
                              "record": record, "origin": origin}
    audit["compatible_seeds"] = sorted(accepted)
    audit["status"] = "compatible" if accepted else "incompatible_or_missing_metadata"
    return accepted, audit


def _valid_seed(path: Path, config: dict, seed: int) -> bool:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return (record.get("status") == "success" and record.get("seed") == seed and
                record.get("config_id") == config_id(config) and
                record.get("completed_iterations") == config["iters"])
    except (OSError, ValueError):
        return False


def _mean_se(values):
    x = np.asarray(values, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None


def _fmt(values) -> str:
    if not values:
        return "—"
    mean, se = _mean_se(values)
    return f"{mean:.4f} ± {se:.5f}" if se is not None else f"{mean:.4f} (SE unavailable; n=1)"


def _ci95(diff):
    if len(diff) < 2:
        return None, None
    from scipy.stats import t
    x = np.asarray(diff, dtype=float)
    half = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return float(x.mean() - half), float(x.mean() + half)


def _write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _curve(record: dict, key: str):
    training = record.get("training", {})
    return training.get("iteration", []), training.get(key, [])


def _plot_curves(output: Path, proposed: list[dict], baseline: dict[int, dict]):
    import matplotlib.pyplot as plt
    panels = (("avg_task_loss", "Train: Average Task Loss"), ("cvar_task_loss", "Train: CVaR0.8"),
              ("val_avg_task_loss", "Held-out: Average Task Loss"), ("val_cvar_task_loss", "Held-out: CVaR0.8"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (key, title) in zip(axes.flat, panels):
        for label, records, color in ((BASELINE_METHOD, [v["record"] for v in baseline.values()], "#777777"),
                                      (METHOD, proposed, "#0072B2")):
            curves = []
            for record in records:
                x, y = _curve(record, key)
                if x and len(x) == len(y):
                    curves.append((np.asarray(x), np.asarray(y, dtype=float)))
            if not curves:
                continue
            common = curves[0][0]
            curves = [y for x, y in curves if np.array_equal(x, common)]
            if not curves:
                continue
            arr = np.vstack(curves); mean = arr.mean(0)
            se = arr.std(0, ddof=1) / math.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(mean)
            ax.plot(common, mean, label=label, color=color)
            ax.fill_between(common, mean - se, mean + se, color=color, alpha=0.2)
        ax.set_title(title); ax.set_xlabel("Iteration"); ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(output / "forrester_smooth_cvar_training_curves.png", dpi=180); plt.close(fig)


def _plot_diagnostics(output: Path, records: list[dict], paired_rows: list[dict]):
    import matplotlib.pyplot as plt
    if not records:
        return
    def diagnostic_curve(key):
        pairs = []
        for record in records:
            d = record["training"].get("diagnostics", [])
            if d and all(key in row for row in d):
                pairs.append((np.array([row["iteration"] for row in d]), np.array([row[key] for row in d], float)))
        return pairs
    for key, name, ylabel in (("ess", "forrester_smooth_cvar_ess.png", "Effective sample size"),
                              ("top_20pct_mass", "forrester_smooth_cvar_top20_mass.png", "Weight mass on highest-loss 20%"),
                              ("xi", "forrester_smooth_cvar_threshold.png", "Optimized threshold xi")):
        curves = diagnostic_curve(key)
        if curves:
            fig, ax = plt.subplots(figsize=(7, 4)); common = curves[0][0]
            ys = np.vstack([y for x, y in curves if np.array_equal(x, common)])
            mean = ys.mean(0); se = ys.std(0, ddof=1) / math.sqrt(len(ys)) if len(ys) > 1 else np.zeros_like(mean)
            ax.plot(common, mean); ax.fill_between(common, mean-se, mean+se, alpha=.2)
            ax.set(xlabel="Iteration", ylabel=ylabel); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output/name, dpi=180); plt.close(fig)
    last = records[-1]["training"]["diagnostics"][-1]
    losses = np.asarray(last["raw_losses"]); smooth = np.asarray(last["task_weights"])
    order = np.argsort(losses); tail = len(losses) * .2; hard = np.zeros(len(losses)); k = int(math.floor(tail))
    hard[np.argsort(losses)[-k:]] = 1/tail if k else 0
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(smooth, bins=30); axes[0].set(xlabel="Task weight", ylabel="Count", title="Smooth-CVaR weight distribution")
    axes[1].plot(losses[order], hard[order], label="Hard empirical CVaR"); axes[1].plot(losses[order], smooth[order], label="Smooth CVaR")
    axes[1].set(xlabel="Raw task loss", ylabel="Task weight"); axes[1].legend(); fig.tight_layout(); fig.savefig(output/"forrester_smooth_cvar_weights.png", dpi=180); plt.close(fig)
    if paired_rows:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].bar([str(r["seed"]) for r in paired_rows], [r["average_loss_difference"] for r in paired_rows])
        axes[1].bar([str(r["seed"]) for r in paired_rows], [r["cvar_difference"] for r in paired_rows])
        axes[0].set_title("Proposed - baseline: Average Loss"); axes[1].set_title("Proposed - baseline: CVaR0.8")
        for ax in axes: ax.axhline(0, color="black", linewidth=.8); ax.set_xlabel("Seed")
        fig.tight_layout(); fig.savefig(output/"forrester_smooth_cvar_paired_differences.png", dpi=180); plt.close(fig)


def aggregate(output: Path, config: dict, planned: list[int], baseline: dict[int, dict], audit: dict):
    seed_dir = output / "seed_results"
    proposed = []
    for seed in planned:
        path = seed_dir / f"seed{seed}.json"
        if _valid_seed(path, config, seed):
            proposed.append(json.loads(path.read_text(encoding="utf-8")))
    per_seed = []
    for record in proposed:
        f = record["training"]["final"]
        per_seed.append({"seed": record["seed"], "train_average_loss": f["train_avg"], "train_cvar_0.8": f["train_cvar"],
                         "held_out_average_loss": f["val_avg"], "held_out_cvar_0.8": f["val_cvar"],
                         "runtime_seconds": record["runtime_seconds"]})
    _write_csv(output/"summary"/"forrester_smooth_cvar_per_seed.csv", per_seed,
               ["seed", "train_average_loss", "train_cvar_0.8", "held_out_average_loss", "held_out_cvar_0.8", "runtime_seconds"])
    paired = []
    proposed_by_seed = {record["seed"]: record for record in proposed}
    audit["paired_episode_checks"] = []
    for row in per_seed:
        if row["seed"] not in baseline:
            continue
        b = baseline[row["seed"]]
        current_episode = proposed_by_seed[row["seed"]].get("episode", {})
        baseline_episode = b["record"].get("episode", {})
        episode_keys = ("data_sha256", "split_sha256", "initialization_sha256")
        same = all(current_episode.get(key) == baseline_episode.get(key) and current_episode.get(key) is not None
                   for key in episode_keys)
        audit["paired_episode_checks"].append({"seed": row["seed"], "compatible": same,
                                                "checked_fields": list(episode_keys)})
        if not same:
            continue
        paired.append({"seed": row["seed"], "baseline_average_loss": b["val_avg"], "proposed_average_loss": row["held_out_average_loss"],
                       "average_loss_difference": row["held_out_average_loss"]-b["val_avg"],
                       "average_improvement_percent": 100*(b["val_avg"]-row["held_out_average_loss"])/b["val_avg"],
                       "baseline_cvar": b["val_cvar"], "proposed_cvar": row["held_out_cvar_0.8"],
                       "cvar_difference": row["held_out_cvar_0.8"]-b["val_cvar"],
                       "cvar_improvement_percent": 100*(b["val_cvar"]-row["held_out_cvar_0.8"])/b["val_cvar"]})
    paired_fields = ["seed", "baseline_average_loss", "proposed_average_loss", "average_loss_difference", "average_improvement_percent",
                     "baseline_cvar", "proposed_cvar", "cvar_difference", "cvar_improvement_percent"]
    _write_csv(output/"summary"/"forrester_smooth_cvar_paired_comparison.csv", paired, paired_fields)
    summary_rows = []
    methods = [(METHOD, per_seed)]
    if audit["status"] != "disabled":
        methods.insert(0, (BASELINE_METHOD, list(baseline.values())))
    for method, rows in methods:
        avg_key = "val_avg" if method == BASELINE_METHOD else "held_out_average_loss"
        cv_key = "val_cvar" if method == BASELINE_METHOD else "held_out_cvar_0.8"
        summary_rows.append({"method": method, "seeds": len(rows), "average_loss_mean": _mean_se([r[avg_key] for r in rows])[0] if rows else None,
                             "average_loss_se": _mean_se([r[avg_key] for r in rows])[1] if rows else None,
                             "cvar_mean": _mean_se([r[cv_key] for r in rows])[0] if rows else None,
                             "cvar_se": _mean_se([r[cv_key] for r in rows])[1] if rows else None,
                             "runtime_mean_seconds": _mean_se([r["runtime_seconds"] for r in rows if r.get("runtime_seconds") is not None])[0] if any(r.get("runtime_seconds") is not None for r in rows) else None})
    _write_csv(output/"summary"/"forrester_smooth_cvar_summary.csv", summary_rows,
               ["method", "seeds", "average_loss_mean", "average_loss_se", "cvar_mean", "cvar_se", "runtime_mean_seconds"])
    avg_diff = [r["average_loss_difference"] for r in paired]; cv_diff = [r["cvar_difference"] for r in paired]
    avg_ci, cv_ci = _ci95(avg_diff), _ci95(cv_diff)
    lines = ["# Forrester Smooth CVaR benchmark", "",
             "| Method | Seeds | Average Loss | CVaR0.8 | Runtime (s) |", "|---|---:|---:|---:|---:|"]
    if audit["status"] != "disabled":
        lines.append(f"| {BASELINE_METHOD} | {len(baseline)} | {_fmt([r['val_avg'] for r in baseline.values()])} | {_fmt([r['val_cvar'] for r in baseline.values()])} | {_fmt([r['runtime_seconds'] for r in baseline.values() if r.get('runtime_seconds') is not None])} |")
    lines.extend([
        f"| {METHOD} | {len(per_seed)} | {_fmt([r['held_out_average_loss'] for r in per_seed])} | {_fmt([r['held_out_cvar_0.8'] for r in per_seed])} | {_fmt([r['runtime_seconds'] for r in per_seed])} |", "",
    ])
    if audit["status"] != "disabled":
        lines.extend([
             f"Baseline audit status: **{audit['status']}**. Compatible baseline seeds: {audit.get('compatible_seeds', [])}.", "",
             f"Paired seeds: {len(paired)}. Differences are Proposed − Baseline (negative is better).",
             f"Average-loss mean difference: {np.mean(avg_diff) if avg_diff else None}; 95% paired CI: {avg_ci}; improved seeds: {sum(x < 0 for x in avg_diff)}/{len(avg_diff)}.",
             f"Average-loss mean relative improvement: {np.mean([r['average_improvement_percent'] for r in paired]) if paired else None}%.",
             f"CVaR mean difference: {np.mean(cv_diff) if cv_diff else None}; 95% paired CI: {cv_ci}; improved seeds: {sum(x < 0 for x in cv_diff)}/{len(cv_diff)}.",
             f"CVaR mean relative improvement: {np.mean([r['cvar_improvement_percent'] for r in paired]) if paired else None}%.", "",
        ])
    lines.append("Average Loss and CVaR0.8 use held-out task-level weighted BCE on Forrester.")
    (output/"summary"/"forrester_smooth_cvar_benchmark.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    runtimes = [r["runtime_seconds"] for r in per_seed]
    (output/"summary"/"forrester_smooth_cvar_runtime.md").write_text(
        "# Runtime\n\n" + (f"Completed {len(runtimes)} seeds; mean {np.mean(runtimes):.2f}s, total {np.sum(runtimes):.2f}s.\n" if runtimes else "No completed Smooth-CVaR seeds.\n") +
        "Local-model fitting is disabled. Smooth CVaR retains every positive task weight, so the unchanged follower processes all tasks.\n", encoding="utf-8")
    write_json(output/"summary"/"baseline_audit.json", audit)
    status = {"planned_seeds": planned, "completed_seeds": [r["seed"] for r in proposed],
              "missing_seeds": sorted(set(planned)-{r["seed"] for r in proposed}), "paired_seeds": [r["seed"] for r in paired]}
    write_json(output/"experiment_status.json", status)
    if proposed:
        _plot_curves(output/"plots", proposed, baseline)
        _plot_diagnostics(output/"plots", proposed, paired)
    return status


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    config = configuration(args)
    planned = list(range(args.seeds))
    selected = args.seed_values if args.seed_values is not None else planned
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(planned):
        raise ValueError("seed-values must be unique members of 0..seeds-1")
    output = args.output / "pilot" if args.pilot else args.output
    for folder in (output/"configs", output/"seed_results", output/"summary", output/"plots"):
        folder.mkdir(parents=True, exist_ok=True)
    write_json(output/"experiment_config.json", config)
    write_json(output/"configs"/"experiment_config.json", config)
    if args.no_baseline:
        baseline, audit = {}, {"requested_path": None, "status": "disabled", "records": []}
    else:
        baseline, audit = load_baseline(args.baseline or _default_baseline(), config)
    if args.dry_run:
        print(json.dumps({"config": config, "planned_seeds": planned, "selected_seeds": selected, "baseline_audit": audit}, indent=2))
        aggregate(output, config, planned, baseline, audit)
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    torch.set_num_threads(1)
    stop = [False]
    def request_stop(signum, frame): stop[0] = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    deadline = time.monotonic() + max(0.0, args.hours * 3600 - 60)
    def stopping(): return stop[0] or time.monotonic() >= deadline
    for seed in selected:
        result_path = output/"seed_results"/f"seed{seed}.json"
        checkpoint = output/"seed_results"/f"seed{seed}.train.pt"
        if _valid_seed(result_path, config, seed):
            print(f"[skip] valid completed seed={seed}", flush=True); continue
        if result_path.exists() and not args.resume:
            raise ValueError(f"existing incomplete/mismatched result at {result_path}; use --resume or a new output")
        if stopping(): break
        tasks = make_meta_tasks(config["n_tasks"], config["n_per_task"], seed)
        cfg = train_config(config, seed, args, checkpoint, stopping)
        game = game_config(config)
        model = MetaGameBORemake(BOUNDS, seed=seed, cfg=cfg, game=game)
        episode = episode_metadata(tasks, {
            **config, "variant": "J2" if args.selector == "smooth" else "J1",
            "leader": config["selector"], "policy": None,
        }, seed)
        started = time.monotonic()
        print(f"[run] selector={args.selector} alpha={args.alpha} tau={args.tau} seed={seed}", flush=True)
        try:
            _, log = meta_train(tasks, cfg, *model._selectors(), log_every=config["log_every"])
            if log.diagnostics:
                last = log.diagnostics[-1]
                log.final.update({
                    "ess": last.get("ess"), "normalized_ess": last.get("normalized_ess"),
                    "final_task_entropy": last.get("task_entropy", last.get("entropy")),
                    "max_task_weight": last.get("max_weight"), "min_task_weight": last.get("min_weight"),
                    "xi": last.get("xi"), "threshold_residual": last.get("threshold_residual"),
                    "threshold_solver_iterations": last.get("solver_iterations"),
                    "top_20pct_mass": last.get("top_20pct_mass"),
                    "numerical_failure_count": sum(row.get("numerical_failure_count", 0) for row in log.diagnostics),
                })
            # The shared loop logs before each update. Append the post-update
            # evaluation at iteration == budget so curves and the primary result agree.
            log.iteration.append(config["iters"])
            log.avg_task_loss.append(log.final["train_avg"])
            log.cvar_task_loss.append(log.final["train_cvar"])
            log.val_avg_task_loss.append(log.final["val_avg"])
            log.val_cvar_task_loss.append(log.final["val_cvar"])
            log.hard_frac.append(log.hard_frac[-1] if log.hard_frac else 1.0)
            log.task_entropy.append(log.task_entropy[-1] if log.task_entropy else math.log(config["n_tasks"]))
            record = {"status": "success", "method": METHOD if args.selector == "smooth" else "Empirical CVaR reference",
                      "seed": seed, "config": config, "config_id": config_id(config), "completed_iterations": config["iters"],
                      "episode": episode, "training": asdict(log), "runtime_seconds": log.final["meta_training_time"],
                      "actual_device": log.final["device"]}
            write_json(result_path, record)
            print(f"[done] seed={seed} avg={log.final['val_avg']:.6f} CVaR={log.final['val_cvar']:.6f}", flush=True)
        except Exception as error:
            write_json(result_path, {"status": "interrupted" if isinstance(error, TrainingInterrupted) else "failed",
                "seed": seed, "config": config, "config_id": config_id(config), "error": str(error),
                "traceback": traceback.format_exc(), "runtime_seconds": time.monotonic()-started})
            print(f"[not complete] seed={seed}: {error}", flush=True)
            if not isinstance(error, TrainingInterrupted):
                aggregate(output, config, planned, baseline, audit)
                return 1
        aggregate(output, config, planned, baseline, audit)
        if stopping(): break
    status = aggregate(output, config, planned, baseline, audit)
    return 0 if not (set(status["completed_seeds"]) & set(selected) == set() and selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
