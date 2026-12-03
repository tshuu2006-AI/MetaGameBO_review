"""Tune RBF strength on Forrester or confirm it with the hosted seed inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib.metadata import version
from io import BytesIO
from math import isfinite
import os
from pathlib import Path
import platform
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.forrester import make_meta_tasks
from experiments import kdpp_author_forrester as runner
from experiments import kdpp_data
from experiments.kdpp_statistics import fixed_scores, summarize


TUNING_SEEDS = runner.SEEDS
CONFIRMATION_SEEDS = tuple(range(50, 60))
CONFIRMATION_LAMBDA = 1.0
NEW_CANDIDATES = (0.25, 0.50)
ALL_CANDIDATES = (0.0, *NEW_CANDIDATES, 1.0)
TAIL = max(1, int(runner.TASKS * (1 - runner.ALPHA)))
WORKER = Path(runner.__file__).resolve()
PRIMARY = "fixed_utility"


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def get_kernel(strength):
    return "diagonal" if strength == 0.0 else "rbf"


def variant(strength):
    return "diagonal" if strength == 0.0 else f"rbf-{strength:.2f}"


def lock_json(path, value):
    if path.exists():
        if runner.read_json(path) != value:
            raise ValueError(f"Recorded specification differs at {path}")
    else:
        runner.write_json(path, value)


def endpoint_checks(args):
    if args.author_site_packages is not None:
        sys.path.append(str(args.author_site_packages))
    sys.path.insert(0, str(args.source))
    import MetaGameBO as author

    base = args.archive / "seed-0"
    with np.load(base / "data.npz", allow_pickle=False) as raw:
        source_losses = raw["y"]
    max_error = {}
    for strength in (0.0, 1.0):
        kernel = get_kernel(strength)
        _, old = runner.load_run(base / "data.npz", base / kernel, 0, kernel)
        cls = runner.optimizer_class(author, "rbf", strength)
        optimizer = cls.__new__(cls)
        optimizer.use_kdpp = True
        optimizer.kdpp = None
        optimizer.seed = 0
        optimizer.alpha = runner.FRACTION
        optimizer.kdpp_lr = runner.KDPP_LR
        errors = []
        for task, y in enumerate(source_losses, start=1):
            rows = old["task"] == task
            adjusted = optimizer._apply_kdpp_weights(old["x"][rows], old["label"][rows],
                                                      old["utility"][rows], y)
            np.testing.assert_allclose(adjusted, old["adjusted"][rows], rtol=1e-12, atol=1e-14)
            errors.append(float(np.max(np.abs(adjusted - old["adjusted"][rows]))))
        max_error[str(strength)] = max(errors)

    probabilities = []
    points = np.array([0.10, 0.11, 0.90])
    pairs = np.triu_indices(3, k=1)
    for strength in ALL_CANDIDATES:
        similarity = runner.rbf_similarity(points, strength)
        np.testing.assert_array_equal(np.diag(similarity), np.ones(3))
        np.testing.assert_allclose(similarity, similarity.T)
        pair_scores = 1.0 - similarity[pairs] ** 2
        probabilities.append(float(pair_scores[0] / pair_scores.sum()))
    if not all(a > b for a, b in zip(probabilities, probabilities[1:])):
        raise ValueError("Increasing lambda should decrease the close-pair probability in the toy example")
    lock_json(args.output / "kernel_checks.json", {
        "archive_seed": 0, "tasks_per_endpoint": runner.TASKS, "max_abs_weight_error": max_error,
        "toy_points": points.tolist(), "lengthscale": runner.LENGTHSCALE,
        "close_pair_probabilities": dict(zip(map(str, ALL_CANDIDATES), probabilities)),
    })
    print(f"Endpoint replay PASS on {runner.TASKS} tasks, max errors {max_error}", flush=True)


def prepare_tuning_data(stage, seeds, reference=None):
    for seed in seeds:
        base = stage / f"seed-{seed}"
        base.mkdir(parents=True, exist_ok=True)
        data = base / "data.npz"
        tasks = make_meta_tasks(runner.TASKS, runner.POINTS, seed)
        arrays = {"x": np.stack([task.X[:, 0] for task in tasks]), "y": np.stack([task.y for task in tasks])}
        if reference is not None:
            old_data = reference / base.name / data.name
            with np.load(old_data, allow_pickle=False) as previous:
                for key, array in arrays.items():
                    np.testing.assert_array_equal(array, previous[key])
        if not data.exists():
            temporary = base / "data.tmp.npz"
            np.savez_compressed(temporary, **arrays)
            temporary.replace(data)
        with np.load(data, allow_pickle=False) as saved:
            for key, array in arrays.items():
                np.testing.assert_array_equal(array, saved[key])


def prepare_confirmation_data(stage, seeds):
    """Download and preserve one identical input file for both kernels per seed."""
    shape = (runner.TASKS, runner.POINTS)
    for seed in seeds:
        relative_path = f"seed-{seed}/data.npz"
        url = f"{kdpp_data.FORRESTER_DATA_URL}/{relative_path}"
        content = kdpp_data.download_input(url)
        with np.load(BytesIO(content), allow_pickle=False) as data:
            if set(data.files) != {"x", "y"} or any(
                data[name].shape != shape or not np.isfinite(data[name]).all() for name in ("x", "y")
            ):
                raise ValueError(f"Invalid Forrester input at {url}; expected finite x and y arrays of shape {shape}")
        path = stage / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"Existing dataset differs from Hugging Face input: {path}")
            continue
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            staged.write_bytes(content)
            staged.replace(path)


def train_run(args, stage, seed, strength):
    base = stage / f"seed-{seed}"
    output = base / variant(strength)
    output.mkdir(exist_ok=True)
    kernel = get_kernel(strength)
    epochs = 1 if args.smoke else runner.EPOCHS
    if not (output / "run.json").exists():
        command = [sys.executable, "-B", str(WORKER), "--worker", "--seed", str(seed),
                   "--kernel", kernel, "--rbf-lambda", str(strength), "--source", str(args.source),
                   "--output", str(stage), "--epochs", str(epochs)]
        if args.author_site_packages is not None:
            command.extend(("--author-site-packages", str(args.author_site_packages)))
        print(f"{stage.name} seed={seed} lambda={strength} starting", flush=True)
        with (output / "training.log").open("a", encoding="utf-8") as log:
            subprocess.run(command, check=True, cwd=output, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, **{name: "1" for name in
                                  ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}})
    record, _ = runner.load_run(base / "data.npz", output, seed, kernel, epochs)
    if record["rbf_lambda"] != strength:
        raise ValueError(f"Unexpected recorded lambda at {output}")
    print(f"{stage.name} seed={seed} lambda={strength} PASS "
          f"Val CVaR={record['native']['cvar_0_8']:.4f} seconds={record['seconds']:.1f}", flush=True)


def train_stage(args, stage, seeds, strengths):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_run, args, stage, seed, strength)
                for seed in seeds for strength in strengths]
        for job in jobs:
            job.result()
    print(f"{stage.name} artifacts verified in {perf_counter() - start:.1f}s", flush=True)


def read_stage(stage, seeds, strengths, archive=None, *, epochs=runner.EPOCHS, save=True):
    scores, task_rows = [], []
    for seed in seeds:
        baseline = None
        for strength in strengths:
            kernel = get_kernel(strength)
            archived = archive is not None and strength in (0.0, 1.0)
            base = (archive if archived else stage) / f"seed-{seed}"
            source = base / (kernel if archived else variant(strength))
            record, capture = runner.load_run(base / "data.npz", source, seed, kernel, epochs)
            if record.get("rbf_lambda", float(kernel == "rbf")) != strength:
                raise ValueError(f"Unexpected lambda at {source}")
            if baseline is None:
                baseline = record, capture
            ref_record, ref_capture = baseline
            for field in runner.PAIR_ARRAYS:
                np.testing.assert_array_equal(capture[field], ref_capture[field], err_msg=str(source))
            for field in ("initialization", "versions", "data_sha256"):
                if record[field] != ref_record[field]:
                    raise ValueError(f"Mismatched {field} at {source}")
            if strength and np.allclose(capture["adjusted"], ref_capture["adjusted"]):
                raise ValueError(f"RBF weights match the diagonal baseline at {source}")
            fixed, losses = fixed_scores(capture, ref_capture["utility"])
            native = record["native"]
            if len(losses) != runner.TASKS or not all(map(isfinite, (*fixed.values(), *native.values()))):
                raise ValueError(f"Missing or nonfinite scores at {source}")
            np.testing.assert_allclose(fixed["cvar_0_8"], np.sort(losses)[-TAIL:].mean(), rtol=1e-13)
            scores.append({"seed": seed, "lambda": strength, "tail_tasks": TAIL,
                           "fixed_cvar": fixed["cvar_0_8"], "fixed_bce": fixed["average_loss"],
                           "native_cvar": native["cvar_0_8"], "native_val_loss": native["average_loss"],
                           "run_record": str(source / "run.json"),
                           "run_sha256": runner.digest(source / "run.json")})
            task_rows.extend({"seed": seed, "lambda": strength, "task": task, "fixed_ei_loss": float(loss)}
                             for task, loss in enumerate(losses, start=1))
    if save:
        save_csv(stage / "scores.csv", scores)
        save_csv(stage / "fixed_task_losses.csv", task_rows)
    return scores


def tuning_means(scores):
    grouped = {strength: [row for row in scores if row["lambda"] == strength] for strength in ALL_CANDIDATES}
    metrics = ("fixed_cvar", "fixed_bce", "native_cvar", "native_val_loss")
    means = [{"lambda": strength, **{key: mean(row[key] for row in rows) for key in metrics}}
             for strength, rows in grouped.items()]
    return means


def best_rbf(means):
    return min((row for row in means if row["lambda"] > 0),
               key=lambda row: (row["fixed_cvar"], row["lambda"]))


def select(args, scores):
    means = tuning_means(scores)
    choice = best_rbf(means)
    save_csv(args.output / "tuning" / "selection_table.csv", means)
    lock_json(args.output / "selection.json", {
        "lambda": choice["lambda"], "criterion": "minimum mean common EI weighted CVaR over RBF candidates",
        "tie_break": "lower lambda", "tuning_seeds": list(TUNING_SEEDS), "means": means,
        "scores_sha256": runner.digest(args.output / "tuning" / "scores.csv"),
    })
    print(f"Locked lambda={choice['lambda']:.2f}, tuning fixed CVaR={choice['fixed_cvar']:.8f}; "
          f"diagonal={means[0]['fixed_cvar']:.8f}", flush=True)
    return choice["lambda"]


def confirmation_report(args, rows, strength):
    stage = args.output / "confirmation"
    labels = {PRIMARY: {"cvar_0_8": "fixed_cvar", "average_loss": "fixed_bce"},
              "native": {"cvar_0_8": "native_cvar", "average_loss": "native_val_loss"}}
    summary, differences = {}, []
    for view, metrics in labels.items():
        pairs = {seed: {} for seed in CONFIRMATION_SEEDS}
        for row in rows:
            pairs[row["seed"]][get_kernel(row["lambda"])] = {key: row[value] for key, value in metrics.items()}
        summary[view], deltas = summarize(pairs, tuple(metrics))
        differences.extend({"view": view, **row} for row in deltas)

    save_csv(stage / "paired_differences.csv", differences)
    runner.write_json(stage / "summary.json", {"lambda": strength, "seeds": list(CONFIRMATION_SEEDS),
                                              "tail_tasks": TAIL, "metrics": summary})
    for view, key, label in ((PRIMARY, "cvar_0_8", "Common-weight CVaR"),
                             ("native", "cvar_0_8", "Trainer CVaR"),
                             ("native", "average_loss", "Trainer Val Loss")):
        values = summary[view][key]
        print(f"{label}: {values['diagonal_mean']:.6f} -> {values['rbf_mean']:.6f} "
              f"(95% paired CI [{values['ci95_low']:+.6f}, {values['ci95_high']:+.6f}])")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned public author checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Optional local archive of the tuning endpoints")
    parser.add_argument("--author-site-packages", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Train one pair for one epoch on seed 50")
    mode.add_argument("--confirmation-only", action="store_true",
                      help="Replay the 10 published pairs at the previously selected lambda (1.0)")
    args = parser.parse_args()
    if args.workers < 1 or ((args.smoke or args.confirmation_only) and args.archive):
        parser.error("Use positive workers, and supply an archive only for a full run")
    args.source = args.source.resolve(strict=True)
    args.output = args.output.resolve()
    if args.author_site_packages:
        args.author_site_packages = args.author_site_packages.resolve(strict=True)
    if args.archive:
        args.archive = args.archive.resolve(strict=True)
        if args.archive == args.output or args.archive in args.output.parents:
            parser.error("--output must be separate from the archived trainer results")

    start = perf_counter()
    runner.check_source(args.source)
    confirmation_seeds = CONFIRMATION_SEEDS[:1] if args.smoke else CONFIRMATION_SEEDS
    tune = not (args.smoke or args.confirmation_only)
    current = {"seeds": list(TUNING_SEEDS if tune else confirmation_seeds),
               "tasks": runner.TASKS, "points_per_task": runner.POINTS,
               "epochs": 1 if args.smoke else runner.EPOCHS, "batch_size": runner.BATCH_SIZE, "alpha": runner.ALPHA,
               "kdpp_fraction": runner.FRACTION, "kdpp_lr": runner.KDPP_LR, "use_dro": True, "use_kdpp": True,
               "rbf_lengthscale": runner.LENGTHSCALE, "author_source_sha256": runner.AUTHOR_HASHES,
               "python": platform.python_version(),
               "packages": {name: version(name) for name in ("numpy", "torch", "scipy", "scikit-learn")}}
    if tune:
        current["generator_sha256"] = runner.digest(Path(make_meta_tasks.__code__.co_filename))
    archive_hash = None
    if args.archive:
        archive_config = args.archive / "config.json"
        archived = runner.read_json(archive_config)
        archived["python"] = archived["python"].split()[0]
        if any(archived[key] != value for key, value in current.items()):
            raise ValueError("The reference archive uses a different training protocol or environment")
        archive_hash = runner.digest(archive_config)

    args.output.mkdir(parents=True, exist_ok=True)
    lock_json(args.output / "config.json", {
        "archive_config_sha256": archive_hash, "training": current, "author_commit": runner.AUTHOR_COMMIT,
        "device": "cpu", "threads_per_worker": 1, "rbf_jitter_on_scaled_kernel": 1e-9,
        "lambda_candidates": list(ALL_CANDIDATES) if tune else [0.0, CONFIRMATION_LAMBDA],
        "confirmation_seeds": list(confirmation_seeds),
        "fixed_ei_tail_tasks": TAIL, "smoke": args.smoke,
        "confirmation_only": args.confirmation_only, "confirmation_data_url": kdpp_data.FORRESTER_DATA_URL,
        "fixed_confirmation_lambda": None if tune else CONFIRMATION_LAMBDA,
        "source_sha256": {path.name: runner.digest(path) for path in
                          (WORKER, Path(__file__), Path(fixed_scores.__code__.co_filename),
                           Path(kdpp_data.__file__))},
    })
    if args.smoke:
        strengths = (0.0, CONFIRMATION_LAMBDA)
        prepare_confirmation_data(args.output, confirmation_seeds)
        train_stage(args, args.output, confirmation_seeds, strengths)
        read_stage(args.output, confirmation_seeds, strengths, epochs=1)
        print("Smoke PASS: matched data, split and initialization, with finite loss for all 200 tasks")
        return

    tuning, confirmation = (args.output / name for name in ("tuning", "confirmation"))
    prepare_confirmation_data(confirmation, confirmation_seeds)
    strength = CONFIRMATION_LAMBDA
    if tune:
        if args.archive:
            endpoint_checks(args)
        prepare_tuning_data(tuning, TUNING_SEEDS, args.archive)
        train_stage(args, tuning, TUNING_SEEDS, NEW_CANDIDATES if args.archive else ALL_CANDIDATES)
        strength = select(args, read_stage(tuning, TUNING_SEEDS, ALL_CANDIDATES, args.archive))
    train_stage(args, confirmation, confirmation_seeds, (0.0, strength))
    confirmation_report(args, read_stage(confirmation, confirmation_seeds, (0.0, strength)), strength)
    print(f"Finished Forrester comparison in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
