"""Pair diagonal and RBF marginal weighting inside the public MetaGameBO trainer."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


SEEDS = tuple(range(10))
KERNELS = ("diagonal", "rbf")
TASKS, POINTS, EPOCHS, BATCH_SIZE = 200, 32, 100, 10
ALPHA, FRACTION, KDPP_LR, LENGTHSCALE = 0.8, 0.4, 0.1, 0.1
AUTHOR_COMMIT = "489213ddcfbfe275a8b443c0d8b136ef6c36ad2c"
AUTHOR_HASHES = {
    "MetaGameBO.py": "8168f5702f2b1938d6bc6e3dd861e9219dda20d19cba6576f9cac4159c6b4cab",
    "meta_learning/trainer.py": "e850b34e83aa94b1dda6ec974774c2b3a4f5a36536dca916e966f1c3479b6b01",
    "meta_learning/meta_classifier.py": "eaa9f2e7e8a3462fa9be835da8faf00cbbe1818f61c31b8d79d09fc72264f607",
}
PAIR_ARRAYS = ("x", "task", "label", "utility", "train", "validation")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_source(source):
    for name, expected in AUTHOR_HASHES.items():
        if digest(source / name) != expected:
            raise ValueError(f"Unexpected author snapshot hash for {name}")


def approximate_marginals(weights, similarity, k):
    """Use the author's logistic approximation in an RBF kernel's eigenbasis."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import expit

    quality = np.sqrt(np.clip(weights, 1e-10, 1e10))
    quality /= quality.max()
    kernel = quality[:, None] * similarity * quality[None, :]
    eig, basis = np.linalg.eigh(kernel + 1e-9 * np.eye(len(weights)))
    log_eig = np.log(np.maximum(eig, 1e-15))
    theta = brentq(lambda offset: float(expit(log_eig + offset).sum() - k), -50.0, 80.0)
    result = (basis ** 2) @ expit(log_eig + theta)
    if not (np.all(np.isfinite(result)) and np.all(result > 0)
            and np.all(result <= 1.0 + 1e-12) and np.isclose(result.sum(), k, rtol=0, atol=1e-9)):
        raise ValueError("Invalid spectral k-DPP marginals")
    return np.clip(result, 0.0, 1.0)


def rbf_similarity(x, strength):
    import numpy as np

    if not 0.0 <= strength <= 1.0:
        raise ValueError("RBF lambda must be between 0 and 1")
    coords = np.asarray(x).reshape(len(x), -1)
    squared_distances = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1)
    similarity = strength * np.exp(-squared_distances / (2 * LENGTHSCALE ** 2))
    np.fill_diagonal(similarity, 1.0)
    return similarity


def optimizer_class(author, kernel, strength):
    import numpy as np

    if kernel == "diagonal" or strength == 0.0:
        return author.MetaGameBO

    class RBFSpectralKPrior(author.DiagonalKDPP):
        @property
        def marginals(self):
            if self.similarity is None:
                return super().marginals
            self.calls += 1
            return approximate_marginals(self.weights, self.similarity, self.k)

        def __init__(self, n, k, seed):
            self.similarity = None
            self.calls = 0
            super().__init__(n, k, seed)

    class AuthorRBF(author.MetaGameBO):
        def _apply_kdpp_weights(self, x, z, w, y):
            k = max(1, int(self.alpha * len(x)))
            if self.kdpp is None or self.kdpp.n != len(x) or self.kdpp.k != k:
                self.kdpp = RBFSpectralKPrior(len(x), k, self.seed)
            self.kdpp.similarity = rbf_similarity(x, strength)
            calls_before = self.kdpp.calls
            adjusted = super()._apply_kdpp_weights(x, z, w, y)
            if self.kdpp.calls - calls_before != 2 or not (np.isfinite(adjusted) & (adjusted > 0)).all():
                raise ValueError("Author weighting fell back or produced invalid RBF weights")
            return adjusted

    return AuthorRBF


def author_logs(path, epochs_expected=EPOCHS):
    labels = {"Final Val Loss": "average_loss", "Final Val CVaR": "cvar_0_8"}
    values, epochs = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        label, _, value = line.partition(":")
        if label in labels:
            values[labels[label]] = float(value)
        fields = line.split("\t")
        if len(fields) == 5 and fields[0].isdigit():
            epochs.append(int(fields[0]))
    if epochs != [1, *range(5, epochs_expected + 1, 5)] or set(values) != set(labels.values()):
        raise ValueError("The official trainer did not log the expected epochs")
    return values


def worker(args):
    """Run one official trainer in an isolated process and capture its actual split."""
    from importlib.metadata import version
    from unittest.mock import patch
    import numpy as np
    import torch

    check_source(args.source)
    if args.author_site_packages is not None:
        sys.path.append(str(args.author_site_packages))
    sys.path.insert(0, str(args.source))
    import parameterspace as ps
    from blackboxopt import EvaluationSpecification
    import MetaGameBO as author
    import meta_learning.meta_classifier as classifier

    versions = {name: version(name) for name in ("numpy", "torch", "scipy", "scikit-learn",
                                                "parameterspace", "blackboxopt")}
    if (versions["parameterspace"], versions["blackboxopt"]) != ("0.10.0", "5.0.4"):
        raise ValueError(f"Unexpected upstream dependencies: {versions}")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    path = Path.cwd()
    with np.load(args.output / f"seed-{args.seed}" / "data.npz", allow_pickle=False) as raw:
        xy = dict(raw)
    space = ps.ParameterSpace()
    space.add(ps.ContinuousParameter(name="x0", bounds=[0.0, 1.0]))
    meta_data = {
        index: [EvaluationSpecification(configuration={"x0": float(x)})
                .create_evaluation(objectives={"loss": float(y)}) for x, y in zip(xs, ys)]
        for index, (xs, ys) in enumerate(zip(xy["x"], xy["y"]), start=1)
    }

    optimizer_type = optimizer_class(author, args.kernel, args.rbf_lambda)
    optimizer = optimizer_type(space, seed=args.seed, use_kdpp=True, alpha=FRACTION, kdpp_lr=KDPP_LR,
                               num_samples_acquisition_function=5120, num_layers=5, num_features=50,
                               num_hidden_units=64, device="cpu")
    capture = {"utility_parts": []}
    reweight = author.MetaGameBO._reweight_samples
    official_train = classifier.train
    official_split = torch.utils.data.random_split
    official_initialize = optimizer.classifier.meta_model.initialize

    def record_utility(x, y, gamma, weight_type="ei"):
        result = reweight(x, y, gamma, weight_type=weight_type)
        capture["utility_parts"].append(np.asarray(result[2]).reshape(-1).copy())
        return result

    def record_split(*split_args, **split_kwargs):
        train, validation = official_split(*split_args, **split_kwargs)
        capture["train"], capture["validation"] = np.array(train.indices), np.array(validation.indices)
        return train, validation

    def record_initialize(*init_args, **init_kwargs):
        result = official_initialize(*init_args, **init_kwargs)
        state = optimizer.classifier.meta_model.state_dict()
        capture["initialization"] = {key: sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                                     for key, value in state.items()}
        return result

    def record_train(*train_args, **train_kwargs):
        capture["data"] = [np.asarray(value).copy() for value in train_kwargs["data"]]
        with patch.object(torch.utils.data, "random_split", record_split):
            return official_train(*train_args, **train_kwargs)

    start = perf_counter()
    with (patch.object(optimizer_type, "_reweight_samples", staticmethod(record_utility)),
          patch.object(classifier, "train", record_train),
          patch.object(optimizer.classifier.meta_model, "initialize", record_initialize)):
        optimizer.meta_fit(meta_data, num_epochs=args.epochs, batch_size=BATCH_SIZE, use_dro=True, alpha=ALPHA,
                           seed=args.seed, use_kdpp=True, kdpp_alpha=FRACTION, kdpp_lr=KDPP_LR)
    x, task, label, adjusted = capture["data"]
    original = np.concatenate(capture["utility_parts"])
    task = np.asarray(task, dtype=np.int64).reshape(-1)
    label, adjusted = label.reshape(-1), adjusted.reshape(-1)
    if len(original) != len(label) or set(task) != set(range(1, TASKS + 1)):
        raise ValueError("Unexpected author row order or tasks")
    train, validation = capture["train"], capture["validation"]
    if not np.array_equal(np.sort(np.r_[train, validation]), np.arange(len(label))):
        raise ValueError("The author row split is incomplete or overlaps")
    model = optimizer.classifier.meta_model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(x[validation], dtype=torch.float64),
                            torch.tensor(task[validation], dtype=torch.long))[1].numpy().reshape(-1)
    if not (np.isfinite(predictions).all() and (adjusted > 0).all()):
        raise ValueError("Nonfinite output from the author trainer")
    np.savez_compressed(path / "predictions.npz", x=x, task=task, label=label, utility=original,
                        adjusted=adjusted, train=train, validation=validation, logits=predictions)
    log_path = path / "results" / f"dro0.8_kdpp0.4_lr0.1_batch10_seed{args.seed}.txt"
    write_json(path / "run.json", {
        "seed": args.seed, "kernel": args.kernel, "native": author_logs(log_path, args.epochs), "epochs": args.epochs,
        "rbf_lambda": args.rbf_lambda if args.kernel == "rbf" else 0.0,
        "initialization": capture["initialization"], "versions": versions,
        "data_sha256": digest(args.output / f"seed-{args.seed}" / "data.npz"),
        "predictions_sha256": digest(path / "predictions.npz"), "author_log_sha256": digest(log_path),
        "seconds": perf_counter() - start,
    })


def load_run(data, path, seed, kernel, epochs=EPOCHS):
    import numpy as np

    record = read_json(path / "run.json")
    log_path = path / "results" / f"dro0.8_kdpp0.4_lr0.1_batch10_seed{seed}.txt"
    if (record["seed"] != seed or record["kernel"] != kernel or record.get("epochs", EPOCHS) != epochs
            or record["data_sha256"] != digest(data)
            or record["predictions_sha256"] != digest(path / "predictions.npz")
            or record["author_log_sha256"] != digest(log_path)
            or record["native"] != author_logs(log_path, epochs)):
        raise ValueError(f"Run evidence mismatch for {seed}/{kernel} at {path}")
    with np.load(path / "predictions.npz", allow_pickle=False) as arrays:
        return record, dict(arrays)


def audit_pair(root, seed):
    import numpy as np

    base = root / f"seed-{seed}"
    captured, records = {}, {}
    for kernel in KERNELS:
        records[kernel], captured[kernel] = load_run(base / "data.npz", base / kernel, seed, kernel)
    for field in PAIR_ARRAYS:
        np.testing.assert_array_equal(captured["diagonal"][field], captured["rbf"][field])
    for field in ("initialization", "versions"):
        if records["diagonal"][field] != records["rbf"][field]:
            raise ValueError(f"Paired models differ in {field}, seed {seed}")
    weights_match = np.allclose(captured["diagonal"]["adjusted"], captured["rbf"]["adjusted"])
    if weights_match != (records["rbf"].get("rbf_lambda", 1.0) == 0.0):
        raise ValueError("Author pipeline weights disagree with the configured kernel contrast")
    return records, captured


def run_seed(args, seed):
    base = args.output / f"seed-{seed}"
    for kernel in KERNELS:
        run = base / kernel
        run.mkdir(exist_ok=True)
        if not (run / "run.json").is_file():
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                       "--seed", str(seed), "--kernel", kernel, "--source", str(args.source),
                       "--output", str(args.output),
                       "--rbf-lambda", str(args.rbf_lambda)]
            if args.author_site_packages is not None:
                command.extend(("--author-site-packages", str(args.author_site_packages)))
            print(f"seed={seed} kernel={kernel} starting", flush=True)
            with (run / "training.log").open("w", encoding="utf-8") as stream:
                completed = subprocess.run(command, cwd=run, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Worker failed for seed {seed}/{kernel}. See {run / 'training.log'}")
        result = read_json(run / "run.json")
        print(f"seed={seed} kernel={kernel} PASS {result['native']} seconds={result['seconds']:.1f}", flush=True)
    audit_pair(args.output, seed)
    print(f"seed={seed} pair PASS", flush=True)


def launch(args):
    from importlib.metadata import version
    import numpy as np
    from benchmarks.forrester import make_meta_tasks

    check_source(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    generator = Path(make_meta_tasks.__code__.co_filename)
    protocol = {
        "seeds": list(SEEDS), "tasks": TASKS, "points_per_task": POINTS, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "use_dro": True, "use_kdpp": True, "alpha": ALPHA, "kdpp_fraction": FRACTION, "kdpp_lr": KDPP_LR,
        "rbf_lengthscale": LENGTHSCALE, "rbf_jitter_on_scaled_kernel": 1e-9,
        "rbf_lambda": args.rbf_lambda,
        "device": "cpu", "threads": 1, "workers": args.workers,
        "python": sys.version, "packages": {pkg: version(pkg) for pkg in ("numpy", "torch", "scipy", "scikit-learn")},
        "author_commit": AUTHOR_COMMIT, "author_source_sha256": AUTHOR_HASHES,
        "experiment_source_sha256": digest(Path(__file__)), "generator_sha256": digest(generator),
        "generator": "team midterm make_meta_tasks, n_tasks=200, n_per_task=32, seeds 0–9",
    }
    config_path = args.output / "config.json"
    if config_path.exists() and read_json(config_path) != protocol:
        raise ValueError("Current experiment configuration differs from saved configuration")
    if not config_path.exists():
        write_json(config_path, protocol)
    for seed in SEEDS:
        path = args.output / f"seed-{seed}" / "data.npz"
        path.parent.mkdir(exist_ok=True)
        tasks = make_meta_tasks(TASKS, POINTS, seed)
        values = {"x": np.stack([task.X[:, 0] for task in tasks]), "y": np.stack([task.y for task in tasks])}
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                for key, val in values.items():
                    np.testing.assert_array_equal(data[key], val)
        else:
            np.savez_compressed(path, **values)
    start = perf_counter()
    run_seed(args, SEEDS[0])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(run_seed, args, seed) for seed in SEEDS[1:]]
        for job in as_completed(pending):
            job.result()
    print(f"All {len(SEEDS)} author trainer pairs passed in {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--author-site-packages", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--kernel", choices=KERNELS, help=argparse.SUPPRESS)
    parser.add_argument("--rbf-lambda", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=EPOCHS, choices=(1, EPOCHS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.source = args.source.resolve(strict=True)
    if args.author_site_packages is not None:
        args.author_site_packages = args.author_site_packages.resolve(strict=True)
    args.output = args.output.resolve()
    if not 0.0 <= args.rbf_lambda <= 1.0:
        parser.error("--rbf-lambda must be between 0 and 1")
    if args.workers < 1 or (args.worker and (args.seed is None or args.kernel is None)):
        parser.error("Expected positive workers and a complete worker selection")
    if args.worker:
        worker(args)
    elif args.epochs == EPOCHS:
        launch(args)
    else:
        parser.error("Use --smoke with experiments.kdpp_forrester_comparison for a short paired run")


if __name__ == "__main__":
    main()
