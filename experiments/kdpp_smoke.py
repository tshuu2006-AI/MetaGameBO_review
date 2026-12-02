"""Run and audit the two local k-DPP smoke cases from the phase 2 protocol."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterator
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import NamedTuple

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/kdpp_phase2.yaml"
SAMPLER = ROOT / "models/metagamebo_remake/kdpp.py"
RBF_JITTER = 1e-9  # Diagonal jitter added by KDPP.quality_diversity.
PAIR_AB = "probability_of_pair_AB"
NEAR = "near_pair_fraction"
COVERAGE = "distinct_cluster_count"


class Layout(NamedTuple):
    """Candidate coordinates, IDs and settings for one smoke case."""

    name: str
    x: np.ndarray
    ids: tuple[str, ...]
    clusters: np.ndarray | None
    k: int
    draws: int
    seed_prefix: list[int]


def protocol_layouts(config: dict) -> Iterator[tuple[str, dict, Layout]]:
    """Yield the protocol coordinate sets, before choosing a kernel."""
    a, b = config["A"], config["B"]
    roots = config["sampler_root_seed"]
    labels = tuple(a["candidate_order"])
    for position_index, position in enumerate(a["B_positions"]):
        points = dict(a["fixed_points"], B=position)
        yield (
            f"A-{position_index:02d}", {"b_position": position},
            Layout("A", np.array([points[label] for label in labels]), labels, None,
                   a["k"], a["draws_per_condition"], [roots, 1, position_index]),
        )

    centers = np.asarray(b["centers"])
    points_per_cluster = b["points_per_cluster"]
    clusters = np.repeat(np.arange(len(centers)), points_per_cluster)
    labels = tuple(map(str, range(len(clusters))))
    for layout_seed in b["layout_seeds"]:
        rng = np.random.Generator(np.random.PCG64(layout_seed))
        offsets = rng.uniform(-1, 1, size=(len(centers), points_per_cluster))
        for radius_index, radius in enumerate(b["radii"]):
            points = (centers[:, None] + radius * offsets).ravel()
            yield (
                f"B-{layout_seed:02d}-{radius_index:02d}",
                {"layout_seed": layout_seed, "radius": radius},
                Layout("B", points, labels, clusters, b["k"], b["draws_per_condition"],
                       [roots, 2, layout_seed, radius_index]),
            )


def smoke_layouts(config: dict) -> tuple[Layout, Layout]:
    """Build A at B=0.11 and B at seed 0/radius 0.01 from the protocol."""
    layouts = list(protocol_layouts(config))
    a = next(layout for _, settings, layout in layouts if settings == {"b_position": 0.11})
    b = next(layout for _, settings, layout in layouts if settings == {"layout_seed": 0, "radius": 0.01})
    return a, b


def measure(layout: Layout, subsets: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    """Return one value per selected subset for each metric of its layout."""
    if layout.name == "A":
        ab = [layout.ids.index(point) for point in ("A", "B")]
        hits = (np.sort(subsets, axis=1) == np.sort(ab)).all(axis=1)
        return {PAIR_AB: hits}
    left, right = np.triu_indices(layout.k, k=1)
    sampled_x = layout.x[subsets]
    near = (np.abs(sampled_x[:, left] - sampled_x[:, right]) <= threshold).mean(axis=1)
    labels = np.sort(layout.clusters[subsets], axis=1)
    coverage = 1 + np.count_nonzero(np.diff(labels, axis=1), axis=1)
    return {NEAR: near, COVERAGE: coverage}


def check_metrics(threshold: float) -> None:
    """Verify metric semantics on fixed samples independently of the sampler."""
    a = Layout("A", np.array([0.1, 0.11, 0.9]), ("A", "B", "C"), None, 2, 3, [])
    np.testing.assert_array_equal(
        measure(a, np.array([[0, 1], [1, 0], [0, 2]]), threshold)[PAIR_AB],
        [True, True, False],
    )
    b = Layout(
        "B", np.array([0.120, 0.128, 0.630, 0.870]), ("0", "1", "2", "3"),
        np.array([1, 1, 3, 4]), 4, 1, [],
    )
    measured = measure(b, np.array([[0, 1, 2, 3]]), threshold)
    np.testing.assert_array_equal(measured[NEAR], [1 / 6])
    np.testing.assert_array_equal(measured[COVERAGE], [3])


def exact_distribution(
    layout: Layout, kernel: str, weight: float, lengthscale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all k-subsets and normalize their kernel determinants."""
    subsets = np.array(list(combinations(range(len(layout.x)), layout.k)))
    if kernel == "diagonal":
        return subsets, np.full(len(subsets), 1 / len(subsets))
    distance = layout.x[:, None] - layout.x
    matrix = weight * np.exp(-0.5 * distance**2 / lengthscale**2)
    matrix += RBF_JITTER * np.eye(len(layout.x))
    minors = matrix[subsets[:, :, None], subsets[:, None, :]]
    masses = np.linalg.det(minors)
    if not np.isfinite(masses).all() or np.any(masses < 0) or masses.sum() <= 0:
        raise ValueError("Invalid determinants in the reference distribution")
    return subsets, masses / masses.sum()


def wilson_interval(hits: int, draws: int) -> list[float]:
    """Compute the two-sided Wilson 95% interval for the pair frequency."""
    z = 1.959963984540054
    p = hits / draws
    denominator = 1 + z * z / draws
    center = (p + z * z / (2 * draws)) / denominator
    half_width = z * math.sqrt((p * (1 - p) + z * z / (4 * draws)) / draws) / denominator
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def smoke(config: dict, output: Path) -> bool:
    """Run all four conditions and write selected IDs, reference means and provenance."""
    from models.metagamebo_remake.kdpp import KDPP

    output.mkdir(parents=True, exist_ok=False)
    threshold = config["B"]["near_pair_distance_lte"]
    check_metrics(threshold)
    weight, lengthscale = config["weight"], config["rbf_lengthscale"]
    summaries = []
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as candidates, (
        output / "draws.csv"
    ).open("w", newline="", encoding="utf-8") as draws:
        candidate_writer = csv.writer(candidates)
        draw_writer = csv.writer(draws)
        candidate_writer.writerow(["experiment", "point_id", "x", "cluster_id"])
        draw_writer.writerow(["experiment", "kernel", "draw", "selected_ids"])
        for layout in smoke_layouts(config):
            x = layout.x.reshape(-1, 1)
            n = len(layout.ids)
            expected_shape = (3, 1) if layout.name == "A" else (32, 1)
            if x.shape != expected_shape or n != len(x):
                raise ValueError(f"{layout.name}: invalid candidate shape {x.shape}")
            domain_min, domain_max = config["candidate_domain"]
            if not np.all((x >= domain_min) & (x <= domain_max)):
                raise ValueError(f"{layout.name}: candidate outside the configured domain")
            for i, point in enumerate(layout.ids):
                cluster = "" if layout.clusters is None else layout.clusters[i]
                candidate_writer.writerow([layout.name, point, layout.x[i], cluster])
            w = np.full(n, weight)
            for kernel_index, kernel in enumerate(config["kernels"]):
                seed = [*layout.seed_prefix, kernel_index]
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
                if kernel == "diagonal":
                    sampler = KDPP.diagonal(w, layout.k)
                elif kernel == "rbf":
                    sampler = KDPP.quality_diversity(w, x, layout.k, lengthscale)
                else:
                    raise ValueError(f"Unknown kernel {kernel!r}")
                if sampler.V.shape != (n, n):
                    raise ValueError(f"{layout.name}/{kernel}: invalid kernel dimensions")
                sampled = np.stack([sampler.sample(rng) for _ in range(layout.draws)])
                if (
                    sampled.shape != (layout.draws, layout.k)
                    or np.any((sampled < 0) | (sampled >= n))
                    or np.any(np.diff(np.sort(sampled, axis=1), axis=1) == 0)
                ):
                    raise ValueError(f"{layout.name}/{kernel}: invalid sampled IDs")
                for index, ids in enumerate(sampled):
                    draw_writer.writerow([layout.name, kernel, index, " ".join(layout.ids[i] for i in ids)])

                subsets, probabilities = exact_distribution(layout, kernel, weight, lengthscale)
                expected_metrics = measure(layout, subsets, threshold)
                results = {}
                for name, values in measure(layout, sampled, threshold).items():
                    exact = expected_metrics[name]
                    mean = float(probabilities @ exact)
                    se = math.sqrt(float(probabilities @ (exact - mean) ** 2) / layout.draws)
                    observed = float(values.mean())
                    entry = {
                        "observed": observed,
                        "exact": mean,
                        "theoretical_mc_se": se,
                        "within_4_mc_se": abs(observed - mean) <= 4 * se + 1e-14,
                    }
                    if name == PAIR_AB:
                        entry["hits"] = int(values.sum())
                        entry["wilson_95"] = wilson_interval(entry["hits"], layout.draws)
                    results[name] = entry
                    print(
                        f"{layout.name}/{kernel:8s} {name:24s} "
                        f"observed={observed:.6f} exact={mean:.6f} "
                        f"4-SE={'PASS' if entry['within_4_mc_se'] else 'FAIL'}",
                        flush=True,
                    )
                summaries.append({
                    "experiment": layout.name, "kernel": kernel, "sampler_seed": seed,
                    "draws": layout.draws, "k": layout.k, "metrics": results,
                })
    passed = all(
        metric["within_4_mc_se"] for condition in summaries for metric in condition["metrics"].values()
    )
    write_json(output / "summary.json", {"passed": passed, "conditions": summaries})
    write_json(output / "metadata.json", {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "sha256": {
            str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
            for path in (CONFIG, SAMPLER, Path(__file__).resolve())
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "torch", "PyYAML")},
        "argv": [sys.executable, "-m", "experiments.kdpp_smoke", *sys.argv[1:]],
        "cases": {"A": {"B": 0.11}, "B": {"layout_seed": 0, "radius": 0.01}},
        "device": "cpu",
    })
    (output / CONFIG.name).write_bytes(CONFIG.read_bytes())
    return passed


def write_json(path: Path, data: dict) -> None:
    """Write a readable JSON artifact."""
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(output: Path) -> None:
    """Recompute reported sample statistics from IDs and coordinates using plain Python."""
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((output / CONFIG.name).read_bytes())
    threshold = config["B"]["near_pair_distance_lte"]
    cases = {(row["experiment"], row["kernel"]): row for row in summary["conditions"]}
    candidates = {}
    with (output / "candidates.csv").open(newline="", encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            candidates[row["experiment"], row["point_id"]] = float(row["x"]), row["cluster_id"]
    counts = defaultdict(int)
    totals = defaultdict(lambda: defaultdict(int))
    with (output / "draws.csv").open(newline="", encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            name = row["experiment"]
            key = name, row["kernel"]
            ids = row["selected_ids"].split()
            k = cases[key]["k"]
            if int(row["draw"]) != counts[key] or len(ids) != k or len(set(ids)) != k:
                raise ValueError(f"Invalid draw: {row}")
            points, labels = zip(*(candidates[name, point] for point in ids))
            counts[key] += 1
            if name == "A":
                totals[key][PAIR_AB] += set(ids) == {"A", "B"}
            else:
                totals[key][NEAR] += sum(abs(i - j) <= threshold for i, j in combinations(points, 2))
                totals[key][COVERAGE] += len(set(labels))
    for key, condition in cases.items():
        draws = condition["draws"]
        if counts[key] != draws:
            raise ValueError(f"{key}: wrong number of draws")
        for name, metric in condition["metrics"].items():
            denominator = draws * math.comb(condition["k"], 2) if name == NEAR else draws
            if not math.isclose(totals[key][name] / denominator, metric["observed"], abs_tol=1e-14):
                raise ValueError(f"{key}: mismatch for {name}")
            if name == PAIR_AB and totals[key][name] != metric["hits"]:
                raise ValueError(f"{key}: mismatch for A–B count")
    print(f"AUDIT PASS: {sum(counts.values()):,} draws across {len(cases)} conditions")


def main() -> int:
    """Dispatch the local smoke run or audit an existing output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New directory for smoke outputs")
    mode.add_argument("--audit", type=Path, help="Recheck an existing run from its CSV files")
    args = parser.parse_args()
    if args.audit is not None:
        audit(args.audit)
        return 0
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")
    config = yaml.safe_load(CONFIG.read_bytes())
    return 0 if smoke(config, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
