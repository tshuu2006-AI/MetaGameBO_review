"""Run the complete k-DPP kernel comparison or audit a saved run."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from scipy.stats import t
import yaml

from experiments import kdpp_smoke as shared


CANDIDATE_FIELDS = ["layout_id", "point_id", "x", "cluster_id"]
DRAW_FIELDS = ["layout_id", "kernel", "draw", "selected_ids"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def write_rows(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def candidate_rows(layouts):
    for layout_id, _, layout in layouts:
        for index, point_id in enumerate(layout.ids):
            yield {
                "layout_id": layout_id,
                "point_id": point_id,
                "x": repr(float(layout.x[index])),
                "cluster_id": "" if layout.clusters is None else str(layout.clusters[index]),
            }


def load_layouts(path, config):
    """Check manifest contents against the fixed seed protocol and consume its coordinates."""
    layouts = list(shared.protocol_layouts(config))
    expected = {(row["layout_id"], row["point_id"]): row for row in candidate_rows(layouts)}
    low, high = config["candidate_domain"]
    points = {}
    for row in read_rows(path):
        key = row["layout_id"], row["point_id"]
        x = float(row["x"])
        if (
            key in points or key not in expected or not low <= x <= high
            or x != float(expected[key]["x"]) or row["cluster_id"] != expected[key]["cluster_id"]
        ):
            raise ValueError(f"Invalid protocol candidate: {row}")
        points[key] = x, row["cluster_id"]
    if points.keys() != expected.keys():
        raise ValueError("Missing protocol candidates")
    for layout_id, settings, layout in layouts:
        coordinates, labels = zip(*(points[layout_id, point_id] for point_id in layout.ids))
        clusters = None if layout.clusters is None else np.asarray(labels, dtype=int)
        yield layout_id, settings, layout._replace(x=np.asarray(coordinates), clusters=clusters)


def draw_rows(layouts, config):
    from models.metagamebo_remake.kdpp import KDPP

    kernels = config["kernels"]
    total = len(layouts) * len(kernels)
    for index, (layout_id, settings, layout) in enumerate(layouts):
        weights = np.full(len(layout.ids), config["weight"])
        samplers = {
            "diagonal": lambda: KDPP.diagonal(weights, layout.k),
            "rbf": lambda: KDPP.quality_diversity(
                weights, layout.x[:, None], layout.k, config["rbf_lengthscale"]
            ),
        }
        for kernel_index, kernel in enumerate(kernels):
            number = index * len(kernels) + kernel_index + 1
            print(f"[{number:02d}/{total}] {layout_id} {settings} {kernel}: {layout.draws:,} draws", flush=True)
            sampler = samplers[kernel]()
            seed = np.random.SeedSequence([*layout.seed_prefix, kernel_index])
            rng = np.random.Generator(np.random.PCG64(seed))
            for draw in range(layout.draws):
                yield {
                    "layout_id": layout_id,
                    "kernel": kernel,
                    "draw": draw,
                    "selected_ids": " ".join(layout.ids[i] for i in sampler.sample(rng)),
                }


def count_draws(path, layouts, config):
    """Use plain Python to score draws directly from the persisted IDs and coordinate manifest."""
    cases = {layout_id: layout for layout_id, _, layout in layouts}
    indices = {key: {point: i for i, point in enumerate(layout.ids)} for key, layout in cases.items()}
    counts = {(key, kernel): 0 for key in cases for kernel in config["kernels"]}
    totals = defaultdict(lambda: defaultdict(int))
    threshold = config["B"]["near_pair_distance_lte"]
    for row in read_rows(path):
        layout_id = row["layout_id"]
        key = layout_id, row["kernel"]
        layout = cases[layout_id]
        selected = row["selected_ids"].split()
        if int(row["draw"]) != counts[key] or len(selected) != layout.k or len(set(selected)) != layout.k:
            raise ValueError(f"Invalid draw: {row}")
        positions = [indices[layout_id][point] for point in selected]
        counts[key] += 1
        if layout.name == "A":
            totals[key][shared.PAIR_AB] += set(selected) == {"A", "B"}
        else:
            coordinates = [float(layout.x[i]) for i in positions]
            totals[key][shared.NEAR] += sum(
                abs(x - y) <= threshold for x, y in combinations(coordinates, 2)
            )
            totals[key][shared.COVERAGE] += len({layout.clusters[i] for i in positions})
    for key, count in counts.items():
        if count != cases[key[0]].draws:
            raise ValueError(f"{key}: expected {cases[key[0]].draws} draws, found {count}")
    return counts, totals


def check_diagonal_reference(layout, name, exact, config):
    """Cross-check the enumerated uniform reference with simple combinatorics."""
    if name == shared.PAIR_AB:
        expected = 1 / math.comb(len(layout.ids), layout.k)
    elif name == shared.COVERAGE:
        clusters, size = np.unique(layout.clusters, return_counts=True)
        excluded = sum(math.comb(len(layout.ids) - int(n), layout.k) for n in size)
        expected = len(clusters) - excluded / math.comb(len(layout.ids), layout.k)
    else:
        threshold = config["B"]["near_pair_distance_lte"]
        expected = sum(abs(x - y) <= threshold for x, y in combinations(layout.x, 2))
        expected /= math.comb(len(layout.ids), 2)
    if not math.isclose(expected, exact, abs_tol=1e-12):
        raise ValueError(f"{name}: enumerated reference {exact} differs from {expected}")


def summarize(output, config, layouts):
    counts, totals = count_draws(output / "draws.csv", layouts, config)
    conditions = []
    for layout_id, settings, layout in layouts:
        for kernel_index, kernel in enumerate(config["kernels"]):
            count = counts[layout_id, kernel]
            subsets, probabilities = shared.exact_distribution(
                layout, kernel, config["weight"], config["rbf_lengthscale"]
            )
            metrics = {}
            for name, values in shared.measure(layout, subsets, config["B"]["near_pair_distance_lte"]).items():
                exact = float(probabilities @ values)
                if kernel == "diagonal":
                    check_diagonal_reference(layout, name, exact, config)
                se = math.sqrt(float(probabilities @ (values - exact) ** 2) / count)
                hits = totals[layout_id, kernel][name]
                denominator = count * math.comb(layout.k, 2) if name == shared.NEAR else count
                observed = hits / denominator
                metrics[name] = {
                    "observed": observed,
                    "exact": exact,
                    "theoretical_mc_se": se,
                    "outside_4_mc_se": abs(observed - exact) > 4 * se + 1e-14,
                }
                if name == shared.PAIR_AB:
                    metrics[name].update(hits=hits, wilson_95=shared.wilson_interval(hits, count))
            conditions.append({
                "layout_id": layout_id, "experiment": layout.name, **settings, "kernel": kernel,
                "draws": count, "k": layout.k, "sampler_seed": [*layout.seed_prefix, kernel_index],
                "subsets_in_reference": len(subsets), "metrics": metrics,
            })

    by_seed = defaultdict(dict)
    for condition in conditions:
        if condition["experiment"] == "B":
            by_seed[condition["radius"], condition["layout_seed"]][condition["kernel"]] = condition
    paired = []
    for radius in config["B"]["radii"]:
        for name in (shared.NEAR, shared.COVERAGE):
            seeds = config["B"]["layout_seeds"]
            diagonal, rbf = (
                np.array([by_seed[radius, seed][kernel]["metrics"][name]["observed"] for seed in seeds])
                for kernel in ("diagonal", "rbf")
            )
            differences = rbf - diagonal
            mean = float(differences.mean())
            half_width = float(t.ppf(0.975, len(seeds) - 1) * differences.std(ddof=1) / math.sqrt(len(seeds)))
            paired.append({
                "radius": radius, "metric": name, "n_seeds": len(seeds),
                "diagonal_mean": float(diagonal.mean()), "rbf_mean": float(rbf.mean()),
                "rbf_minus_diagonal": mean, "paired_t_95": [mean - half_width, mean + half_width],
                "difference_by_seed": dict(zip(map(str, seeds), differences.tolist())),
            })
    return {
        "n_conditions": len(conditions), "n_draws": sum(counts.values()), "conditions": conditions,
        "paired_B": paired,
    }


def save_tables(output, summary):
    rows = []
    for condition in summary["conditions"]:
        for name, values in condition["metrics"].items():
            interval = values.get("wilson_95", [None, None])
            rows.append({
                **{key: condition.get(key) for key in (
                    "layout_id", "experiment", "b_position", "layout_seed", "radius", "kernel", "draws"
                )},
                "metric": name,
                **{key: values.get(key) for key in (
                    "observed", "exact", "theoretical_mc_se", "outside_4_mc_se", "hits"
                )},
                "wilson_low": interval[0], "wilson_high": interval[1],
            })
    write_rows(output / "condition_metrics.csv", list(rows[0]), rows)
    rows = []
    for entry in summary["paired_B"]:
        low, high = entry["paired_t_95"]
        rows.append({
            **{key: entry[key] for key in (
                "radius", "metric", "n_seeds", "diagonal_mean", "rbf_mean", "rbf_minus_diagonal"
            )},
            "paired_t_low": low, "paired_t_high": high,
        })
    write_rows(output / "paired_B.csv", list(rows[0]), rows)


def run(output, candidate_source):
    start = perf_counter()
    config_bytes = shared.CONFIG.read_bytes()
    config = yaml.safe_load(config_bytes)
    shared.check_metrics(config["B"]["near_pair_distance_lte"])
    output.mkdir(parents=True, exist_ok=False)
    (output / shared.CONFIG.name).write_bytes(config_bytes)
    manifest = output / "candidates.csv"
    if candidate_source and candidate_source.startswith("https://"):
        with urlopen(candidate_source, timeout=30) as response:
            manifest.write_bytes(response.read())
    elif candidate_source:
        manifest.write_bytes(Path(candidate_source).read_bytes())
    else:
        write_rows(manifest, CANDIDATE_FIELDS, candidate_rows(shared.protocol_layouts(config)))
    layouts = list(load_layouts(manifest, config))
    write_rows(output / "draws.csv", DRAW_FIELDS, draw_rows(layouts, config))
    print("Recomputing metrics from raw CSV and enumerating exact references", flush=True)
    summary = summarize(output, config, layouts)
    shared.write_json(output / "summary.json", summary)
    save_tables(output, summary)

    sources = [Path(__file__).resolve(), Path(shared.__file__).resolve(), shared.SAMPLER]
    for path in sources:
        snapshot = output / "source" / path.relative_to(shared.ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=shared.ROOT, text=True).strip()

    shared.write_json(output / "metadata.json", {
        "run_id": output.name,
        "candidate_source": candidate_source or "generated locally from the saved protocol configuration",
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "git_status": git("status", "--short"),
        "argv": [sys.executable, "-m", "experiments.kdpp_kernel_comparison", *sys.argv[1:]],
        "device": "cpu",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "torch", "PyYAML", "matplotlib")},
        "thread_settings": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "runtime_seconds": perf_counter() - start,
        "sha256": {
            str(path.relative_to(output)): sha256(path.read_bytes()).hexdigest()
            for path in (
                manifest, output / "draws.csv", output / "summary.json", output / shared.CONFIG.name,
                output / "condition_metrics.csv", output / "paired_B.csv",
                *(output / "source" / source.relative_to(shared.ROOT) for source in sources),
            )
        },
    })
    print(f"Saved {summary['n_draws']:,} draws across {summary['n_conditions']} conditions in {output}", flush=True)


def audit(output):
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    for filename, expected in metadata["sha256"].items():
        if sha256((output / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {filename}")
    config = yaml.safe_load((output / shared.CONFIG.name).read_bytes())
    layouts = list(load_layouts(output / "candidates.csv", config))
    calculated = summarize(output, config, layouts)
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if calculated != saved:
        raise ValueError("Recomputed metrics differ from the saved summary")
    print(f"AUDIT PASS: {calculated['n_draws']:,} draws across {calculated['n_conditions']} conditions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="New directory for one full run")
    action.add_argument("--audit", type=Path, help="Verify a run and recalculate its metrics from disk")
    parser.add_argument("--candidate-source", help="Local file or HTTPS URL for the fixed candidate CSV")
    args = parser.parse_args()
    if args.audit is not None:
        if args.candidate_source:
            parser.error("--candidate-source is only valid with --output")
        audit(args.audit)
    else:
        run(args.output, args.candidate_source)


if __name__ == "__main__":
    main()
