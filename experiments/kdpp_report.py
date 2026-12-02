"""Build the three k-DPP tables from compact evidence without sampling or training."""

import argparse
import csv
from itertools import product
from pathlib import Path

import yaml

from experiments import kdpp_smoke as synthetic
from experiments.kdpp_forrester_comparison import (
    ALL_CANDIDATES,
    CONFIRMATION_SEEDS,
    TAIL,
    TUNING_SEEDS,
    best_rbf,
    tuning_means,
)
from experiments.kdpp_statistics import summarize

EVIDENCE = synthetic.ROOT / "results" / "kdpp"
FORRESTER_METRICS = {
    "fixed_cvar": "CVaR₀.₈ với trọng số EI chung",
    "native_cvar": "CVaR₀.₈ do trainer báo cáo",
    "native_val_loss": "Val Loss do trainer báo cáo",
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def index_rows(rows, parse_key, expected):
    indexed = {parse_key(row): row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != set(expected):
        raise ValueError("Evidence has duplicated, missing or unexpected conditions")
    return indexed


def pair_table(rows, protocol):
    config = protocol["A"]
    kernels = protocol["kernels"]
    pairs = index_rows(rows, lambda row: (float(row["b_position"]), row["kernel"]),
                       product(config["B_positions"], kernels))
    lines = ["### 1. Xác suất chọn cặp A–B", "",
             "| Khoảng cách A–B | Kernel | Lý thuyết | Quan sát (KTC Wilson 95%) |",
             "|---:|---|---:|---:|"]
    for _, settings, layout in synthetic.protocol_layouts(protocol):
        if layout.name != "A":
            continue
        position = settings["b_position"]
        for kernel in kernels:
            row = pairs[position, kernel]
            hits, draws = int(row["hits"]), int(row["draws"])
            if draws != config["draws_per_condition"] or not 0 <= hits <= draws:
                raise ValueError(f"Invalid A–B count for {position}/{kernel}")
            subsets, probabilities = synthetic.exact_distribution(
                layout, kernel, protocol["weight"], protocol["rbf_lengthscale"]
            )
            probability = probabilities[(subsets == [0, 1]).all(axis=1)].item()
            low, high = synthetic.wilson_interval(hits, draws)
            distance = abs(position - config["fixed_points"]["A"])
            lines.append(f"| {distance:.2f} | {kernel} | {probability:.3%} | "
                         f"{hits / draws:.2%} [{low:.2%}, {high:.2%}] |")
    return "\n".join(lines)


def cluster_table(rows, protocol):
    config = protocol["B"]
    radii, seeds, kernels = config["radii"], config["layout_seeds"], protocol["kernels"]
    conditions = index_rows(
        rows, lambda row: (float(row["radius"]), int(row["layout_seed"]), row["kernel"]),
        product(radii, seeds, kernels)
    )
    lines = ["### 2. Độ đa dạng trên dữ liệu có cụm", "",
             "| Bán kính | Chỉ số | Đường chéo | RBF | Δ RBF − đường chéo (KTC 95%) |",
             "|---:|---|---:|---:|---:|"]
    for radius in radii:
        pairs = {}
        for seed in seeds:
            pairs[seed] = {}
            for kernel in kernels:
                row = conditions[radius, seed, kernel]
                near, coverage = float(row[synthetic.NEAR]), float(row[synthetic.COVERAGE])
                if (int(row["draws"]) != config["draws_per_condition"]
                        or not 0 <= near <= 1 or not 1 <= coverage <= config["k"]):
                    raise ValueError(f"Invalid cluster metrics for {radius}/{seed}/{kernel}")
                pairs[seed][kernel] = {synthetic.NEAR: near, synthetic.COVERAGE: coverage}
        metrics, _ = summarize(pairs, config["metrics"])
        for name, data in metrics.items():
            a, b, delta, low, high = (data[key] for key in (
                "diagonal_mean", "rbf_mean", "delta_mean", "ci95_low", "ci95_high"
            ))
            if name == synthetic.NEAR:
                lines.append(f"| {radius:.2f} | Tỷ lệ cặp gần | {a:.2%} | {b:.2%} | "
                             f"{100 * delta:+.2f} điểm % [{100 * low:+.2f}, {100 * high:+.2f}] |")
            else:
                lines.append(f"| {radius:.2f} | Số cụm được chọn | {a:.3f} | {b:.3f} | "
                             f"{delta:+.3f} [{low:+.3f}, {high:+.3f}] |")
    return "\n".join(lines)


def forrester_table(rows):
    from math import isfinite

    def get_stage(name, seeds, strengths):
        return index_rows(
            [row for row in rows if row["stage"] == name],
            lambda row: (int(row["seed"]), float(row["lambda"])),
            product(seeds, strengths)
        )

    if any(row["stage"] not in ("tuning", "confirmation") for row in rows):
        raise ValueError("Unexpected Forrester stage")
    for row in rows:
        kernel = "diagonal" if float(row["lambda"]) == 0 else "rbf"
        if (row["kernel"] != kernel or int(row["tail_tasks"]) != TAIL
                or not all(isfinite(float(row[key])) for key in (*FORRESTER_METRICS, "fixed_bce"))):
            raise ValueError(f"Invalid Forrester metrics for {row['stage']}/{row['seed']}/{kernel}")

    tuning = get_stage("tuning", TUNING_SEEDS, ALL_CANDIDATES)
    score_fields = ("lambda", *FORRESTER_METRICS, "fixed_bce")
    means = tuning_means([{key: float(row[key]) for key in score_fields} for row in tuning.values()])
    strength = best_rbf(means)["lambda"]
    confirmed = get_stage("confirmation", CONFIRMATION_SEEDS, (0.0, strength))
    pairs = {seed: {kernel: {metric: float(confirmed[seed, value][metric]) for metric in FORRESTER_METRICS}
                    for kernel, value in (("diagonal", 0.0), ("rbf", strength))}
             for seed in CONFIRMATION_SEEDS}
    metrics, _ = summarize(pairs, FORRESTER_METRICS)
    lines = ["### 3. Ảnh hưởng của kernel RBF lên MetaGameBO", "",
             f"λ = {strength:g} được chọn trên seed 0–9 theo CVaR với trọng số EI chung.",
             "CVaR trung bình khi chọn λ: " + ", ".join(
                 f"λ={row['lambda']:g} → {row['fixed_cvar']:.5f}" for row in means
             ) + ".",
             "Bảng dưới dùng 10 cặp seed kiểm chứng 50–59.", "",
             "| Chỉ số ↓ | Đường chéo | RBF | Δ RBF − đường chéo (KTC 95%) | Seed RBF thấp hơn |",
             "|---|---:|---:|---:|---:|"]
    for metric, label in FORRESTER_METRICS.items():
        data = metrics[metric]
        lines.append(f"| {label} | {data['diagonal_mean']:.5f} | {data['rbf_mean']:.5f} | "
                     f"{data['delta_mean']:+.5f} [{data['ci95_low']:+.5f}, {data['ci95_high']:+.5f}] | "
                     f"{data['rbf_wins']}/{len(pairs)} |")
    return "\n".join(lines)


def tables(evidence):
    protocol = yaml.safe_load(synthetic.CONFIG.read_text(encoding="utf-8"))
    return (
        pair_table(read_rows(evidence / "pair_selection.csv"), protocol),
        cluster_table(read_rows(evidence / "cluster_diversity.csv"), protocol),
        forrester_table(read_rows(evidence / "forrester_scores.csv")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    try:
        print("\n\n".join(tables(args.evidence)))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Cannot build k-DPP tables: {exc}\n")


if __name__ == "__main__":
    main()
