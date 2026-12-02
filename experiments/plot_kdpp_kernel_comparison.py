"""Export the two poster figures from saved kernel comparison metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import yaml

from experiments.kdpp_smoke import CONFIG, COVERAGE, NEAR, PAIR_AB


COLORS = {"diagonal": "#245682", "rbf": "#bd4819"}


def export(figure, output, name):
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{name}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_a(output, summary, config):
    """Plot empirical Wilson intervals against the five exact references."""
    figure, axis = plt.subplots(figsize=(6.7, 3.9), layout="constrained")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.22)
    fixed_a = config["A"]["fixed_points"]["A"]
    for kernel, name, marker in (("diagonal", "Đường chéo", "o"), ("rbf", "RBF", "s")):
        rows = sorted(
            (row for row in summary["conditions"] if row["experiment"] == "A" and row["kernel"] == kernel),
            key=lambda row: abs(row["b_position"] - fixed_a),
        )
        x = [abs(row["b_position"] - fixed_a) for row in rows]
        values = [row["metrics"][PAIR_AB] for row in rows]
        observed = 100 * np.array([value["observed"] for value in values])
        exact = 100 * np.array([value["exact"] for value in values])
        low, high = 100 * np.array([value["wilson_95"] for value in values]).T
        color = COLORS[kernel]
        axis.plot(x, exact, linestyle="--", color=color, alpha=0.75)
        axis.errorbar(
            x, observed, yerr=[observed - low, high - observed],
            fmt=marker, color=color, markerfacecolor="none",
            markersize=7.5 if kernel == "diagonal" else 4.5,
            capsize=4 if kernel == "diagonal" else 2.5, label=name,
        )
    axis.set_xticks(x, [f"{distance:.2f}".replace(".", ",") for distance in x])
    axis.set(xlabel="Khoảng cách A–B", ylabel="Xác suất chọn cặp A–B (%)", ylim=(-1.5, 39))
    axis.set_title("A  Xác suất đồng chọn khi A và B tiến gần nhau", loc="left", fontweight="bold")
    handles, labels = axis.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#526171", linestyle="--"))
    labels.append("Lý thuyết")
    axis.legend(handles, labels, loc="lower right", frameon=False)
    export(figure, output, "figure_A_pair_selection")


def plot_b(output, summary, config):
    """Plot per-seed paired effects and their paired t confidence intervals."""
    figure, axes = plt.subplots(1, 2, figsize=(9.3, 3.9), layout="constrained")
    figure.suptitle("B  Chênh lệch giữa kernel RBF và kernel đường chéo", x=0.02, ha="left", fontweight="bold")
    radii = config["B"]["radii"]
    for axis, name, label, unit, scale in (
        (axes[0], NEAR, "Tỷ lệ cặp gần trùng", "điểm phần trăm", 100),
        (axes[1], COVERAGE, "Độ phủ cụm", "số cụm", 1),
    ):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
        axis.axhline(0, linestyle="--", linewidth=1, color="#687681")
        rows = {entry["radius"]: entry for entry in summary["paired_B"] if entry["metric"] == name}
        for index, radius in enumerate(radii):
            row = rows[radius]
            effects = scale * np.array(list(row["difference_by_seed"].values()))
            axis.scatter(
                index + np.linspace(-0.12, 0.12, len(effects)), effects,
                color="#758ca2", alpha=0.65, s=16, label="Từng seed" if index == 0 else None,
            )
        mean = scale * np.array([rows[radius]["rbf_minus_diagonal"] for radius in radii])
        low, high = scale * np.array([rows[radius]["paired_t_95"] for radius in radii]).T
        axis.errorbar(
            range(len(radii)), mean, yerr=[mean - low, high - mean], fmt="D",
            color=COLORS["rbf"], capsize=4, label="Trung bình và KTC 95%",
        )
        axis.set_xticks(range(len(radii)), [f"{radius:.2f}".replace(".", ",") for radius in radii])
        axis.set(xlabel="Bán kính cụm", ylabel=f"RBF trừ đường chéo ({unit})", xlim=(-0.35, len(radii) - 0.65))
        axis.set_title(label, loc="left", fontsize=11)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}".replace(".", ",")))
    export(figure, output, "figure_B_cluster_diversity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing kernel comparison summary and configuration")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((args.run / CONFIG.name).read_bytes())
    plot_a(args.run, summary, config)
    plot_b(args.run, summary, config)


if __name__ == "__main__":
    main()
