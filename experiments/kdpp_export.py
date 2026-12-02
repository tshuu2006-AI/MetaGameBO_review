"""Export compact evidence from completed k-DPP runs to a new directory."""

import argparse
from pathlib import Path

from experiments.kdpp_author_forrester import digest, read_json, write_json
from experiments.kdpp_forrester_comparison import save_csv
from experiments.kdpp_report import read_rows, tables
from experiments.kdpp_smoke import COVERAGE, NEAR


def synthetic_rows(root):
    metrics = read_rows(root / "condition_metrics.csv")
    pairs = [{key: row[key] for key in ("b_position", "kernel", "hits", "draws")}
             for row in metrics if row["experiment"] == "A"]
    clusters = {}
    for row in metrics:
        if row["experiment"] != "B":
            continue
        key = tuple(row[name] for name in ("layout_seed", "radius", "kernel"))
        record = clusters.setdefault(key, dict(zip(("layout_seed", "radius", "kernel"), key)))
        if row["metric"] in record or row["metric"] not in (NEAR, COVERAGE):
            raise ValueError(f"Unexpected cluster metric at {key}")
        if record.setdefault("draws", row["draws"]) != row["draws"]:
            raise ValueError(f"Inconsistent draw count at {key}")
        record[row["metric"]] = row["observed"]
    fields = ("layout_seed", "radius", "kernel", "draws", NEAR, COVERAGE)
    return pairs, [{name: record[name] for name in fields} for record in clusters.values()]


def forrester_rows(root):
    for stage in ("tuning", "confirmation"):
        for row in read_rows(root / stage / "scores.csv"):
            yield {
                "stage": stage,
                "kernel": "diagonal" if float(row["lambda"]) == 0 else "rbf",
                **{name: row[name] for name in (
                    "seed", "lambda", "tail_tasks", "fixed_cvar", "fixed_bce", "native_cvar", "native_val_loss"
                )},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("synthetic", "forrester", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    synthetic = read_json(args.synthetic / "metadata.json")
    forrester = read_json(args.forrester / "config.json")
    selected = read_json(args.forrester / "selection.json")
    synthetic_hash = digest(args.synthetic / "condition_metrics.csv")
    forrester_hashes = {f"{stage}/scores.csv": digest(args.forrester / stage / "scores.csv")
                        for stage in ("tuning", "confirmation")}
    if (synthetic_hash != synthetic["sha256"]["condition_metrics.csv"]
            or forrester_hashes["tuning/scores.csv"] != selected["scores_sha256"]):
        raise ValueError("Input score CSV checksum mismatch")
    pairs, clusters = synthetic_rows(args.synthetic)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("pair_selection.csv", pairs), ("cluster_diversity.csv", clusters),
                       ("forrester_scores.csv", list(forrester_rows(args.forrester)))):
        save_csv(args.output / name, rows)
    tables(args.output)
    write_json(args.output / "provenance.json", {
        "synthetic": {
            "run_id": synthetic["run_id"],
            "base_commit": synthetic["git_head"],
            "python": synthetic["python"],
            "packages": synthetic["packages"],
            "original_sha256": synthetic["sha256"],
        },
        "forrester": {
            "run_id": args.forrester.name,
            "author_commit": forrester["author_commit"],
            "training": forrester["training"],
            "selected_lambda": selected["lambda"],
            "confirmation_seeds": forrester["confirmation_seeds"],
            "source_sha256": forrester["source_sha256"],
            "original_sha256": forrester_hashes,
        },
        "published_sha256": {path.name: digest(path) for path in sorted(args.output.glob("*.csv"))},
    })


if __name__ == "__main__":
    main()
