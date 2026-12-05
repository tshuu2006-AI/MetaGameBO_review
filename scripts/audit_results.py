"""Check expected benchmark jobs and finite metrics before sharing experiment results."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from benchmarks import hpob
from experiments.common import slug
from models import METHODS


def check_record(record, dataset, method, seed, budget, expected_targets=1):
    if "error" in record:
        raise ValueError(record["error"])
    if record["method"] != method or record["seed"] != seed:
        raise ValueError("method/seed does not match filename")
    if dataset == "forrester":
        values = [record["avg"], record["cvar"]]
    else:
        if record["budget"] != budget or len(record["runs"]) != expected_targets:
            raise ValueError("budget mismatch or missing/extra target runs")
        if len({r["problem"] for r in record["runs"]}) != expected_targets:
            raise ValueError("duplicate target problems")
        values = []
        for run in record["runs"]:
            curve = np.asarray(run["regret"], dtype=float)
            if curve.ndim != 1 or len(curve) != budget:
                raise ValueError("invalid regret curve length")
            values.extend(curve)
    if not np.isfinite(values).all():
        raise ValueError("NaN/Inf in reported metrics")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT/"results"/"paper_run")
    ap.add_argument("--seeds", type=int, default=5, choices=range(1, 6))
    ap.add_argument("--include-forrester", action="store_true")
    ap.add_argument("--forrester-seeds", type=int, default=10)
    a = ap.parse_args()
    settings = [("hpobench", list(range(4)), 500), ("nasbench201", list(range(3)), 500),
                ("hpob_discrete", hpob.search_spaces(), 105)]
    if a.include_forrester:
        settings.append(("forrester", [None], None))
    report = dict(results=str(a.results.resolve()), datasets={}, missing=[], invalid=[])
    for dataset, groups, budget in settings:
        methods = METHODS
        n_seeds = a.seeds
        if dataset == "forrester":
            from experiments.analyze_forrester import METHODS as methods
            n_seeds = a.forrester_seeds
        valid, expected = 0, len(methods)*len(groups)*n_seeds
        for method in methods:
            for group in groups:
                targets = 1
                if dataset == "hpob_discrete":
                    with np.load(hpob.CACHE/f"{group}.npz") as data:
                        targets = sum(k.startswith("test_X_") for k in data.files)
                for seed in range(n_seeds):
                    name = (f"{slug(method)}__s{seed}.json" if dataset == "forrester" else
                            f"{slug(method)}__{slug(str(group))}__s{seed}__b{budget}.json")
                    path = a.results/"raw"/dataset/name
                    if not path.is_file():
                        report["missing"].append(str(path))
                        continue
                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                        if group is not None and record.get("group") != str(group):
                            raise ValueError("group does not match filename")
                        check_record(record, dataset, method, seed, budget, targets)
                        valid += 1
                    except (ValueError, TypeError, KeyError) as exc:
                        report["invalid"].append(dict(path=str(path), error=str(exc)))
        report["datasets"][dataset] = dict(expected_jobs=expected, valid_jobs=valid)
        print(f"{dataset}: {valid}/{expected} valid jobs")
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results/"audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["missing"] or report["invalid"]:
        print(f"INCOMPLETE: {len(report['missing'])} missing, {len(report['invalid'])} invalid; see audit.json")
        raise SystemExit(1)
    print("PASS: all expected jobs exist and all reported metrics are finite")


if __name__ == "__main__":
    main()
