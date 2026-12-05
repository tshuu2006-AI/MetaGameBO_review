"""Validate the local benchmark inputs and optionally run real-data BO smoke jobs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from benchmarks import hpob, hpobench, nasbench201


def finite(a, name):
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite values in {name}")


def validate_table(module, dimension):
    X, Y = module.load()
    Ys = module.load_seeds()
    assert X.ndim == 2 and X.shape[1] == dimension
    assert Y.shape == (len(module.TASKS), len(X))
    assert Ys.shape[0] == len(module.TASKS) and Ys.shape[2] == len(X)
    finite(X, f"{module.__name__}.X"); finite(Y, f"{module.__name__}.Y")
    np.testing.assert_allclose(np.nanmean(Ys, axis=1), Y)
    assert ((X >= 0) & (X <= 1)).all()
    raw = np.load(module.DATA/"objectives_evaluations.npy", mmap_mode="r")
    raw_final = np.asarray(raw[:, :, :, -1, 0], dtype=float).transpose(0, 2, 1)
    np.testing.assert_allclose(raw_final, Ys, equal_nan=True)
    problems = module.problems(0)
    for problem in problems:
        assert problem.bounds.shape == (dimension, 2)
        np.testing.assert_allclose(problem.objective(problem.pool[:3]), Y[module.TASKS.index(problem.name.split('/')[-1]), :3])
        finite(problem.regret(problem.objective(problem.pool[:3])), problem.name)
    return dict(configurations=len(X), dimensions=dimension, targets=len(problems),
                raw_shape=list(raw.shape), seed_shape=list(Ys.shape), raw_matches_cache=True)


def validate_hpob():
    result = {}
    for space in hpob.search_spaces():
        with np.load(hpob.CACHE/f"{space}.npz") as data:
            train_keys = [k for k in data.files if k.startswith("train_X_")]
            test_keys = [k for k in data.files if k.startswith("test_X_")]
            assert train_keys and test_keys
            dim = data[test_keys[0]].shape[1]
            for prefix, keys in (("train", train_keys), ("test", test_keys)):
                for key in keys:
                    suffix = key[len(prefix)+3:]
                    X, y = data[key], data[f"{prefix}_y_{suffix}"].reshape(-1)
                    assert X.ndim == 2 and X.shape == (len(y), dim) and len(y) > 1
                    finite(X, f"{space}/{key}"); finite(y, f"{space}/{prefix}_y_{suffix}")
                    assert ((X >= 0) & (X <= 1)).all()
                    if prefix == "test":
                        for seed in hpob.SEEDS:
                            init = data[f"init_{suffix}_{seed}"]
                            assert init.shape == (5,) and np.issubdtype(init.dtype, np.integer)
                            assert ((init >= 0) & (init < len(X))).all()
                        # Exercise the actual XGBoost wrapper on every target surrogate.
                        sur = hpob.Surrogate(space, suffix)
                        pred = sur(X[:3])
                        assert pred.shape == (3,)
                        finite(pred, f"surrogate {space}/{suffix}")
                        finite(sur.regret(pred), f"surrogate regret {space}/{suffix}")
            result[space] = dict(dimensions=dim, source_tasks=len(train_keys), targets=len(test_keys))
    assert len(result) == 16
    return result


def smoke_group(key, seed):
    if key == "hpobench":
        return hpobench.problems(seed)[:1]
    if key == "nasbench201":
        return nasbench201.problems(seed)[:1]
    return hpob.problems("5860", hpob.SEEDS[seed], discrete=key == "hpob_discrete")[:1]


def run_smoke(out):
    import torch
    from experiments.common import _run_job, plot_benchmark
    torch.set_num_threads(1)
    kwargs = {"MALIBO": dict(iters=5), "PFN": dict(meta_epochs=2, device="cpu")}
    results = []
    raw = out/"smoke"
    raw.mkdir(parents=True, exist_ok=True)
    for dataset in ("hpobench", "nasbench201", "hpob_discrete", "hpob"):
        group_results = []
        for method in ("MALIBO", "PFN"):
            path = raw/f"{dataset}_{method}.json"
            # Separate smoke output; never read previous full-run caches.
            status = _run_job((str(path), method, smoke_group, dataset, 0, 8, 5, kwargs))
            print(status, flush=True)
            result = json.loads(path.read_text(encoding="utf-8"))
            if "error" in result:
                raise RuntimeError(result["traceback"])
            curves = np.array([r["regret"] for r in result["runs"]])
            assert curves.shape == (1, 8)
            finite(curves, f"{dataset}/{method} regret")
            group_results.append(result)
            results.append(dict(dataset=dataset, method=method, evaluations=8,
                                final_regret=float(curves[0, -1])))
        plot_benchmark(group_results, ["MALIBO", "PFN"], 8, f"{dataset}: data smoke test",
                       out/f"{dataset}_smoke.png")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="also train MALIBO/PFN briefly on one real target per setting")
    ap.add_argument("--output", type=Path, default=ROOT/"results"/"data-validation")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    report = dict(data_path=str((ROOT/"benchmarks"/"data").resolve()),
                  hpobench=validate_table(hpobench, 9), nasbench201=validate_table(nasbench201, 6),
                  hpob=validate_hpob())
    report["hpob_target_count"] = sum(s["targets"] for s in report["hpob"].values())
    print(json.dumps(report, indent=2), flush=True)
    if a.smoke:
        report["smoke"] = run_smoke(a.output)
    (a.output/"validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("PASS:", a.output/"validation.json", flush=True)


if __name__ == "__main__":
    main()
