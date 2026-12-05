"""Package source/config/docs only, never datasets, weights, environments or results."""
from pathlib import Path
import argparse
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=root / "metagamebo_v2_forrester.zip")
    args = ap.parse_args()
    files = []
    for folder in ("models", "benchmarks", "experiments", "visualizer", "tests"):
        for path in (root / folder).rglob("*.py"):
            relative = path.relative_to(root)
            if not any(part in ("author", "PFNs4BO", "data", "__pycache__") for part in relative.parts):
                files.append(path)
    files += [root / name for name in ("kaggle_run.py", "README.md", "KL_DRO_RUNS.md",
              "configs/forrester_kl_dro_v2.json", "docs/KL_DRO_V2_THEORETICAL_ANALYSIS.md", "docs/KL_DRO_V2_AUDIT.md",
              "docs/KL_DRO_V2_VALIDATION.md")]
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, path.relative_to(root).as_posix())
    print(args.output, args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
