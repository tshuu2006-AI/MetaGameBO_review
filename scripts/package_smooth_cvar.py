"""Build the lightweight source ZIP consumed by the Smooth-CVaR Kaggle notebook."""
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "metagamebo_smooth_cvar_code.zip"


def main() -> None:
    files = []
    for folder in ("benchmarks", "experiments", "models", "visualizer"):
        files.extend((ROOT / folder).rglob("*.py"))
    files.extend([
        ROOT / "kaggle_forrester_smooth_cvar.ipynb",
        ROOT / "docs" / "SMOOTH_CVAR_THEORY.md",
        ROOT / "docs" / "SMOOTH_CVAR_KAGGLE.md",
        ROOT / "docs" / "SMOOTH_CVAR_BASELINE_AUDIT.md",
    ])
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
