"""Download the published inputs for the final k-DPP experiments."""

from urllib.request import urlopen


HF_DATASET = "Huu-ai/metagamebo-benchmarks"
HF_REVISION = "60e9d7b987b864716990b8438e1782303d4cd1ac"
HF_DATA_ROOT = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}/kdpp"
KERNEL_CANDIDATES_URL = f"{HF_DATA_ROOT}/kernel/candidates.csv"
FORRESTER_DATA_URL = f"{HF_DATA_ROOT}/forrester"


def download_input(url: str) -> bytes:
    """Read one input file over HTTPS and report its URL on failure."""
    print(f"Downloading {url}", flush=True)
    try:
        with urlopen(url, timeout=30) as response:
            return response.read()
    except OSError as exc:
        raise RuntimeError(f"Could not download experiment input {url}: {exc}") from exc
