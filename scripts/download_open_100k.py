"""Fast 16-connection parallel range downloader for open-source 100K+ mechanism datasets
from HuggingFace (`SchwallerGroup/mech_uspto_31k` and `SchwallerGroup/pmechdb_elem`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external" / "open_100k"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("mech_uspto_31k_train.parquet", "https://huggingface.co/datasets/SchwallerGroup/mech_uspto_31k/resolve/main/data/train-00000-of-00001.parquet"),
    ("mech_uspto_31k_val.parquet", "https://huggingface.co/datasets/SchwallerGroup/mech_uspto_31k/resolve/main/data/val-00000-of-00001.parquet"),
    ("pmechdb_elem_train.parquet", "https://huggingface.co/datasets/SchwallerGroup/pmechdb_elem/resolve/main/data/train-00000-of-00001.parquet"),
    ("pmechdb_elem_val.parquet", "https://huggingface.co/datasets/SchwallerGroup/pmechdb_elem/resolve/main/data/val-00000-of-00001.parquet"),
]


def _resolve_url_and_size(url: str) -> tuple[str, int]:
    r = subprocess.run(
        ["curl.exe", "-sIL", "-o", "NUL", "-w", "%{url_effective}\n%{size_download}", url],
        capture_output=True,
        text=True,
        timeout=30,
    )
    # Also parse Content-Length from headers
    r2 = subprocess.run(["curl.exe", "-sIL", url], capture_output=True, text=True, timeout=30)
    final_url = r.stdout.splitlines()[0].strip() if r.stdout.splitlines() else url
    cl = 0
    for line in r2.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                cl = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return final_url, cl


def download_parallel(fname: str, url: str, n_chunks: int = 16) -> None:
    out_path = OUT_DIR / fname
    t0 = time.perf_counter()
    final_url, total_size = _resolve_url_and_size(url)
    if total_size <= 0:
        raise RuntimeError(f"Could not determine size for {fname}")
    print(f"Downloading {fname} ({total_size / (1024*1024):.2f} MB) in {n_chunks} parallel chunks...", flush=True)

    chunk_size = (total_size + n_chunks - 1) // n_chunks
    part_dir = OUT_DIR / f".parts_{fname}"
    part_dir.mkdir(exist_ok=True)

    def _fetch_part(idx: int) -> Path:
        start = idx * chunk_size
        end = min(total_size - 1, start + chunk_size - 1)
        pf = part_dir / f"part_{idx:02d}"
        if start > end:
            pf.write_bytes(b"")
            return pf
        for attempt in range(4):
            res = subprocess.run(
                ["curl.exe", "-sfL", "--retry", "2", "-r", f"{start}-{end}", "-o", str(pf), final_url],
                capture_output=True,
                timeout=300,
            )
            if res.returncode == 0 and pf.exists() and pf.stat().st_size == (end - start + 1):
                return pf
        raise RuntimeError(f"Failed chunk {idx} of {fname}")

    with ThreadPoolExecutor(max_workers=n_chunks) as ex:
        parts = list(ex.map(_fetch_part, range(n_chunks)))

    with out_path.open("wb") as out_f:
        for pf in parts:
            out_f.write(pf.read_bytes())
            pf.unlink(missing_ok=True)
    part_dir.rmdir()
    elapsed = time.perf_counter() - t0
    print(f"  DONE {fname}: {out_path.stat().st_size / (1024*1024):.2f} MB in {elapsed:.1f}s ({total_size / max(0.1, elapsed) / 1024:.0f} KB/s)", flush=True)


def main() -> None:
    for fname, url in TARGETS:
        download_parallel(fname, url, n_chunks=16)


if __name__ == "__main__":
    main()
