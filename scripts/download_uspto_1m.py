"""Fast 16-connection parallel downloader for 1.5M+ USPTO reaction datasets
(`pingzhili/uspto-full` ~1M reactions + `weidawang/USPTO_Condition` ~550K conditioned reactions).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external" / "uspto_1m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    (
        "uspto_full_train_0.parquet",
        "https://huggingface.co/datasets/pingzhili/uspto-full/resolve/main/data/train-00000-of-00002-3c2af9cceb0559df.parquet",
    ),
    (
        "uspto_full_train_1.parquet",
        "https://huggingface.co/datasets/pingzhili/uspto-full/resolve/main/data/train-00001-of-00002-09b2f46010ab5053.parquet",
    ),
    (
        "uspto_condition_train.csv",
        "https://huggingface.co/datasets/weidawang/USPTO_Condition/resolve/main/train.csv",
    ),
]


def _resolve_url_and_size(url: str) -> tuple[str, int]:
    r = subprocess.run(
        ["curl.exe", "-sIL", "-o", "NUL", "-w", "%{url_effective}", url],
        capture_output=True,
        text=True,
        timeout=30,
    )
    final_url = r.stdout.strip() or url
    r2 = subprocess.run(["curl.exe", "-sIL", url], capture_output=True, text=True, timeout=30)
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
    if out_path.exists() and out_path.stat().st_size > 10_000_000:
        print(f"Already exists: {fname} ({out_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        return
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
        for _ in range(4):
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
    print(
        f"  DONE {fname}: {out_path.stat().st_size / (1024*1024):.2f} MB in {elapsed:.1f}s "
        f"({total_size / max(0.1, elapsed) / 1024:.0f} KB/s)",
        flush=True,
    )


def main() -> None:
    for fname, url in TARGETS:
        download_parallel(fname, url, n_chunks=16)


if __name__ == "__main__":
    main()
