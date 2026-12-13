"""Build strictly Tier-1 zero-leakage Stage B Hard-Domain Curriculum TSV for L5 post-training.

Input: ONLY `data/splits/l5_finetune_multidomain.tsv` (which is already verified
zero-leakage against Tier-2 & Tier-3 `sealed_vault_v2`).
Output:
  - `data/splits/l5_curriculum_tier1.tsv` (~400k rows: ~60% hard organometallic /
    ring-forming / pericyclic / complex-scaffold reactions + ~40% general anchor mix)
  - `out/tmp/colab_l5_stageB_data.zip` (~10-15 MB compressed, Tier-3 = 0)
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC_TSV = ROOT / "data" / "splits" / "l5_finetune_multidomain.tsv"
OUT_TSV = ROOT / "data" / "splits" / "l5_curriculum_tier1.tsv"
OUT_ZIP = ROOT / "out" / "tmp" / "colab_l5_stageB_data.zip"
OUT_META = ROOT / "data" / "rsi_logs" / "l5_stageB_curriculum_meta.json"

METAL_RE = re.compile(
    r"(\[Pd|Pd\(|\[Ru|\[Rh|\[Ir|\[Ni|\[Cu|\[Cr|\[Au|\[Pt|\[Fe|\[Co|\[Mn|\[Ti|\[Zr|\[Zn|\[Sn|\[Mg|B\(O|B1O|\[B-\])"
)
PERICYCLIC_CUE_RE = re.compile(
    r"(C=CC=C|C#C|\[N-\]=\[N\+\]=\[N-\]|\[N\+\]\(\[O-\]\)|C#\[N\+\]\[O-\]|\[C-\]\[N\+\]#N)"
)
RING_DIGIT_RE = re.compile(r"(?<!\[)[1-9](?!\])|%\d\d")


def _ring_count_proxy(smi: str) -> int:
    # Each ring closure appears twice in SMILES
    return len(RING_DIGIT_RE.findall(smi)) // 2


def _classify_row(src: str, tgt: str) -> str:
    rct = src.split(">", 1)[0]
    if METAL_RE.search(src):
        return "organometallic_coupling"
    rct_frags = [f for f in rct.split(".") if f]
    max_rct_rings = max((_ring_count_proxy(f) for f in rct_frags), default=0)
    tgt_rings = _ring_count_proxy(tgt)
    if tgt_rings > max_rct_rings and tgt_rings >= 2:
        return "ring_forming_cyclization"
    if PERICYCLIC_CUE_RE.search(rct) and tgt_rings >= 1:
        return "pericyclic_unsaturated"
    if len(tgt) >= 55 and tgt_rings >= 3 and ("@" in tgt):
        return "complex_polycyclic_stereo"
    return "general_anchor"


def main() -> None:
    rng = random.Random(20261210)
    buckets: dict[str, list[str]] = {
        "organometallic_coupling": [],
        "ring_forming_cyclization": [],
        "pericyclic_unsaturated": [],
        "complex_polycyclic_stereo": [],
        "general_anchor": [],
    }
    total_scanned = 0
    with SRC_TSV.open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            total_scanned += 1
            src, tgt = line.rstrip("\r\n").split("\t", 1)
            cat = _classify_row(src, tgt)
            if cat == "general_anchor":
                # Reservoir-like downsampling (~15% kept in memory)
                if rng.random() < 0.15:
                    buckets[cat].append(line)
            else:
                buckets[cat].append(line)

    raw_counts = {k: len(v) for k, v in buckets.items()}

    # Target ~420,000 rows: ~60% hard domain + ~40% general anchor
    quotas = {
        "organometallic_coupling": 95_000,
        "ring_forming_cyclization": 90_000,
        "pericyclic_unsaturated": 45_000,
        "complex_polycyclic_stereo": 30_000,
        "general_anchor": 160_000,
    }
    selected: list[str] = []
    final_counts: dict[str, int] = {}
    for cat, q in quotas.items():
        pool = buckets[cat]
        if not pool:
            final_counts[cat] = 0
            continue
        if len(pool) >= q:
            chosen = rng.sample(pool, q)
        else:
            # Upweight with replacement up to 3x max to avoid extreme memorization
            cap = min(q, len(pool) * 3)
            chosen = pool * (cap // len(pool)) + rng.sample(pool, cap % len(pool))
        selected.extend(chosen)
        final_counts[cat] = len(chosen)

    rng.shuffle(selected)
    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TSV.open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(selected)

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        rel = OUT_TSV.relative_to(ROOT).as_posix()
        assert "sealed_vault" not in rel.lower()
        zf.write(OUT_TSV, rel)

    meta = {
        "source": str(SRC_TSV.relative_to(ROOT).as_posix()),
        "total_scanned": total_scanned,
        "raw_bucket_counts_in_mem": raw_counts,
        "final_counts": final_counts,
        "total_selected": len(selected),
        "out_tsv_mb": round(OUT_TSV.stat().st_size / 1024**2, 2),
        "out_zip_mb": round(OUT_ZIP.stat().st_size / 1024**2, 2),
        "tier3_touched": False,
    }
    OUT_META.parent.mkdir(parents=True, exist_ok=True)
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
