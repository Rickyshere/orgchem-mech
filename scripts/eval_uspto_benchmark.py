"""Benchmark L5 Macro Reaction Transformer on unseen USPTO reactions (`l5_val_uspto500.tsv`).

Reports BOTH 2D-canonical accuracy (`top1_2d_pct`, `top4_2d_pct`, `top5_2d_pct`)
AND exact isomeric accuracy (`top1_iso_pct`, `top4_iso_pct`, `top5_iso_pct`),
plus SMILES validity, heavy-atom subset conservation rate, and latency (`ms/rxn`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import orgchem_mech.chem.l5_macro_transformer as l5


def _canon_2d(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi.strip()
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _heavy_atom_conserved(rct_smi: str, prd_smi: str) -> bool:
    mr = Chem.MolFromSmiles(rct_smi)
    mp = Chem.MolFromSmiles(prd_smi)
    if mr is None or mp is None:
        return False
    cr = Counter(a.GetAtomicNum() for a in mr.GetAtoms() if a.GetAtomicNum() > 1)
    cp = Counter(a.GetAtomicNum() for a in mp.GetAtoms() if a.GetAtomicNum() > 1)
    return all(cp[z] <= cr[z] for z in cp)


def eval_ckpt(
    ckpt_path: Path,
    lines: list[str],
    *,
    beam_size: int,
    tta_views: int,
    length_penalty: float,
    include_merged_reagent_view: bool,
    max_new_tokens: int = 112,
) -> dict:
    os.environ["ORGCHEM_L5_MODEL"] = str(ckpt_path.resolve())
    bundle = l5.reload_l5_macro_predictor()
    if bundle is None:
        raise SystemExit(f"Failed to load L5 checkpoint: {ckpt_path}")

    # Warm up CUDA on first reaction
    s0, _ = lines[0].split("\t", 1)
    r0, rg0 = (s0.split(">", 1) + [""])[:2]
    l5.predict_macro_products_beam(
        r0,
        rg0,
        beam_size=beam_size,
        max_new_tokens=max_new_tokens,
        length_penalty=length_penalty,
        tta_views=tta_views,
        include_merged_reagent_view=include_merged_reagent_view,
        canonical_isomeric=True,
    )

    n = len(lines)
    t1_iso = t4_iso = t5_iso = 0
    t1_2d = t4_2d = t5_2d = 0
    valid1 = cons1 = 0
    t_start = time.perf_counter()
    for line in lines:
        src, tgt = line.split("\t", 1)
        rct, reag = (src.split(">", 1) + [""])[:2]
        tgt_2d = _canon_2d(tgt)
        preds = l5.predict_macro_products_beam(
            rct,
            reag,
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            tta_views=tta_views,
            include_merged_reagent_view=include_merged_reagent_view,
            canonical_isomeric=True,
        )
        smis_iso = [s for s, _ in preds]
        smis_2d: list[str] = []
        seen_2d: set[str] = set()
        for s in smis_iso:
            c2 = _canon_2d(s)
            if c2 not in seen_2d:
                seen_2d.add(c2)
                smis_2d.append(c2)

        if smis_iso:
            valid1 += 1
            if _heavy_atom_conserved(f"{rct}.{reag}" if reag else rct, smis_iso[0]):
                cons1 += 1
            if smis_iso[0] == tgt:
                t1_iso += 1
            if tgt in smis_iso[:4]:
                t4_iso += 1
            if tgt in smis_iso[:5]:
                t5_iso += 1
            if smis_2d[0] == tgt_2d:
                t1_2d += 1
            if tgt_2d in smis_2d[:4]:
                t4_2d += 1
            if tgt_2d in smis_2d[:5]:
                t5_2d += 1

    dt = time.perf_counter() - t_start
    return {
        "ckpt": str(ckpt_path.name),
        "n": n,
        "beam_size": beam_size,
        "tta_views": tta_views,
        "length_penalty": length_penalty,
        "include_merged_reagent_view": include_merged_reagent_view,
        "top1_iso": t1_iso,
        "top1_iso_pct": round(100.0 * t1_iso / max(1, n), 2),
        "top4_iso": t4_iso,
        "top4_iso_pct": round(100.0 * t4_iso / max(1, n), 2),
        "top5_iso": t5_iso,
        "top5_iso_pct": round(100.0 * t5_iso / max(1, n), 2),
        "top1_2d": t1_2d,
        "top1_2d_pct": round(100.0 * t1_2d / max(1, n), 2),
        "top4_2d": t4_2d,
        "top4_2d_pct": round(100.0 * t4_2d / max(1, n), 2),
        "top5_2d": t5_2d,
        "top5_2d_pct": round(100.0 * t5_2d / max(1, n), 2),
        "valid1_pct": round(100.0 * valid1 / max(1, n), 2),
        "atom_cons1_pct": round(100.0 * cons1 / max(1, n), 2),
        "elapsed_s": round(dt, 2),
        "ms_per_rxn": round(1000.0 * dt / max(1, n), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-tsv", default="data/splits/l5_val_uspto500.tsv")
    ap.add_argument("--ckpt", default="models/l5_macro_transformer_149m.pt")
    ap.add_argument("--baseline-ckpt", default="")
    ap.add_argument("--beam-size", type=int, default=8)
    ap.add_argument("--tta-views", type=int, default=8)
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--no-merged-view", action="store_true")
    ap.add_argument("--max-items", type=int, default=500)
    ap.add_argument("--out", default="data/rsi_logs/eval_uspto_val500_r11.json")
    args = ap.parse_args()

    lines = [
        l.strip()
        for l in (ROOT / args.val_tsv).read_text(encoding="utf-8").splitlines()
        if "\t" in l
    ][: args.max_items]

    report: dict = {"val_tsv": args.val_tsv, "n": len(lines), "runs": {}}
    if args.baseline_ckpt:
        b_res = eval_ckpt(
            ROOT / args.baseline_ckpt,
            lines,
            beam_size=5,
            tta_views=1,
            length_penalty=0.0,
            include_merged_reagent_view=False,
        )
        report["runs"]["baseline"] = b_res
        print("[baseline]", json.dumps(b_res), flush=True)

    u_res = eval_ckpt(
        ROOT / args.ckpt,
        lines,
        beam_size=args.beam_size,
        tta_views=args.tta_views,
        length_penalty=args.length_penalty,
        include_merged_reagent_view=not args.no_merged_view,
    )
    report["runs"]["upgraded"] = u_res
    print("[upgraded]", json.dumps(u_res), flush=True)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
