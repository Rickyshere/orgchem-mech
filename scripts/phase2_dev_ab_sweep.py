"""Phase 2.3 Controlled Dev A/B Sweep on RSI-Holdout (n=100) and USPTO-Val-500 (n=500).

Zero-Leakage Guarantee:
  Reads ONLY `data/splits/rsi_train_pool.jsonl[400:500]` (RSI-Holdout) and
  `data/splits/l5_val_uspto500.tsv` (USPTO-Val-500). NEVER reads any sealed blind suite.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_uspto_benchmark as uspto_eval
import orgchem_mech.chem.l5_macro_transformer as l5
from orgchem_mech.chem.elementary_beam_search import (
    _extract_initial_reagent_frags,
    _heavy_atom_subset_ok,
    _is_closed_shell_neutral,
    _is_closed_shell_octet_ok,
)
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings
from train_l4c_pathway_reranker import _canon, _target_set


def eval_rsi_holdout_l5(
    ckpt_path: Path,
    rows: list[dict],
    *,
    beam_size: int = 8,
    tta_views: int = 1,
    length_penalty: float = 0.6,
) -> dict:
    os.environ["ORGCHEM_L5_MODEL"] = str(ckpt_path.resolve())
    bundle = l5.reload_l5_macro_predictor()
    if bundle is None:
        raise SystemExit(f"Failed to load L5 checkpoint: {ckpt_path}")

    n = len(rows)
    t1 = t4 = top5 = 0
    hits_blocked_by_heavy_subset = 0
    hits_blocked_by_octet = 0
    hits_charged_valid_octet = 0
    valid1 = 0
    t0 = time.perf_counter()

    with suppress_rdkit_warnings():
        for r in rows:
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            init_sub_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
            l5_rct = ".".join(sorted(init_sub_frags))
            init_frags = list(init_sub_frags)
            for rf in _extract_initial_reagent_frags(reags):
                if rf not in init_frags:
                    init_frags.append(rf)

            preds = l5.predict_macro_products_beam(
                l5_rct,
                reags,
                beam_size=beam_size,
                max_new_tokens=112,
                length_penalty=length_penalty,
                tta_views=tta_views,
                include_merged_reagent_view=True,
                return_rich=True,
            )
            smis = [_canon(str(d["smiles"])) for d in preds]
            if smis:
                valid1 += 1
                if smis[0] in tgts:
                    t1 += 1
                if any(s in tgts for s in smis[:4]):
                    t4 += 1
                if any(s in tgts for s in smis[:5]):
                    top5 += 1

                for d in preds[:4]:
                    ps = str(d["smiles"])
                    if _canon(ps) in tgts:
                        if not _heavy_atom_subset_ok(init_frags, ps):
                            hits_blocked_by_heavy_subset += 1
                        if not _is_closed_shell_octet_ok(ps):
                            hits_blocked_by_octet += 1
                        if _is_closed_shell_octet_ok(ps) and not _is_closed_shell_neutral(ps):
                            hits_charged_valid_octet += 1
                        break

    dt = time.perf_counter() - t0
    return {
        "ckpt": ckpt_path.name,
        "n": n,
        "beam_size": beam_size,
        "tta_views": tta_views,
        "length_penalty": length_penalty,
        "top1": t1,
        "top1_pct": round(100.0 * t1 / max(1, n), 2),
        "top4": t4,
        "top4_pct": round(100.0 * t4 / max(1, n), 2),
        "top5": top5,
        "top5_pct": round(100.0 * top5 / max(1, n), 2),
        "valid1_pct": round(100.0 * valid1 / max(1, n), 2),
        "hits_blocked_by_heavy_subset": hits_blocked_by_heavy_subset,
        "hits_blocked_by_octet": hits_blocked_by_octet,
        "hits_charged_valid_octet": hits_charged_valid_octet,
        "elapsed_s": round(dt, 2),
        "ms_per_rxn": round(1000.0 * dt / max(1, n), 2),
    }


def main() -> None:
    out_path = ROOT / "out" / "tmp" / "phase2_l5_rtta_ab.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rsi_rows = [
        json.loads(l)
        for l in (ROOT / "data" / "splits" / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ][400:500]
    uspto_lines = [
        l.strip()
        for l in (ROOT / "data" / "splits" / "l5_val_uspto500.tsv").read_text(encoding="utf-8").splitlines()
        if "\t" in l
    ][:500]

    orig_ckpt = ROOT / "models" / "l5_macro_transformer_149m.pt"
    rtta_ckpt = ROOT / "models" / "l5_macro_transformer_149m_rtta.pt"
    p1_ref_path = ROOT / "out" / "tmp" / "phase1_uspto_val500.json"

    report: dict = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    if p1_ref_path.exists() and "orig_tta1_uspto_ref" not in report:
        report["orig_tta1_uspto_ref"] = json.loads(p1_ref_path.read_text(encoding="utf-8")).get("runs", {}).get("upgraded")

    configs = [
        ("orig_tta1", orig_ckpt, 1, True, False),   # USPTO already in orig_tta1_uspto_ref
        ("rtta_tta1", rtta_ckpt, 1, True, True),
        ("orig_tta4", orig_ckpt, 4, True, True),
        ("rtta_tta4", rtta_ckpt, 4, True, True),
        ("orig_tta8", orig_ckpt, 8, True, True),
        ("rtta_tta8", rtta_ckpt, 8, True, True),
    ]

    for key, ckpt, tta, run_rsi, run_uspto in configs:
        entry = report.get(key, {})
        if run_rsi and "rsi_holdout" not in entry:
            print(f"=== Running {key} on RSI-Holdout (n={len(rsi_rows)}) ===", flush=True)
            entry["rsi_holdout"] = eval_rsi_holdout_l5(
                ckpt, rsi_rows, beam_size=8, tta_views=tta, length_penalty=0.6
            )
            print(f"[{key} RSI]", json.dumps(entry["rsi_holdout"]), flush=True)
            report[key] = entry
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        if run_uspto and "uspto_val500" not in entry:
            print(f"=== Running {key} on USPTO-Val-500 (n={len(uspto_lines)}) ===", flush=True)
            entry["uspto_val500"] = uspto_eval.eval_ckpt(
                ckpt,
                uspto_lines,
                beam_size=8,
                tta_views=tta,
                length_penalty=0.6,
                include_merged_reagent_view=True,
            )
            print(f"[{key} USPTO]", json.dumps(entry["uspto_val500"]), flush=True)
            report[key] = entry
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"All Phase 2.3 dev A/B results saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
