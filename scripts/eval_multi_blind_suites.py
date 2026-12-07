"""Evaluate pure bottom-up prediction (`beam_search_only=True`) and optional curated mode
across ALL 5 strictly sealed blind test suites (918 total unseen reactions).

Usage:
  python scripts/eval_multi_blind_suites.py --tag round0_baseline --mode pure
  python scripts/eval_multi_blind_suites.py --tag round2_rsi --mode both
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


SUITES: list[tuple[str, str]] = [
    ("Suite_A_Blind300", "blind_test_300.jsonl"),
    ("Suite_B_Human150", "blind_suite_b_human_150.jsonl"),
    ("Suite_C_Fukuyama120", "blind_suite_c_fukuyama_120.jsonl"),
    ("Suite_D_oMe200", "blind_suite_d_ome_200.jsonl"),
    ("Suite_E_SynEPD150", "blind_suite_e_synepd_150.jsonl"),
]


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi.strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _target_set(row: dict) -> set[str]:
    in_set = {_canon(s) for s in row.get("substrate_smiles", []) if s}
    out = [_canon(s) for s in row.get("answer_product_smiles", []) if s]
    changed = [s for s in out if s not in in_set]
    pool = changed if changed else out
    if not pool:
        return set()
    def _h(s: str) -> int:
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 0
    mh = max(_h(s) for s in pool)
    return {s for s in pool if _h(s) >= max(1, mh - 2)}


def _cand_matches(cand, targets: set[str], in_set: set[str]) -> bool:
    pm = _canon(cand.major_product_smiles)
    if pm in targets:
        return True
    if getattr(cand, "overall_rxn_smiles", "") and ">>" in cand.overall_rxn_smiles:
        rhs = cand.overall_rxn_smiles.split(">>", 1)[1]
        for tok in rhs.split("."):
            ct = _canon(tok)
            if ct and ct not in in_set and ct in targets:
                return True
    return False


def _compose_condition_input(row: dict) -> str:
    reags = [str(s).strip() for s in row.get("reagent_smiles", []) if s]
    cond_txt = str(row.get("conditions") or "").strip()
    if not cond_txt:
        return ".".join(reags)
    if not reags:
        return cond_txt
    missing = [r for r in reags if r not in cond_txt and _canon(r) not in cond_txt]
    if not missing:
        return cond_txt
    return f"{'.'.join(missing)}; {cond_txt}"


def eval_suite(path: Path, *, beam_search_only: bool, max_items: int = 0) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    t0 = time.perf_counter()
    n = len(rows)
    top1 = 0
    top4 = 0
    pool_hit = 0
    mech_pass = 0
    joint = 0
    produced = 0

    with suppress_rdkit_warnings():
        for row in rows:
            subs = [s for s in row.get("substrate_smiles", []) if s]
            targets = _target_set(row)
            if not subs or not targets:
                continue
            rct_smi = ".".join(subs)
            cond_str = _compose_condition_input(row)
            in_set = {_canon(s) for s in subs}
            try:
                _, _, cands = predict_substrate_reaction_pathways(
                    rct_smi,
                    cond_str,
                    beam_search_only=beam_search_only,
                )
            except Exception:
                cands = []

            if not cands:
                continue
            produced += 1
            hit1 = _cand_matches(cands[0], targets, in_set)
            hit4 = any(_cand_matches(c, targets, in_set) for c in cands[:4])
            hit_pool = any(_cand_matches(c, targets, in_set) for c in cands)
            if hit1:
                top1 += 1
            if hit4:
                top4 += 1
            if hit_pool:
                pool_hit += 1

            # Strict MechGate check on Top-1 candidate
            c0 = cands[0]
            try:
                chk = audit_predicted_pathway(c0)
                ok_m = bool(chk.passed_strict_gate)
            except Exception:
                ok_m = False
            if ok_m:
                mech_pass += 1
            if hit1 and ok_m:
                joint += 1

    elapsed = time.perf_counter() - t0
    return {
        "n": n,
        "produced": produced,
        "top1": top1,
        "top1_pct": round(100.0 * top1 / max(1, n), 2),
        "top4": top4,
        "top4_pct": round(100.0 * top4 / max(1, n), 2),
        "pool_hit": pool_hit,
        "pool_hit_pct": round(100.0 * pool_hit / max(1, n), 2),
        "mech_gate": mech_pass,
        "mech_gate_pct": round(100.0 * mech_pass / max(1, n), 2),
        "joint": joint,
        "joint_pct": round(100.0 * joint / max(1, n), 2),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["pure", "curated", "both"], default="pure")
    ap.add_argument("--max-items", type=int, default=0, help="0 = full suite")
    ap.add_argument("--l4c-model", default=None, help="optional L4c JSON to evaluate instead of models/l4c_pathway_reranker.json")
    ap.add_argument("--l4c-dual-model", default=None, help="optional L4c dual-track JSON to evaluate")
    ap.add_argument("--l5-model", default=None, help="optional L5 checkpoint .pt to evaluate")
    ap.add_argument(
        "--use-fukuyama-cond",
        dest="use_fukuyama_cond",
        action="store_true",
        default=True,
        help="Use restored conditions for Suite C Fukuyama-120 when available (default).",
    )
    ap.add_argument(
        "--no-fukuyama-cond",
        dest="use_fukuyama_cond",
        action="store_false",
        help="Use legacy empty-condition Suite C Fukuyama-120.",
    )
    args = ap.parse_args()

    splits_dir = ROOT / "data" / "splits"
    out_dir = ROOT / "data" / "rsi_logs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.l4c_model:
        model_path = Path(args.l4c_model)
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        if not model_path.exists():
            raise SystemExit(f"L4c model not found: {model_path}")
        os.environ["ORGCHEM_L4C_MODEL"] = str(model_path.resolve())
        from orgchem_mech.chem.l4_pathway_reranker import reload_l4c_pathway_reranker

        if reload_l4c_pathway_reranker() is None:
            raise SystemExit(f"Failed to load L4c model: {model_path}")
        print(f"Using L4c model: {model_path}")

    if args.l4c_dual_model:
        if args.l4c_dual_model.strip().lower() in ("off", "none", "disable"):
            os.environ["ORGCHEM_L4C_DUAL_MODEL"] = "off"
            from orgchem_mech.chem.l4_pathway_reranker import reload_l4c_dual_track_reranker

            reload_l4c_dual_track_reranker()
            print("Disabled L4c dual-track reranker (mode=off)")
        else:
            d_path = Path(args.l4c_dual_model)
            if not d_path.is_absolute():
                d_path = ROOT / d_path
            if not d_path.exists():
                raise SystemExit(f"L4c dual model not found: {d_path}")
            os.environ["ORGCHEM_L4C_DUAL_MODEL"] = str(d_path.resolve())
            from orgchem_mech.chem.l4_pathway_reranker import reload_l4c_dual_track_reranker

            if reload_l4c_dual_track_reranker() is None:
                raise SystemExit(f"Failed to load L4c dual model: {d_path}")
            print(f"Using L4c dual model: {d_path}")

    if args.l5_model:
        l5_path = Path(args.l5_model)
        if not l5_path.is_absolute():
            l5_path = ROOT / l5_path
        if not l5_path.exists():
            raise SystemExit(f"L5 model not found: {l5_path}")
        os.environ["ORGCHEM_L5_MODEL"] = str(l5_path.resolve())
        from orgchem_mech.chem.l5_macro_transformer import reload_l5_macro_predictor

        if reload_l5_macro_predictor() is None:
            raise SystemExit(f"Failed to load L5 model: {l5_path}")
        print(f"Using L5 model: {l5_path}")

    modes = ["pure", "curated"] if args.mode == "both" else [args.mode]
    report: dict = {
        "tag": args.tag,
        "l4c_model": args.l4c_model,
        "l4c_dual_model": args.l4c_dual_model,
        "l5_model": args.l5_model,
        "use_fukuyama_cond": bool(args.use_fukuyama_cond),
        "results": {},
    }

    for m in modes:
        beam_only = m == "pure"
        print(f"\n=== Evaluating [{args.tag}] mode={m} (beam_search_only={beam_only}) ===")
        mode_res: dict = {}
        tot_n = tot_t1 = tot_t4 = tot_pool = tot_mg = tot_j = 0
        for name, fname in SUITES:
            if name == "Suite_C_Fukuyama120" and args.use_fukuyama_cond:
                cand_with_cond = splits_dir / "blind_suite_c_fukuyama_120_with_cond.jsonl"
                if cand_with_cond.exists():
                    fname = "blind_suite_c_fukuyama_120_with_cond.jsonl"
            p = splits_dir / fname
            if not p.exists():
                continue
            r = eval_suite(p, beam_search_only=beam_only, max_items=args.max_items)
            mode_res[name] = r
            tot_n += r["n"]
            tot_t1 += r["top1"]
            tot_t4 += r["top4"]
            tot_pool += r["pool_hit"]
            tot_mg += r["mech_gate"]
            tot_j += r["joint"]
            print(
                f"  {name:20s} | Top-1: {r['top1']:3d}/{r['n']:3d} ({r['top1_pct']:5.2f}%) | "
                f"Top-4: {r['top4']:3d}/{r['n']:3d} ({r['top4_pct']:5.2f}%) | "
                f"Pool: {r['pool_hit']:3d}/{r['n']:3d} ({r['pool_hit_pct']:5.2f}%) | "
                f"MechGate: {r['mech_gate_pct']:5.2f}% | {r['elapsed_s']:.1f}s"
            )
        mode_res["OVERALL"] = {
            "n": tot_n,
            "top1": tot_t1,
            "top1_pct": round(100.0 * tot_t1 / max(1, tot_n), 2),
            "top4": tot_t4,
            "top4_pct": round(100.0 * tot_t4 / max(1, tot_n), 2),
            "pool_hit": tot_pool,
            "pool_hit_pct": round(100.0 * tot_pool / max(1, tot_n), 2),
            "mech_gate": tot_mg,
            "mech_gate_pct": round(100.0 * tot_mg / max(1, tot_n), 2),
            "joint": tot_j,
            "joint_pct": round(100.0 * tot_j / max(1, tot_n), 2),
        }
        ov = mode_res["OVERALL"]
        print(
            f"  {'OVERALL (5 SUITES)':20s} | Top-1: {ov['top1']:3d}/{ov['n']:3d} ({ov['top1_pct']:5.2f}%) | "
            f"Top-4: {ov['top4']:3d}/{ov['n']:3d} ({ov['top4_pct']:5.2f}%) | "
            f"Pool: {ov['pool_hit']:3d}/{ov['n']:3d} ({ov['pool_hit_pct']:5.2f}%) | "
            f"MechGate: {ov['mech_gate_pct']:5.2f}%"
        )
        report["results"][m] = mode_res

    out_file = out_dir / f"eval_{args.tag}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved evaluation report -> {out_file}")


if __name__ == "__main__":
    main()
