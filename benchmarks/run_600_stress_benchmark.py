"""Zero-leakage evaluation harness for the 600 newly added mechanistic stress benchmarks:
  - chrimp_100.jsonl (100)
  - mechdata_100.jsonl (100)
  - mech_uspto_100.jsonl (100)
  - pmechdb_300.jsonl (300)
Total = 600 problems.

Strictly ZERO reaction-name / class-label leakage:
  Only `substrate_smiles` and `reagent_smiles` are passed to `predict_substrate_reaction_pathways`.
  Any "Class: ..." or reaction name metadata in `conditions` is stripped before prediction.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings

BENCH_OUT = Path(
    os.environ.get(
        "ORGCHEM_BENCHMARK_OUT_DIR",
        str(ROOT / "data" / "external" / "organic_mech_benchmark" / "out"),
    )
)

DATASETS = [
    ("pmechdb_300", BENCH_OUT / "pmechdb_300.jsonl"),
    ("mech_uspto_100", BENCH_OUT / "mech_uspto_100.jsonl"),
    ("mechdata_100", BENCH_OUT / "mechdata_100.jsonl"),
    ("chrimp_100", BENCH_OUT / "chrimp_100.jsonl"),
]


def _canon(smi: str) -> str:
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi.strip()
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _heavy_count(smi: str) -> int:
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(smi)
        return m.GetNumHeavyAtoms() if m is not None else 0


def _apply_chrimp_last_step_arrows(mech_smi: str) -> list[str]:
    """Apply the final ChRIMP MechSMILES arrow list `lhs|arrows` to obtain the chemically true final products."""
    if "|" not in mech_smi:
        return []
    lhs, arrows_str = mech_smi.split("|", 1)
    with suppress_rdkit_warnings():
        ps = Chem.SmilesParserParams()
        ps.removeHs = False
        mol = Chem.MolFromSmiles(lhs, ps)
        if mol is None:
            return []
        rw = Chem.RWMol(mol)
        map_to_idx: dict[int, int] = {}
        for a in rw.GetAtoms():
            mp = a.GetAtomMapNum()
            if mp > 0:
                map_to_idx[mp] = a.GetIdx()

        def _inc_bond(u: int, v: int) -> None:
            b = rw.GetBondBetweenAtoms(u, v)
            if b is None:
                rw.AddBond(u, v, Chem.BondType.SINGLE)
            elif b.GetBondType() == Chem.BondType.SINGLE:
                b.SetBondType(Chem.BondType.DOUBLE)
            elif b.GetBondType() == Chem.BondType.DOUBLE:
                b.SetBondType(Chem.BondType.TRIPLE)

        def _dec_bond(u: int, v: int) -> None:
            b = rw.GetBondBetweenAtoms(u, v)
            if b is None:
                return
            if b.GetBondType() == Chem.BondType.TRIPLE:
                b.SetBondType(Chem.BondType.DOUBLE)
            elif b.GetBondType() == Chem.BondType.DOUBLE:
                b.SetBondType(Chem.BondType.SINGLE)
            else:
                rw.RemoveBond(u, v)

        import ast

        for part in arrows_str.split(";"):
            part = part.strip()
            if not part:
                continue
            try:
                src, dst = ast.literal_eval(part)
            except Exception:
                continue
            if isinstance(src, int) and isinstance(dst, int):
                u, v = map_to_idx.get(src), map_to_idx.get(dst)
                if u is not None and v is not None:
                    _inc_bond(u, v)
                    rw.GetAtomWithIdx(u).SetFormalCharge(rw.GetAtomWithIdx(u).GetFormalCharge() + 1)
                    rw.GetAtomWithIdx(v).SetFormalCharge(rw.GetAtomWithIdx(v).GetFormalCharge() - 1)
            elif isinstance(src, tuple) and len(src) == 2 and isinstance(dst, int):
                a_m, b_m = src
                u, v, w = map_to_idx.get(a_m), map_to_idx.get(b_m), map_to_idx.get(dst)
                if u is None or v is None or w is None:
                    continue
                _dec_bond(u, v)
                if w == v:
                    rw.GetAtomWithIdx(u).SetFormalCharge(rw.GetAtomWithIdx(u).GetFormalCharge() + 1)
                    rw.GetAtomWithIdx(v).SetFormalCharge(rw.GetAtomWithIdx(v).GetFormalCharge() - 1)
                elif w == u:
                    rw.GetAtomWithIdx(v).SetFormalCharge(rw.GetAtomWithIdx(v).GetFormalCharge() + 1)
                    rw.GetAtomWithIdx(u).SetFormalCharge(rw.GetAtomWithIdx(u).GetFormalCharge() - 1)
                else:
                    _inc_bond(v, w)
                    rw.GetAtomWithIdx(u).SetFormalCharge(rw.GetAtomWithIdx(u).GetFormalCharge() + 1)
                    rw.GetAtomWithIdx(w).SetFormalCharge(rw.GetAtomWithIdx(w).GetFormalCharge() - 1)

        try:
            m_out = rw.GetMol()
            for a in m_out.GetAtoms():
                a.SetAtomMapNum(0)
            Chem.SanitizeMol(m_out)
            m_out = Chem.RemoveHs(m_out)
            smi = Chem.MolToSmiles(m_out, isomericSmiles=False, canonical=True)
            return [_canon(p) for p in smi.split(".") if p.strip()]
        except Exception:
            return []


_STOICH_BYPRODUCTS = {
    "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
    "[OH+]=P(c1ccccc1)(c1ccccc1)c1ccccc1",
    "O=C(NC1CCCCC1)NC1CCCCC1",
    "CCOC(=O)NNC(=O)OCC",
    "CC(C)OC(=O)NNC(=O)OC(C)C",
    "CCN(CC)CC",
    "O=P(O)(Cl)Cl",
    "O=C=O",
    "CSC",
    "BrCc1ccccc1",
}


def _extract_target_products(row: dict[str, Any], reactant_frags: set[str]) -> set[str]:
    """Extract canonical target organic product SMILES (excluding unchanged spectators & stoichiometric byproducts)."""
    raw_ans = row.get("answer_product_smiles", [])
    ans_list = raw_ans if isinstance(raw_ans, list) else [str(raw_ans)]
    all_frags: list[str] = []
    for item in ans_list:
        for part in str(item).split("."):
            part = part.strip()
            if part:
                all_frags.append(_canon(part))

    # For ChRIMP pathways where answer_product_smiles is the LHS of the final step before arrows,
    # compute the chemically true post-arrow final product(s).
    mech = row.get("mechanism")
    post_frags: list[str] = []
    if isinstance(mech, list) and mech and isinstance(mech[-1], dict) and "mech_smi" in mech[-1]:
        post_frags = _apply_chrimp_last_step_arrows(mech[-1]["mech_smi"])

    pool_src = post_frags if post_frags else all_frags
    if not pool_src:
        return set()

    # Prefer transformed non-byproduct organic fragments
    changed = [f for f in pool_src if f not in reactant_frags and f not in _STOICH_BYPRODUCTS]
    if not changed:
        changed = [f for f in pool_src if f not in reactant_frags]
    pool = changed if changed else pool_src

    max_heavy = max(_heavy_count(f) for f in pool)
    targets = {f for f in pool if _heavy_count(f) >= max(1, max_heavy - 2)}
    return targets


def _sanitize_conditions(row: dict[str, Any]) -> str:
    """Build zero-leakage condition string strictly from reagent_smiles (never reaction name/class)."""
    reags = row.get("reagent_smiles", [])
    if isinstance(reags, list):
        reag_str = " ".join(str(r).strip() for r in reags if str(r).strip())
    else:
        reag_str = str(reags or "").strip()
    return reag_str


def evaluate_dataset(
    name: str,
    path: Path,
    limit: int | None = None,
    beam_search_only: bool = False,
) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        rows = rows[:limit]

    t0 = time.perf_counter()
    top1 = 0
    top4 = 0
    mech_gate_pass = 0
    joint_top1 = 0
    mech_gate_failures: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for row in rows:
        sub_raw = row.get("substrate_smiles", [])
        sub_list = sub_raw if isinstance(sub_raw, list) else [str(sub_raw)]
        sub_list = [s.strip() for s in sub_list if s and str(s).strip()]
        sub_smi = ".".join(sub_list)

        reag_raw = row.get("reagent_smiles", [])
        reag_list = reag_raw if isinstance(reag_raw, list) else ([str(reag_raw)] if reag_raw else [])
        reag_list = [s.strip() for s in reag_list if s and str(s).strip()]

        reactant_frags = {_canon(s) for s in sub_list + reag_list}
        targets = _extract_target_products(row, reactant_frags)
        cond_str = _sanitize_conditions(row)

        try:
            _, _, cands = predict_substrate_reaction_pathways(
                sub_smi,
                cond_str,
                run_visual_gate=False,
                max_verified=6,
                elementary_step_only=(name == "pmechdb_300" and not beam_search_only),
                beam_search_only=beam_search_only,
            )
        except Exception as exc:
            cands = []
            failures.append(
                {
                    "id": row.get("id"),
                    "sub": sub_smi,
                    "reag": cond_str,
                    "targets": sorted(targets),
                    "pred1": f"ERROR: {exc}",
                    "top4_hit": False,
                }
            )
            continue

        pred_prds = [_canon(c.major_product_smiles) for c in cands]
        # Also allow matching any fragment of a multi-fragment predicted product
        def _hit(pred_smi: str) -> bool:
            if pred_smi in targets:
                return True
            for p in pred_smi.split("."):
                if _canon(p) in targets:
                    return True
            return False

        t1 = bool(pred_prds and _hit(pred_prds[0]))
        t4 = any(_hit(p) for p in pred_prds[:4])
        gate_ok = False
        gate_issues: list[str] = []
        if cands:
            audit = audit_predicted_pathway(cands[0])
            gate_ok = audit.passed_strict_gate
            gate_issues = audit.issues
        if gate_ok:
            mech_gate_pass += 1
        elif cands:
            mech_gate_failures.append(
                {
                    "id": row.get("id"),
                    "pathway_id": cands[0].pathway_id,
                    "issues": gate_issues[:4],
                }
            )
        if t1:
            top1 += 1
            if gate_ok:
                joint_top1 += 1
        if t4:
            top4 += 1
        if not t1:
            failures.append(
                {
                    "id": row.get("id"),
                    "sub": sub_smi,
                    "reag": cond_str,
                    "targets": sorted(targets),
                    "pred1": pred_prds[0] if pred_prds else "NONE",
                    "pred_ids": [c.pathway_id for c in cands[:4]],
                    "top4_hit": t4,
                    "mech_gate_ok": gate_ok,
                    "mech_gate_issues": gate_issues[:3],
                }
            )

    dt = time.perf_counter() - t0
    n = len(rows)
    return {
        "dataset": name,
        "total": n,
        "top1": top1,
        "top1_pct": round(100.0 * top1 / n, 2) if n else 0.0,
        "top4": top4,
        "top4_pct": round(100.0 * top4 / n, 2) if n else 0.0,
        "mech_gate_pass": mech_gate_pass,
        "mech_gate_pct": round(100.0 * mech_gate_pass / n, 2) if n else 0.0,
        "joint_top1": joint_top1,
        "joint_top1_pct": round(100.0 * joint_top1 / n, 2) if n else 0.0,
        "elapsed_s": round(dt, 2),
        "mech_gate_failures": mech_gate_failures[:30],
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", help="all | pmechdb_300 | mech_uspto_100 | mechdata_100 | chrimp_100")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--beam-search-only", action="store_true", help="Disable all macro SMARTS and run pure L2 Elementary Beam Search")
    args = parser.parse_args()

    selected = [(n, p) for n, p in DATASETS if args.dataset == "all" or args.dataset == n]
    summary: dict[str, Any] = {"datasets": []}
    tot_n = tot_t1 = tot_t4 = tot_mg = tot_jt = 0

    for name, path in selected:
        res = evaluate_dataset(name, path, limit=args.limit, beam_search_only=args.beam_search_only)
        summary["datasets"].append(res)
        tot_n += res["total"]
        tot_t1 += res["top1"]
        tot_t4 += res["top4"]
        tot_mg += res["mech_gate_pass"]
        tot_jt += res["joint_top1"]
        print(
            f"[{name}] Top-1: {res['top1']}/{res['total']} ({res['top1_pct']:.2f}%) | "
            f"Top-4: {res['top4']}/{res['total']} ({res['top4_pct']:.2f}%) | "
            f"MechGate: {res['mech_gate_pass']}/{res['total']} ({res['mech_gate_pct']:.2f}%) | "
            f"Joint: {res['joint_top1']}/{res['total']} ({res['joint_top1_pct']:.2f}%) | "
            f"{res['elapsed_s']:.1f}s"
        )

    summary["overall"] = {
        "total": tot_n,
        "top1": tot_t1,
        "top1_pct": round(100.0 * tot_t1 / tot_n, 2) if tot_n else 0.0,
        "top4": tot_t4,
        "top4_pct": round(100.0 * tot_t4 / tot_n, 2) if tot_n else 0.0,
        "mech_gate_pass": tot_mg,
        "mech_gate_pct": round(100.0 * tot_mg / tot_n, 2) if tot_n else 0.0,
        "joint_top1": tot_jt,
        "joint_top1_pct": round(100.0 * tot_jt / tot_n, 2) if tot_n else 0.0,
    }
    print(
        f"\n[OVERALL 600-SET] Top-1: {tot_t1}/{tot_n} ({summary['overall']['top1_pct']:.2f}%) | "
        f"Top-4: {tot_t4}/{tot_n} ({summary['overall']['top4_pct']:.2f}%) | "
        f"MechGate: {tot_mg}/{tot_n} ({summary['overall']['mech_gate_pct']:.2f}%) | "
        f"Joint: {tot_jt}/{tot_n} ({summary['overall']['joint_top1_pct']:.2f}%)"
    )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        from orgchem_mech.chem.quantum_xtb import flush_xtb_disk_cache
        flush_xtb_disk_cache()
    except Exception:
        pass


if __name__ == "__main__":
    main()
