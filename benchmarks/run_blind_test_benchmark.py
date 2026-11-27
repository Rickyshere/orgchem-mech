"""Evaluate the full pure-local L1+L2+L3(GFN2-xTB)+L4a+L4b(ONNX GNN) stack on the
SEALED, strictly disjoint Scaffold-Split Blind Test Set (`data/splits/blind_test_300.jsonl`).

ZERO reaction-name leakage. ZERO overlap with Dev 600-Set or L4 Training Set.
Enforces strict `mechanism_chain_validator` (`MechGate`) on every Top-1 prediction.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.quantum_xtb import flush_xtb_disk_cache


_STOICH_BYPRODUCTS = {
    "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
    "O=C(NC1CCCCC1)NC1CCCCC1",
    "CCOC(=O)NNC(=O)OCC",
    "CC(C)OC(=O)NNC(=O)OC(C)C",
    "O",
    "O=C=O",
    "N#N",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "[Na+]",
    "[K+]",
    "[Li+]",
}


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi.strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _heavy(smi: str) -> int:
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m is not None else 0


def _extract_targets(row: dict[str, Any], reactant_frags: set[str]) -> set[str]:
    ans = row.get("answer_product_smiles") or []
    if isinstance(ans, str):
        ans = [ans]
    pool_src = [_canon(p) for a in ans for p in str(a).split(".") if p.strip()]
    changed = [f for f in pool_src if f not in reactant_frags and f not in _STOICH_BYPRODUCTS]
    if not changed:
        changed = [f for f in pool_src if f not in reactant_frags]
    pool = changed if changed else pool_src
    if not pool:
        return set()
    mh = max(_heavy(f) for f in pool)
    return {f for f in pool if _heavy(f) >= max(1, mh - 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beam-search-only", action="store_true", help="Pure zero-macro-SMARTS track")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    blind_path = ROOT / "data" / "splits" / "blind_test_300.jsonl"
    rows = [json.loads(l) for l in blind_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    t0 = time.perf_counter()
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "t1": 0, "t4": 0, "mg": 0, "jt": 0})

    for row in rows:
        track = row["track"]
        subs = [s.strip() for s in (row.get("substrate_smiles") or []) if s and s.strip()]
        reags = [s.strip() for s in (row.get("reagent_smiles") or []) if s and s.strip()]
        cond_extra = str(row.get("conditions") or "").strip()
        sub_smi = ".".join(subs)
        cond_str = (" ".join(reags) + " " + cond_extra).strip() if cond_extra else " ".join(reags)
        rct_frags = {_canon(s) for s in subs + reags}
        targets = _extract_targets(row, rct_frags)

        is_elem = (track == "blind_elem_150") and not args.beam_search_only
        try:
            _, _, cands = predict_substrate_reaction_pathways(
                sub_smi,
                cond_str,
                run_visual_gate=False,
                max_verified=6,
                elementary_step_only=is_elem,
                beam_search_only=args.beam_search_only,
            )
        except Exception:
            cands = []

        pred_prds = [_canon(c.major_product_smiles) for c in cands]

        def _hit(p: str) -> bool:
            return (p in targets) or any(_canon(x) in targets for x in p.split("."))

        t1 = bool(pred_prds and _hit(pred_prds[0]))
        t4 = any(_hit(p) for p in pred_prds[:4])
        mg = bool(cands and audit_predicted_pathway(cands[0]).passed_strict_gate)

        st = stats[track]
        st["n"] += 1
        st["t1"] += int(t1)
        st["t4"] += int(t4)
        st["mg"] += int(mg)
        st["jt"] += int(t1 and mg)

    flush_xtb_disk_cache()
    dt = time.perf_counter() - t0

    tot = {"n": 0, "t1": 0, "t4": 0, "mg": 0, "jt": 0}
    print(f"=== SEALED BLIND TEST ({len(rows)} UNSEEN REACTIONS, {dt:.1f}s) ===", flush=True)
    for track in ("blind_elem_150", "blind_uspto_100", "blind_gold_50"):
        st = stats[track]
        n = max(1, st["n"])
        for k in tot:
            tot[k] += st[k]
        print(
            f"[{track}] Top-1: {st['t1']}/{st['n']} ({100*st['t1']/n:.2f}%) | "
            f"Top-4: {st['t4']}/{st['n']} ({100*st['t4']/n:.2f}%) | "
            f"MechGate: {st['mg']}/{st['n']} ({100*st['mg']/n:.2f}%) | "
            f"Joint: {st['jt']}/{st['n']} ({100*st['jt']/n:.2f}%)",
            flush=True,
        )
    tn = max(1, tot["n"])
    print(
        f"\n[OVERALL BLIND TEST] Top-1: {tot['t1']}/{tot['n']} ({100*tot['t1']/tn:.2f}%) | "
        f"Top-4: {tot['t4']}/{tot['n']} ({100*tot['t4']/tn:.2f}%) | "
        f"MechGate: {tot['mg']}/{tot['n']} ({100*tot['mg']/tn:.2f}%) | "
        f"Joint: {tot['jt']}/{tot['n']} ({100*tot['jt']/tn:.2f}%)",
        flush=True,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"tracks": stats, "overall": tot, "elapsed_s": round(dt, 2)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
