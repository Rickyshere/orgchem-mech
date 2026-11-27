"""RSI (Recursive Self-Improvement) Self-Play Explorer & Hard-Negative Miner.

Runs strictly on `data/splits/rsi_train_pool.jsonl` (500 strictly disjoint reactions:
400 RSI-Explore + 100 RSI-Holdout Promotion Gate). NEVER reads any blind test suite.

For each reaction in RSI-Explore:
  1. Runs pure bottom-up `L2 Beam Search + L4b GNN + L4a Reranker` (`beam_search_only=True`).
  2. Audits every candidate with strict `audit_predicted_pathway` (MechGate).
  3. Harvests verified positive trajectories (both ground-truth mapped steps and
     MCS-mapped self-discovered elementary steps that pass MechGate) -> `verified_steps.jsonl`.
  4. Mines Hard Negatives (cases where Top-1 missed or Top-4 hit but Top-1 missed) -> `hard_negatives.jsonl`.
  5. Evaluates the 100-problem RSI-Holdout Promotion Gate and saves summary metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from rdkit import Chem
from rdkit.Chem import rdFMCS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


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
    if _canon(cand.major_product_smiles) in targets:
        return True
    if getattr(cand, "overall_rxn_smiles", "") and ">>" in cand.overall_rxn_smiles:
        rhs = cand.overall_rxn_smiles.split(">>", 1)[1]
        for tok in rhs.split("."):
            ct = _canon(tok)
            if ct and ct not in in_set and ct in targets:
                return True
    return False


def _mcs_map_step_smirks(rxn_smi: str) -> str | None:
    """Create a best-effort atom-mapped SMIRKS for a verified self-discovered elementary step
    using RDKit MCS between LHS and RHS (only when heavy-atom counts match cleanly).
    """
    if ">>" not in rxn_smi:
        return None
    lhs_s, rhs_s = rxn_smi.split(">>", 1)
    m_l = Chem.MolFromSmiles(lhs_s)
    m_r = Chem.MolFromSmiles(rhs_s)
    if m_l is None or m_r is None:
        return None
    if m_l.GetNumHeavyAtoms() != m_r.GetNumHeavyAtoms() or m_l.GetNumHeavyAtoms() > 45:
        return None
    try:
        mcs = rdFMCS.FindMCS(
            [m_l, m_r],
            timeout=1,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=False,
            completeRingsOnly=False,
        )
        if mcs.numAtoms < max(2, m_l.GetNumHeavyAtoms() - 4):
            return None
        patt = Chem.MolFromSmarts(mcs.smartsString)
        if patt is None:
            return None
        match_l = m_l.GetSubstructMatch(patt)
        match_r = m_r.GetSubstructMatch(patt)
        if not match_l or not match_r or len(match_l) != len(match_r):
            return None
        ml_c = Chem.Mol(m_l)
        mr_c = Chem.Mol(m_r)
        for a in ml_c.GetAtoms():
            a.SetAtomMapNum(0)
        for a in mr_c.GetAtoms():
            a.SetAtomMapNum(0)
        used_l: set[int] = set()
        used_r: set[int] = set()
        next_map = 1
        for il, ir in zip(match_l, match_r):
            ml_c.GetAtomWithIdx(il).SetAtomMapNum(next_map)
            mr_c.GetAtomWithIdx(ir).SetAtomMapNum(next_map)
            used_l.add(il)
            used_r.add(ir)
            next_map += 1
        # Map remaining unmapped heavy atoms by matching element if unique
        rem_l = [a for a in ml_c.GetAtoms() if a.GetIdx() not in used_l]
        rem_r = [a for a in mr_c.GetAtoms() if a.GetIdx() not in used_r]
        for al in rem_l:
            for ar in rem_r:
                if ar.GetAtomMapNum() == 0 and ar.GetAtomicNum() == al.GetAtomicNum():
                    al.SetAtomMapNum(next_map)
                    ar.SetAtomMapNum(next_map)
                    next_map += 1
                    break
        return f"{Chem.MolToSmiles(ml_c, isomericSmiles=False)}>>{Chem.MolToSmiles(mr_c, isomericSmiles=False)}"
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--pool-jsonl", default="data/splits/rsi_train_pool.jsonl")
    ap.add_argument("--holdout-only", action="store_true", help="Only evaluate the 100-problem promotion gate")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pool_path = ROOT / args.pool_jsonl
    rows = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Fixed deterministic split: first 400 = RSI-Explore, last 100 = RSI-Holdout Promotion Gate
    explore_rows = rows[:400]
    holdout_rows = rows[400:]

    out_dir = ROOT / "data" / "rsi_logs"
    out_dir.mkdir(parents=True, exist_ok=True)

    verified_steps: list[dict] = []
    hard_negatives: list[dict] = []
    exp_t1 = exp_t4 = exp_mg = 0

    with suppress_rdkit_warnings():
        if not args.holdout_only:
            for row in explore_rows:
                subs = row.get("substrate_smiles", [])
                reags = row.get("reagent_smiles", [])
                targets = _target_set(row)
                if not subs or not targets:
                    continue
                in_set = {_canon(s) for s in subs}
                try:
                    _, _, cands = predict_substrate_reaction_pathways(
                        ".".join(subs), ".".join(reags), beam_search_only=True
                    )
                except Exception:
                    cands = []
                if not cands:
                    continue

                hit1 = _cand_matches(cands[0], targets, in_set)
                hit4 = any(_cand_matches(c, targets, in_set) for c in cands[:4])
                if hit1:
                    exp_t1 += 1
                if hit4:
                    exp_t4 += 1

                chk0 = audit_predicted_pathway(cands[0])
                if chk0.passed_strict_gate:
                    exp_mg += 1

                # 1. Harvest verified positive trajectories (for L4b GNN self-play distillation)
                for c in cands[:4]:
                    if _cand_matches(c, targets, in_set):
                        chk = audit_predicted_pathway(c)
                        if chk.passed_strict_gate:
                            if row.get("smirks"):
                                verified_steps.append(
                                    {"source": f"rsi_r{args.round}_gt", "id": row["id"], "smirks": row["smirks"]}
                                )
                            else:
                                for st in (c.steps_raw or []):
                                    if isinstance(st, (tuple, list)) and len(st) >= 3:
                                        mapped = _mcs_map_step_smirks(st[2])
                                        if mapped:
                                            verified_steps.append(
                                                {"source": f"rsi_r{args.round}_selfplay", "id": row["id"], "smirks": mapped}
                                            )
                            break

                # 2. Mine Hard Negatives for L4a Reranker (wrong Top-1 on elementary reactions)
                if (not hit1) and row.get("smirks"):
                    hard_negatives.append(
                        {
                            "source": f"rsi_r{args.round}_hn",
                            "id": row["id"],
                            "hit4": hit4,
                            "smirks": row["smirks"],
                        }
                    )

            vs_path = out_dir / f"rsi_round{args.round}_verified_steps.jsonl"
            hn_path = out_dir / f"rsi_round{args.round}_hard_negatives.jsonl"
            vs_path.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in verified_steps) + ("\n" if verified_steps else ""),
                encoding="utf-8",
            )
            hn_path.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in hard_negatives) + ("\n" if hard_negatives else ""),
                encoding="utf-8",
            )
            print(
                f"RSI Round {args.round} Explore (400): Top-1={exp_t1}/400 ({exp_t1/4:.1f}%) | "
                f"Top-4={exp_t4}/400 ({exp_t4/4:.1f}%) | MechGate={exp_mg/4:.1f}% | "
                f"Harvested {len(verified_steps)} verified steps & {len(hard_negatives)} hard negatives"
            )

        # Evaluate 100-problem RSI-Holdout Promotion Gate
        h_t1 = h_t4 = h_mg = 0
        for row in holdout_rows:
            subs = row.get("substrate_smiles", [])
            reags = row.get("reagent_smiles", [])
            targets = _target_set(row)
            if not subs or not targets:
                continue
            in_set = {_canon(s) for s in subs}
            try:
                _, _, cands = predict_substrate_reaction_pathways(
                    ".".join(subs), ".".join(reags), beam_search_only=True
                )
            except Exception:
                cands = []
            if not cands:
                continue
            if _cand_matches(cands[0], targets, in_set):
                h_t1 += 1
            if any(_cand_matches(c, targets, in_set) for c in cands[:4]):
                h_t4 += 1
            if audit_predicted_pathway(cands[0]).passed_strict_gate:
                h_mg += 1

    summary = {
        "round": args.round,
        "explore_top1_pct": round(100.0 * exp_t1 / max(1, len(explore_rows)), 2) if not args.holdout_only else None,
        "explore_top4_pct": round(100.0 * exp_t4 / max(1, len(explore_rows)), 2) if not args.holdout_only else None,
        "harvested_verified_steps": len(verified_steps),
        "mined_hard_negatives": len(hard_negatives),
        "holdout_n": len(holdout_rows),
        "holdout_top1": h_t1,
        "holdout_top1_pct": round(100.0 * h_t1 / max(1, len(holdout_rows)), 2),
        "holdout_top4": h_t4,
        "holdout_top4_pct": round(100.0 * h_t4 / max(1, len(holdout_rows)), 2),
        "holdout_mech_gate_pct": round(100.0 * h_mg / max(1, len(holdout_rows)), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    sum_path = out_dir / f"rsi_round{args.round}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"RSI Round {args.round} Holdout Gate (100): Top-1={h_t1}/100 ({summary['holdout_top1_pct']:.1f}%) | "
        f"Top-4={h_t4}/100 ({summary['holdout_top4_pct']:.1f}%) | MechGate={summary['holdout_mech_gate_pct']:.1f}% | "
        f"{summary['elapsed_s']:.1f}s"
    )


if __name__ == "__main__":
    main()
