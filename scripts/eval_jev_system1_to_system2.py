"""System-1 (L6 Chem-Jev-Lite) -> System-2 (GFN2-xTB Quantum Reranker) Selective Escalation Audit.

Evaluates on strictly unseen `data/splits/rsi_train_pool.jsonl[400:500]` (n=100):
  1. `system1_only`      : Fast L2+L5+L6 System-1 decisions (`use_xtb_rerank=False`)
  2. `jev_selective_xtb` : Invokes expensive System-2 GFN2-xTB (`_rerank_beam_candidates_with_xtb`)
                           ONLY when System-1 Top-1 emits `jev_decision == "ESCALATE"`
  3. `full_xtb`          : Runs System-2 GFN2-xTB unconditionally on 100% of reactions

Reports exact accuracy (Top-1, Top-4, MechGate), compute savings %, and end-to-end wall-clock speedup.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from rdkit import RDLogger
import torch

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_multi_blind_suites import _cand_matches, _target_set  # noqa: E402
from orgchem_mech.chem.forward_predictor import (  # noqa: E402
    _rerank_beam_candidates_with_xtb,
    predict_substrate_reaction_pathways,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway  # noqa: E402
from orgchem_mech.chem.quantum_xtb import resolve_alpb_solvent  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _canon  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/splits/rsi_train_pool.jsonl")
    ap.add_argument("--start", type=int, default=400)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--out", default="data/rsi_logs/eval_round15_system1_system2_audit.json")
    args = ap.parse_args()

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.58)
        except Exception:
            pass

    rows = [json.loads(l) for l in (ROOT / args.split).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[args.start : args.end]
    n = len(rows)

    stats: dict[str, dict[str, Any]] = {
        k: {"n": n, "top1": 0, "top4": 0, "mech_gate": 0, "xtb_calls": 0, "time_s": 0.0}
        for k in ("system1_only", "jev_selective_xtb", "full_xtb")
    }
    cases: list[dict[str, Any]] = []

    with suppress_rdkit_warnings():
        for idx, row in enumerate(rows, start=1):
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            targets = _target_set(row)
            rct_smi = ".".join(subs)
            cond_str = ".".join(reags)
            in_set = {_canon(s) for s in subs}

            t_s1_0 = time.perf_counter()
            _, cond_prof, cands_s1 = predict_substrate_reaction_pathways(
                rct_smi,
                cond_str,
                beam_search_only=True,
                use_xtb_rerank=False,
            )
            dt_s1 = time.perf_counter() - t_s1_0
            alpb_solvent = cond_prof.alpb_solvent_override or resolve_alpb_solvent(cond_str)

            t1_s1 = int(bool(cands_s1) and _cand_matches(cands_s1[0], targets, in_set))
            t4_s1 = int(any(_cand_matches(c, targets, in_set) for c in cands_s1[:4]))
            try:
                mg_s1 = int(bool(cands_s1) and audit_predicted_pathway(cands_s1[0]).passed_strict_gate)
            except Exception:
                mg_s1 = 0
            stats["system1_only"]["top1"] += t1_s1
            stats["system1_only"]["top4"] += t4_s1
            stats["system1_only"]["mech_gate"] += mg_s1
            stats["system1_only"]["time_s"] += dt_s1

            dec0 = getattr(cands_s1[0], "jev_decision", "ESCALATE") if cands_s1 else "ESCALATE"
            is_escalate = dec0 == "ESCALATE"

            t_xtb_0 = time.perf_counter()
            if len(cands_s1) >= 2:
                cands_xtb = _rerank_beam_candidates_with_xtb(list(cands_s1), solvent=alpb_solvent, top_k=4)
                xtb_ran = 1
            else:
                cands_xtb = list(cands_s1)
                xtb_ran = 0
            dt_xtb = time.perf_counter() - t_xtb_0

            t1_full = int(bool(cands_xtb) and _cand_matches(cands_xtb[0], targets, in_set))
            t4_full = int(any(_cand_matches(c, targets, in_set) for c in cands_xtb[:4]))
            try:
                mg_full = int(bool(cands_xtb) and audit_predicted_pathway(cands_xtb[0]).passed_strict_gate)
            except Exception:
                mg_full = 0

            stats["full_xtb"]["top1"] += t1_full
            stats["full_xtb"]["top4"] += t4_full
            stats["full_xtb"]["mech_gate"] += mg_full
            stats["full_xtb"]["xtb_calls"] += xtb_ran
            stats["full_xtb"]["time_s"] += dt_s1 + dt_xtb

            cands_sel = cands_xtb if is_escalate else cands_s1
            t1_sel = t1_full if is_escalate else t1_s1
            t4_sel = t4_full if is_escalate else t4_s1
            mg_sel = mg_full if is_escalate else mg_s1
            stats["jev_selective_xtb"]["top1"] += t1_sel
            stats["jev_selective_xtb"]["top4"] += t4_sel
            stats["jev_selective_xtb"]["mech_gate"] += mg_sel
            stats["jev_selective_xtb"]["xtb_calls"] += (xtb_ran if is_escalate else 0)
            stats["jev_selective_xtb"]["time_s"] += dt_s1 + (dt_xtb if is_escalate else 0.0)

            cases.append(
                {
                    "id": row.get("id", f"idx_{idx}"),
                    "jev_decision": dec0,
                    "top1_s1": t1_s1,
                    "top1_selective_xtb": t1_sel,
                    "top1_full_xtb": t1_full,
                    "dt_s1_s": round(dt_s1, 2),
                    "dt_xtb_s": round(dt_xtb, 2),
                }
            )
            if idx % 20 == 0 or idx == n:
                print(
                    f"  [{idx}/{n}] S1={stats['system1_only']['top1']} | "
                    f"SelXTB={stats['jev_selective_xtb']['top1']} (calls={stats['jev_selective_xtb']['xtb_calls']}) | "
                    f"FullXTB={stats['full_xtb']['top1']}",
                    flush=True,
                )

    for k, d in stats.items():
        d["top1_pct"] = round(100.0 * d["top1"] / max(1, n), 2)
        d["top4_pct"] = round(100.0 * d["top4"] / max(1, n), 2)
        d["mech_gate_pct"] = round(100.0 * d["mech_gate"] / max(1, n), 2)
        d["time_s"] = round(d["time_s"], 1)

    xtb_saved_pct = round(
        100.0 * (1.0 - stats["jev_selective_xtb"]["xtb_calls"] / max(1, stats["full_xtb"]["xtb_calls"])), 2
    )
    time_saved_vs_full_pct = round(
        100.0 * (1.0 - stats["jev_selective_xtb"]["time_s"] / max(1e-3, stats["full_xtb"]["time_s"])), 2
    )
    summary = {
        "n": n,
        "modes": stats,
        "xtb_compute_saved_pct": xtb_saved_pct,
        "end_to_end_time_saved_vs_full_xtb_pct": time_saved_vs_full_pct,
        "cases": cases,
    }
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== System-1 -> System-2 Closed-Loop Audit ===\n{json.dumps({k: v for k, v in summary.items() if k != 'cases'}, indent=2)}")


if __name__ == "__main__":
    main()
