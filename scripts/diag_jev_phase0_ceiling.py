"""Phase 0 Diagnostic: Chem-Jev Decision-Model Ceiling & Error-Taxonomy on RSI-Holdout.

Strictly Zero-Leakage: evaluates ONLY on `data/splits/rsi_train_pool.jsonl[400:500]`
(n=100 dev holdout) and NEVER touches any `blind_*` test suite.

Measures:
  - Top-1 / Top-2 / Top-4 / Top-8 / Oracle@14 accuracy of the production Dual-Track
    L2 + L5 + L4c-v2 pipeline (`run_elementary_beam_search` defaults, max_results=14).
  - Strict MechGate pass rate overall and specifically on WRONG Top-1 predictions.
  - Track confusion matrix (`wrong_top1_track -> gt_track`).
  - Score margin (`top1 - top2`) & `l5_prob` separation across Correct / Rerankable / Miss.
  - Structured chemical failure taxonomy + concrete case dump for Phase 1/2 design.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    BeamSearchPathway,
    run_elementary_beam_search,
)
from orgchem_mech.chem.forward_predictor import (  # noqa: E402
    _beam_pathway_to_candidate,
    parse_condition_profile,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _canon, _target_set  # noqa: E402


def _bp_matches(bp: BeamSearchPathway, targets: set[str], in_set: set[str]) -> bool:
    if _canon(bp.major_product_smiles) in targets:
        return True
    for tok in (bp.all_product_smiles or "").split("."):
        ct = _canon(tok)
        if ct and ct not in in_set and ct in targets:
            return True
    return False


def _bp_track(bp: BeamSearchPathway) -> str:
    if getattr(bp, "is_consensus", False):
        return "consensus"
    if getattr(bp, "is_astar_unfolded", False):
        return "l5_astar_unfolded"
    if getattr(bp, "is_macro_only", False):
        return "l5_macro_only"
    return "bu_only"


def _mol_stats(smi: str) -> dict[str, Any]:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return {
            "formula": "",
            "heavy": 0,
            "abs_charge": 0,
            "n_rings": 0,
            "n_arom_atoms": 0,
            "has_strained_ring": False,
            "has_gem_unstable": False,
            "fp": None,
        }
    abs_charge = 0
    n_arom = 0
    strained = False
    gem_unstable = False
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        abs_charge += abs(a.GetFormalCharge())
        if a.GetIsAromatic():
            n_arom += 1
        if a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4)):
            strained = True
        if z == 6 and a.GetHybridization() == Chem.HybridizationType.SP3:
            nbs = a.GetNeighbors()
            n_on = sum(1 for nb in nbs if nb.GetAtomicNum() in (7, 8))
            n_oh = sum(
                1
                for nb in nbs
                if nb.GetAtomicNum() == 8 and int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1
            )
            n_hal = sum(1 for nb in nbs if nb.GetAtomicNum() in (17, 35, 53))
            if (n_on >= 1 and n_hal >= 1) or n_oh >= 2:
                gem_unstable = True
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
    except Exception:
        fp = None
    return {
        "formula": rdMolDescriptors.CalcMolFormula(m),
        "heavy": int(m.GetNumHeavyAtoms()),
        "abs_charge": int(abs_charge),
        "n_rings": int(m.GetRingInfo().NumRings()),
        "n_arom_atoms": int(n_arom),
        "has_strained_ring": bool(strained),
        "has_gem_unstable": bool(gem_unstable),
        "fp": fp,
    }


def _tanimoto(fp1: Any, fp2: Any) -> float:
    if fp1 is None or fp2 is None:
        return 0.0
    try:
        return float(DataStructs.TanimotoSimilarity(fp1, fp2))
    except Exception:
        return 0.0


def _classify_failure_tags(
    subs: list[str],
    wrong_smi: str,
    gt_smis: set[str],
    wrong_bp: BeamSearchPathway,
) -> list[str]:
    wrong_stats = _mol_stats(wrong_smi)
    sub_stats_list = [_mol_stats(s) for s in subs if s]
    sub_stats_list = [st for st in sub_stats_list if st["heavy"] > 0]
    main_sub = max(sub_stats_list, key=lambda st: st["heavy"]) if sub_stats_list else _mol_stats("")

    gt_candidates = [(g, _mol_stats(g)) for g in sorted(gt_smis)]
    if gt_candidates:
        gt_smi, gt_stats = max(
            gt_candidates,
            key=lambda item: _tanimoto(wrong_stats["fp"], item[1]["fp"]),
        )
    else:
        gt_smi, gt_stats = "", _mol_stats("")

    tags: list[str] = []
    if wrong_stats["formula"] and wrong_stats["formula"] == gt_stats["formula"]:
        tags.append("same_formula_isomer_or_regio")

    sim_wrong_sub = max(
        (_tanimoto(wrong_stats["fp"], st["fp"]) for st in sub_stats_list),
        default=0.0,
    )
    sim_gt_sub = _tanimoto(gt_stats["fp"], main_sub["fp"])
    if (sim_wrong_sub >= 0.85 and sim_gt_sub < 0.85) or (
        wrong_bp.depth == 1
        and main_sub["heavy"] > 0
        and wrong_stats["heavy"] == main_sub["heavy"]
        and sim_wrong_sub >= 0.70
        and wrong_smi != gt_smi
    ):
        tags.append("near_noop_or_premature_stop")

    if abs(wrong_stats["heavy"] - gt_stats["heavy"]) >= 3:
        tags.append("heavy_atom_mismatch_ge3")

    if (
        wrong_stats["n_rings"] != gt_stats["n_rings"]
        or wrong_stats["n_arom_atoms"] != gt_stats["n_arom_atoms"]
    ):
        tags.append("ring_or_aromaticity_mismatch")

    if (
        (wrong_stats["abs_charge"] > 0 and gt_stats["abs_charge"] == 0)
        or (wrong_stats["has_strained_ring"] and not gt_stats["has_strained_ring"])
        or (wrong_stats["has_gem_unstable"] and not gt_stats["has_gem_unstable"])
    ):
        tags.append("charge_or_strained_or_gem_artifact")

    if (
        "same_formula_isomer_or_regio" not in tags
        and "heavy_atom_mismatch_ge3" not in tags
    ):
        tags.append("functional_group_or_redox_mismatch")

    return tags


def _serialize_bp(bp: BeamSearchPathway, rank: int | None = None) -> dict[str, Any]:
    return {
        "rank": rank,
        "pathway_id": bp.pathway_id,
        "smiles": _canon(bp.major_product_smiles),
        "all_product_smiles": bp.all_product_smiles,
        "track": _bp_track(bp),
        "score": round(float(bp.total_score), 4),
        "bu_raw_score": round(float(bp.bu_raw_score), 4),
        "bu_rank": int(bp.bu_rank),
        "l5_prob": round(float(bp.l5_prob), 4),
        "l5_max_prob": round(float(bp.l5_max_prob), 4),
        "l5_vote_frac": round(float(bp.l5_vote_frac), 4),
        "l5_rank": int(bp.l5_rank),
        "depth": int(bp.depth),
        "is_closed_shell_neutral": bool(bp.is_closed_shell_neutral),
        "jev_decision": str(getattr(bp, "jev_decision", "") or ""),
        "jev_plausibility": float(getattr(bp, "jev_plausibility", 0.0)),
        "jev_top_mechanisms": list(getattr(bp, "jev_top_mechanisms", []) or []),
        "jev_red_flags": list(getattr(bp, "jev_red_flags", []) or []),
        "macro_audit_flags": list(getattr(bp, "macro_audit_flags", []) or []),
        "step_names": [st.name_zh for st in bp.steps],
        "step_rxns": [f"{st.reactant_smiles}>>{st.all_product_smiles}" for st in bp.steps],
    }


def _summary_stats(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(float(statistics.mean(vals)), 4),
        "median": round(float(statistics.median(vals)), 4),
        "min": round(float(min(vals)), 4),
        "max": round(float(max(vals)), 4),
    }


def run_diagnostic(
    rsi_pool_path: Path,
    *,
    start: int = 400,
    end: int = 500,
    max_items: int = 0,
    out_json: Path,
) -> dict[str, Any]:
    lines = [l for l in rsi_pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [json.loads(l) for l in lines[start:end]]
    if max_items > 0:
        rows = rows[:max_items]

    n = len(rows)
    produced = 0
    hits_k = {1: 0, 2: 0, 4: 0, 8: 0, 14: 0}
    mech_gate_top1 = 0
    mech_gate_on_wrong_top1 = 0
    wrong_top1_count = 0

    track_confusion: Counter[str] = Counter()
    wrong_track_rerankable: Counter[str] = Counter()
    wrong_track_miss: Counter[str] = Counter()
    tags_rerankable: Counter[str] = Counter()
    tags_miss: Counter[str] = Counter()

    margins_correct: list[float] = []
    margins_rerankable: list[float] = []
    margins_miss: list[float] = []
    l5p_correct: list[float] = []
    l5p_rerankable: list[float] = []
    l5p_miss: list[float] = []
    jev_accept_total = 0
    jev_accept_correct = 0
    jev_escalate_total = 0
    jev_escalate_correct = 0

    rerankable_cases: list[dict[str, Any]] = []
    recall_miss_cases: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    with suppress_rdkit_warnings():
        for idx, row in enumerate(rows, start=1):
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            cond_str = ".".join(reags)
            targets = _target_set(subs, row.get("answer_product_smiles", []))
            if not subs or not targets:
                continue

            in_set = {_canon(s) for s in subs}
            try:
                bps = run_elementary_beam_search(
                    subs,
                    cond_str,
                    beam_width=6,
                    max_depth=6,
                    max_results=14,
                )
            except Exception as exc:
                print(f"[WARN] idx={idx} id={row.get('id')} beam search error: {exc}", flush=True)
                bps = []

            if not bps:
                recall_miss_cases.append(
                    {
                        "id": row.get("id"),
                        "kind": row.get("kind"),
                        "substrates": subs,
                        "reagents": reags,
                        "ground_truth": sorted(targets),
                        "category": "recall_miss_empty",
                        "first_hit_rank": None,
                        "top1_mech_gate_pass": False,
                        "failure_tags": ["empty_candidates"],
                        "wrong_top1": None,
                        "gt_candidate": None,
                        "score_gap_top1_minus_gt": None,
                        "top4_summary": [],
                    }
                )
                wrong_top1_count += 1
                continue

            produced += 1
            first_hit_rank: int | None = None
            first_hit_bp: BeamSearchPathway | None = None
            for rank_i, bp in enumerate(bps, start=1):
                if _bp_matches(bp, targets, in_set):
                    first_hit_rank = rank_i
                    first_hit_bp = bp
                    break

            for k in hits_k:
                if first_hit_rank is not None and first_hit_rank <= k:
                    hits_k[k] += 1

            try:
                cand0 = _beam_pathway_to_candidate(
                    bps[0], parse_condition_profile(cond_str), is_primary=True
                )
                mech_ok = bool(audit_predicted_pathway(cand0).passed_strict_gate)
            except Exception:
                mech_ok = False

            if mech_ok:
                mech_gate_top1 += 1

            margin = (
                float(bps[0].total_score) - float(bps[1].total_score)
                if len(bps) >= 2
                else float(bps[0].total_score)
            )
            top1_l5p = float(bps[0].l5_prob)
            top1_dec = str(getattr(bps[0], "jev_decision", "") or "")
            if top1_dec == "ACCEPT":
                jev_accept_total += 1
                if first_hit_rank == 1:
                    jev_accept_correct += 1
            elif top1_dec:
                jev_escalate_total += 1
                if first_hit_rank == 1:
                    jev_escalate_correct += 1

            if first_hit_rank == 1:
                margins_correct.append(margin)
                l5p_correct.append(top1_l5p)
            else:
                wrong_top1_count += 1
                if mech_ok:
                    mech_gate_on_wrong_top1 += 1

                wrong_bp = bps[0]
                wrong_smi = _canon(wrong_bp.major_product_smiles)
                wrong_trk = _bp_track(wrong_bp)
                ftags = _classify_failure_tags(subs, wrong_smi, targets, wrong_bp)

                if first_hit_rank is not None:
                    cat = "rerankable_in_top4" if first_hit_rank <= 4 else "rerankable_in_top5_14"
                    gt_trk = _bp_track(first_hit_bp)  # type: ignore[arg-type]
                    track_confusion[f"{wrong_trk} -> {gt_trk}"] += 1
                    wrong_track_rerankable[wrong_trk] += 1
                    for tg in ftags:
                        tags_rerankable[tg] += 1
                    margins_rerankable.append(margin)
                    l5p_rerankable.append(top1_l5p)
                else:
                    cat = "recall_miss"
                    wrong_track_miss[wrong_trk] += 1
                    for tg in ftags:
                        tags_miss[tg] += 1
                    margins_miss.append(margin)
                    l5p_miss.append(top1_l5p)

                case_obj = {
                    "id": row.get("id"),
                    "kind": row.get("kind"),
                    "substrates": subs,
                    "reagents": reags,
                    "ground_truth": sorted(targets),
                    "category": cat,
                    "first_hit_rank": first_hit_rank,
                    "top1_mech_gate_pass": mech_ok,
                    "failure_tags": ftags,
                    "wrong_top1": _serialize_bp(wrong_bp, rank=1),
                    "gt_candidate": (
                        _serialize_bp(first_hit_bp, rank=first_hit_rank)
                        if first_hit_bp is not None
                        else None
                    ),
                    "score_gap_top1_minus_gt": (
                        round(float(wrong_bp.total_score) - float(first_hit_bp.total_score), 4)
                        if first_hit_bp is not None
                        else None
                    ),
                    "top4_summary": [
                        {
                            "rank": r_i,
                            "smiles": _canon(bp_i.major_product_smiles),
                            "track": _bp_track(bp_i),
                            "score": round(float(bp_i.total_score), 4),
                            "l5_prob": round(float(bp_i.l5_prob), 4),
                            "depth": int(bp_i.depth),
                            "is_gt": _bp_matches(bp_i, targets, in_set),
                        }
                        for r_i, bp_i in enumerate(bps[:4], start=1)
                    ],
                }
                if first_hit_rank is not None:
                    rerankable_cases.append(case_obj)
                else:
                    recall_miss_cases.append(case_obj)

            if idx % 20 == 0 or idx == n:
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{idx}/{n}] Top1={hits_k[1]} Top4={hits_k[4]} Oracle14={hits_k[14]} ({elapsed:.1f}s)",
                    flush=True,
                )

    elapsed_s = round(time.perf_counter() - t0, 2)
    denom = max(1, n)
    summary = {
        "split": str(rsi_pool_path.relative_to(ROOT)),
        "slice": [start, start + n],
        "n": n,
        "produced": produced,
        "top1": hits_k[1],
        "top1_pct": round(100.0 * hits_k[1] / denom, 2),
        "top2": hits_k[2],
        "top2_pct": round(100.0 * hits_k[2] / denom, 2),
        "top4": hits_k[4],
        "top4_pct": round(100.0 * hits_k[4] / denom, 2),
        "top8": hits_k[8],
        "top8_pct": round(100.0 * hits_k[8] / denom, 2),
        "oracle_top14": hits_k[14],
        "oracle_top14_pct": round(100.0 * hits_k[14] / denom, 2),
        "mech_gate_top1": mech_gate_top1,
        "mech_gate_top1_pct": round(100.0 * mech_gate_top1 / denom, 2),
        "wrong_top1_count": wrong_top1_count,
        "mech_gate_on_wrong_top1": mech_gate_on_wrong_top1,
        "mech_gate_on_wrong_top1_pct": round(
            100.0 * mech_gate_on_wrong_top1 / max(1, wrong_top1_count), 2
        ),
        "headroom_top4_minus_top1": hits_k[4] - hits_k[1],
        "headroom_top4_minus_top1_pct": round(100.0 * (hits_k[4] - hits_k[1]) / denom, 2),
        "headroom_oracle14_minus_top1": hits_k[14] - hits_k[1],
        "headroom_oracle14_minus_top1_pct": round(100.0 * (hits_k[14] - hits_k[1]) / denom, 2),
        "rerankable_in_top4_count": sum(
            1 for c in rerankable_cases if c["category"] == "rerankable_in_top4"
        ),
        "rerankable_in_top5_14_count": sum(
            1 for c in rerankable_cases if c["category"] == "rerankable_in_top5_14"
        ),
        "recall_miss_count": len(recall_miss_cases),
        "jev_routing_summary": {
            "accept_count": jev_accept_total,
            "accept_top1": jev_accept_correct,
            "accept_top1_pct": round(100.0 * jev_accept_correct / max(1, jev_accept_total), 2) if jev_accept_total else 0.0,
            "escalate_count": jev_escalate_total,
            "escalate_top1": jev_escalate_correct,
            "escalate_top1_pct": round(100.0 * jev_escalate_correct / max(1, jev_escalate_total), 2) if jev_escalate_total else 0.0,
        },
        "elapsed_s": elapsed_s,
    }

    report = {
        "summary": summary,
        "rerankable_track_confusion": dict(track_confusion.most_common()),
        "wrong_top1_track_counts": {
            "rerankable": dict(wrong_track_rerankable.most_common()),
            "recall_miss": dict(wrong_track_miss.most_common()),
        },
        "failure_tag_counts": {
            "rerankable": dict(tags_rerankable.most_common()),
            "recall_miss": dict(tags_miss.most_common()),
        },
        "score_margin_stats": {
            "correct_top1": _summary_stats(margins_correct),
            "rerankable_wrong_top1": _summary_stats(margins_rerankable),
            "recall_miss_wrong_top1": _summary_stats(margins_miss),
        },
        "l5_prob_stats": {
            "correct_top1": _summary_stats(l5p_correct),
            "rerankable_wrong_top1": _summary_stats(l5p_rerankable),
            "recall_miss_wrong_top1": _summary_stats(l5p_miss),
        },
        "rerankable_cases": rerankable_cases,
        "recall_miss_cases": recall_miss_cases,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Phase 0 RSI-Holdout Diagnostic Summary ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Track confusion (rerankable):", report["rerankable_track_confusion"], flush=True)
    print("Failure tags:", report["failure_tag_counts"], flush=True)
    print("Score margin stats:", json.dumps(report["score_margin_stats"], ensure_ascii=False), flush=True)
    print("L5 prob stats:", json.dumps(report["l5_prob_stats"], ensure_ascii=False), flush=True)
    print(f"Saved detailed diagnostic JSON -> {out_json}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rsi-pool", default="data/splits/rsi_train_pool.jsonl")
    ap.add_argument("--start", type=int, default=400)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--out-json", default="out/tmp/jev_phase0_rsi_holdout_diag.json")
    args = ap.parse_args()

    rsi_path = Path(args.rsi_pool)
    if not rsi_path.is_absolute():
        rsi_path = ROOT / rsi_path
    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    run_diagnostic(
        rsi_path,
        start=args.start,
        end=args.end,
        max_items=args.max_items,
        out_json=out_path,
    )


if __name__ == "__main__":
    main()
