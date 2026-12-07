"""Per-Reaction-Family 4-Way Error Analysis Report (#14, Tier-2 Dev Only).

Classifies every sample into mutually-exclusive diagnostic buckets:
  1. `joint_success`           : Top-1 hit + MechGate pass
  2. `mech_gate_false_reject`  : Top-1 hit + MechGate fail
  3. `top1_rank_error_in_top4` : Missed Top-1, hit in Top-4
  4. `rank_error_outside_top4` : Missed Top-4, hit in returned pool (L6 hard negative)
  5. `pool_miss_cond_error`    : Missed pool with empty/conflicting/low-confidence condition parse
  6. `pool_miss_generation_gap`: Missed pool despite clean condition parse

Strictly refuses Tier-3 `sealed_vault_v2` splits (#15).
Outputs `data/rsi_logs/error_analysis_<tag>.json` and `data/rsi_logs/error_analysis_<tag>.md`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways  # noqa: E402
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402


SUITE_MAP: dict[str, str] = {
    "suite_a": "blind_test_300.jsonl",
    "suite_b": "blind_suite_b_human_150.jsonl",
    "suite_c": "blind_suite_c_fukuyama_120.jsonl",
    "fukuyama120_with_cond": "blind_suite_c_fukuyama_120_with_cond.jsonl",
    "suite_d": "blind_suite_d_ome_200.jsonl",
    "suite_e": "blind_suite_e_synepd_150.jsonl",
    "nl_cond_bench": "nl_cond_bench.jsonl",
}

DEV918_SUITES: list[str] = ["suite_a", "suite_b", "fukuyama120_with_cond", "suite_d", "suite_e"]

FAMILIES: tuple[str, ...] = (
    "reductive_amination",
    "thiol_thio_reaction",
    "deprotection_hydrolysis",
    "cross_coupling_organometallic",
    "multistep_tandem",
    "acyl_substitution_condensation",
    "nucleophilic_substitution",
    "nucleophilic_addition",
    "elimination_dehydration",
    "cyclization_pericyclic",
    "rearrangement_isomerization",
    "redox_oxidation_reduction",
    "aromatic_substitution",
    "other",
)

OUTCOMES: tuple[str, ...] = (
    "joint_success",
    "mech_gate_false_reject",
    "top1_rank_error_in_top4",
    "rank_error_outside_top4",
    "pool_miss_cond_error",
    "pool_miss_generation_gap",
)


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return (smi or "").strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _target_set(row: dict[str, Any]) -> set[str]:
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


def _compose_condition_input(row: dict[str, Any]) -> str:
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


def _cand_matches(cand: Any, targets: set[str], in_set: set[str]) -> bool:
    pm = _canon(cand.major_product_smiles)
    if pm in targets:
        return True
    rxn = getattr(cand, "overall_rxn_smiles", "") or ""
    if ">>" in rxn:
        rhs = rxn.split(">>", 1)[1]
        for tok in rhs.split("."):
            ct = _canon(tok)
            if ct and ct not in in_set and ct in targets:
                return True
    return False


def _infer_reaction_family(
    row: dict[str, Any],
    cond_str: str,
    cond_prof: Any,
    targets: set[str],
) -> str:
    low = (cond_str or "").lower()
    tags = set(getattr(cond_prof, "detected_reagent_tags", []) or [])
    priors = list(getattr(cond_prof, "mechanism_family_priors", []) or [])
    parsed_json = getattr(cond_prof, "parsed_json", None) or {}
    step_seq = list(parsed_json.get("step_sequence") or []) if isinstance(parsed_json, dict) else []
    n_mech_steps = int(row.get("n_mech_steps") or 0)

    subs = [s for s in row.get("substrate_smiles", []) if s]
    sub_mols = [Chem.MolFromSmiles(s) for s in subs if Chem.MolFromSmiles(s) is not None]
    tgt_smi = sorted(targets)[0] if targets else ""
    tgt_mol = Chem.MolFromSmiles(tgt_smi) if tgt_smi else None

    # 1. Reductive amination
    if any(k in low for k in ("nabh3cn", "nabh(oac)3", "reductive amination")) or (
        ("nabh4" in tags or "[bh4-]" in low or "[bh3-]c#n" in low)
        and any(m.HasSubstructMatch(Chem.MolFromSmarts("[#6]=[#8,#7]")) for m in sub_mols)
        and any(a.GetAtomicNum() == 7 for m in sub_mols for a in m.GetAtoms())
    ):
        return "reductive_amination"

    # 2. Thiol / thio reactions
    if any(k in low for k in ("lawesson", "p4s10", "p2s5", "tcdi", "sh", "thiol", "thio", "s=c(")) or any(
        a.GetAtomicNum() == 16 and not a.GetIsAromatic()
        for m in (sub_mols + ([tgt_mol] if tgt_mol is not None else []))
        for a in m.GetAtoms()
    ):
        if any(k in low for k in ("lawesson", "p4s10", "p2s5", "tcdi", "thiol", "s-")) or (
            tgt_mol is not None
            and any(a.GetAtomicNum() == 16 for a in tgt_mol.GetAtoms())
            != any(a.GetAtomicNum() == 16 for m in sub_mols for a in m.GetAtoms())
        ):
            return "thiol_thio_reaction"

    # 3. Cross-coupling / organometallic (Pd, Cu, Ni, Sn, B, Mg, Li, Sm, Ti)
    if any(
        k in low
        for k in (
            "pd", "cui", "cu(", "ni(", "smi2", "bu3snh", "mgbr", "mgcl", "mgi",
            "buli", "meli", "suzuki", "heck", "sonogashira", "stille", "buchwald", "grignard",
        )
    ) or "aromatic_substitution_or_coupling" in priors[:1]:
        return "cross_coupling_organometallic"

    # 4. Deprotection / hydrolysis
    if any(t in tags for t in ("desilylation", "boc_deprotection")) or any(
        k in low for k in ("tbaf", "tfa", "deprotect", "hydroly", "me3sii", "tmsi", "脱保护", "水解")
    ) or "deprotection_or_hydrolysis" in priors[:1]:
        return "deprotection_hydrolysis"

    # 5. Multi-step tandem (explicit multi-step conditions or >= 5 mech steps)
    if len(step_seq) >= 2 or re.search(r"(?:^|[;\n])\s*2[).]", cond_str or "") or n_mech_steps >= 5:
        return "multistep_tandem"

    # 6. Specific mechanism priors & structural cues
    if priors:
        p0 = priors[0]
        mapping = {
            "acyl_substitution_condensation": "acyl_substitution_condensation",
            "nucleophilic_substitution": "nucleophilic_substitution",
            "nucleophilic_addition": "nucleophilic_addition",
            "elimination_dehydration": "elimination_dehydration",
            "cyclization_or_pericyclic": "cyclization_pericyclic",
            "rearrangement_isomerization": "rearrangement_isomerization",
            "redox_hydrogenation_oxidation": "redox_oxidation_reduction",
            "aromatic_substitution_or_coupling": "aromatic_substitution",
        }
        if p0 in mapping:
            return mapping[p0]

    # 7. Structural diff heuristics
    if sub_mols and tgt_mol is not None:
        sub_rings = sum(m.GetRingInfo().NumRings() for m in sub_mols)
        tgt_rings = tgt_mol.GetRingInfo().NumRings()
        if tgt_rings > sub_rings:
            return "cyclization_pericyclic"
        sub_unsat = sum(1 for m in sub_mols for b in m.GetBonds() if not b.GetIsAromatic() and b.GetBondTypeAsDouble() >= 1.9)
        tgt_unsat = sum(1 for b in tgt_mol.GetBonds() if not b.GetIsAromatic() and b.GetBondTypeAsDouble() >= 1.9)
        sub_h = sum(m.GetNumHeavyAtoms() for m in sub_mols)
        tgt_h = tgt_mol.GetNumHeavyAtoms()
        if any(t in tags for t in ("nabh4", "lialh4", "hydroboration", "hydrogenation", "peroxyacid", "pcc", "dmp", "kmno4", "chromic", "ozonolysis")):
            return "redox_oxidation_reduction"
        if getattr(cond_prof, "has_oxidant", False) or getattr(cond_prof, "has_reductant", False):
            return "redox_oxidation_reduction"
        if any(t in tags for t in ("amide_coupling", "ac2o", "acyl_chloride", "mitsunobu")):
            return "acyl_substitution_condensation"
        if tgt_unsat > sub_unsat and tgt_h <= sub_h:
            return "elimination_dehydration"
        if len(sub_mols) == 1 and tgt_h == sub_h:
            return "rearrangement_isomerization"
        if any(m.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=[OX1])[#7,#8,Cl,Br]")) for m in sub_mols):
            return "acyl_substitution_condensation"
        if any(m.HasSubstructMatch(Chem.MolFromSmarts("[#6X4][F,Cl,Br,I]")) for m in sub_mols):
            return "nucleophilic_substitution"
        if any(m.HasSubstructMatch(Chem.MolFromSmarts("[#6]=[#8,#7]")) for m in sub_mols):
            return "nucleophilic_addition"
    return "other"


def _is_condition_error(cond_str: str, cond_prof: Any) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    raw = (cond_str or "").strip()
    if not raw:
        reasons.append("empty_condition")
        return True, reasons
    parsed_json = getattr(cond_prof, "parsed_json", None) or {}
    conf = float(getattr(cond_prof, "condition_confidence", 1.0))
    conflicts = list(parsed_json.get("conflicts") or []) if isinstance(parsed_json, dict) else []
    if conflicts:
        reasons.extend(conflicts)
    if conf < 0.65:
        reasons.append(f"low_conf:{conf:.2f}")
    act = list(getattr(cond_prof, "active_reagent_smiles", []) or [])
    cat = list(getattr(cond_prof, "catalyst_smiles", []) or [])
    if not act and not cat and not any(
        k in raw.lower() for k in ("heat", "reflux", "hv", "uv", "°c", "加热", "回流", "光照")
    ):
        reasons.append("unparsed_reagent_text")
    return bool(reasons), reasons


def _extract_missed_reagent_tokens(cond_str: str, cond_prof: Any) -> list[str]:
    act = list(getattr(cond_prof, "active_reagent_smiles", []) or [])
    cat = list(getattr(cond_prof, "catalyst_smiles", []) or [])
    if act or cat:
        return []
    toks: list[str] = []
    for raw_tok in re.split(r"[,;\n]+", cond_str or ""):
        t = re.sub(r"^\s*\d+[).]\s*", "", raw_tok).strip()
        if not t or len(t) > 40:
            continue
        low = t.lower()
        if low in ("rt", "reflux", "heat", "h2o", "meoh", "etoh", "thf", "ch2cl2", "dcm", "dmf", "dmso", "toluene", "et2o", "acetone"):
            continue
        if re.search(r"^\d+\s*°?c$", low):
            continue
        toks.append(t)
    return toks


def _render_markdown(report: dict[str, Any]) -> str:
    ov = report["overall"]
    lines = [
        f"# Error Analysis Report (`{report['tag']}`)",
        "",
        f"- **Suites**: {', '.join(report['suites'])}",
        f"- **Condition Mode**: `{report['cond_mode']}` | **Beam Search Only**: `{report['beam_search_only']}`",
        f"- **Samples**: {ov['n']} | **Elapsed**: {ov['elapsed_s']}s",
        f"- **Pool Recall**: {ov['pool_hit']}/{ov['n']} (**{ov['pool_hit_pct']:.2f}%**)",
        f"- **Top-4**: {ov['top4']}/{ov['n']} (**{ov['top4_pct']:.2f}%**)",
        f"- **Top-1**: {ov['top1']}/{ov['n']} (**{ov['top1_pct']:.2f}%**)",
        f"- **MechGate**: {ov['mech_gate']}/{ov['n']} (**{ov['mech_gate_pct']:.2f}%**)",
        f"- **MechPlausibility AUROC**: {ov.get('mech_plausibility_auroc', 0.0):.4f} "
        f"(hit_mean={ov.get('mech_plausibility_top1_hit_mean', 0.0):.4f}, miss_mean={ov.get('mech_plausibility_top1_miss_mean', 0.0):.4f})",
        f"- **Top-1 Calibration**: ECE={ov.get('top1_calibrated_ece', 0.0):.4f} | Brier={ov.get('top1_brier_score', 0.0):.4f}",
        "",
        "## Outcome Breakdown",
        "",
        "| Outcome Bucket | Count | Share (%) |",
        "| --- | ---: | ---: |",
    ]
    for k in OUTCOMES:
        cnt = ov["outcomes"][k]
        pct = 100.0 * cnt / max(1, ov["n"])
        lines.append(f"| `{k}` | {cnt} | {pct:.2f}% |")

    lines.extend(
        [
            "",
            "## Per-Reaction-Family Breakdown",
            "",
            "| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fam, fd in report["by_family"].items():
        if fd["n"] == 0:
            continue
        oc = fd["outcomes"]
        lines.append(
            f"| `{fam}` | {fd['n']} | {fd['pool_hit_pct']:.1f}% | {fd['top4_pct']:.1f}% | {fd['top1_pct']:.1f}% | "
            f"{oc['joint_success']} | {oc['mech_gate_false_reject']} | {oc['top1_rank_error_in_top4']} | "
            f"{oc['rank_error_outside_top4']} | {oc['pool_miss_cond_error']} | {oc['pool_miss_generation_gap']} |"
        )

    lines.extend(["", "## Top Condition Conflicts / Missed Reagent Motifs", ""])
    if report["top_condition_conflicts"]:
        lines.append("### Condition Conflicts")
        for k, v in report["top_condition_conflicts"][:15]:
            lines.append(f"- `{k}`: {v}")
        lines.append("")
    if report["top_unparsed_reagent_motifs"]:
        lines.append("### Unparsed Reagent Tokens on Pool Misses")
        for k, v in report["top_unparsed_reagent_motifs"][:20]:
            lines.append(f"- `{k}`: {v}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="fukuyama120_with_cond", help="Comma-separated Tier-2 suite names or 'dev918'")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cond-mode", choices=["deterministic", "auto", "off"], default="deterministic")
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--beam-search-only", dest="beam_search_only", action="store_true", default=True)
    ap.add_argument("--no-beam-search-only", dest="beam_search_only", action="store_false")
    args = ap.parse_args()

    if args.suites.strip().lower() == "dev918":
        suite_keys = list(DEV918_SUITES)
    else:
        suite_keys = [s.strip() for s in args.suites.split(",") if s.strip()]

    splits_dir = ROOT / "data" / "splits"
    suite_paths: list[tuple[str, Path]] = []
    for sk in suite_keys:
        if "sealed_vault" in sk.lower() or "vault_" in sk.lower():
            raise SystemExit(f"REFUSED: Tier-3 sealed_vault_v2 suite '{sk}' is forbidden for error analysis (#15).")
        fname = SUITE_MAP.get(sk, sk)
        p = Path(fname) if Path(fname).is_absolute() else (splits_dir / fname)
        if "sealed_vault_v2" in str(p.resolve()).lower():
            raise SystemExit(f"REFUSED: Path inside sealed_vault_v2 is forbidden (#15): {p}")
        if not p.exists():
            raise SystemExit(f"Suite file not found: {p}")
        suite_paths.append((sk, p))

    os.environ["ORGCHEM_LLM_COND_PARSER"] = args.cond_mode
    use_llm_flag: bool | None = False if args.cond_mode == "off" else None

    out_dir = ROOT / "data" / "rsi_logs"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    fam_buckets: dict[str, dict[str, Any]] = {
        f: {
            "n": 0,
            "produced": 0,
            "pool_hit": 0,
            "top4": 0,
            "top1": 0,
            "mech_gate": 0,
            "outcomes": {o: 0 for o in OUTCOMES},
        }
        for f in FAMILIES
    }
    ov_outcomes: Counter[str] = Counter({o: 0 for o in OUTCOMES})
    conflict_counter: Counter[str] = Counter()
    unparsed_motif_counter: Counter[str] = Counter()
    sample_records: list[dict[str, Any]] = []

    tot_n = tot_prod = tot_pool = tot_t4 = tot_t1 = tot_mg = 0

    with suppress_rdkit_warnings():
        for sk, sp in suite_paths:
            rows = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
            if args.max_items > 0:
                rows = rows[: args.max_items]
            for row in rows:
                subs = [s for s in row.get("substrate_smiles", []) if s]
                targets = _target_set(row)
                if not subs or not targets:
                    continue
                rct_smi = ".".join(subs)
                cond_str = _compose_condition_input(row)
                in_set = {_canon(s) for s in subs}

                cond_prof = None
                try:
                    _, cond_prof, cands = predict_substrate_reaction_pathways(
                        rct_smi,
                        cond_str,
                        beam_search_only=args.beam_search_only,
                        use_llm_condition_parser=use_llm_flag,
                    )
                except Exception:
                    cands = []

                fam = _infer_reaction_family(row, cond_str, cond_prof, targets)
                fb = fam_buckets[fam]
                tot_n += 1
                fb["n"] += 1

                if cands:
                    tot_prod += 1
                    fb["produced"] += 1

                hit1 = bool(cands) and _cand_matches(cands[0], targets, in_set)
                hit4 = bool(cands) and any(_cand_matches(c, targets, in_set) for c in cands[:4])
                hit_pool = bool(cands) and any(_cand_matches(c, targets, in_set) for c in cands)

                ok_m = False
                mp_score = 0.0
                cal_prob = 0.0
                if cands:
                    try:
                        audit_rep = audit_predicted_pathway(cands[0])
                        ok_m = bool(audit_rep.passed_strict_gate)
                        mp_score = float(getattr(cands[0], "mech_plausibility_score", 0.0) or audit_rep.mech_plausibility_score or 0.0)
                    except Exception:
                        ok_m = False
                    cal_prob = float(getattr(cands[0], "calibrated_prob", 0.0) or getattr(cands[0], "jev_plausibility", 0.0) or mp_score or 0.0)

                if hit_pool:
                    tot_pool += 1
                    fb["pool_hit"] += 1
                if hit4:
                    tot_t4 += 1
                    fb["top4"] += 1
                if hit1:
                    tot_t1 += 1
                    fb["top1"] += 1
                if ok_m:
                    tot_mg += 1
                    fb["mech_gate"] += 1

                cond_err, cond_reasons = _is_condition_error(cond_str, cond_prof)
                for cr in cond_reasons:
                    conflict_counter[cr] += 1

                if hit1 and ok_m:
                    outcome = "joint_success"
                elif hit1 and not ok_m:
                    outcome = "mech_gate_false_reject"
                elif hit4:
                    outcome = "top1_rank_error_in_top4"
                elif hit_pool:
                    outcome = "rank_error_outside_top4"
                elif cond_err:
                    outcome = "pool_miss_cond_error"
                    for tok in _extract_missed_reagent_tokens(cond_str, cond_prof):
                        unparsed_motif_counter[tok] += 1
                else:
                    outcome = "pool_miss_generation_gap"

                ov_outcomes[outcome] += 1
                fb["outcomes"][outcome] += 1

                sample_records.append(
                    {
                        "suite": sk,
                        "id": row.get("id", ""),
                        "family": fam,
                        "outcome": outcome,
                        "hit1": hit1,
                        "hit4": hit4,
                        "hit_pool": hit_pool,
                        "mech_gate": ok_m,
                        "mech_plausibility": round(mp_score, 4),
                        "calibrated_prob": round(cal_prob, 4),
                        "n_cands": len(cands),
                        "cond_reasons": cond_reasons,
                        "conditions": cond_str,
                        "pred_top1": cands[0].major_product_smiles if cands else "",
                        "targets": sorted(targets),
                    }
                )

    elapsed = round(time.perf_counter() - t0, 1)
    by_family_out: dict[str, Any] = {}
    for fam in FAMILIES:
        fb = fam_buckets[fam]
        n_f = max(1, fb["n"])
        by_family_out[fam] = {
            **fb,
            "pool_hit_pct": round(100.0 * fb["pool_hit"] / n_f, 2),
            "top4_pct": round(100.0 * fb["top4"] / n_f, 2),
            "top1_pct": round(100.0 * fb["top1"] / n_f, 2),
            "mech_gate_pct": round(100.0 * fb["mech_gate"] / n_f, 2),
        }

    # Exact Mann-Whitney U AUROC for MechanismPlausibilityScore & 10-bin ECE / Brier for Top-1 calibration (#13)
    hit_mp = [float(r["mech_plausibility"]) for r in sample_records if r["hit1"]]
    miss_mp = [float(r["mech_plausibility"]) for r in sample_records if not r["hit1"]]
    if hit_mp and miss_mp:
        wins = 0.0
        for h_v in hit_mp:
            for m_v in miss_mp:
                if h_v > m_v:
                    wins += 1.0
                elif h_v == m_v:
                    wins += 0.5
        mp_auroc = wins / float(len(hit_mp) * len(miss_mp))
    else:
        mp_auroc = 0.5
    mp_hit_mean = (sum(hit_mp) / len(hit_mp)) if hit_mp else 0.0
    mp_miss_mean = (sum(miss_mp) / len(miss_mp)) if miss_mp else 0.0

    brier_sum = 0.0
    ece_sum = 0.0
    if sample_records:
        probs_y = [(float(r["calibrated_prob"]), 1.0 if r["hit1"] else 0.0) for r in sample_records]
        brier_sum = sum((p - y) ** 2 for p, y in probs_y) / float(len(probs_y))
        for b in range(10):
            lo, hi = b / 10.0, (b + 1) / 10.0
            in_b = [(p, y) for p, y in probs_y if (p >= lo and (p < hi if b < 9 else p <= hi))]
            if in_b:
                acc_b = sum(y for _, y in in_b) / float(len(in_b))
                conf_b = sum(p for p, _ in in_b) / float(len(in_b))
                ece_sum += (float(len(in_b)) / float(len(probs_y))) * abs(acc_b - conf_b)

    overall = {
        "n": tot_n,
        "produced": tot_prod,
        "pool_hit": tot_pool,
        "pool_hit_pct": round(100.0 * tot_pool / max(1, tot_n), 2),
        "top4": tot_t4,
        "top4_pct": round(100.0 * tot_t4 / max(1, tot_n), 2),
        "top1": tot_t1,
        "top1_pct": round(100.0 * tot_t1 / max(1, tot_n), 2),
        "mech_gate": tot_mg,
        "mech_gate_pct": round(100.0 * tot_mg / max(1, tot_n), 2),
        "mech_plausibility_top1_hit_mean": round(mp_hit_mean, 4),
        "mech_plausibility_top1_miss_mean": round(mp_miss_mean, 4),
        "mech_plausibility_auroc": round(mp_auroc, 4),
        "top1_calibrated_ece": round(ece_sum, 4),
        "top1_brier_score": round(brier_sum, 4),
        "outcomes": dict(ov_outcomes),
        "elapsed_s": elapsed,
    }

    report = {
        "tag": args.tag,
        "suites": suite_keys,
        "cond_mode": args.cond_mode,
        "beam_search_only": args.beam_search_only,
        "overall": overall,
        "by_family": by_family_out,
        "top_condition_conflicts": conflict_counter.most_common(25),
        "top_unparsed_reagent_motifs": unparsed_motif_counter.most_common(30),
        "samples": sample_records,
    }

    json_path = out_dir / f"error_analysis_{args.tag}.json"
    md_path = out_dir / f"error_analysis_{args.tag}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")

    print(
        f"[{args.tag}] N={tot_n} | Pool={tot_pool}/{tot_n} ({overall['pool_hit_pct']:.2f}%) | "
        f"Top-4={tot_t4}/{tot_n} ({overall['top4_pct']:.2f}%) | "
        f"Top-1={tot_t1}/{tot_n} ({overall['top1_pct']:.2f}%) | "
        f"MechGate={overall['mech_gate_pct']:.2f}% | {elapsed:.1f}s"
    )
    print(f"Outcomes: {dict(ov_outcomes)}")
    print(f"Saved -> {json_path} and {md_path}")


if __name__ == "__main__":
    main()
