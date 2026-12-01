"""Controlled evaluation on Fukuyama-120 with restored original conditions text.

Compares 3 modes on the exact same 120 mechanisms from `blind_suite_c_fukuyama_120.jsonl`,
without modifying the original sealed blind split:
  1. `no_cond_baseline`     : Original blind suite inputs (`reagent_smiles` only; 78.3% empty)
  2. `deterministic_with_cond`: Restored full `conditions` parsed by deterministic rules
  3. `qwen3_lora_with_cond` : Restored full `conditions` parsed by Qwen3-4B QLoRA

Outputs:
  - `data/splits/blind_suite_c_fukuyama_120_with_cond.jsonl`
  - `out/tmp/fukuyama120_cond_cache_{mode}.jsonl`
  - `data/rsi_logs/eval_fukuyama120_with_cond_comparison.json`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

from rdkit import Chem, RDLogger
from scipy.stats import binomtest

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways  # noqa: E402
from orgchem_mech.chem.llm_condition_parser import (  # noqa: E402
    deterministic_condition_parse,
    get_llm_condition_parser,
    unload_llm_condition_parser,
    validate_and_canonicalize_condition_json,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402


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
    mh = max((Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0) for s in pool)
    return {
        s
        for s in pool
        if (Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0) >= max(1, mh - 2)
    }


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


def _mcnemar_and_bootstrap(
    base_hits: list[int],
    cand_hits: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(base_hits)
    n01 = sum(1 for b, c in zip(base_hits, cand_hits) if b == 0 and c == 1)
    n10 = sum(1 for b, c in zip(base_hits, cand_hits) if b == 1 and c == 0)
    disc = n01 + n10
    p_val = float(binomtest(n01, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    delta = 100.0 * (sum(cand_hits) - sum(base_hits)) / max(1, n)

    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        deltas.append(100.0 * sum(cand_hits[i] - base_hits[i] for i in idxs) / max(1, n))
    deltas.sort()
    return {
        "n": n,
        "base_pct": round(100.0 * sum(base_hits) / max(1, n), 2),
        "cand_pct": round(100.0 * sum(cand_hits) / max(1, n), 2),
        "delta_pp": round(delta, 2),
        "n01_gained": n01,
        "n10_lost": n10,
        "mcnemar_p": round(p_val, 6),
        "bootstrap_95ci_pp": [round(deltas[int(0.025 * n_boot)], 2), round(deltas[int(0.975 * n_boot)], 2)],
    }


def _extract_full_conditions(mech_data: dict[str, Any]) -> str:
    """Extract complete, non-truncated conditions across all steps/reactions."""
    reactions = mech_data.get("reactions") or []
    step_groups: dict[str, list[str]] = defaultdict(list)
    step_order: list[str] = []

    for r_idx, rxn in enumerate(reactions):
        conds = rxn.get("conditions") or []
        for c in conds:
            txt = str(c.get("text", "")).strip()
            if not txt:
                continue
            rstep = str(c.get("reaction_step", "")).strip()
            if rstep and rstep.lower() != "none":
                key = f"{r_idx}:{rstep}" if len(reactions) > 1 else rstep
            else:
                key = str(r_idx + 1) if len(reactions) > 1 else "1"
            if key not in step_groups:
                step_order.append(key)
            if txt not in step_groups[key]:
                step_groups[key].append(txt)

    if not step_order:
        return ""
    if len(step_order) == 1:
        return ", ".join(step_groups[step_order[0]])
    parts = []
    for i, key in enumerate(step_order, start=1):
        parts.append(f"{i}) {', '.join(step_groups[key])}")
    return "; ".join(parts)


def build_fukuyama120_with_cond_split() -> list[dict[str, Any]]:
    src_path = ROOT / "data" / "splits" / "blind_suite_c_fukuyama_120.jsonl"
    out_path = ROOT / "data" / "splits" / "blind_suite_c_fukuyama_120_with_cond.jsonl"
    mech_root = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms"

    rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    enriched: list[dict[str, Any]] = []
    for r in rows:
        cid = str(r["id"]).replace("BLIND_C_", "")
        m_data = json.loads((mech_root / cid / "mechanism.json").read_text(encoding="utf-8"))
        rxn_path = mech_root / cid / "rxn.json"
        n_steps = 0
        if rxn_path.exists():
            n_steps = len(json.loads(rxn_path.read_text(encoding="utf-8")).get("mechanism_rxn") or [])
        cond_text = _extract_full_conditions(m_data)
        enriched.append(
            {
                "id": r["id"],
                "track": "blind_suite_c_fukuyama_120_with_cond",
                "tier": cid[0],
                "n_mech_steps": n_steps,
                "substrate_smiles": list(r.get("substrate_smiles", [])),
                "reagent_smiles": list(r.get("reagent_smiles", [])),
                "conditions": cond_text,
                "answer_product_smiles": list(r.get("answer_product_smiles", [])),
            }
        )

    out_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in enriched) + "\n",
        encoding="utf-8",
    )
    non_empty = sum(1 for x in enriched if x["conditions"])
    print(f"Wrote {out_path} ({len(enriched)} rows, non-empty conditions={non_empty}/{len(enriched)})", flush=True)
    return enriched


def _merge_reagent_smiles(
    parsed_dict: dict[str, Any],
    reagent_smiles: list[str],
    raw_conditions: str,
) -> dict[str, Any]:
    if not reagent_smiles:
        return parsed_dict
    merged = dict(parsed_dict)
    cur_act = list(merged.get("active_reagent_smiles") or [])
    cur_set = {_canon(s) for s in cur_act if s}
    # Preserve existing curated SMILES reagents first if absent
    extras = []
    for rs in reagent_smiles:
        cs = _canon(rs)
        if cs and cs not in cur_set:
            extras.append(cs)
            cur_set.add(cs)
    if extras:
        merged["active_reagent_smiles"] = extras + cur_act
    res = validate_and_canonicalize_condition_json(
        merged,
        raw_conditions,
        source=str(merged.get("source") or "external_json"),
        merge_deterministic=False,
    )
    return res.to_dict()


def _parse_conditions_for_mode(
    rows: list[dict[str, Any]],
    mode: str,
    *,
    refresh_cache: bool,
) -> dict[str, dict[str, Any]]:
    if mode == "no_cond_baseline":
        return {}

    short = "deterministic" if mode == "deterministic_with_cond" else "qwen3_lora"
    cache_path = ROOT / "out" / "tmp" / f"fukuyama120_cond_cache_{short}.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if cache_path.exists() and not refresh_cache:
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[str(obj["id"])] = obj["parsed"]

    if mode == "deterministic_with_cond":
        for r in rows:
            rid = str(r["id"])
            if rid not in existing:
                rct = ".".join(r.get("substrate_smiles", []))
                existing[rid] = deterministic_condition_parse(r.get("conditions", ""), rct).to_dict()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            "\n".join(json.dumps({"id": r["id"], "parsed": existing[str(r["id"])]}, ensure_ascii=False) for r in rows)
            + "\n",
            encoding="utf-8",
        )
        return existing

    # qwen3_lora_with_cond
    os.environ.pop("ORGCHEM_LLM_COND_ADAPTER", None)
    missing = [r for r in rows if str(r["id"]) not in existing]
    if missing:
        parser = get_llm_condition_parser()
        if parser is None:
            raise SystemExit("Qwen3 condition parser model not found!")
        print(f"Parsing {len(missing)}/{len(rows)} Fukuyama conditions with {parser.source_tag}...", flush=True)
        t0 = time.perf_counter()
        bsz = 8
        for start in range(0, len(missing), bsz):
            chunk = missing[start : start + bsz]
            pairs = [(r.get("conditions", ""), ".".join(r.get("substrate_smiles", []))) for r in chunk]
            res_list = parser.parse_batch(pairs, batch_size=bsz, max_new_tokens=260)
            for r, res in zip(chunk, res_list):
                existing[str(r["id"])] = res.to_dict()
            print(f"  [LLM Parse] {min(len(missing), start + bsz)}/{len(missing)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            "\n".join(json.dumps({"id": r["id"], "parsed": existing[str(r["id"])]}, ensure_ascii=False) for r in rows)
            + "\n",
            encoding="utf-8",
        )
        unload_llm_condition_parser()
        print(f"Unloaded LLM parser cleanly ({time.perf_counter()-t0:.1f}s).", flush=True)

    return {str(r["id"]): existing[str(r["id"])] for r in rows}


def _evaluate_mode(
    rows: list[dict[str, Any]],
    mode: str,
    parsed_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = len(rows)
    produced = top1 = top4 = mech_pass = joint = 0
    tier_stats: dict[str, dict[str, int]] = {t: {"n": 0, "top1": 0, "top4": 0, "mech_gate": 0} for t in ("A", "B", "C")}
    per_item: list[dict[str, Any]] = []
    json_ok = 0

    with suppress_rdkit_warnings():
        for idx, row in enumerate(rows, start=1):
            rid = str(row["id"])
            tier = str(row.get("tier", "?"))
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            targets = _target_set(row)
            rct_smi = ".".join(subs)
            in_set = {_canon(s) for s in subs}

            cond_json: dict[str, Any] | None = None
            cond_text = ""
            if mode == "no_cond_baseline":
                cond_text = ".".join(reags)
            else:
                raw_p = parsed_map.get(rid, {})
                if raw_p and not str(raw_p.get("source", "")).endswith("_fallback"):
                    json_ok += 1
                cond_text = row.get("conditions", "") or ".".join(reags)
                cond_json = _merge_reagent_smiles(raw_p, reags, cond_text) if raw_p else None

            try:
                _, _, cands = predict_substrate_reaction_pathways(
                    rct_smi,
                    cond_text,
                    beam_search_only=True,
                    condition_json=cond_json,
                    use_llm_condition_parser=False,
                )
            except Exception:
                cands = []

            if cands:
                produced += 1
                hit1 = int(_cand_matches(cands[0], targets, in_set))
                hit4 = int(any(_cand_matches(c, targets, in_set) for c in cands[:4]))
                try:
                    ok_m = int(bool(audit_predicted_pathway(cands[0]).passed_strict_gate))
                except Exception:
                    ok_m = 0
                pred_top1 = _canon(cands[0].major_product_smiles)
            else:
                hit1 = hit4 = ok_m = 0
                pred_top1 = ""

            top1 += hit1
            top4 += hit4
            mech_pass += ok_m
            if hit1 and ok_m:
                joint += 1
            if tier in tier_stats:
                tier_stats[tier]["n"] += 1
                tier_stats[tier]["top1"] += hit1
                tier_stats[tier]["top4"] += hit4
                tier_stats[tier]["mech_gate"] += ok_m

            per_item.append(
                {
                    "id": rid,
                    "tier": tier,
                    "n_mech_steps": row.get("n_mech_steps", 0),
                    "conditions": row.get("conditions", ""),
                    "orig_reagent_smiles": reags,
                    "parsed_l5_reagents": (cond_json or {}).get("l5_reagent_smiles", ""),
                    "ground_truth": sorted(targets),
                    "pred_top1": pred_top1,
                    "top1": hit1,
                    "top4": hit4,
                    "mech_gate": ok_m,
                }
            )
            if idx % 40 == 0 or idx == n:
                print(f"  [{mode}] {idx}/{n} Top1={top1}/{idx} Top4={top4}/{idx} ({time.perf_counter()-t0:.1f}s)", flush=True)

    tier_summary = {}
    for t, d in tier_stats.items():
        tn = max(1, d["n"])
        tier_summary[t] = {
            **d,
            "top1_pct": round(100.0 * d["top1"] / tn, 2),
            "top4_pct": round(100.0 * d["top4"] / tn, 2),
            "mech_gate_pct": round(100.0 * d["mech_gate"] / tn, 2),
        }

    return {
        "mode": mode,
        "n": n,
        "produced": produced,
        "top1": top1,
        "top1_pct": round(100.0 * top1 / max(1, n), 2),
        "top4": top4,
        "top4_pct": round(100.0 * top4 / max(1, n), 2),
        "mech_gate": mech_pass,
        "mech_gate_pct": round(100.0 * mech_pass / max(1, n), 2),
        "joint": joint,
        "joint_pct": round(100.0 * joint / max(1, n), 2),
        "json_valid_pct": round(100.0 * json_ok / max(1, n), 2) if mode != "no_cond_baseline" else None,
        "tier_breakdown": tier_summary,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "items": per_item,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["no_cond_baseline", "deterministic_with_cond", "qwen3_lora_with_cond"],
    )
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--out", default="data/rsi_logs/eval_fukuyama120_with_cond_comparison.json")
    args = ap.parse_args()

    rows = build_fukuyama120_with_cond_split()

    # Parse all requested LLM/deterministic caches first so LLM is unloaded cleanly before Phase 1
    parsed_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in args.modes:
        parsed_by_mode[mode] = _parse_conditions_for_mode(rows, mode, refresh_cache=args.refresh_cache)

    mode_reports: dict[str, dict[str, Any]] = {}
    for mode in args.modes:
        print(f"\n=== Evaluating Fukuyama-120 [{mode}] ===", flush=True)
        mode_reports[mode] = _evaluate_mode(rows, mode, parsed_by_mode[mode])

    sig: dict[str, Any] = {}
    if "no_cond_baseline" in mode_reports:
        b_t1 = [x["top1"] for x in mode_reports["no_cond_baseline"]["items"]]
        b_t4 = [x["top4"] for x in mode_reports["no_cond_baseline"]["items"]]
        for mode, rep in mode_reports.items():
            if mode == "no_cond_baseline":
                continue
            c_t1 = [x["top1"] for x in rep["items"]]
            c_t4 = [x["top4"] for x in rep["items"]]
            sig[mode] = {
                "top1": _mcnemar_and_bootstrap(b_t1, c_t1),
                "top4": _mcnemar_and_bootstrap(b_t4, c_t4),
            }

    gained_cases: list[dict[str, Any]] = []
    lost_cases: list[dict[str, Any]] = []
    if "no_cond_baseline" in mode_reports and "qwen3_lora_with_cond" in mode_reports:
        b_items = mode_reports["no_cond_baseline"]["items"]
        q_items = mode_reports["qwen3_lora_with_cond"]["items"]
        for bi, qi in zip(b_items, q_items):
            if bi["top1"] == 0 and qi["top1"] == 1:
                gained_cases.append(qi)
            elif bi["top1"] == 1 and qi["top1"] == 0:
                lost_cases.append({"id": qi["id"], "tier": qi["tier"], "conditions": qi["conditions"], "base_pred": bi["pred_top1"], "qwen_pred": qi["pred_top1"], "ground_truth": qi["ground_truth"]})

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "blind_suite_c_fukuyama_120_with_cond",
        "n": len(rows),
        "summary": {
            m: {k: v for k, v in rep.items() if k != "items"}
            for m, rep in mode_reports.items()
        },
        "significance_vs_no_cond_baseline": sig,
        "qwen3_lora_gained_top1_cases": gained_cases,
        "qwen3_lora_lost_top1_cases": lost_cases,
        "per_mode_items": {m: rep["items"] for m, rep in mode_reports.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Summary ===\n{json.dumps(payload['summary'], indent=2, ensure_ascii=False)}")
    print(f"Significance: {json.dumps(sig, indent=2, ensure_ascii=False)}")
    print(f"Gained Top-1 cases ({len(gained_cases)}): {[c['id'] for c in gained_cases]}")
    print(f"Lost Top-1 cases ({len(lost_cases)}): {[c['id'] for c in lost_cases]}")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
