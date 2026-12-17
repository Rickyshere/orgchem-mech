"""Evaluate Pre-Phase-1 Condition-to-JSON Parser + Phase 1 Pipeline on `NL-Cond-Bench` (n=180).

Supports modes:
  - `baseline`       : Original Phase 1 (`use_llm_condition_parser=False`)
  - `deterministic`  : Rule/lexicon-only Condition JSON -> Phase 1
  - `qwen3_zeroshot` : Qwen3-4B (4-bit NF4, zero-shot) -> Condition JSON -> Phase 1
  - `qwen3_lora`     : Qwen3-4B + QLoRA adapter -> Condition JSON -> Phase 1

Reports:
  1. Intrinsic Condition-JSON accuracy on Tracks 1 & 2 (Reagent SMILES F1, ALPB solvent acc,
     15-Switch Macro-F1, Reagent Tag F1, Mechanism Prior Recall).
  2. End-to-End Phase 1 prediction accuracy (Top-1, Top-4, MechGate, Joint) across all 3 tracks
     in `pure` mode (plus optional `curated` mode on Track 1).
  3. Exact two-sided McNemar's test p-value & paired bootstrap 95% CI vs `--baseline-report`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any
import warnings

from rdkit import Chem, RDLogger
from scipy.stats import binomtest

if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem import llm_condition_parser as llm_cp  # noqa: E402
from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways  # noqa: E402
from orgchem_mech.chem.llm_condition_parser import (  # noqa: E402
    COND_JSON_SCHEMA,
    SWITCH_NAMES,
    deterministic_condition_parse,
    get_llm_condition_parser,
    unload_llm_condition_parser,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402

REPORT_FP_SCHEMA = "orgchem_mech.nl_cond_item_fp.v1"
CACHE_FP_SCHEMA = "orgchem_mech.nl_cond_cache_fp.v1"


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_item_fingerprints(row: dict[str, Any]) -> tuple[str, dict[str, str]]:
    components = {
        "substrate": [str(s) for s in (row.get("substrate_smiles") or [])],
        "conditions": str(row.get("conditions", "")),
        "answer": [str(s) for s in (row.get("answer_product_smiles") or [])],
        "track": str(row.get("track", "unknown")),
        "scoring_annotations": (
            {"expected_json": row["expected_json"]}
            if isinstance(row.get("expected_json"), dict)
            else {"expected_json": None}
        ),
    }
    field_fps = {k: _json_sha256(v) for k, v in components.items()}
    content_fp = _json_sha256({"schema": REPORT_FP_SCHEMA, "fields": components})
    return content_fp, field_fps


def _parse_input_fingerprint(row: dict[str, Any]) -> str:
    return _json_sha256(
        {
            "substrate_smiles": ".".join(str(s) for s in (row.get("substrate_smiles") or [])),
            "conditions": str(row.get("conditions", "")),
        }
    )


def _deterministic_code_fingerprint(recovery_model: str | None) -> str:
    parts: dict[str, Any] = {
        "llm_condition_parser_py": _file_sha256(Path(llm_cp.__file__)),
        "condition_text_py": _file_sha256(Path(llm_cp.__file__).with_name("condition_text.py")),
    }
    if recovery_model:
        rm_path = Path(recovery_model)
        if not rm_path.is_absolute():
            rm_path = ROOT / rm_path
        parts["condition_recovery_py"] = _file_sha256(Path(llm_cp.__file__).with_name("condition_recovery.py"))
        parts["recovery_model_path"] = str(recovery_model)
        parts["recovery_model_sha256"] = _file_sha256(rm_path)
    return _json_sha256(parts)


def _resolve_parse_config(
    *,
    parser_mode: str,
    adapter_dir: str | None,
    recovery_model: str | None,
    max_new_tokens: int,
) -> tuple[dict[str, Any], str]:
    if parser_mode == "deterministic":
        cfg: dict[str, Any] = {
            "parser_mode": "deterministic",
            "recovery_model": recovery_model or "",
            "code_sha256": _deterministic_code_fingerprint(recovery_model),
        }
        return cfg, _json_sha256(cfg)

    model_dir = os.environ.get("ORGCHEM_LLM_COND_MODEL", "").strip() or llm_cp.DEFAULT_QWEN3_MODEL_DIR
    eff_adapter = ""
    if parser_mode == "qwen3_lora":
        if adapter_dir:
            p = Path(adapter_dir).expanduser()
            if not p.is_absolute():
                p = ROOT / p
            eff_adapter = str(p)
        else:
            default_adp = ROOT / "models" / "qwen3_4b_cond_lora"
            if default_adp.exists() and (default_adp / "adapter_config.json").exists():
                eff_adapter = str(default_adp)

    model_path = Path(model_dir)
    adapter_info: dict[str, Any] | None = None
    if eff_adapter:
        ap_dir = Path(eff_adapter)
        adapter_info = {
            "adapter_dir": eff_adapter,
            "adapter_config_sha256": _file_sha256(ap_dir / "adapter_config.json"),
            "adapter_weights_sha256": _file_sha256(ap_dir / "adapter_model.safetensors"),
        }

    cfg = {
        "parser_mode": parser_mode,
        "model": {
            "model_dir": model_dir,
            "config_sha256": _file_sha256(model_path / "config.json"),
            "tokenizer_config_sha256": _file_sha256(model_path / "tokenizer_config.json"),
        },
        "adapter": adapter_info,
        "prompt": {
            "cond_json_schema": COND_JSON_SCHEMA,
            "system_prompt": llm_cp.SYSTEM_PROMPT,
            "sample_chat_messages": llm_cp.build_condition_prompt("<SUB>", "<COND>"),
        },
        "decoding": {
            "do_sample": False,
            "max_new_tokens": int(max_new_tokens),
            "enable_thinking": False,
        },
        "reconcile_code_sha256": _deterministic_code_fingerprint(None),
    }
    return cfg, _json_sha256(cfg)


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
    return {s for s in pool if (Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0) >= max(1, mh - 2)}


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


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(gold)
    return 2.0 * p * r / (p + r)


def _mcnemar_and_bootstrap(
    base_hits: list[int],
    cand_hits: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    assert len(base_hits) == len(cand_hits)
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
        d = 100.0 * (sum(cand_hits[i] - base_hits[i] for i in idxs)) / max(1, n)
        deltas.append(d)
    deltas.sort()
    ci_lo = deltas[int(0.025 * n_boot)]
    ci_hi = deltas[int(0.975 * n_boot)]
    return {
        "n": n,
        "base_pct": round(100.0 * sum(base_hits) / max(1, n), 2),
        "cand_pct": round(100.0 * sum(cand_hits) / max(1, n), 2),
        "delta_pp": round(delta, 2),
        "n01_gained": n01,
        "n10_lost": n10,
        "mcnemar_p": round(p_val, 6),
        "bootstrap_95ci_pp": [round(ci_lo, 2), round(ci_hi, 2)],
    }


def _parse_all_conditions(
    rows: list[dict[str, Any]],
    *,
    parser_mode: str,
    adapter_dir: str | None,
    cache_path: Path,
    refresh_cache: bool,
    recovery_model: str | None = None,
    max_new_tokens: int = 260,
    cache_stats: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run Condition-to-JSON parsing (and unload LLM cleanly afterwards)."""
    stats: dict[str, Any] = {
        "cache_schema": CACHE_FP_SCHEMA,
        "parser_mode": parser_mode,
        "total": len(rows),
        "hits": 0,
        "recomputed": 0,
        "invalidated_missing_fingerprint": 0,
        "invalidated_config_mismatch": 0,
        "invalidated_input_mismatch": 0,
        "refresh_cache": bool(refresh_cache),
        "config_fingerprint": None,
    }
    if parser_mode == "baseline":
        if cache_stats is not None:
            cache_stats.update(stats)
        return {}

    _, config_fp = _resolve_parse_config(
        parser_mode=parser_mode,
        adapter_dir=adapter_dir,
        recovery_model=recovery_model,
        max_new_tokens=max_new_tokens,
    )
    stats["config_fingerprint"] = config_fp

    valid_cached: dict[str, dict[str, Any]] = {}
    missing_fp_count = 0
    config_mismatch_count = 0
    if cache_path.exists() and not refresh_cache:
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("id", ""))
            in_fp = obj.get("input_fingerprint")
            cfg_fp = obj.get("config_fingerprint")
            cache_fp = obj.get("cache_fingerprint")
            if not rid or not in_fp or not cfg_fp or not cache_fp or not isinstance(obj.get("parsed"), dict):
                missing_fp_count += 1
                continue
            expected_cache_fp = _json_sha256(
                {"schema": CACHE_FP_SCHEMA, "config_fp": config_fp, "input_fp": in_fp}
            )
            if cfg_fp != config_fp or cache_fp != expected_cache_fp:
                config_mismatch_count += 1
                continue
            valid_cached[rid] = obj

    if missing_fp_count > 0:
        warnings.warn(
            f"Ignoring {missing_fp_count} legacy condition cache entries missing content/config fingerprints.",
            UserWarning,
        )

    existing: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, Any]] = []
    input_fps: dict[str, str] = {}
    for r in rows:
        rid = str(r["id"])
        in_fp = _parse_input_fingerprint(r)
        input_fps[rid] = in_fp
        cached = valid_cached.get(rid)
        if cached is not None:
            if cached["input_fingerprint"] == in_fp:
                existing[rid] = cached["parsed"]
                stats["hits"] += 1
            else:
                stats["invalidated_input_mismatch"] += 1
                missing.append(r)
        else:
            missing.append(r)

    stats["invalidated_missing_fingerprint"] = missing_fp_count
    stats["invalidated_config_mismatch"] = config_mismatch_count
    stats["recomputed"] = len(missing)

    if parser_mode == "deterministic":
        if missing:
            parse = deterministic_condition_parse
            if recovery_model:
                from orgchem_mech.chem.condition_recovery import ReagentRecovery

                parse = ReagentRecovery.load(ROOT / recovery_model).parse
            for r in missing:
                rid = str(r["id"])
                sub_s = ".".join(r.get("substrate_smiles", []))
                existing[rid] = parse(r.get("conditions", ""), sub_s).to_dict()
    else:
        # LLM mode: qwen3_zeroshot or qwen3_lora
        if parser_mode == "qwen3_zeroshot":
            os.environ["ORGCHEM_LLM_COND_ADAPTER"] = "off"
        elif parser_mode == "qwen3_lora":
            if adapter_dir:
                os.environ["ORGCHEM_LLM_COND_ADAPTER"] = adapter_dir
            else:
                os.environ.pop("ORGCHEM_LLM_COND_ADAPTER", None)

        if missing:
            parser = get_llm_condition_parser()
            if parser is None:
                raise SystemExit("Qwen3 condition parser model not found!")
            print(f"Parsing {len(missing)}/{len(rows)} conditions with {parser.source_tag} (batched)...", flush=True)
            t0 = time.perf_counter()
            bsz = 8
            for start in range(0, len(missing), bsz):
                chunk = missing[start : start + bsz]
                pairs = [(r.get("conditions", ""), ".".join(r.get("substrate_smiles", []))) for r in chunk]
                parsed_chunk = parser.parse_batch(pairs, batch_size=bsz, max_new_tokens=max_new_tokens)
                for r, res in zip(chunk, parsed_chunk):
                    existing[str(r["id"])] = res.to_dict()
                done = min(len(missing), start + bsz)
                print(f"  [LLM Parse] {done}/{len(missing)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            unload_llm_condition_parser()
            print(f"Unloaded LLM parser to free VRAM ({time.perf_counter()-t0:.1f}s total).", flush=True)

    if missing or missing_fp_count or config_mismatch_count or not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for r in rows:
            rid = str(r["id"])
            in_fp = input_fps[rid]
            cache_fp = _json_sha256(
                {"schema": CACHE_FP_SCHEMA, "config_fp": config_fp, "input_fp": in_fp}
            )
            lines.append(
                json.dumps(
                    {
                        "id": r["id"],
                        "cache_schema": CACHE_FP_SCHEMA,
                        "config_fingerprint": config_fp,
                        "input_fingerprint": in_fp,
                        "cache_fingerprint": cache_fp,
                        "parsed": existing[rid],
                    },
                    ensure_ascii=False,
                )
            )
        cache_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if cache_stats is not None:
        cache_stats.update(stats)
    return {str(r["id"]): existing[str(r["id"])] for r in rows}


def _active_set(d: dict[str, Any]) -> set[str]:
    """Exclude spectator alkali ions in both aggregate and per-example comparisons."""
    return {_canon(s) for s in d.get('active_reagent_smiles') or [] if s} - {'[Na+]', '[K+]', '[Li+]'}


def _compute_intrinsic_metrics(rows: list[dict[str, Any]], parsed_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eval_rows = [r for r in rows if isinstance(r.get("expected_json"), dict)]
    if not eval_rows or not parsed_map:
        return {}

    n = len(eval_rows)
    json_ok = 0
    reag_f1s: list[float] = []
    reag_exact = 0
    alpb_ok = 0
    tag_f1s: list[float] = []
    mech_rec = 0
    sw_tp = {k: 0 for k in SWITCH_NAMES}
    sw_fp = {k: 0 for k in SWITCH_NAMES}
    sw_fn = {k: 0 for k in SWITCH_NAMES}

    for r in eval_rows:
        rid = str(r["id"])
        pred = parsed_map.get(rid, {})
        gold = r["expected_json"]
        if not str(pred.get("source", "")).endswith("_fallback"):
            json_ok += 1

        pa = _active_set(pred)
        ga = _active_set(gold)
        reag_f1s.append(_set_f1(pa, ga))
        if pa == ga:
            reag_exact += 1

        if str(pred.get("alpb_solvent", "")) == str(gold.get("alpb_solvent", "")):
            alpb_ok += 1

        pt = {str(t).lower() for t in (pred.get("detected_reagent_tags") or [])}
        gt = {str(t).lower() for t in (gold.get("detected_reagent_tags") or [])}
        tag_f1s.append(_set_f1(pt, gt))

        gp = gold.get("mechanism_family_priors") or []
        pp = pred.get("mechanism_family_priors") or []
        if not gp or gp[0] in pp[:3]:
            mech_rec += 1

        psw = pred.get("switches") or {}
        gsw = gold.get("switches") or {}
        for k in SWITCH_NAMES:
            pv = bool(psw.get(k, False))
            gv = bool(gsw.get(k, False))
            if pv and gv:
                sw_tp[k] += 1
            elif pv and not gv:
                sw_fp[k] += 1
            elif not pv and gv:
                sw_fn[k] += 1

    sw_f1s = []
    for k in SWITCH_NAMES:
        tp, fp, fn = sw_tp[k], sw_fp[k], sw_fn[k]
        if tp + fp + fn == 0:
            continue
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        sw_f1s.append(f1)

    return {
        "n": n,
        "json_valid_pct": round(100.0 * json_ok / n, 2),
        "active_reagent_f1_pct": round(100.0 * sum(reag_f1s) / n, 2),
        "active_reagent_exact_pct": round(100.0 * reag_exact / n, 2),
        "alpb_solvent_acc_pct": round(100.0 * alpb_ok / n, 2),
        "switch_macro_f1_pct": round(100.0 * sum(sw_f1s) / max(1, len(sw_f1s)), 2),
        "reagent_tag_f1_pct": round(100.0 * sum(tag_f1s) / n, 2),
        "mech_prior_top3_recall_pct": round(100.0 * mech_rec / n, 2),
    }


def _compare_reports(
    baseline: dict[str, Any],
    items: list[dict[str, Any]],
    curated: list[int],
    *,
    allow_unverified_baseline: bool = False,
) -> dict[str, Any]:
    """Pair by sample identity and content fingerprint, including the textbook-only vector."""
    previous = baseline["items"]
    by_id = {r["id"]: r for r in previous}
    current_ids = {r["id"] for r in items}
    if len(by_id) != len(previous) or len(current_ids) != len(items):
        raise ValueError("Duplicate sample IDs in paired evaluation")
    if set(by_id) != current_ids or any(by_id[r["id"]]["track"] != r["track"] for r in items):
        raise ValueError("Baseline and current benchmark must have the same sample IDs and tracks")

    missing_prev = [str(r["id"]) for r in previous if not r.get("content_fingerprint")]
    missing_curr = [str(r["id"]) for r in items if not r.get("content_fingerprint")]
    if missing_prev or missing_curr:
        if not allow_unverified_baseline:
            raise ValueError(
                "Paired report is missing item content_fingerprint "
                f"(baseline_missing={missing_prev[:5]}, current_missing={missing_curr[:5]}). "
                "Rebuild the baseline report or pass --allow-unverified-baseline for unverified compatibility mode."
            )
        pairing_verified = False
        pairing_status = "unverified_legacy_compat"
    else:
        mismatches: list[str] = []
        for r in items:
            rid = r["id"]
            old_r = by_id[rid]
            if old_r["content_fingerprint"] != r["content_fingerprint"]:
                old_fields = old_r.get("field_fingerprints") or {}
                new_fields = r.get("field_fingerprints") or {}
                diff_fields = [
                    k
                    for k in ("substrate", "conditions", "answer", "track", "scoring_annotations")
                    if old_fields.get(k) != new_fields.get(k)
                ]
                mismatches.append(f"{rid}({','.join(diff_fields) or 'content'})")
        if mismatches:
            raise ValueError(
                f"Paired evaluation content fingerprint mismatch before significance test: {', '.join(mismatches[:10])}"
            )
        pairing_verified = True
        pairing_status = "verified"

    def compare(group: list[dict[str, Any]], metric: str) -> dict[str, Any]:
        res = _mcnemar_and_bootstrap(
            [int(by_id[r["id"]][metric]) for r in group], [int(r[metric]) for r in group]
        )
        res["pairing_verified"] = pairing_verified
        res["pairing_status"] = pairing_status
        return res

    results = {f"pure_{k}_overall": compare(items, k) for k in ("top1", "top4")}
    for track in dict.fromkeys(r["track"] for r in items):
        results[f"pure_top1_{track}"] = compare([r for r in items if r["track"] == track], "top1")

    if curated and baseline.get("curated_t1_vec"):
        textbook = "Track_1_Textbook_NL"
        original_ids = [r["id"] for r in previous if r["track"] == textbook]
        old = dict(zip(original_ids, baseline["curated_t1_vec"], strict=True))
        aligned = [old[r["id"]] for r in items if r["track"] == textbook]
        if len(aligned) != len(curated):
            raise ValueError("Invalid curated textbook vector length")
        curated_res = _mcnemar_and_bootstrap(aligned, curated)
        curated_res["pairing_verified"] = pairing_verified
        curated_res["pairing_status"] = pairing_status
        results["curated_top1_Track_1"] = curated_res
    return results


def _top1_calibration(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Ten equal-width bins. Abstentions have no prediction to calibrate."""
    pairs = [(r["calibrated_prob"], r["top1"]) for r in items if r["calibrated_prob"] is not None]
    if not pairs:
        return {"calibration_n": 0, "top1_ece": None, "top1_brier": None}
    residuals = [0.0] * 10
    for prob, hit in pairs:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"Invalid calibrated probability: {prob}")
        residuals[min(int(prob * 10), 9)] += prob - hit
    return {
        "calibration_n": len(pairs),
        "top1_ece": round(sum(map(abs, residuals)) / len(pairs), 6),
        "top1_brier": round(sum((p - y) ** 2 for p, y in pairs) / len(pairs), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parser-mode", choices=["baseline", "deterministic", "qwen3_zeroshot", "qwen3_lora"], required=True)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--bench", default="data/splits/nl_cond_bench.jsonl")
    ap.add_argument("--baseline-report", default=None)
    ap.add_argument("--allow-unverified-baseline", action="store_true")
    ap.add_argument("--eval-curated-track1", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument('--recovery-model', help='Optional trained reagent completion JSON for deterministic mode')
    args = ap.parse_args()
    if args.recovery_model and args.parser_mode != 'deterministic':
        ap.error('--recovery-model requires --parser-mode deterministic')

    bench_path = Path(args.bench)
    if not bench_path.is_absolute():
        bench_path = ROOT / bench_path
    bench_sha256 = _file_sha256(bench_path)
    rows = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_items > 0:
        rows = rows[: args.max_items]

    if not rows or len({str(row['id']) for row in rows}) != len(rows):
        raise ValueError("Benchmark must be non-empty and have unique sample IDs")
    cache_path = ROOT / "out" / "tmp" / f"nl_cond_cache_{args.tag}.jsonl"
    errors: list[dict[str, str]] = []
    cache_stats: dict[str, Any] = {}
    parse_start = time.perf_counter()
    parsed_map = _parse_all_conditions(
        rows,
        parser_mode=args.parser_mode,
        adapter_dir=args.adapter_dir,
        cache_path=cache_path,
        refresh_cache=args.refresh_cache,
        recovery_model=args.recovery_model,
        cache_stats=cache_stats,
    )

    parse_elapsed_s = time.perf_counter() - parse_start
    intrinsic = _compute_intrinsic_metrics(rows, parsed_map)
    if intrinsic:
        print(f"\n=== Intrinsic Condition-JSON Metrics [{args.tag}] ===")
        print(json.dumps(intrinsic, indent=2, ensure_ascii=False))

    # End-to-End Phase 1 Evaluation (Pure Mode)
    t0 = time.perf_counter()
    per_track: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "produced": 0, "top1": 0, "top4": 0, "mech_gate": 0, "joint": 0})
    item_records: list[dict[str, Any]] = []

    with suppress_rdkit_warnings():
        for idx, row in enumerate(rows, start=1):
            rid = str(row["id"])
            trk = str(row.get("track", "unknown"))
            subs = [s for s in row.get("substrate_smiles", []) if s]
            cond_txt = str(row.get("conditions", ""))
            targets = _target_set(row)
            in_set = {_canon(s) for s in subs}
            c_json = parsed_map.get(rid)

            try:
                _, _, cands = predict_substrate_reaction_pathways(
                    ".".join(subs),
                    cond_txt,
                    beam_search_only=True,
                    run_visual_gate=False,
                    condition_json=c_json,
                    use_llm_condition_parser=False,
                )
            except Exception as exc:
                errors.append({"id": rid, "stage": "pure_predict", "error": repr(exc)})
                cands = []

            st = per_track[trk]
            st["n"] += 1
            hit1 = hit4 = ok_m = False
            if cands:
                st["produced"] += 1
                hit1 = _cand_matches(cands[0], targets, in_set)
                hit4 = any(_cand_matches(c, targets, in_set) for c in cands[:4])
                if hit1:
                    st["top1"] += 1
                if hit4:
                    st["top4"] += 1
                try:
                    ok_m = bool(audit_predicted_pathway(cands[0]).passed_strict_gate)
                except Exception as exc:
                    errors.append({"id": rid, "stage": "pure_audit", "error": repr(exc)})
                    ok_m = False
                if ok_m:
                    st["mech_gate"] += 1
                if hit1 and ok_m:
                    st["joint"] += 1

            content_fp, field_fps = _build_item_fingerprints(row)
            item_records.append(
                {
                    "id": rid,
                    "track": trk,
                    "content_fingerprint": content_fp,
                    "field_fingerprints": field_fps,
                    "top1": int(hit1),
                    "top4": int(hit4),
                    "mech_gate": int(ok_m),
                    "calibrated_prob": cands[0].calibrated_prob if cands else None,
                    "is_macro_only": cands[0].is_macro_only if cands else None,
                    "is_astar_unfolded": cands[0].is_astar_unfolded if cands else None,
                    "pred_top1": cands[0].major_product_smiles if cands else "",
                    "l5_reag_used": c_json.get("l5_reagent_smiles", "") if c_json else cond_txt,
                }
            )
            if idx % 45 == 0 or idx == len(rows):
                print(f"  [Phase 1 Pure] {idx}/{len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary_tracks: dict[str, Any] = {}
    tot_n = tot_p = tot_1 = tot_4 = tot_m = tot_j = 0
    print(f"\n=== End-to-End Phase 1 Pure Metrics [{args.tag}] ===")
    for trk, st in per_track.items():
        n_t = max(1, st["n"])
        summary_tracks[trk] = {
            **st,
            "top1_pct": round(100.0 * st["top1"] / n_t, 2),
            "top4_pct": round(100.0 * st["top4"] / n_t, 2),
            "mech_gate_pct": round(100.0 * st["mech_gate"] / n_t, 2),
            "joint_pct": round(100.0 * st["joint"] / n_t, 2),
        }
        tot_n += st["n"]
        tot_p += st["produced"]
        tot_1 += st["top1"]
        tot_4 += st["top4"]
        tot_m += st["mech_gate"]
        tot_j += st["joint"]
        print(
            f"  {trk:24s} | Top-1: {st['top1']:3d}/{st['n']:3d} ({100.0*st['top1']/n_t:5.2f}%) | "
            f"Top-4: {st['top4']:3d}/{st['n']:3d} ({100.0*st['top4']/n_t:5.2f}%)"
        )

    overall = {
        **_top1_calibration(item_records),
        "n": tot_n,
        "produced": tot_p,
        "top1": tot_1,
        "top1_pct": round(100.0 * tot_1 / max(1, tot_n), 2),
        "top4": tot_4,
        "top4_pct": round(100.0 * tot_4 / max(1, tot_n), 2),
        "mech_gate": tot_m,
        "mech_gate_pct": round(100.0 * tot_m / max(1, tot_n), 2),
        "joint": tot_j,
        "joint_pct": round(100.0 * tot_j / max(1, tot_n), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    summary_tracks["OVERALL"] = overall
    print(
        f"  {'OVERALL':24s} | Top-1: {tot_1:3d}/{tot_n:3d} ({overall['top1_pct']:5.2f}%) | "
        f"Top-4: {tot_4:3d}/{tot_n:3d} ({overall['top4_pct']:5.2f}%) | MechGate: {overall['mech_gate_pct']:5.2f}%"
    )

    curated_t1_summary = None
    curated_t1_vec: list[int] = []
    if args.eval_curated_track1:
        t1_rows = [r for r in rows if r.get("track") == "Track_1_Textbook_NL"]
        curated_start = time.perf_counter()
        c_hit1 = c_hit4 = c_gate = c_joint = c_produced = 0
        with suppress_rdkit_warnings():
            for row in t1_rows:
                rid = str(row["id"])
                subs = [s for s in row.get("substrate_smiles", []) if s]
                targets = _target_set(row)
                in_set = {_canon(s) for s in subs}
                c_json = parsed_map.get(rid)
                try:
                    _, _, cands = predict_substrate_reaction_pathways(
                        ".".join(subs),
                        str(row.get("conditions", "")),
                        beam_search_only=False,
                        run_visual_gate=False,
                        condition_json=c_json,
                        use_llm_condition_parser=False,
                    )
                except Exception as exc:
                    errors.append({"id": rid, "stage": "curated_predict", "error": repr(exc)})
                    cands = []
                h1 = bool(cands and _cand_matches(cands[0], targets, in_set))
                if cands:
                    c_produced += 1
                    try:
                        passed = audit_predicted_pathway(cands[0]).passed_strict_gate
                    except Exception as exc:
                        errors.append({"id": rid, "stage": "curated_audit", "error": repr(exc)})
                        passed = False
                    c_gate += int(passed)
                    c_joint += int(h1 and passed)
                h4 = bool(cands and any(_cand_matches(c, targets, in_set) for c in cands[:4]))
                if h1:
                    c_hit1 += 1
                if h4:
                    c_hit4 += 1
                curated_t1_vec.append(1 if h1 else 0)
        curated_t1_summary = {
            "n": len(t1_rows),
            "elapsed_s": round(time.perf_counter() - curated_start, 2),
            "produced": c_produced,
            "mech_gate": c_gate,
            "joint": c_joint,
            "top1": c_hit1,
            "top1_pct": round(100.0 * c_hit1 / max(1, len(t1_rows)), 2),
            "top4": c_hit4,
            "top4_pct": round(100.0 * c_hit4 / max(1, len(t1_rows)), 2),
        }
        print(f"  Track_1_Curated          | Top-1: {c_hit1}/{len(t1_rows)} ({curated_t1_summary['top1_pct']:.2f}%) | Top-4: {c_hit4}/{len(t1_rows)} ({curated_t1_summary['top4_pct']:.2f}%)")

    significance: dict[str, Any] = {}
    baseline_pairing: dict[str, Any] = {"paired": False, "verified": False, "status": "none"}
    if args.baseline_report:
        bp = Path(args.baseline_report)
        if not bp.is_absolute():
            bp = ROOT / bp
        baseline = json.loads(bp.read_text(encoding="utf-8"))
        significance = _compare_reports(
            baseline,
            item_records,
            curated_t1_vec,
            allow_unverified_baseline=args.allow_unverified_baseline,
        )
        first_metric = next(iter(significance.values()), {})
        baseline_pairing = {
            "paired": True,
            "baseline_report": str(args.baseline_report),
            "verified": bool(first_metric.get("pairing_verified", False)),
            "status": str(first_metric.get("pairing_status", "unknown")),
            "allow_unverified_baseline": bool(args.allow_unverified_baseline),
        }
        print(f"\n=== Significance vs {bp.name} ===")
        print(json.dumps(significance, indent=2, ensure_ascii=False))

    out_path = ROOT / "data" / "rsi_logs" / f"eval_nl_cond_{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "tag": args.tag,
        "report_fingerprint_schema": REPORT_FP_SCHEMA,
        "benchmark_metadata": {
            "bench": str(args.bench),
            "bench_sha256": bench_sha256,
            "n_items": len(rows),
            "max_items": args.max_items,
            "item_content_fingerprints_sha256": _json_sha256(
                [r["content_fingerprint"] for r in item_records]
            ),
        },
        "cache_metadata": cache_stats,
        "baseline_pairing": baseline_pairing,
        "arguments": vars(args),
        "parse_elapsed_s": round(parse_elapsed_s, 4),
        "errors": errors,
        "parser_mode": args.parser_mode,
        "intrinsic_json_metrics": intrinsic,
        "pure_results": summary_tracks,
        "curated_track1_results": curated_t1_summary,
        "curated_t1_vec": curated_t1_vec,
        "significance_vs_baseline": significance,
        "items": item_records,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
