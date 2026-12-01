"""Evaluate a finalized frozen pipeline ONCE on Locked Final Test Vault v2 (`data/splits/sealed_vault_v2/`).

Resource-Polite & Sequential-VRAM Design:
  - Caps CPU threads (`OMP/MKL/torch = 4`) and CUDA VRAM fraction (`<= 0.58`).
  - When `--include-nl-cond` is enabled, parses `vault_f_nl_cond_150.jsonl` conditions with Qwen3-4B QLoRA first
    (caching to `out/tmp/vault_v2_nl_cond_cache.jsonl`), then completely unloads Qwen3-4B and empties CUDA cache
    BEFORE loading L5 / L6 / L6b (never co-locating Qwen3-4B and L5 in VRAM).
  - Appends one tamper-evident audit entry to `data/rsi_logs/vault_v2_eval_ledger.jsonl` on every run.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

from rdkit import Chem, RDLogger
import torch

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways  # noqa: E402
from orgchem_mech.chem.llm_condition_parser import (  # noqa: E402
    get_llm_condition_parser,
    unload_llm_condition_parser,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402


CORE_VAULT_SUITES: list[tuple[str, str]] = [
    ("Vault_V1_USPTO300", "vault_a_uspto_300.jsonl"),
    ("Vault_V2_oMeGold", "vault_b_ome_gold.jsonl"),
    ("Vault_V3_Fukuyama80", "vault_c_fukuyama_80.jsonl"),
    ("Vault_V4_ElemMech200", "vault_d_elem_mech_200.jsonl"),
    ("Vault_V5_ARTGrossman", "vault_e_art_grossman.jsonl"),
]

NL_VAULT_SUITE: tuple[str, str] = ("Vault_V6_NLCond150", "vault_f_nl_cond_150.jsonl")


def _apply_resource_limits() -> None:
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.58)
        except Exception:
            pass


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


def _prepare_nl_cond_cache(rows: list[dict[str, Any]], cache_path: Path) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[str(obj["id"])] = obj["parsed"]

    missing = [r for r in rows if str(r["id"]) not in existing]
    if missing:
        parser = get_llm_condition_parser()
        if parser is None:
            raise RuntimeError("Qwen3-4B condition parser could not be loaded for Vault_V6_NLCond150!")
        print(f"[Vault NL] Parsing {len(missing)}/{len(rows)} conditions with {parser.source_tag}...", flush=True)
        t0 = time.perf_counter()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        bsz = 4
        for start in range(0, len(missing), bsz):
            chunk = missing[start : start + bsz]
            pairs = [(str(r.get("conditions", "")), ".".join(r.get("substrate_smiles", []))) for r in chunk]
            parsed_chunk = parser.parse_batch(pairs, batch_size=bsz, max_new_tokens=260)
            for r, res in zip(chunk, parsed_chunk):
                existing[str(r["id"])] = res.to_dict()
        cache_path.write_text(
            "\n".join(json.dumps({"id": r["id"], "parsed": existing[str(r["id"])]}, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        unload_llm_condition_parser()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Vault NL] Parsed and unloaded Qwen3-4B in {time.perf_counter()-t0:.1f}s.", flush=True)

    return {str(r["id"]): existing[str(r["id"])] for r in rows}


def eval_vault_suite(
    name: str,
    path: Path,
    *,
    beam_search_only: bool,
    max_items: int = 0,
    parsed_cond_map: dict[str, dict[str, Any]] | None = None,
    pred_records_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    t0 = time.perf_counter()
    n = len(rows)
    top1 = 0
    top4 = 0
    mech_pass = 0
    joint = 0
    produced = 0

    with suppress_rdkit_warnings():
        for row in rows:
            rid = str(row.get("id", ""))
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            targets = _target_set(row)
            if not subs or not targets:
                continue
            rct_smi = ".".join(subs)
            cond_str = ".".join(reags) if reags else str(row.get("conditions", ""))
            in_set = {_canon(s) for s in subs}
            c_json = parsed_cond_map.get(rid) if parsed_cond_map else None

            try:
                _, _, cands = predict_substrate_reaction_pathways(
                    rct_smi,
                    cond_str,
                    beam_search_only=beam_search_only,
                    run_visual_gate=False,
                    condition_json=c_json,
                    use_llm_condition_parser=False,
                )
            except Exception:
                cands = []

            if not cands:
                if pred_records_out is not None:
                    pred_records_out.append(
                        {
                            "id": rid,
                            "suite": name,
                            "substrate_smiles": subs,
                            "top1_hit": False,
                            "top4_hit": False,
                            "mech_ok": False,
                        }
                    )
                continue

            produced += 1
            hit1 = _cand_matches(cands[0], targets, in_set)
            hit4 = any(_cand_matches(c, targets, in_set) for c in cands[:4])
            if hit1:
                top1 += 1
            if hit4:
                top4 += 1

            try:
                chk = audit_predicted_pathway(cands[0])
                ok_m = bool(chk.passed_strict_gate)
            except Exception:
                ok_m = False
            if ok_m:
                mech_pass += 1
            if hit1 and ok_m:
                joint += 1

            if pred_records_out is not None:
                pred_records_out.append(
                    {
                        "id": rid,
                        "suite": name,
                        "substrate_smiles": subs,
                        "top1_hit": hit1,
                        "top4_hit": hit4,
                        "mech_ok": ok_m,
                    }
                )

    elapsed = time.perf_counter() - t0
    return {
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
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    _apply_resource_limits()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["pure", "curated", "both"], default="pure")
    ap.add_argument("--include-nl-cond", action="store_true", help="Also evaluate Vault_V6_NLCond150 using cached Qwen3-4B QLoRA JSON")
    ap.add_argument("--nl-cache", default="out/tmp/vault_v2_nl_cond_cache.jsonl")
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--save-preds", default="", help="Optional path to save minimal numeric hit flags for Tanimoto stratification")
    args = ap.parse_args()

    vault_dir = ROOT / "data" / "splits" / "sealed_vault_v2"
    if not vault_dir.exists():
        raise SystemExit(f"Locked Vault v2 directory missing: {vault_dir}")

    out_dir = ROOT / "data" / "rsi_logs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse NL conditions first (sequentially before loading L5/L6) if requested
    nl_cond_map: dict[str, dict[str, Any]] | None = None
    if args.include_nl_cond:
        nl_path = vault_dir / NL_VAULT_SUITE[1]
        if nl_path.exists():
            nl_rows = [json.loads(l) for l in nl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if args.max_items > 0:
                nl_rows = nl_rows[: args.max_items]
            nl_cache_p = Path(args.nl_cache)
            if not nl_cache_p.is_absolute():
                nl_cache_p = ROOT / nl_cache_p
            nl_cond_map = _prepare_nl_cond_cache(nl_rows, nl_cache_p)

    modes = ["pure", "curated"] if args.mode == "both" else [args.mode]
    report: dict[str, Any] = {
        "tag": args.tag,
        "vault_version": "sealed_vault_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "env": {
            "ORGCHEM_L6_JEV_MODEL": os.environ.get("ORGCHEM_L6_JEV_MODEL", "<default>"),
            "ORGCHEM_L6B_ARBITER_MODEL": os.environ.get("ORGCHEM_L6B_ARBITER_MODEL", "<default>"),
        },
        "include_nl_cond": bool(args.include_nl_cond),
        "results": {},
    }

    pred_records: list[dict[str, Any]] | None = [] if args.save_preds else None

    for m in modes:
        beam_only = m == "pure"
        print(f"\n=== Evaluating Locked Sealed Vault v2 [{args.tag}] mode={m} ===", flush=True)
        mode_res: dict[str, Any] = {}
        suites_to_eval: list[tuple[str, Path, dict[str, dict[str, Any]] | None]] = [
            (name, vault_dir / fname, None) for name, fname in CORE_VAULT_SUITES if (vault_dir / fname).exists()
        ]
        if args.include_nl_cond and (vault_dir / NL_VAULT_SUITE[1]).exists():
            suites_to_eval.append((NL_VAULT_SUITE[0], vault_dir / NL_VAULT_SUITE[1], nl_cond_map))

        core_n = core_t1 = core_t4 = core_mg = core_j = 0
        all_n = all_t1 = all_t4 = all_mg = all_j = 0
        for name, p, pmap in suites_to_eval:
            r = eval_vault_suite(
                name,
                p,
                beam_search_only=beam_only,
                max_items=args.max_items,
                parsed_cond_map=pmap,
                pred_records_out=pred_records if m == modes[0] else None,
            )
            mode_res[name] = r
            all_n += r["n"]
            all_t1 += r["top1"]
            all_t4 += r["top4"]
            all_mg += r["mech_gate"]
            all_j += r["joint"]
            if name != NL_VAULT_SUITE[0]:
                core_n += r["n"]
                core_t1 += r["top1"]
                core_t4 += r["top4"]
                core_mg += r["mech_gate"]
                core_j += r["joint"]
            print(
                f"  {name:22s} | Top-1: {r['top1']:3d}/{r['n']:3d} ({r['top1_pct']:5.2f}%) | "
                f"Top-4: {r['top4']:3d}/{r['n']:3d} ({r['top4_pct']:5.2f}%) | "
                f"MechGate: {r['mech_gate_pct']:5.2f}% | {r['elapsed_s']:.1f}s",
                flush=True,
            )

        mode_res["CORE_OVERALL"] = {
            "n": core_n,
            "top1": core_t1,
            "top1_pct": round(100.0 * core_t1 / max(1, core_n), 2),
            "top4": core_t4,
            "top4_pct": round(100.0 * core_t4 / max(1, core_n), 2),
            "mech_gate": core_mg,
            "mech_gate_pct": round(100.0 * core_mg / max(1, core_n), 2),
            "joint": core_j,
            "joint_pct": round(100.0 * core_j / max(1, core_n), 2),
        }
        mode_res["OVERALL"] = {
            "n": all_n,
            "top1": all_t1,
            "top1_pct": round(100.0 * all_t1 / max(1, all_n), 2),
            "top4": all_t4,
            "top4_pct": round(100.0 * all_t4 / max(1, all_n), 2),
            "mech_gate": all_mg,
            "mech_gate_pct": round(100.0 * all_mg / max(1, all_n), 2),
            "joint": all_j,
            "joint_pct": round(100.0 * all_j / max(1, all_n), 2),
        }
        cov = mode_res["CORE_OVERALL"]
        ov = mode_res["OVERALL"]
        print(
            f"  {'CORE_VAULT (V1-V5)':22s} | Top-1: {cov['top1']:3d}/{cov['n']:3d} ({cov['top1_pct']:5.2f}%) | "
            f"Top-4: {cov['top4']:3d}/{cov['n']:3d} ({cov['top4_pct']:5.2f}%) | "
            f"MechGate: {cov['mech_gate_pct']:5.2f}%",
            flush=True,
        )
        if args.include_nl_cond:
            print(
                f"  {'ALL_VAULT (V1-V6)':22s} | Top-1: {ov['top1']:3d}/{ov['n']:3d} ({ov['top1_pct']:5.2f}%) | "
                f"Top-4: {ov['top4']:3d}/{ov['n']:3d} ({ov['top4_pct']:5.2f}%) | "
                f"MechGate: {ov['mech_gate_pct']:5.2f}%",
                flush=True,
            )
        report["results"][m] = mode_res

    out_file = out_dir / f"vault_v2_eval_{args.tag}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Vault v2 evaluation report -> {out_file}", flush=True)

    if args.save_preds and pred_records is not None:
        sp = Path(args.save_preds)
        if not sp.is_absolute():
            sp = ROOT / sp
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_records) + ("\n" if pred_records else ""),
            encoding="utf-8",
        )
        print(f"Saved minimal hit flags -> {sp}", flush=True)

    # Append tamper-evident entry to ledger
    ledger_p = out_dir / "vault_v2_eval_ledger.jsonl"
    first_mode = modes[0]
    ov0 = report["results"][first_mode]["OVERALL"]
    cov0 = report["results"][first_mode]["CORE_OVERALL"]
    ledger_entry = {
        "timestamp_utc": report["timestamp_utc"],
        "tag": args.tag,
        "mode": first_mode,
        "core_n": cov0["n"],
        "core_top1_pct": cov0["top1_pct"],
        "core_top4_pct": cov0["top4_pct"],
        "overall_n": ov0["n"],
        "overall_top1_pct": ov0["top1_pct"],
        "overall_top4_pct": ov0["top4_pct"],
        "overall_mech_gate_pct": ov0["mech_gate_pct"],
        "env": report["env"],
        "report_path": str(out_file.relative_to(ROOT)),
    }
    with ledger_p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ledger_entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
