"""Build Strictly Sealed Final Test Vault v2 (`data/splits/sealed_vault_v2/`).

Establishes a clean 3-Tier evaluation separation:
  - Tier 1 (Training / OOF / Aux): L4, L5, L4c, Qwen3-LoRA, `jev_10x_oof_pool.jsonl`, `rsi_train_pool[:400]`
  - Tier 2 (Dev / Diagnostic): Dev-918 (5 existing blind suites), `RSI-Holdout[400:500]`, `NL-Cond-Bench` (180)
  - Tier 3 (Locked Final Sealed Vault v2): Globally unseen across ALL Tier 1 & Tier 2 corpora!
      1. `vault_a_uspto_300.jsonl`    (300 USPTO patent reactions from `l5_uspto_2m_val.tsv[1300:]`)
      2. `vault_b_ome_gold.jsonl`     (~130+ curated textbook multi-step reactions from `oMe_Combined_mapped` gold)
      3. `vault_c_fukuyama_80.jsonl`  (80 complex total-synthesis mechanisms from `fukuyama_bench`)
      4. `vault_d_elem_mech_200.jsonl`(up to 200 elementary steps from `pmechdb_elem_val` + `mech_uspto_31k_val`)
      5. `vault_e_art_grossman.jsonl` (~35 Grossman ART multi-step mechanisms from `ART_mechanisms_gemini`)
      6. `vault_f_nl_cond_150.jsonl`  (150 natural-language condition patent reactions from `crc32(source) % 20 == 0`)

Also atomically filters `data/splits/jev_10x_oof_pool.jsonl` to remove any overlap with
`sealed_vault_v2/` and performs a strict programmatic 0-overlap audit across all corpora.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any
import zlib

import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_l5_rtta_and_oof_splits import _is_forbidden, _register_keys, canon_no_map, canon_set_key  # noqa: E402
from build_multi_blind_and_train_splits import extract_rxn_from_entry  # noqa: E402
from build_nl_cond_benchmark_and_sft import _render_uspto_cond_prose  # noqa: E402
from eval_fukuyama_with_cond import _extract_full_conditions  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _target_set  # noqa: E402


def _fast_raw_keys(smi_str: str) -> tuple[str, str]:
    parts = [p.strip() for p in smi_str.split(".") if p.strip()]
    return ".".join(sorted(parts)), ".".join(sorted(set(parts)))


def _heavy_atom_bounds_ok(subs: list[str], min_h: int = 2, max_h: int = 65) -> bool:
    mh = max(
        (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in subs if s and Chem.MolFromSmiles(s) is not None),
        default=0,
    )
    return min_h <= mh <= max_h


def _is_globally_seen(
    subs: list[str],
    reags: list[str],
    forbidden_canon: set[str],
    raw_rcts_large: set[str],
) -> bool:
    if _is_forbidden(forbidden_canon, subs, reags):
        return True
    k_sorted = ".".join(sorted(subs))
    k_set = ".".join(sorted(set(subs)))
    if k_sorted in raw_rcts_large or k_set in raw_rcts_large:
        return True
    if k_sorted in forbidden_canon or k_set in forbidden_canon:
        return True
    return False


def _register_raw_and_canon(target_canon: set[str], raw_set: set[str], rct_str: str) -> None:
    k_sorted, k_unique = _fast_raw_keys(rct_str)
    if k_sorted:
        raw_set.add(k_sorted)
    if k_unique:
        raw_set.add(k_unique)
    # Also register canonical if fast check isn't identical
    subs = [canon_no_map(p) for p in rct_str.split(".") if canon_no_map(p)]
    if subs:
        _register_keys(target_canon, subs, [])


def build_global_exclusion() -> tuple[set[str], set[str], dict[str, int]]:
    """Collect keys from ALL Tier-1 training sets & Tier-2 dev/diagnostic sets."""
    t0 = time.perf_counter()
    splits_dir = ROOT / "data" / "splits"
    forbidden_canon: set[str] = set()
    raw_rcts_large: set[str] = set()
    audit_sources: dict[str, int] = {}

    # Tier-2 Dev-918 + NL-Cond-Bench + RSI-Train-Pool + L4c-OOF + Qwen3 SFT + USPTO-Val500
    jsonl_sources = [
        "blind_test_300.jsonl",
        "blind_suite_b_human_150.jsonl",
        "blind_suite_c_fukuyama_120.jsonl",
        "blind_suite_d_ome_200.jsonl",
        "blind_suite_e_synepd_150.jsonl",
        "l4c_dual_oof_pool.jsonl",
        "rsi_train_pool.jsonl",
        "nl_cond_bench.jsonl",
        "llm_cond_sft_train.jsonl",
        "llm_cond_sft_val.jsonl",
    ]
    for fn in jsonl_sources:
        p = splits_dir / fn
        cnt = 0
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                subs = row.get("substrate_smiles", [])
                reags = row.get("reagent_smiles", [])
                if subs:
                    _register_keys(forbidden_canon, subs, reags)
                    cnt += 1
        audit_sources[fn] = cnt

    # L5 USPTO Val 500
    val500_p = splits_dir / "l5_val_uspto500.tsv"
    cnt_v500 = 0
    if val500_p.exists():
        for line in val500_p.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            src = line.split("\t", 1)[0]
            rct, reag = (src.split(">", 1) + [""])[:2]
            _register_keys(
                forbidden_canon,
                [s for s in rct.split(".") if s],
                [s for s in reag.split(".") if s] if reag else [],
            )
            cnt_v500 += 1
    audit_sources["l5_val_uspto500.tsv"] = cnt_v500

    # L5 USPTO 2M Val [0:1300] (0:500 is val500, 500:1300 was OOF pool slice)
    val2m_p = splits_dir / "l5_uspto_2m_val.tsv"
    if val2m_p.exists():
        for line in val2m_p.read_text(encoding="utf-8").splitlines()[:1300]:
            if "\t" not in line:
                continue
            src = line.split("\t", 1)[0]
            rct, reag = (src.split(">", 1) + [""])[:2]
            _register_keys(
                forbidden_canon,
                [s for s in rct.split(".") if s],
                [s for s in reag.split(".") if s] if reag else [],
            )

    # L4 training SMIRKS corpora (LHS reactants)
    for fn in ("l4_train_expanded.jsonl", "l4_v4_train_steps.jsonl", "l4_v5_100k_corpus.jsonl", "l4_train_elementary.jsonl"):
        p = splits_dir / fn
        cnt = 0
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sm = str(row.get("smirks") or row.get("rxn_smiles") or "")
                    if ">>" in sm:
                        lhs = sm.split(">>", 1)[0]
                        if ":" in lhs:
                            # Atom-mapped SMIRKS -> canonicalize cleanly
                            subs = [canon_no_map(t) for t in lhs.split(".") if t.strip()]
                            subs = [s for s in subs if s]
                            if subs:
                                k_set = ".".join(sorted(set(subs)))
                                k_srt = ".".join(sorted(subs))
                                forbidden_canon.add(k_set)
                                raw_rcts_large.add(k_srt)
                                raw_rcts_large.add(k_set)
                        else:
                            k_srt, k_set = _fast_raw_keys(lhs)
                            if k_srt:
                                raw_rcts_large.add(k_srt)
                            if k_set:
                                raw_rcts_large.add(k_set)
                        cnt += 1
        audit_sources[fn] = cnt

    # L5 multi-domain fine-tuning corpus (~1.46M unique reactant strings)
    l5_ft = splits_dir / "l5_finetune_multidomain.tsv"
    cnt_l5 = 0
    if l5_ft.exists():
        with l5_ft.open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" not in line:
                    continue
                src = line.split("\t", 1)[0]
                rct = src.split(">", 1)[0]
                k_srt, k_set = _fast_raw_keys(rct)
                if k_srt:
                    raw_rcts_large.add(k_srt)
                if k_set:
                    raw_rcts_large.add(k_set)
                cnt_l5 += 1
    audit_sources["l5_finetune_multidomain.tsv_rows"] = cnt_l5

    print(
        f"[Exclusion] Built global exclusion in {time.perf_counter()-t0:.1f}s: "
        f"forbidden_canon={len(forbidden_canon)}, raw_rcts_large={len(raw_rcts_large)}",
        flush=True,
    )
    return forbidden_canon, raw_rcts_large, audit_sources


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_vault(seed: int = 20261203) -> dict[str, Any]:
    rng = random.Random(seed)
    splits_dir = ROOT / "data" / "splits"
    ext_base = ROOT / "data" / "external"
    vault_dir = splits_dir / "sealed_vault_v2"
    vault_dir.mkdir(parents=True, exist_ok=True)

    with suppress_rdkit_warnings():
        forbidden_canon, raw_rcts_large, excl_stats = build_global_exclusion()

        # Also track keys already claimed within sealed_vault_v2 across all 6 suites
        vault_seen: set[str] = set()
        # Canonical check against L5/L4 raw strings by building normalized map on raw_rcts_large entries?
        # Every candidate passes canon_no_map -> canon_set_key; both sorted(subs) and sorted(set(subs)) are checked.

        def _make_record(
            rid: str,
            track: str,
            subs: list[str],
            reags: list[str],
            ans_prods: list[str],
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
            reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
            if not subs_c or not _heavy_atom_bounds_ok(subs_c):
                return None
            tset = _target_set(subs_c, ans_prods)
            if not tset:
                return None
            if _is_globally_seen(subs_c, reags_c, forbidden_canon, raw_rcts_large):
                return None
            vk = canon_set_key(subs_c)
            vk_both = canon_set_key(subs_c + reags_c) if reags_c else vk
            if not vk or vk in vault_seen or vk_both in vault_seen:
                return None
            vault_seen.add(vk)
            vault_seen.add(vk_both)
            _register_keys(forbidden_canon, subs_c, reags_c)
            rec: dict[str, Any] = {
                "id": rid,
                "track": track,
                "substrate_smiles": subs_c,
                "reagent_smiles": reags_c,
                "answer_product_smiles": sorted(tset),
            }
            if extra:
                rec.update(extra)
            return rec

        suites_written: dict[str, list[dict[str, Any]]] = {}

        # ------------------------------------------------------------------
        # V1: USPTO-300 from l5_uspto_2m_val.tsv[1300:]
        # ------------------------------------------------------------------
        val_lines = [l.strip() for l in (splits_dir / "l5_uspto_2m_val.tsv").read_text(encoding="utf-8").splitlines() if "\t" in l]
        v1_cands = list(enumerate(val_lines[1300:], start=1300))
        rng.shuffle(v1_cands)
        v1_rows: list[dict[str, Any]] = []
        for idx, line in v1_cands:
            if len(v1_rows) >= 300:
                break
            src, tgt = line.split("\t", 1)
            rct, reag = (src.split(">", 1) + [""])[:2]
            subs = [s for s in rct.split(".") if s]
            reags = [s for s in reag.split(".") if s] if reag else []
            rec = _make_record(f"VAULT_V1_USPTO_{idx}", "vault_a_uspto_300", subs, reags, [tgt.strip()])
            if rec is not None:
                v1_rows.append(rec)
        suites_written["vault_a_uspto_300.jsonl"] = v1_rows
        print(f"  V1 (USPTO-300)     : {len(v1_rows)} items", flush=True)

        # ------------------------------------------------------------------
        # V2: oMe-Gold (textbook curated multi-step unseen)
        # ------------------------------------------------------------------
        ome_all = json.loads(
            (ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "oMe_Combined_mapped.json").read_text(encoding="utf-8")
        )["data"]
        rng.shuffle(ome_all)
        v2_rows: list[dict[str, Any]] = []
        for entry in ome_all:
            if str(entry.get("source", "")).lower() != "gold":
                continue
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            rec = _make_record(f"VAULT_V2_OMEGOLD_{entry.get('id', len(v2_rows)+1)}", "vault_b_ome_gold", subs, reags, prods)
            if rec is not None:
                v2_rows.append(rec)
        suites_written["vault_b_ome_gold.jsonl"] = v2_rows
        print(f"  V2 (oMe-Gold)      : {len(v2_rows)} items", flush=True)

        # ------------------------------------------------------------------
        # V3: Fukuyama-80 (complex total synthesis, keeping remaining for training!)
        # ------------------------------------------------------------------
        fuk_files = sorted((ext_base / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms").glob("*/mechanism.json"))
        rng.shuffle(fuk_files)
        v3_rows: list[dict[str, Any]] = []
        for fp in fuk_files:
            if len(v3_rows) >= 80:
                break
            entry = json.loads(fp.read_text(encoding="utf-8"))
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            cond_txt = _extract_full_conditions(entry)
            rec = _make_record(
                f"VAULT_V3_FUK_{fp.parent.name}",
                "vault_c_fukuyama_80",
                subs,
                reags,
                prods,
                extra={"conditions": cond_txt, "mech_dir": fp.parent.name},
            )
            if rec is not None:
                v3_rows.append(rec)
        suites_written["vault_c_fukuyama_80.jsonl"] = v3_rows
        print(f"  V3 (Fukuyama-80)   : {len(v3_rows)} items", flush=True)

        # ------------------------------------------------------------------
        # V4: Elementary Mechanisms (200 unseen from pmechdb_elem_val + mech_uspto_31k_val)
        # ------------------------------------------------------------------
        v4_rows: list[dict[str, Any]] = []
        for pq_name, cap in (("pmechdb_elem_val.parquet", 100), ("mech_uspto_31k_val.parquet", 100)):
            pq_p = ext_base / "open_100k" / pq_name
            if not pq_p.exists():
                continue
            tbl = pq.read_table(str(pq_p), columns=["rxn_idx", "step_idx_forward", "elem_reac_min", "rxn_prod_min"])
            seen_ridx: set[int] = set()
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            added = 0
            for i in idxs:
                if added >= cap:
                    break
                if int(tbl["step_idx_forward"][i].as_py()) != 0:
                    continue
                ridx = int(tbl["rxn_idx"][i].as_py())
                if ridx in seen_ridx:
                    continue
                seen_ridx.add(ridx)
                subs = [s for s in str(tbl["elem_reac_min"][i].as_py() or "").split(".") if s.strip()]
                prods = [s for s in str(tbl["rxn_prod_min"][i].as_py() or "").split(".") if s.strip()]
                rec = _make_record(
                    f"VAULT_V4_{pq_name[:7].upper()}_{ridx}",
                    "vault_d_elem_mech_200",
                    subs,
                    [],
                    prods,
                    extra={"source_parquet": pq_name},
                )
                if rec is not None:
                    v4_rows.append(rec)
                    added += 1
        suites_written["vault_d_elem_mech_200.jsonl"] = v4_rows
        print(f"  V4 (ElemMech-200)  : {len(v4_rows)} items", flush=True)

        # ------------------------------------------------------------------
        # V5: ART Grossman Mechanisms (unseen by L4/L5/Dev-918)
        # ------------------------------------------------------------------
        art_files = sorted(
            (ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "ART_mechanisms_gemini").glob("*/mechanism.json")
        )
        rng.shuffle(art_files)
        v5_rows: list[dict[str, Any]] = []
        for fp in art_files:
            entry = json.loads(fp.read_text(encoding="utf-8"))
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            cond_txt = _extract_full_conditions(entry)
            rec = _make_record(
                f"VAULT_V5_ART_{fp.parent.name}",
                "vault_e_art_grossman",
                subs,
                reags,
                prods,
                extra={"conditions": cond_txt, "mech_dir": fp.parent.name},
            )
            if rec is not None:
                v5_rows.append(rec)
        suites_written["vault_e_art_grossman.jsonl"] = v5_rows
        print(f"  V5 (ART-Grossman)  : {len(v5_rows)} items", flush=True)

        # ------------------------------------------------------------------
        # V6: NL Condition Patent Bucket (150 unseen, crc32(source)%20 == 0)
        # ------------------------------------------------------------------
        v6_rows: list[dict[str, Any]] = []
        uspto_cond_csv = ext_base / "uspto_1m" / "uspto_condition_train.csv"
        if uspto_cond_csv.exists():
            nl_cands: list[tuple[int, str, dict[str, str]]] = []
            with uspto_cond_csv.open(encoding="utf-8") as f:
                for idx, row in enumerate(csv.DictReader(f)):
                    src = str(row.get("source") or "").strip()
                    if not src or (zlib.crc32(src.encode("utf-8")) % 20 != 0):
                        continue
                    nl_cands.append((idx, src, row))
            rng.shuffle(nl_cands)
            for idx, src, row in nl_cands:
                if len(v6_rows) >= 150:
                    break
                rxn = str(row.get("canonical_rxn") or "").strip()
                if ">>" not in rxn:
                    continue
                lhs_s, rhs_s = rxn.split(">>", 1)
                subs = [canon_no_map(s) for s in lhs_s.split(".") if canon_no_map(s)]
                prods = [canon_no_map(s) for s in rhs_s.split(".") if canon_no_map(s)]
                cat_toks, solv_toks, reag_toks = [], [], []
                struct_reags: list[str] = []
                for col, dst in (
                    ("catalyst1", cat_toks),
                    ("solvent1", solv_toks),
                    ("solvent2", solv_toks),
                    ("reagent1", reag_toks),
                    ("reagent2", reag_toks),
                ):
                    val = str(row.get(col) or "").strip()
                    if val:
                        for p in val.split("."):
                            cp = canon_no_map(p)
                            if cp:
                                dst.append(cp)
                                struct_reags.append(cp)
                if not struct_reags:
                    continue
                cond_txt = _render_uspto_cond_prose(
                    reag_toks,
                    cat_toks,
                    solv_toks,
                    rng,
                    is_heated=(idx % 4 == 0),
                    is_cold=(idx % 7 == 0),
                    has_aq_workup=(idx % 5 == 0),
                )
                if not cond_txt.strip():
                    continue
                # Store empty `reagent_smiles` so raw Phase 1 uses NL text via Qwen3-4B QLoRA,
                # while preserving `structured_reagent_smiles` ONLY for reference / leakage tracking.
                rec = _make_record(
                    f"VAULT_V6_NLCOND_{idx}",
                    "vault_f_nl_cond_150",
                    subs,
                    [],
                    prods,
                    extra={
                        "conditions": cond_txt,
                        "structured_reagent_smiles": struct_reags,
                        "source_patent": src,
                    },
                )
                if rec is not None:
                    # Also register substrate+structured_reagents into vault_seen & forbidden
                    _register_keys(forbidden_canon, rec["substrate_smiles"], struct_reags)
                    _register_keys(vault_seen, rec["substrate_smiles"], struct_reags)
                    v6_rows.append(rec)
        suites_written["vault_f_nl_cond_150.jsonl"] = v6_rows
        print(f"  V6 (NL-Cond-150)   : {len(v6_rows)} items", flush=True)

        # Write all 6 vault JSONL files
        checksums: dict[str, dict[str, Any]] = {}
        total_vault = 0
        for fname, rows in suites_written.items():
            out_p = vault_dir / fname
            out_p.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
                encoding="utf-8",
            )
            total_vault += len(rows)
            checksums[fname] = {
                "count": len(rows),
                "sha256": _sha256(out_p),
            }

        # ------------------------------------------------------------------
        # Filter `data/splits/jev_10x_oof_pool.jsonl` atomically against vault_seen
        # ------------------------------------------------------------------
        pool_path = splits_dir / "jev_10x_oof_pool.jsonl"
        pool_before = 0
        pool_after = 0
        removed_by_domain: Counter[str] = Counter()
        kept_domain: Counter[str] = Counter()
        if pool_path.exists():
            kept_lines: list[str] = []
            for line in pool_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pool_before += 1
                row = json.loads(line)
                subs = row.get("substrate_smiles", [])
                reags = row.get("reagent_smiles", [])
                if _is_forbidden(vault_seen, subs, reags):
                    removed_by_domain[str(row.get("domain", "unknown"))] += 1
                    continue
                kept_lines.append(line)
                kept_domain[str(row.get("domain", "unknown"))] += 1
                pool_after += 1
            tmp_pool = splits_dir / "jev_10x_oof_pool.jsonl.tmp"
            tmp_pool.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
            tmp_pool.replace(pool_path)
            print(
                f"\n[Filter] jev_10x_oof_pool.jsonl: {pool_before} -> {pool_after} "
                f"(removed {pool_before - pool_after}: {dict(removed_by_domain)})",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Strict Programmatic 0-Overlap Audit Across All Corpora
        # ------------------------------------------------------------------
        vault_sub_keys: set[str] = set()
        for rows in suites_written.values():
            for r in rows:
                k = canon_set_key(r["substrate_smiles"])
                if k:
                    vault_sub_keys.add(k)

        audit_files = [
            "blind_test_300.jsonl",
            "blind_suite_b_human_150.jsonl",
            "blind_suite_c_fukuyama_120.jsonl",
            "blind_suite_d_ome_200.jsonl",
            "blind_suite_e_synepd_150.jsonl",
            "jev_10x_oof_pool.jsonl",
            "l4c_dual_oof_pool.jsonl",
            "rsi_train_pool.jsonl",
            "nl_cond_bench.jsonl",
            "llm_cond_sft_train.jsonl",
            "llm_cond_sft_val.jsonl",
        ]
        overlap_audit: dict[str, int] = {}
        for fn in audit_files:
            p = splits_dir / fn
            ov = 0
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if canon_set_key(r.get("substrate_smiles", [])) in vault_sub_keys:
                        ov += 1
            overlap_audit[fn] = ov
            if ov != 0:
                raise AssertionError(f"Zero-leakage violation: {fn} overlaps {ov} items with sealed_vault_v2!")

        # Also check raw L5 finetune TSV overlap against vault_sub_keys
        ov_l5 = 0
        with (splits_dir / "l5_finetune_multidomain.tsv").open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" not in line:
                    continue
                rct = line.split("\t", 1)[0].split(">", 1)[0]
                k_srt, k_set = _fast_raw_keys(rct)
                if k_srt in vault_sub_keys or k_set in vault_sub_keys:
                    ov_l5 += 1
        overlap_audit["l5_finetune_multidomain.tsv"] = ov_l5
        if ov_l5 != 0:
            raise AssertionError(f"Zero-leakage violation: l5_finetune_multidomain.tsv overlaps {ov_l5} rows!")

        manifest = {
            "version": "sealed_vault_v2",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "total_items": total_vault,
            "core_structured_items": sum(
                checksums[k]["count"] for k in checksums if k != "vault_f_nl_cond_150.jsonl"
            ),
            "suites": checksums,
            "jev_10x_pool_filter": {
                "before": pool_before,
                "after": pool_after,
                "removed": pool_before - pool_after,
                "removed_by_domain": dict(removed_by_domain),
                "kept_by_domain": dict(kept_domain),
            },
            "exclusion_source_counts": excl_stats,
            "zero_overlap_audit": overlap_audit,
        }
        (vault_dir / "vault_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        readme = """# Locked Final Test Vault v2 (`sealed_vault_v2`)

This directory contains **strictly locked, globally unseen final evaluation benchmarks** created under the 3-Tier evaluation separation protocol:

- **Tier 1 (Training / OOF / Aux)**: L4, L5, L4c, Qwen3-4B QLoRA, `jev_10x_oof_pool.jsonl`, `rsi_train_pool[:400]`
- **Tier 2 (Dev / Diagnostic)**: Old 918 suites (`blind_test_300` + `blind_suite_b..e`), `RSI-Holdout[400:500]`, `NL-Cond-Bench (180)`
- **Tier 3 (`sealed_vault_v2/`, Locked)**: Used **only once** at the end of a development cycle after all architecture, hyperparameter, and model-selection decisions are frozen on Tier 2.

## Protocol Rules
1. **NEVER** train, tune, mine hard negatives, or inspect individual failure cases from `sealed_vault_v2/`.
2. Every future training corpus builder MUST call `build_sealed_forbidden()`, which permanently registers all files in `sealed_vault_v2/`.
3. Run evaluation only via `scripts/eval_sealed_vault_v2.py`, which appends a tamper-evident entry to `data/rsi_logs/vault_v2_eval_ledger.jsonl`.
"""
        (vault_dir / "README.md").write_text(readme, encoding="utf-8")
        print(
            f"\n[Sealed Vault v2] Built {total_vault} globally unseen test items across 6 suites. Zero-overlap audit PASSED!",
            flush=True,
        )
        return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    build_vault(seed=args.seed)


if __name__ == "__main__":
    main()
