"""Build 10x Multi-Domain Zero-Leakage Jev v3 Dataset (`~10,000` Track B OOF + `25,000` Track A Aux).

Resource-Polite Design:
  - Caps CPU threads (`OMP/MKL/torch = 4`) and CUDA VRAM fraction (`<= 0.58`, ~4.65 GB peak on 8 GB RTX 4060)
    so the user's desktop remains responsive.
  - Never co-locates Qwen3-4B and L5 149M in VRAM (unloads Qwen3-4B before loading L5).
  - Stores embeddings and 268-dim diff_vec tensors in `torch.float16` to keep disk usage compact (< 1.2 GB).
  - Strictly enforces zero overlap against all 5 Sealed Blind Suites, oMe-Gold, RSI-Holdout[400:500],
    USPTO-Val-500, NL-Cond-Bench, and the held-out `crc32(source) % 20 == 0` USPTO patent bucket.

Stages:
  1. `pool`     -> `data/splits/jev_10x_oof_pool.jsonl`
  2. `parse_nl` -> `out/tmp/jev_10x_nl_cond_cache.jsonl`
  3. `rollout`  -> `out/tmp/jev_phase3_oof_raw_10x.jsonl` (resumable, reuses `jev_phase1_oof_raw.jsonl`)
  4. `caches`   -> `out/tmp/jev_phase3_aux_cache_10x.pt` + `out/tmp/jev_phase3_oof_cache_10x.pt`
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
from collections import Counter, defaultdict
import csv
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any
import zlib

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
import torch

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_jev_phase1_dataset import (  # noqa: E402
    _SyntheticPathwayStub,
    _cf_atom_or_charge_corrupt,
    _cf_ring_shuffle,
    _derive_red_flag_targets,
    _make_stub_from_dict,
    _matches,
    _serialize_bp_raw,
    build_sealed_forbidden,
)
from build_l5_rtta_and_oof_splits import _is_forbidden, _register_keys, canon_no_map  # noqa: E402
from build_multi_blind_and_train_splits import extract_rxn_from_entry  # noqa: E402
from build_nl_cond_benchmark_and_sft import _render_uspto_cond_prose  # noqa: E402
from eval_fukuyama_with_cond import _extract_full_conditions, _merge_reagent_smiles  # noqa: E402
from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    compute_v6_terminal_scores,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_pathway_reranker import extract_dual_track_v3_features  # noqa: E402
from orgchem_mech.chem.l5_macro_transformer import encode_smiles_pooled_l5  # noqa: E402
from orgchem_mech.chem.l6_chem_jev_lite import (  # noqa: E402
    RED_FLAG_CLASSES,
    extract_reaction_diff_and_fg_features,
    format_l5_context_smiles,
    infer_mechanism_family_labels,
)
from orgchem_mech.chem.llm_condition_parser import (  # noqa: E402
    condition_parse_to_vector,
    get_llm_condition_parser,
    unload_llm_condition_parser,
)
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _canon, _target_set  # noqa: E402


def _apply_resource_limits() -> None:
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.58)
        except Exception:
            pass


def _build_full_forbidden() -> set[str]:
    forbidden = build_sealed_forbidden()
    nl_p = ROOT / "data" / "splits" / "nl_cond_bench.jsonl"
    if nl_p.exists():
        for line in nl_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                _register_keys(forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))
    return forbidden


def _sub_key(subs: list[str]) -> str:
    return ".".join(sorted(canon_no_map(s) for s in subs if canon_no_map(s)))


def _heavy_atom_bounds_ok(subs: list[str], min_h: int = 2, max_h: int = 65) -> bool:
    mh = max(
        (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in subs if s and Chem.MolFromSmiles(s) is not None),
        default=0,
    )
    return min_h <= mh <= max_h


def _encode_smiles_chunked_fp16(smiles_list: list[str], chunk_size: int = 2048) -> torch.Tensor:
    """Encode large SMILES vocabularies cleanly within <= 58% VRAM cap in fp16 on CPU."""
    chunks: list[torch.Tensor] = []
    t0 = time.perf_counter()
    for start in range(0, len(smiles_list), chunk_size):
        sub = smiles_list[start : start + chunk_size]
        emb = encode_smiles_pooled_l5(sub, batch_size=32, to_cpu_fp16=True)
        if emb is None or emb.size(0) != len(sub):
            raise RuntimeError(f"L5 encoding failed at offset {start} (len={len(sub)})")
        chunks.append(emb.to(dtype=torch.float16, device="cpu"))
        if (start // chunk_size + 1) % 4 == 0 or start + chunk_size >= len(smiles_list):
            print(
                f"  [L5 Encode] {min(len(smiles_list), start + chunk_size)}/{len(smiles_list)} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    return torch.cat(chunks, dim=0)


def _extract_art_rxn(entry: dict[str, Any]) -> tuple[list[str], list[str], list[str], str] | None:
    steps = entry.get("steps") or []
    if not steps:
        return None
    lhs_raw = [canon_no_map(t) for t in str(steps[0].get("reactants", "")).split(".") if canon_no_map(t)]
    rhs_raw = [canon_no_map(t) for t in str(steps[-1].get("products", "")).split(".") if canon_no_map(t)]
    if not lhs_raw or not rhs_raw:
        return None
    # Keep organic substrates (>= 2 heavy atoms); tiny fragments stay in reags
    subs = [s for s in lhs_raw if Chem.MolFromSmiles(s) and Chem.MolFromSmiles(s).GetNumHeavyAtoms() >= 2]
    reags = [s for s in lhs_raw if s not in subs]
    if not subs:
        subs, reags = lhs_raw, []
    conds = [str(c.get("text", "")).strip() for c in (entry.get("conditions") or []) if str(c.get("text", "")).strip()]
    cond_str = ", ".join(dict.fromkeys(conds))
    return subs, reags, rhs_raw, cond_str


def _extract_synepd_rxn(rec: dict[str, Any]) -> tuple[list[str], list[str], list[str]] | None:
    rsmi = str(rec.get("rsmi") or "")
    if ">>" not in rsmi:
        return None
    lhs_s, rhs_s = rsmi.split(">>", 1)
    subs = [canon_no_map(t) for t in lhs_s.split(".") if canon_no_map(t)]
    prods = [canon_no_map(t) for t in rhs_s.split(".") if canon_no_map(t)]
    if not subs or not prods:
        return None
    return subs, [], prods


def stage_pool(forbidden: set[str], out_path: Path, *, seed: int = 20261202) -> list[dict[str, Any]]:
    """Stage 1: Assemble ~10,000 zero-leakage multi-domain Track B target reactions."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    ext_base = ROOT / "data" / "external"
    splits_dir = ROOT / "data" / "splits"

    rows_out: list[dict[str, Any]] = []
    seen_sub_keys: set[str] = set()
    domain_counts: Counter[str] = Counter()

    def _try_add(
        rid: str,
        domain: str,
        subs: list[str],
        reags: list[str],
        ans_prods: list[str],
        *,
        kind: str = "multistep",
        conditions: str = "",
        needs_nl_parse: bool = False,
    ) -> bool:
        subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
        reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
        if not subs_c or not _heavy_atom_bounds_ok(subs_c):
            return False
        tset = _target_set(subs_c, ans_prods)
        if not tset:
            return False
        if _is_forbidden(forbidden, subs_c, reags_c):
            return False
        sk = _sub_key(subs_c) + ">>" + _sub_key(reags_c)
        if not sk or sk in seen_sub_keys:
            return False
        seen_sub_keys.add(sk)
        rows_out.append(
            {
                "id": rid,
                "domain": domain,
                "kind": kind,
                "substrate_smiles": subs_c,
                "reagent_smiles": reags_c,
                "conditions": conditions,
                "needs_nl_parse": bool(needs_nl_parse and bool(conditions.strip())),
                "answer_product_smiles": sorted(tset),
            }
        )
        domain_counts[domain] += 1
        return True

    with suppress_rdkit_warnings():
        # 1. Reuse existing 1,200 l4c_dual_oof_pool items first so existing rollout is 100% preserved
        existing_pool = splits_dir / "l4c_dual_oof_pool.jsonl"
        if existing_pool.exists():
            for line in existing_pool.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r.get("id", ""))
                dom = "ome" if rid.startswith("OOF_OME") else ("uspto" if rid.startswith("OOF_USPTO") else "other")
                _try_add(
                    rid,
                    dom,
                    r.get("substrate_smiles", []),
                    r.get("reagent_smiles", []),
                    r.get("answer_product_smiles", []),
                    kind=str(r.get("kind", "multistep")),
                )

        # 2. All remaining non-sealed oMe_Combined_mapped
        ome_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "oMe_Combined_mapped.json"
        if ome_p.exists():
            ome_all = json.loads(ome_p.read_text(encoding="utf-8"))["data"]
            rng.shuffle(ome_all)
            for entry in ome_all:
                if str(entry.get("source", "")).lower() == "gold":
                    continue
                ext = extract_rxn_from_entry(entry)
                if ext is None:
                    continue
                subs, reags, prods = ext
                _try_add(f"J10X_OME_{entry.get('id', '')}", "ome", subs, reags, prods, kind="multistep")

        # 3. All non-sealed HumanBenchmark (~200)
        hb_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "350_HumanBenchmark_mapped.json"
        if hb_p.exists():
            hb_all = json.loads(hb_p.read_text(encoding="utf-8"))["data"]
            rng.shuffle(hb_all)
            for entry in hb_all:
                ext = extract_rxn_from_entry(entry)
                if ext is None:
                    continue
                subs, reags, prods = ext
                _try_add(f"J10X_HUMAN_{entry.get('id', '')}", "human", subs, reags, prods, kind="multistep")

        # 4. All non-sealed FukuyamaBench WITH full conditions (~199)
        fuk_files = sorted((ext_base / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms").glob("*/mechanism.json"))
        rng.shuffle(fuk_files)
        for fp in fuk_files:
            entry = json.loads(fp.read_text(encoding="utf-8"))
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            cond_txt = _extract_full_conditions(entry)
            _try_add(
                f"J10X_FUK_{fp.parent.name}",
                "fukuyama",
                subs,
                reags,
                prods,
                kind="multistep",
                conditions=cond_txt,
                needs_nl_parse=bool(cond_txt),
            )

        # 5. Non-sealed SynEPD polar (cap 1,600)
        syn_p = ext_base / "synepd" / "polar.json"
        if syn_p.exists():
            syn_recs = json.loads(syn_p.read_text(encoding="utf-8"))["records"]
            rng.shuffle(syn_recs)
            added = 0
            for rec in syn_recs:
                if added >= 1600:
                    break
                ext = _extract_synepd_rxn(rec)
                if ext is None:
                    continue
                subs, reags, prods = ext
                if _try_add(f"J10X_SYN_{rec.get('id', added)}", "synepd", subs, reags, prods, kind="elementary"):
                    added += 1

        # 6. Non-sealed rsi_train_pool[:400] (STRICTLY [:400], NEVER [400:500])
        rsi_p = splits_dir / "rsi_train_pool.jsonl"
        if rsi_p.exists():
            for row in [json.loads(l) for l in rsi_p.read_text(encoding="utf-8").splitlines() if l.strip()][:400]:
                _try_add(
                    f"J10X_RSI_{row.get('id', '')}",
                    "rsi",
                    row.get("substrate_smiles", []),
                    row.get("reagent_smiles", []),
                    row.get("answer_product_smiles", []),
                    kind=str(row.get("kind", "elementary")),
                )

        # 7. Non-sealed art_augmented_reactions (cap 800)
        art_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "art_augmented_reactions.json"
        if art_p.exists():
            art_recs = json.loads(art_p.read_text(encoding="utf-8"))["reactions"]
            rng.shuffle(art_recs)
            added = 0
            for entry in art_recs:
                if added >= 800:
                    break
                ext = _extract_art_rxn(entry)
                if ext is None:
                    continue
                subs, reags, prods, cond_txt = ext
                if _try_add(
                    f"J10X_ART_{entry.get('reaction_id', added)}",
                    "art",
                    subs,
                    reags,
                    prods,
                    kind="multistep",
                    conditions=cond_txt,
                    needs_nl_parse=bool(cond_txt),
                ):
                    added += 1

        # 8. Elementary open_100k parquets: mech_uspto_31k (cap 1,000) + pmechdb_elem (cap 600)
        for pq_name, cap in (("mech_uspto_31k_train.parquet", 1000), ("pmechdb_elem_train.parquet", 600)):
            pq_p = ext_base / "open_100k" / pq_name
            if not pq_p.exists():
                continue
            tbl = pq.read_table(str(pq_p), columns=["rxn_idx", "step_idx_forward", "elem_reac_min", "rxn_prod_min"])
            seen_rxn: set[int] = set()
            cand_indices = list(range(tbl.num_rows))
            rng.shuffle(cand_indices)
            added = 0
            for i in cand_indices:
                if added >= cap:
                    break
                if int(tbl["step_idx_forward"][i].as_py()) != 0:
                    continue
                ridx = int(tbl["rxn_idx"][i].as_py())
                if ridx in seen_rxn:
                    continue
                seen_rxn.add(ridx)
                subs = [s for s in str(tbl["elem_reac_min"][i].as_py() or "").split(".") if s.strip()]
                prods = [s for s in str(tbl["rxn_prod_min"][i].as_py() or "").split(".") if s.strip()]
                if _try_add(f"J10X_{pq_name[:6].upper()}_{ridx}", "elem_uspto", subs, [], prods, kind="elementary"):
                    added += 1

        # 9. USPTO Condition Train (cap 2,800; strictly skip crc32(source)%20 == 0 NL-Cond-Bench bucket!)
        uspto_csv = ext_base / "uspto_1m" / "uspto_condition_train.csv"
        if uspto_csv.exists():
            added = 0
            nl_added = 0
            with uspto_csv.open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    if added >= 2800:
                        break
                    src = str(row.get("source") or "").strip()
                    if src and (zlib.crc32(src.encode("utf-8")) % 20 == 0):
                        continue
                    rxn = str(row.get("canonical_rxn") or "").strip()
                    if ">>" not in rxn:
                        continue
                    lhs_s, rhs_s = rxn.split(">>", 1)
                    subs = [canon_no_map(s) for s in lhs_s.split(".") if canon_no_map(s)]
                    prods = [canon_no_map(s) for s in rhs_s.split(".") if canon_no_map(s)]
                    reags = []
                    cat_toks, solv_toks, reag_toks = [], [], []
                    for col, dst in (("catalyst1", cat_toks), ("solvent1", solv_toks), ("solvent2", solv_toks), ("reagent1", reag_toks), ("reagent2", reag_toks)):
                        val = str(row.get(col) or "").strip()
                        if val:
                            for p in val.split("."):
                                cp = canon_no_map(p)
                                if cp:
                                    dst.append(cp)
                                    reags.append(cp)
                    cond_txt = ""
                    use_nl = False
                    if nl_added < 600 and reags:
                        cond_txt = _render_uspto_cond_prose(
                            reag_toks,
                            cat_toks,
                            solv_toks,
                            rng,
                            is_heated=(idx % 4 == 0),
                            is_cold=(idx % 7 == 0),
                            has_aq_workup=(idx % 5 == 0),
                        )
                        use_nl = True
                    if _try_add(
                        f"J10X_USPTO_{idx}",
                        "uspto",
                        subs,
                        reags,
                        prods,
                        kind="uspto",
                        conditions=cond_txt,
                        needs_nl_parse=use_nl,
                    ):
                        added += 1
                        if use_nl:
                            nl_added += 1

    # Strict programmatic zero-leakage assertion on every assembled row
    for r in rows_out:
        if _is_forbidden(forbidden, r["substrate_smiles"], r["reagent_smiles"]):
            raise AssertionError(f"Zero-leakage check failed on {r['id']}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out) + "\n", encoding="utf-8")
    nl_cnt = sum(1 for r in rows_out if r.get("needs_nl_parse"))
    print(f"Assembled {len(rows_out):,} zero-leakage reactions -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"Domain breakdown: {dict(domain_counts)} | needs_nl_parse={nl_cnt}", flush=True)
    return rows_out


def stage_parse_nl(pool_rows: list[dict[str, Any]], cache_path: Path) -> dict[str, dict[str, Any]]:
    """Stage 2: Parse NL conditions (`batch_size=4`, <= 4.6 GB VRAM) and unload Qwen3-4B cleanly."""
    existing: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[str(obj["id"])] = obj["parsed"]

    targets = [r for r in pool_rows if r.get("needs_nl_parse") and r.get("conditions")]
    missing = [r for r in targets if str(r["id"]) not in existing]
    print(f"[parse_nl] targets={len(targets)}, already_cached={len(targets)-len(missing)}, to_parse={len(missing)}", flush=True)
    if not missing:
        return existing

    os.environ.pop("ORGCHEM_LLM_COND_ADAPTER", None)
    parser = get_llm_condition_parser()
    if parser is None:
        raise SystemExit("Qwen3-4B QLoRA condition parser not available!")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bsz = 4  # Low VRAM footprint (~3.3 GB) for desktop responsiveness
    try:
        for start in range(0, len(missing), bsz):
            chunk = missing[start : start + bsz]
            pairs = [(r["conditions"], ".".join(r["substrate_smiles"])) for r in chunk]
            res_list = parser.parse_batch(pairs, batch_size=bsz, max_new_tokens=260)
            for r, res in zip(chunk, res_list):
                existing[str(r["id"])] = res.to_dict()
            done = min(len(missing), start + bsz)
            if done % 32 == 0 or done == len(missing):
                cache_path.write_text(
                    "\n".join(
                        json.dumps({"id": r["id"], "parsed": existing[str(r["id"])]}, ensure_ascii=False)
                        for r in targets
                        if str(r["id"]) in existing
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(f"  [parse_nl] {done}/{len(missing)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        unload_llm_condition_parser()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[parse_nl] Unloaded Qwen3-4B & cleared CUDA cache.", flush=True)

    return existing


def stage_rollout(
    pool_rows: list[dict[str, Any]],
    nl_cache: dict[str, dict[str, Any]],
    raw_out_path: Path,
) -> None:
    """Stage 3: Resumable Phase 1 Beam-Search Rollout -> `out/tmp/jev_phase3_oof_raw_10x.jsonl`."""
    t0 = time.perf_counter()
    # Seed from existing jev_phase1_oof_raw.jsonl + any prior jev_phase3_oof_raw_10x.jsonl
    seed_raw: dict[str, dict[str, Any]] = {}
    p1_raw = ROOT / "out" / "tmp" / "jev_phase1_oof_raw.jsonl"
    if p1_raw.exists():
        for line in p1_raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                seed_raw[str(obj["id"])] = obj

    done_ids: set[str] = set()
    if raw_out_path.exists():
        for line in raw_out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_ids.add(str(obj["id"]))

    pool_map = {str(r["id"]): r for r in pool_rows}
    reused_written = 0
    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_out_path.open("a", encoding="utf-8") as fout:
        for rid, rec in seed_raw.items():
            if rid in pool_map and rid not in done_ids:
                rec_copy = dict(rec)
                rec_copy["domain"] = pool_map[rid]["domain"]
                rec_copy["cond_vec"] = condition_parse_to_vector(
                    None, reagent_smiles_str=".".join(rec_copy.get("reags", []))
                ).tolist()
                fout.write(json.dumps(rec_copy, ensure_ascii=False) + "\n")
                done_ids.add(rid)
                reused_written += 1

    todo = [r for r in pool_rows if str(r["id"]) not in done_ids]
    print(
        f"[rollout] total_pool={len(pool_rows)}, already_done={len(done_ids)} "
        f"(seeded_from_p1={reused_written}), todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return

    new_groups = 0
    t_roll = time.perf_counter()
    with suppress_rdkit_warnings(), raw_out_path.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(todo, start=1):
            rid = str(row["id"])
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            raw_cond_str = row.get("conditions") or ".".join(reags)
            parsed_json = nl_cache.get(rid)
            if parsed_json is not None and reags:
                parsed_json = _merge_reagent_smiles(parsed_json, reags, raw_cond_str)
            effective_reag = (
                (parsed_json or {}).get("l5_reagent_smiles") or ".".join(reags) or raw_cond_str
            )
            tgts = sorted(_target_set(subs, row.get("answer_product_smiles", [])))
            if not subs or not tgts:
                continue

            try:
                bps = run_elementary_beam_search(
                    subs,
                    effective_reag,
                    beam_width=6,
                    max_depth=6,
                    max_results=14,
                    use_l4c_pathway_reranker=True,
                    use_l4c_dual_reranker=False,
                    use_l6_chem_jev=False,
                    admit_low_conf_macro=True,
                    use_l5_macro=True,
                    parsed_cond_json=parsed_json,
                )
            except Exception:
                bps = []
            if len(bps) < 2:
                continue

            init_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
            for rf in _extract_initial_reagent_frags(effective_reag):
                if rf not in init_frags:
                    init_frags.append(rf)

            v6_scores = compute_v6_terminal_scores(bps, effective_reag)
            feats_64, _ = extract_dual_track_v3_features(
                bps, init_frags, reagent_smiles_str=effective_reag, v6_scores=v6_scores, parsed_cond_json=parsed_json
            )
            cond_vec = condition_parse_to_vector(parsed_json, reagent_smiles_str=effective_reag)
            in_set = {_canon(s) for s in subs if s}
            ys = [1.0 if _matches(bp, set(tgts), in_set) else 0.0 for bp in bps]
            rec = {
                "id": rid,
                "domain": row.get("domain", "other"),
                "kind": row.get("kind", "multistep"),
                "subs": [_canon(s) for s in subs],
                "reags": [_canon(s) for s in reags],
                "effective_reag": effective_reag,
                "targets": tgts,
                "init_frags": init_frags,
                "v6_scores": [[float(a), float(b)] for a, b in v6_scores],
                "candidates": [_serialize_bp_raw(bp) for bp in bps],
                "feats_64": feats_64.tolist(),
                "cond_vec": cond_vec.tolist(),
                "labels": ys,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            new_groups += 1
            if idx % 25 == 0:
                fout.flush()
            if idx % 100 == 0 or idx == len(todo):
                dt = time.perf_counter() - t_roll
                rate = idx / max(1e-3, dt)
                eta_min = (len(todo) - idx) / max(1e-3, rate) / 60.0
                print(
                    f"  [rollout] {idx}/{len(todo)} done (new_groups={new_groups}, {rate:.2f} it/s, ETA={eta_min:.1f} min)",
                    flush=True,
                )
    print(f"[rollout] Finished in {time.perf_counter()-t0:.1f}s -> {raw_out_path}", flush=True)


def _build_aux_10x_cache(forbidden: set[str], out_path: Path, *, max_aux: int = 25000, seed: int = 42) -> None:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    ext_base = ROOT / "data" / "external"
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add_rec(rid: str, subs: list[str], reags: list[str], prod: str, ome_types: list[str] | None = None) -> None:
        subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
        reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
        prod_c = canon_no_map(prod)
        if not subs_c or not prod_c or not _heavy_atom_bounds_ok(subs_c) or _is_forbidden(forbidden, subs_c, reags_c):
            return
        k = ".".join(sorted(subs_c)) + ">>" + prod_c
        if k in seen_keys:
            return
        seen_keys.add(k)
        mech_vec = infer_mechanism_family_labels(subs_c, reags_c, prod_c, ome_step_types=ome_types)
        records.append({"id": rid, "subs": subs_c, "reags": reags_c, "prod": prod_c, "mech_vec": mech_vec})

    with suppress_rdkit_warnings():
        ome_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "oMe_Combined_mapped.json"
        if ome_p.exists():
            for entry in json.loads(ome_p.read_text(encoding="utf-8"))["data"]:
                if str(entry.get("source", "")).lower() == "gold":
                    continue
                ext = extract_rxn_from_entry(entry)
                if ext:
                    subs, reags, prods = ext
                    tset = _target_set(subs, prods)
                    if tset:
                        ome_types = [str(m.get("type", "")) for m in entry.get("mechanism", []) if m.get("type")]
                        _add_rec(f"AUX_OME_{entry.get('id', '')}", subs, reags, max(tset, key=len), ome_types=ome_types)

        hb_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "350_HumanBenchmark_mapped.json"
        if hb_p.exists():
            for entry in json.loads(hb_p.read_text(encoding="utf-8"))["data"]:
                ext = extract_rxn_from_entry(entry)
                if ext:
                    subs, reags, prods = ext
                    tset = _target_set(subs, prods)
                    if tset:
                        _add_rec(f"AUX_HB_{entry.get('id', '')}", subs, reags, max(tset, key=len))

        syn_p = ext_base / "synepd" / "polar.json"
        if syn_p.exists():
            for rec in json.loads(syn_p.read_text(encoding="utf-8"))["records"]:
                ext = _extract_synepd_rxn(rec)
                if ext:
                    subs, reags, prods = ext
                    tset = _target_set(subs, prods)
                    if tset:
                        _add_rec(f"AUX_SYN_{rec.get('id', '')}", subs, reags, max(tset, key=len))

        art_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "art_augmented_reactions.json"
        if art_p.exists():
            for entry in json.loads(art_p.read_text(encoding="utf-8"))["reactions"]:
                ext = _extract_art_rxn(entry)
                if ext:
                    subs, reags, prods, _ = ext
                    tset = _target_set(subs, prods)
                    if tset:
                        _add_rec(f"AUX_ART_{entry.get('reaction_id', '')}", subs, reags, max(tset, key=len))

        rsi_p = ROOT / "data" / "splits" / "rsi_train_pool.jsonl"
        if rsi_p.exists():
            for row in [json.loads(l) for l in rsi_p.read_text(encoding="utf-8").splitlines() if l.strip()][:400]:
                subs = row.get("substrate_smiles", [])
                reags = row.get("reagent_smiles", [])
                tset = _target_set(subs, row.get("answer_product_smiles", []))
                if tset:
                    _add_rec(f"AUX_RSI_{row.get('id', '')}", subs, reags, max(tset, key=len))

        for pq_name, cap in (("mech_uspto_31k_train.parquet", 6000), ("pmechdb_elem_train.parquet", 3000)):
            pq_p = ext_base / "open_100k" / pq_name
            if not pq_p.exists():
                continue
            tbl = pq.read_table(str(pq_p), columns=["rxn_idx", "step_idx_forward", "elem_reac_min", "rxn_prod_min"])
            seen_rxn: set[int] = set()
            added = 0
            for i in range(tbl.num_rows):
                if added >= cap:
                    break
                if int(tbl["step_idx_forward"][i].as_py()) != 0:
                    continue
                ridx = int(tbl["rxn_idx"][i].as_py())
                if ridx in seen_rxn:
                    continue
                seen_rxn.add(ridx)
                subs = [s for s in str(tbl["elem_reac_min"][i].as_py() or "").split(".") if s.strip()]
                prods = [s for s in str(tbl["rxn_prod_min"][i].as_py() or "").split(".") if s.strip()]
                tset = _target_set(subs, prods)
                if tset:
                    _add_rec(f"AUX_{pq_name[:6]}_{ridx}", subs, [], max(tset, key=len))
                    added += 1

        uspto_csv = ext_base / "uspto_1m" / "uspto_condition_train.csv"
        if uspto_csv.exists():
            added = 0
            with uspto_csv.open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    if added >= 14000 or len(records) >= max_aux + 4000:
                        break
                    src = str(row.get("source") or "").strip()
                    if src and (zlib.crc32(src.encode("utf-8")) % 20 == 0):
                        continue
                    rxn = str(row.get("canonical_rxn") or "").strip()
                    if ">>" not in rxn:
                        continue
                    lhs_s, rhs_s = rxn.split(">>", 1)
                    subs = [s for s in lhs_s.split(".") if s.strip()]
                    prods = [s for s in rhs_s.split(".") if s.strip()]
                    reags = [str(row.get(c) or "").strip() for c in ("catalyst1", "solvent1", "solvent2", "reagent1", "reagent2") if str(row.get(c) or "").strip()]
                    tset = _target_set(subs, prods)
                    if tset:
                        _add_rec(f"AUX_USPTO_{idx}", subs, reags, max(tset, key=len))
                        added += 1

        rng.shuffle(records)
        records = records[:max_aux]
        print(f"Building Track A Aux 10x features for {len(records):,} multi-domain reactions...", flush=True)

        by_mech: dict[int, list[tuple[str, int]]] = defaultdict(list)
        for rec in records:
            pm = Chem.MolFromSmiles(rec["prod"])
            hv = pm.GetNumHeavyAtoms() if pm is not None else 0
            if hv >= 4:
                for m_i, v in enumerate(rec["mech_vec"]):
                    if v > 0.5:
                        by_mech[m_i].append((rec["prod"], hv))

        all_unique_smiles: set[str] = set()
        groups_meta: list[dict[str, Any]] = []
        for idx, rec in enumerate(records, start=1):
            subs, reags, gt_prod = rec["subs"], rec["reags"], rec["prod"]
            reag_str = ".".join(reags)
            ctx_str = format_l5_context_smiles(subs, reag_str)
            all_unique_smiles.add(ctx_str)
            all_unique_smiles.add(gt_prod)

            init_frags = list(subs)
            for rf in _extract_initial_reagent_frags(reag_str):
                if rf not in init_frags:
                    init_frags.append(rf)

            cand_stubs = [_SyntheticPathwayStub("aux_gt", ".".join(subs), gt_prod, gt_prod)]
            cand_labels = [1.0]
            cand_flag_targets = [[0.0] * len(RED_FLAG_CLASSES)]
            used_cands = {gt_prod}

            for fn in (_cf_ring_shuffle, lambda s: _cf_atom_or_charge_corrupt(s, rng)):
                cf_smi = fn(gt_prod)
                if cf_smi and cf_smi not in used_cands:
                    used_cands.add(cf_smi)
                    st_cf = _SyntheticPathwayStub("aux_cf", ".".join(subs), cf_smi, cf_smi)
                    cand_stubs.append(st_cf)
                    cand_labels.append(0.0)
                    cand_flag_targets.append(_derive_red_flag_targets(init_frags, reag_str, st_cf, False, {gt_prod}))
                    all_unique_smiles.add(cf_smi)

            active_mechs = [m_i for m_i, v in enumerate(rec["mech_vec"]) if v > 0.5]
            pool_negs = by_mech[rng.choice(active_mechs)] if active_mechs and by_mech[active_mechs[0]] else []
            gt_hv = Chem.MolFromSmiles(gt_prod).GetNumHeavyAtoms() if Chem.MolFromSmiles(gt_prod) else 10
            tries = 0
            while len(cand_stubs) < 6 and tries < 18 and pool_negs:
                tries += 1
                neg_smi, neg_hv = rng.choice(pool_negs)
                if neg_smi not in used_cands and abs(neg_hv - gt_hv) <= 8:
                    used_cands.add(neg_smi)
                    st_n = _SyntheticPathwayStub("aux_neg", ".".join(subs), neg_smi, neg_smi)
                    cand_stubs.append(st_n)
                    cand_labels.append(0.0)
                    cand_flag_targets.append(_derive_red_flag_targets(init_frags, reag_str, st_n, False, {gt_prod}))
                    all_unique_smiles.add(neg_smi)

            if len(cand_stubs) < 2:
                continue

            v6_sc = compute_v6_terminal_scores(cand_stubs, reag_str)
            feats_64, _ = extract_dual_track_v3_features(cand_stubs, init_frags, reagent_smiles_str=reag_str, v6_scores=v6_sc)
            cand_smis = [canon_no_map(st.major_product_smiles) for st in cand_stubs]
            cond_vec = condition_parse_to_vector(None, reagent_smiles_str=reag_str)
            diff_vec = extract_reaction_diff_and_fg_features(subs, cand_smis)

            groups_meta.append(
                {
                    "id": rec["id"],
                    "ctx_str": ctx_str,
                    "cand_smis": cand_smis,
                    "feats_64": torch.from_numpy(feats_64),
                    "cond_vec": torch.from_numpy(cond_vec),
                    "diff_vec": torch.from_numpy(diff_vec).to(dtype=torch.float16),
                    "labels": torch.tensor(cand_labels, dtype=torch.float32),
                    "mech_vec": torch.tensor(rec["mech_vec"], dtype=torch.float32),
                    "flag_targets": torch.tensor(cand_flag_targets, dtype=torch.float32),
                }
            )
            if idx % 2500 == 0 or idx == len(records):
                print(f"  [Aux Features] {idx}/{len(records)} groups prepared", flush=True)

    vocab = sorted(all_unique_smiles)
    smi_to_idx = {s: i for i, s in enumerate(vocab)}
    print(f"Encoding {len(vocab):,} unique Track A 10x SMILES in chunked fp16...", flush=True)
    emb_tensor = _encode_smiles_chunked_fp16(vocab, chunk_size=2048)

    final_groups = []
    for g in groups_meta:
        final_groups.append(
            {
                "id": g["id"],
                "ctx_idx": smi_to_idx[g["ctx_str"]],
                "cand_idx": [smi_to_idx[s] for s in g["cand_smis"]],
                "feats_64": g["feats_64"],
                "cond_vec": g["cond_vec"],
                "diff_vec": g["diff_vec"],
                "labels": g["labels"],
                "mech_vec": g["mech_vec"],
                "flag_targets": g["flag_targets"],
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"groups": final_groups, "embeddings": emb_tensor, "vocab": vocab}, str(out_path))
    print(f"Saved Track A 10x cache ({len(final_groups):,} groups) -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def _build_oof_10x_cache(
    forbidden: set[str],
    raw_oof_path: Path,
    val_raw_path: Path,
    out_path: Path,
    *,
    seed: int = 42,
) -> None:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    tr_raw = [json.loads(l) for l in raw_oof_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_raw = [json.loads(l) for l in val_raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    all_unique_smiles: set[str] = set()
    tr_meta: list[dict[str, Any]] = []
    val_meta: list[dict[str, Any]] = []
    dom_ctr: Counter[str] = Counter()

    def _convert(rec: dict[str, Any], *, is_train: bool) -> dict[str, Any] | None:
        ys = list(rec["labels"])
        if is_train and (sum(ys) <= 0.0 or sum(ys) >= len(ys)):
            return None
        subs = list(rec["subs"])
        reags = list(rec["reags"])
        reag_str = rec.get("effective_reag") or ".".join(reags)
        if is_train and _is_forbidden(forbidden, subs, reags):
            raise AssertionError(f"Zero-leakage breach in OOF rollout: {rec['id']}")

        tgts = set(rec["targets"])
        init_frags = list(rec["init_frags"])
        ctx_str = format_l5_context_smiles(subs, reag_str)
        all_unique_smiles.add(ctx_str)

        cands_raw = list(rec["candidates"])
        stubs = [_make_stub_from_dict(c, i) for i, c in enumerate(cands_raw)]
        v6_sc = [(float(a), float(b)) for a, b in rec["v6_scores"]]
        gt_first = sorted(tgts)[0]
        mech_vec = infer_mechanism_family_labels(subs, reags, gt_first)
        flag_targets = [
            _derive_red_flag_targets(init_frags, reag_str, st, ys[i] > 0.5, tgts)
            for i, st in enumerate(stubs)
        ]
        feats_64 = np.asarray(rec["feats_64"], dtype=np.float32)

        if is_train:
            used_cands = {_canon(st.major_product_smiles) for st in stubs} | tgts
            neg_indices = [i for i, y in enumerate(ys) if y < 0.5]
            cf_items: list[tuple[str, str]] = []
            cf1 = _cf_ring_shuffle(gt_first)
            if cf1 and cf1 not in used_cands:
                cf_items.append((cf1, "SCAFFOLD_OR_RING_HALLUCINATION"))
                used_cands.add(cf1)
            cf2 = _cf_atom_or_charge_corrupt(gt_first, rng)
            if cf2 and cf2 not in used_cands:
                cf_items.append((cf2, "ATOM_OR_CHARGE_VIOLATION"))
                used_cands.add(cf2)
            if cf_items:
                extra_stubs, extra_v6, extra_flags = [], [], []
                for cf_smi, flag_name in cf_items[:2]:
                    decoy = stubs[rng.choice(neg_indices) if neg_indices else 0]
                    st_new = _SyntheticPathwayStub(
                        pathway_id=f"cf_{flag_name.lower()}",
                        reactant_smiles=".".join(subs),
                        major_product_smiles=cf_smi,
                        all_product_smiles=cf_smi,
                        total_score=decoy.total_score - 0.5,
                        depth=decoy.depth,
                        bu_raw_score=decoy.bu_raw_score,
                        bu_rank=decoy.bu_rank,
                        l5_prob=max(0.05, decoy.l5_prob * 0.7),
                        l5_max_prob=max(0.05, decoy.l5_max_prob * 0.7),
                        l5_vote_frac=decoy.l5_vote_frac,
                        l5_rank=decoy.l5_rank,
                        is_macro_only=decoy.is_macro_only,
                    )
                    extra_stubs.append(st_new)
                    extra_v6.append(v6_sc[neg_indices[0]] if neg_indices else (0.0, 0.0))
                    ys.append(0.0)
                    ft = [0.0] * len(RED_FLAG_CLASSES)
                    ft[RED_FLAG_CLASSES.index(flag_name)] = 1.0
                    extra_flags.append(ft)
                extra_f64, _ = extract_dual_track_v3_features(
                    extra_stubs, init_frags, reagent_smiles_str=reag_str, v6_scores=extra_v6
                )
                feats_64 = np.concatenate([feats_64, extra_f64], axis=0)
                stubs.extend(extra_stubs)
                flag_targets.extend(extra_flags)

        cand_smis = [canon_no_map(st.major_product_smiles) for st in stubs]
        for s in cand_smis:
            all_unique_smiles.add(s)

        cond_vec = (
            np.asarray(rec["cond_vec"], dtype=np.float32)
            if rec.get("cond_vec")
            else condition_parse_to_vector(None, reagent_smiles_str=reag_str)
        )
        diff_vec = extract_reaction_diff_and_fg_features(subs, cand_smis)
        dom = str(rec.get("domain") or "other")
        if is_train:
            dom_ctr[dom] += 1
        return {
            "id": rec["id"],
            "domain": dom,
            "ctx_str": ctx_str,
            "cand_smis": cand_smis,
            "feats_64": torch.from_numpy(feats_64),
            "cond_vec": torch.from_numpy(cond_vec),
            "diff_vec": torch.from_numpy(diff_vec).to(dtype=torch.float16),
            "raw_scores": torch.tensor([float(st.total_score) for st in stubs], dtype=torch.float32),
            "labels": torch.tensor(ys, dtype=torch.float32),
            "mech_vec": torch.tensor(mech_vec, dtype=torch.float32),
            "flag_targets": torch.tensor(flag_targets, dtype=torch.float32),
        }

    with suppress_rdkit_warnings():
        for i, r in enumerate(tr_raw, start=1):
            g = _convert(r, is_train=True)
            if g is not None:
                tr_meta.append(g)
            if i % 1000 == 0 or i == len(tr_raw):
                print(f"  [OOF Features] {i}/{len(tr_raw)} (contrastive={len(tr_meta)})", flush=True)
        for r in val_raw:
            g = _convert(r, is_train=False)
            if g is not None:
                val_meta.append(g)

    print(f"Contrastive Track B OOF domain distribution: {dict(dom_ctr)} | total={len(tr_meta)}", flush=True)
    if len(tr_meta) < 5000:
        print(f"WARNING: contrastive OOF groups = {len(tr_meta)} (< 5,000 target).", flush=True)

    vocab = sorted(all_unique_smiles)
    smi_to_idx = {s: i for i, s in enumerate(vocab)}
    print(f"Encoding {len(vocab):,} unique Track B 10x SMILES in chunked fp16...", flush=True)
    emb_tensor = _encode_smiles_chunked_fp16(vocab, chunk_size=2048)

    def _finalize(meta_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": g["id"],
                "domain": g["domain"],
                "ctx_idx": smi_to_idx[g["ctx_str"]],
                "cand_idx": [smi_to_idx[s] for s in g["cand_smis"]],
                "feats_64": g["feats_64"],
                "cond_vec": g["cond_vec"],
                "diff_vec": g["diff_vec"],
                "raw_scores": g["raw_scores"],
                "labels": g["labels"],
                "mech_vec": g["mech_vec"],
                "flag_targets": g["flag_targets"],
            }
            for g in meta_list
        ]

    train_groups = _finalize(tr_meta)
    val_groups = _finalize(val_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_groups": train_groups,
            "val_groups": val_groups,
            "embeddings": emb_tensor,
            "vocab": vocab,
            "domain_counts": dict(dom_ctr),
        },
        str(out_path),
    )
    print(
        f"Saved Track B 10x cache (train={len(train_groups):,}, val={len(val_groups)}) "
        f"-> {out_path} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "pool", "parse_nl", "rollout", "caches"], default="all")
    ap.add_argument("--max-aux", type=int, default=25000)
    args = ap.parse_args()

    _apply_resource_limits()
    splits_dir = ROOT / "data" / "splits"
    out_dir = ROOT / "out" / "tmp"
    pool_path = splits_dir / "jev_10x_oof_pool.jsonl"
    nl_cache_path = out_dir / "jev_10x_nl_cond_cache.jsonl"
    raw_oof_path = out_dir / "jev_phase3_oof_raw_10x.jsonl"
    val_raw_path = out_dir / "jev_phase1_val_raw.jsonl"
    aux_cache_path = out_dir / "jev_phase3_aux_cache_10x.pt"
    oof_cache_path = out_dir / "jev_phase3_oof_cache_10x.pt"

    forbidden = _build_full_forbidden()
    print(f"Full forbidden keys (sealed + nl_cond_bench): {len(forbidden):,}", flush=True)

    if args.stage in ("all", "pool"):
        pool_rows = stage_pool(forbidden, pool_path)
    else:
        pool_rows = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage in ("all", "parse_nl"):
        nl_cache = stage_parse_nl(pool_rows, nl_cache_path)
    else:
        nl_cache = {}
        if nl_cache_path.exists():
            for line in nl_cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    nl_cache[str(obj["id"])] = obj["parsed"]

    if args.stage in ("all", "rollout"):
        stage_rollout(pool_rows, nl_cache, raw_oof_path)

    if args.stage in ("all", "caches"):
        _build_aux_10x_cache(forbidden, aux_cache_path, max_aux=args.max_aux)
        _build_oof_10x_cache(forbidden, raw_oof_path, val_raw_path, oof_cache_path)


if __name__ == "__main__":
    main()
