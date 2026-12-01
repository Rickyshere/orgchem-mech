"""Build Phase 2 / L6 Chem-Jev-Lite v2 zero-leakage caches with `cond_vec (28)` and `diff_vec (268)`.

Reuses existing `out/tmp/jev_phase1_oof_raw.jsonl` and `jev_phase1_val_raw.jsonl` (zero
redundant beam search) and enforces strict zero-leakage against `sealed_forbidden`
(including all 5 Sealed Blind Suites, oMe-Gold, RSI-Holdout[400:500], USPTO-Val-500)
plus `data/splits/nl_cond_bench.jsonl`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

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
    build_sealed_forbidden,
)
from build_l5_rtta_and_oof_splits import _is_forbidden, _register_keys, canon_no_map  # noqa: E402
from build_multi_blind_and_train_splits import extract_rxn_from_entry  # noqa: E402
from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    compute_v6_terminal_scores,
)
from orgchem_mech.chem.l4_pathway_reranker import extract_dual_track_v3_features  # noqa: E402
from orgchem_mech.chem.l5_macro_transformer import encode_smiles_pooled_l5  # noqa: E402
from orgchem_mech.chem.l6_chem_jev_lite import (  # noqa: E402
    FLAG_TO_IDX,
    RED_FLAG_CLASSES,
    extract_reaction_diff_and_fg_features,
    format_l5_context_smiles,
    infer_mechanism_family_labels,
)
from orgchem_mech.chem.llm_condition_parser import condition_parse_to_vector  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _canon, _target_set  # noqa: E402


def _build_full_forbidden() -> set[str]:
    forbidden = build_sealed_forbidden()
    nl_p = ROOT / "data" / "splits" / "nl_cond_bench.jsonl"
    if nl_p.exists():
        for line in nl_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                _register_keys(forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))
    return forbidden


def _build_aux_v2_cache(
    forbidden: set[str],
    out_path: Path,
    *,
    max_aux: int = 3500,
    seed: int = 42,
) -> None:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    ext_base = ROOT / "data" / "external"
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add_rec(rid: str, subs: list[str], reags: list[str], prod: str, ome_types: list[str] | None = None) -> None:
        subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
        reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
        prod_c = canon_no_map(prod)
        if not subs_c or not prod_c or _is_forbidden(forbidden, subs_c, reags_c):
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
                if ext is None:
                    continue
                subs, reags, prods = ext
                tset = _target_set(subs, prods)
                if tset:
                    ome_types = [str(m.get("type", "")) for m in entry.get("mechanism", []) if m.get("type")]
                    _add_rec(f"AUX_OME_{entry.get('id', '')}", subs, reags, max(tset, key=len), ome_types=ome_types)

        rsi_p = ROOT / "data" / "splits" / "rsi_train_pool.jsonl"
        if rsi_p.exists():
            for row in [json.loads(l) for l in rsi_p.read_text(encoding="utf-8").splitlines() if l.strip()][:400]:
                subs = row.get("substrate_smiles", [])
                reags = row.get("reagent_smiles", [])
                tset = _target_set(subs, row.get("answer_product_smiles", []))
                if tset:
                    _add_rec(f"AUX_RSI_{row.get('id', '')}", subs, reags, max(tset, key=len))

        for pq_name, cap in (("mech_uspto_31k_train.parquet", 1500), ("pmechdb_elem_train.parquet", 800)):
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

        rng.shuffle(records)
        records = records[:max_aux]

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
        for rec in records:
            subs = rec["subs"]
            reags = rec["reags"]
            reag_str = ".".join(reags)
            gt_prod = rec["prod"]
            ctx_str = format_l5_context_smiles(subs, reag_str)
            all_unique_smiles.add(ctx_str)
            all_unique_smiles.add(gt_prod)

            init_frags = list(subs)
            for rf in _extract_initial_reagent_frags(reag_str):
                if rf not in init_frags:
                    init_frags.append(rf)

            cand_stubs: list[Any] = [
                _SyntheticPathwayStub("aux_gt", ".".join(subs), gt_prod, gt_prod)
            ]
            cand_labels = [1.0]
            cand_flag_targets = [[0.0] * len(RED_FLAG_CLASSES)]
            used_cands = {gt_prod}

            cf_shuf = _cf_ring_shuffle(gt_prod)
            if cf_shuf and cf_shuf not in used_cands:
                used_cands.add(cf_shuf)
                cand_stubs.append(_SyntheticPathwayStub("cf_shuf", ".".join(subs), cf_shuf, cf_shuf))
                cand_labels.append(0.0)
                fl = [0.0] * len(RED_FLAG_CLASSES)
                fl[FLAG_TO_IDX["SCAFFOLD_OR_RING_HALLUCINATION"]] = 1.0
                cand_flag_targets.append(fl)

            cf_atom = _cf_atom_or_charge_corrupt(gt_prod, rng)
            if cf_atom and cf_atom not in used_cands:
                used_cands.add(cf_atom)
                cand_stubs.append(_SyntheticPathwayStub("cf_atom", ".".join(subs), cf_atom, cf_atom))
                cand_labels.append(0.0)
                fl = [0.0] * len(RED_FLAG_CLASSES)
                fl[FLAG_TO_IDX["ATOM_OR_CHARGE_VIOLATION"]] = 1.0
                cand_flag_targets.append(fl)

            gt_m = Chem.MolFromSmiles(gt_prod)
            gt_hv = gt_m.GetNumHeavyAtoms() if gt_m is not None else 10
            other_classes = [i for i, v in enumerate(rec["mech_vec"]) if v < 0.5 and by_mech.get(i)]
            if other_classes:
                c_pool = by_mech[rng.choice(other_classes)]
                for _ in range(6):
                    cand_sw, chv = rng.choice(c_pool)
                    if cand_sw not in used_cands and 0.55 * gt_hv <= chv <= 1.75 * gt_hv:
                        used_cands.add(cand_sw)
                        cand_stubs.append(_SyntheticPathwayStub("cf_swap", ".".join(subs), cand_sw, cand_sw))
                        cand_labels.append(0.0)
                        fl = [0.0] * len(RED_FLAG_CLASSES)
                        fl[FLAG_TO_IDX["MECHANISM_OR_CONDITION_MISMATCH"]] = 1.0
                        cand_flag_targets.append(fl)
                        break

            main_sub = max(subs, key=lambda s: (Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0))
            if main_sub not in used_cands:
                used_cands.add(main_sub)
                cand_stubs.append(_SyntheticPathwayStub("cf_noop", ".".join(subs), main_sub, main_sub))
                cand_labels.append(0.0)
                fl = [0.0] * len(RED_FLAG_CLASSES)
                fl[FLAG_TO_IDX["PREMATURE_STOP_OR_OVER_DISSOCIATION"]] = 1.0
                cand_flag_targets.append(fl)

            if len(cand_stubs) < 2:
                continue

            feats_64, _ = extract_dual_track_v3_features(
                cand_stubs, init_frags, reagent_smiles_str=reag_str, v6_scores=[(0.5, 0.5)] * len(cand_stubs)
            )
            cand_strs = [st.major_product_smiles for st in cand_stubs]
            for s in cand_strs:
                all_unique_smiles.add(s)
            cond_vec = condition_parse_to_vector(None, reagent_smiles_str=reag_str)
            diff_vec = extract_reaction_diff_and_fg_features(subs, cand_strs)

            groups_meta.append(
                {
                    "id": rec["id"],
                    "ctx_str": ctx_str,
                    "cand_strs": cand_strs,
                    "feats_64": feats_64,
                    "cond_vec": cond_vec,
                    "diff_vec": diff_vec,
                    "labels": np.asarray(cand_labels, dtype=np.float32),
                    "mech_vec": np.asarray(rec["mech_vec"], dtype=np.float32),
                    "flag_targets": np.asarray(cand_flag_targets, dtype=np.float32),
                }
            )

    smiles_list = sorted(all_unique_smiles)
    print(f"Encoding {len(smiles_list):,} unique Track A v2 SMILES...", flush=True)
    embs = encode_smiles_pooled_l5(smiles_list, batch_size=128, to_cpu_fp16=True)
    if embs is None:
        raise RuntimeError("L5 checkpoint unavailable!")
    smi_to_idx = {s: i for i, s in enumerate(smiles_list)}

    compact = [
        {
            "id": g["id"],
            "ctx_idx": smi_to_idx[g["ctx_str"]],
            "cand_idx": [smi_to_idx[s] for s in g["cand_strs"]],
            "feats_64": torch.from_numpy(g["feats_64"]),
            "cond_vec": torch.from_numpy(g["cond_vec"]),
            "diff_vec": torch.from_numpy(g["diff_vec"]),
            "labels": torch.from_numpy(g["labels"]),
            "mech_vec": torch.from_numpy(g["mech_vec"]),
            "flag_targets": torch.from_numpy(g["flag_targets"]),
        }
        for g in groups_meta
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeddings": embs, "groups": compact}, str(out_path))
    print(f"Saved Track A v2 cache ({len(compact)} groups) -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def _build_oof_v2_cache(forbidden: set[str], out_dir: Path, *, seed: int = 42) -> None:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    tr_raw_p = out_dir / "jev_phase1_oof_raw.jsonl"
    va_raw_p = out_dir / "jev_phase1_val_raw.jsonl"
    if not tr_raw_p.exists() or not va_raw_p.exists():
        raise SystemExit("Missing jev_phase1_oof_raw.jsonl / val_raw.jsonl!")

    tr_raw = [json.loads(l) for l in tr_raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in va_raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Verify zero leakage of train rows against sealed + nl_cond_bench
    for r in tr_raw:
        if _is_forbidden(forbidden, r.get("subs", []), r.get("reags", [])):
            raise AssertionError(f"Zero-leakage violation in OOF train row: {r.get('id')}")

    all_unique_smiles: set[str] = set()

    def _prep(rec: dict[str, Any], *, add_cf: bool) -> dict[str, Any] | None:
        ys = list(rec["labels"])
        if add_cf and (sum(ys) <= 0.0 or sum(ys) >= len(ys)):
            return None
        subs = rec["subs"]
        reags = rec["reags"]
        reag_str = ".".join(reags)
        tgts = set(rec["targets"])
        init_frags = rec["init_frags"]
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

        if add_cf:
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
            # Harder negative: unchanged main substrate (premature stop)
            main_sub = max(subs, key=lambda s: (Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0))
            if main_sub not in used_cands:
                cf_items.append((main_sub, "PREMATURE_STOP_OR_OVER_DISSOCIATION"))
                used_cands.add(main_sub)

            if cf_items:
                extra_stubs, extra_v6, extra_flags = [], [], []
                for cf_smi, flag_name in cf_items:
                    decoy_idx = rng.choice(neg_indices) if neg_indices else 0
                    decoy = stubs[decoy_idx]
                    extra_stubs.append(
                        _SyntheticPathwayStub(
                            f"cf_{flag_name.lower()}",
                            ".".join(subs),
                            cf_smi,
                            cf_smi,
                            total_score=decoy.total_score,
                            depth=decoy.depth,
                            bu_raw_score=decoy.bu_raw_score,
                            bu_rank=decoy.bu_rank,
                            l5_prob=max(0.55, decoy.l5_prob),
                            l5_max_prob=max(0.60, decoy.l5_max_prob),
                            l5_vote_frac=decoy.l5_vote_frac,
                            l5_rank=decoy.l5_rank,
                            is_consensus=False,
                            is_astar_unfolded=False,
                            is_macro_only=True,
                        )
                    )
                    extra_v6.append(v6_sc[decoy_idx])
                    fl = [0.0] * len(RED_FLAG_CLASSES)
                    fl[FLAG_TO_IDX[flag_name]] = 1.0
                    extra_flags.append(fl)
                combined_stubs = stubs + extra_stubs
                combined_feats_64, _ = extract_dual_track_v3_features(
                    combined_stubs, init_frags, reagent_smiles_str=reag_str, v6_scores=v6_sc + extra_v6
                )
                combined_feats_64[: len(stubs), :50] = feats_64[:, :50]
                feats_64 = combined_feats_64
                stubs = combined_stubs
                ys.extend([0.0] * len(extra_stubs))
                flag_targets.extend(extra_flags)

        cand_strs = [_canon(st.major_product_smiles) for st in stubs]
        for s in cand_strs:
            all_unique_smiles.add(s)
        raw_scores = np.array([float(st.total_score) for st in stubs], dtype=np.float32)
        cond_vec = condition_parse_to_vector(None, reagent_smiles_str=reag_str)
        diff_vec = extract_reaction_diff_and_fg_features(subs, cand_strs)

        return {
            "id": rec["id"],
            "ctx_str": ctx_str,
            "cand_strs": cand_strs,
            "feats_64": feats_64,
            "cond_vec": cond_vec,
            "diff_vec": diff_vec,
            "raw_scores": raw_scores,
            "labels": np.asarray(ys, dtype=np.float32),
            "mech_vec": np.asarray(mech_vec, dtype=np.float32),
            "flag_targets": np.asarray(flag_targets, dtype=np.float32),
        }

    with suppress_rdkit_warnings():
        tr_prep = [g for r in tr_raw if (g := _prep(r, add_cf=True)) is not None]
        va_prep = [g for r in va_raw if (g := _prep(r, add_cf=False)) is not None]

    smiles_list = sorted(all_unique_smiles)
    print(f"Encoding {len(smiles_list):,} unique Track B v2 SMILES...", flush=True)
    embs = encode_smiles_pooled_l5(smiles_list, batch_size=128, to_cpu_fp16=True)
    if embs is None:
        raise RuntimeError("L5 checkpoint unavailable!")
    smi_to_idx = {s: i for i, s in enumerate(smiles_list)}

    def _compact(gs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": g["id"],
                "ctx_idx": smi_to_idx[g["ctx_str"]],
                "cand_idx": [smi_to_idx[s] for s in g["cand_strs"]],
                "feats_64": torch.from_numpy(g["feats_64"]),
                "cond_vec": torch.from_numpy(g["cond_vec"]),
                "diff_vec": torch.from_numpy(g["diff_vec"]),
                "raw_scores": torch.from_numpy(g["raw_scores"]),
                "labels": torch.from_numpy(g["labels"]),
                "mech_vec": torch.from_numpy(g["mech_vec"]),
                "flag_targets": torch.from_numpy(g["flag_targets"]),
            }
            for g in gs
        ]

    out_p = out_dir / "jev_phase2_oof_cache.pt"
    torch.save({"embeddings": embs, "train_groups": _compact(tr_prep), "val_groups": _compact(va_prep)}, str(out_p))
    print(
        f"Saved Track B v2 cache ({len(tr_prep)} train, {len(va_prep)} val) -> {out_p} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out/tmp")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    forbidden = _build_full_forbidden()
    print(f"Full forbidden keys (sealed + nl_cond_bench): {len(forbidden):,}", flush=True)
    _build_aux_v2_cache(forbidden, out_dir / "jev_phase2_aux_cache.pt", max_aux=3500, seed=args.seed)
    _build_oof_v2_cache(forbidden, out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
