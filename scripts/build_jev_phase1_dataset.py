"""Build strictly zero-leakage datasets and frozen L5 encoder caches for Phase 1 Chem-Jev-Lite.

Strictly Zero-Leakage:
  - Reconstructs `sealed_forbidden` from all 5 Sealed Blind Suites, oMe-Gold,
    USPTO-Val-500, and RSI-Holdout[400:500], and asserts ZERO overlap with any
    training reaction in Track A (auxiliary mechanism corpus) or Track B (OOF groups).

Outputs under `--out-dir` (default `out/tmp`):
  - `jev_phase1_aux_mech_cache.pt`: Auxiliary mechanism + counterfactual corpus
    (oMe-silver + mech_uspto_31k_train + pmechdb_elem_train + rsi_train_pool[:400])
  - `jev_phase1_oof_raw.jsonl` / `jev_phase1_val_raw.jsonl`: Resumable raw candidate groups
  - `jev_phase1_oof_cache.pt`: Real OOF contrastive groups + counterfactual negatives
    + validation (`RSI-Holdout[400:500]`) groups with pre-encoded fp16 L5 embeddings.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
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

from build_l5_rtta_and_oof_splits import (  # noqa: E402
    _is_forbidden,
    _register_keys,
    canon_no_map,
)
from build_multi_blind_and_train_splits import extract_rxn_from_entry  # noqa: E402
from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    compute_v6_terminal_scores,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_pathway_reranker import extract_dual_track_v3_features  # noqa: E402
from orgchem_mech.chem.l5_macro_transformer import encode_smiles_pooled_l5  # noqa: E402
from orgchem_mech.chem.l6_chem_jev_lite import (  # noqa: E402
    FLAG_TO_IDX,
    MECHANISM_FAMILIES,
    RED_FLAG_CLASSES,
    format_l5_context_smiles,
    infer_mechanism_family_labels,
)
from orgchem_mech.chem.macro_conservation_audit import audit_macro_conservation  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _canon, _matches, _target_set  # noqa: E402


@dataclass
class _SyntheticPathwayStub:
    pathway_id: str
    reactant_smiles: str
    major_product_smiles: str
    all_product_smiles: str
    total_score: float = 0.0
    depth: int = 1
    steps: list[Any] = field(default_factory=list)
    is_closed_shell_neutral: bool = True
    aromaticity_gain: int = 0
    charge_neutralized: int = 0
    rationale_zh: str = ""
    bu_raw_score: float = 0.0
    bu_rank: int = -1
    l5_prob: float = 0.75
    l5_max_prob: float = 0.80
    l5_vote_frac: float = 1.0
    l5_rank: int = 0
    is_consensus: bool = False
    is_astar_unfolded: bool = False
    is_macro_only: bool = True


def build_sealed_forbidden() -> set[str]:
    """Reconstruct exact forbidden canonical reactant keys (Blind A-E + oMe-Gold + RSI-Holdout + USPTO-Val500)."""
    splits_dir = ROOT / "data" / "splits"
    ext_base = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "data_prep" / "sources"
    forbidden: set[str] = set()

    for bname in (
        "blind_test_300.jsonl",
        "blind_suite_b_human_150.jsonl",
        "blind_suite_c_fukuyama_120.jsonl",
        "blind_suite_d_ome_200.jsonl",
        "blind_suite_e_synepd_150.jsonl",
    ):
        bp = splits_dir / bname
        if bp.exists():
            for line in bp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    _register_keys(forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))

    ome_p = ext_base / "oMe_Combined_mapped.json"
    if ome_p.exists():
        ome_all = json.loads(ome_p.read_text(encoding="utf-8"))["data"]
        for entry in ome_all:
            if str(entry.get("source", "")).lower() == "gold":
                ext = extract_rxn_from_entry(entry)
                if ext is not None:
                    _register_keys(forbidden, ext[0], ext[1])

    rsi_p = splits_dir / "rsi_train_pool.jsonl"
    if rsi_p.exists():
        rsi_rows = [json.loads(l) for l in rsi_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for row in rsi_rows[400:500]:
            _register_keys(forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))

    val_p = splits_dir / "l5_uspto_2m_val.tsv"
    if val_p.exists():
        val_lines = [l for l in val_p.read_text(encoding="utf-8").splitlines() if "\t" in l][:500]
        for line in val_lines:
            src, _ = line.split("\t", 1)
            rct, reag = (src.split(">", 1) + [""])[:2]
            _register_keys(
                forbidden,
                [s for s in rct.split(".") if s],
                [s for s in reag.split(".") if s] if reag else [],
            )

    vault_dir = splits_dir / "sealed_vault_v2"
    if vault_dir.exists():
        for vp in sorted(vault_dir.glob("vault_*.jsonl")):
            for line in vp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                subs = row.get("substrate_smiles", [])
                _register_keys(forbidden, subs, row.get("reagent_smiles", []))
                if row.get("structured_reagent_smiles"):
                    _register_keys(forbidden, subs, row.get("structured_reagent_smiles", []))
    return forbidden


def _cf_ring_shuffle(prod_smi: str) -> str | None:
    """Swap two substituent attachments on a monocyclic 6-membered aromatic ring."""
    m = Chem.MolFromSmiles(prod_smi)
    if m is None:
        return None
    ri = m.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) != 6:
            continue
        if not all(m.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        rset = set(ring)
        # Collect ring atoms having single-bond exocyclic non-H attachments not in another ring
        attach_pairs: list[tuple[int, int]] = []
        for idx in ring:
            a = m.GetAtomWithIdx(idx)
            exo = [nb for nb in a.GetNeighbors() if nb.GetIdx() not in rset and nb.GetAtomicNum() > 1]
            if len(exo) == 1:
                nb = exo[0]
                b = m.GetBondBetweenAtoms(idx, nb.GetIdx())
                if b is not None and b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing():
                    attach_pairs.append((idx, nb.GetIdx()))
        if len(attach_pairs) < 3:
            continue
        # Try swapping pairs of attachments that produce a distinct valid isomer
        for i in range(len(attach_pairs)):
            for j in range(i + 1, len(attach_pairs)):
                r1, e1 = attach_pairs[i]
                r2, e2 = attach_pairs[j]
                try:
                    rw = Chem.RWMol(m)
                    rw.RemoveBond(r1, e1)
                    rw.RemoveBond(r2, e2)
                    rw.AddBond(r1, e2, Chem.BondType.SINGLE)
                    rw.AddBond(r2, e1, Chem.BondType.SINGLE)
                    nm = rw.GetMol()
                    Chem.SanitizeMol(nm)
                    cs = Chem.MolToSmiles(nm, isomericSmiles=False, canonical=True)
                    if cs and cs != _canon(prod_smi):
                        return cs
                except Exception:
                    continue
    return None


def _cf_atom_or_charge_corrupt(prod_smi: str, rng: random.Random) -> str | None:
    """Create a realistic valency-legal atom/charge conservation error (neutralized ion or stray Br/truncate)."""
    m = Chem.MolFromSmiles(prod_smi)
    if m is None:
        return None
    # 1. Charge drop if charged
    for a in m.GetAtoms():
        q = a.GetFormalCharge()
        if q != 0 and a.GetAtomicNum() in (6, 7, 8, 16):
            try:
                rw = Chem.RWMol(m)
                ra = rw.GetAtomWithIdx(a.GetIdx())
                ra.SetFormalCharge(0)
                nm = rw.GetMol()
                Chem.SanitizeMol(nm)
                cs = Chem.MolToSmiles(nm, isomericSmiles=False, canonical=True)
                if cs and cs != _canon(prod_smi):
                    return cs
            except Exception:
                pass
    # 2. Stray aromatic bromination on unsubstituted aromatic C
    arom_ch = [
        a.GetIdx()
        for a in m.GetAtoms()
        if a.GetIsAromatic() and a.GetAtomicNum() == 6 and int(a.GetTotalNumHs()) >= 1
    ]
    if arom_ch:
        pick = rng.choice(arom_ch)
        try:
            rw = Chem.RWMol(m)
            br_idx = rw.AddAtom(Chem.Atom(35))
            rw.AddBond(pick, br_idx, Chem.BondType.SINGLE)
            nm = rw.GetMol()
            Chem.SanitizeMol(nm)
            cs = Chem.MolToSmiles(nm, isomericSmiles=False, canonical=True)
            if cs and cs != _canon(prod_smi):
                return cs
        except Exception:
            pass
    # 3. Trim a terminal methyl/halide atom
    leaf_c = [
        a.GetIdx()
        for a in m.GetAtoms()
        if a.GetDegree() == 1 and a.GetAtomicNum() in (6, 9, 17, 35, 53) and not a.IsInRing()
    ]
    if leaf_c and m.GetNumHeavyAtoms() >= 6:
        try:
            rw = Chem.RWMol(m)
            rw.RemoveAtom(rng.choice(leaf_c))
            nm = rw.GetMol()
            Chem.SanitizeMol(nm)
            cs = Chem.MolToSmiles(nm, isomericSmiles=False, canonical=True)
            if cs and cs != _canon(prod_smi) and "." not in cs:
                return cs
        except Exception:
            pass
    return None


def _derive_red_flag_targets(
    subs: list[str],
    reags: str,
    bp: Any,
    is_gt: bool,
    gt_smis: set[str],
) -> list[float]:
    """Compute 6-dim multi-label chemical red-flag targets for Head C."""
    vec = [0.0] * len(RED_FLAG_CLASSES)
    if is_gt:
        return vec
    rep = audit_macro_conservation(subs, reags, bp, pool=None)
    for cat in rep.red_flag_categories:
        if cat in FLAG_TO_IDX:
            vec[FLAG_TO_IDX[cat]] = 1.0

    # Additional Ground-Truth comparison cues for wrong candidates
    cand_smi = _canon(getattr(bp, "major_product_smiles", "") or "")
    sub_canons = {_canon(s) for s in subs if s}
    if cand_smi in sub_canons or bool(getattr(bp, "is_astar_unfolded", False)) and rep.spurious_salt_dissociation:
        vec[FLAG_TO_IDX["PREMATURE_STOP_OR_OVER_DISSOCIATION"]] = 1.0

    cm = Chem.MolFromSmiles(cand_smi) if cand_smi else None
    gt_first = next(iter(gt_smis), "")
    gm = Chem.MolFromSmiles(gt_first) if gt_first else None
    if cm is not None and gm is not None:
        from rdkit.Chem import rdMolDescriptors

        if rdMolDescriptors.CalcMolFormula(cm) == rdMolDescriptors.CalcMolFormula(gm):
            vec[FLAG_TO_IDX["REGIO_OR_CHEMOSELECTIVITY_ERROR"]] = 1.0
        elif sum(vec) == 0.0:
            vec[FLAG_TO_IDX["MECHANISM_OR_CONDITION_MISMATCH"]] = 1.0
    elif sum(vec) == 0.0:
        vec[FLAG_TO_IDX["MECHANISM_OR_CONDITION_MISMATCH"]] = 1.0
    return vec


def _make_stub_from_dict(d: dict[str, Any], idx_fallback: int) -> _SyntheticPathwayStub:
    return _SyntheticPathwayStub(
        pathway_id=str(d.get("pathway_id", f"cand_{idx_fallback}")),
        reactant_smiles=str(d.get("reactant_smiles", "")),
        major_product_smiles=str(d.get("major_product_smiles", "")),
        all_product_smiles=str(d.get("all_product_smiles", d.get("major_product_smiles", ""))),
        total_score=float(d.get("total_score", 0.0)),
        depth=int(d.get("depth", 1)),
        steps=[],
        is_closed_shell_neutral=bool(d.get("is_closed_shell_neutral", True)),
        aromaticity_gain=int(d.get("aromaticity_gain", 0)),
        charge_neutralized=int(d.get("charge_neutralized", 0)),
        rationale_zh=str(d.get("rationale_zh", "")),
        bu_raw_score=float(d.get("bu_raw_score", 0.0)),
        bu_rank=int(d.get("bu_rank", -1)),
        l5_prob=float(d.get("l5_prob", 0.0)),
        l5_max_prob=float(d.get("l5_max_prob", 0.0)),
        l5_vote_frac=float(d.get("l5_vote_frac", 0.0)),
        l5_rank=int(d.get("l5_rank", -1)),
        is_consensus=bool(d.get("is_consensus", False)),
        is_astar_unfolded=bool(d.get("is_astar_unfolded", False)),
        is_macro_only=bool(d.get("is_macro_only", False)),
    )


def _serialize_bp_raw(bp: Any) -> dict[str, Any]:
    return {
        "pathway_id": bp.pathway_id,
        "reactant_smiles": bp.reactant_smiles,
        "major_product_smiles": _canon(bp.major_product_smiles),
        "all_product_smiles": bp.all_product_smiles,
        "total_score": float(bp.total_score),
        "depth": int(bp.depth),
        "is_closed_shell_neutral": bool(bp.is_closed_shell_neutral),
        "aromaticity_gain": int(bp.aromaticity_gain),
        "charge_neutralized": int(bp.charge_neutralized),
        "rationale_zh": bp.rationale_zh,
        "bu_raw_score": float(bp.bu_raw_score),
        "bu_rank": int(bp.bu_rank),
        "l5_prob": float(bp.l5_prob),
        "l5_max_prob": float(bp.l5_max_prob),
        "l5_vote_frac": float(bp.l5_vote_frac),
        "l5_rank": int(bp.l5_rank),
        "is_consensus": bool(bp.is_consensus),
        "is_astar_unfolded": bool(bp.is_astar_unfolded),
        "is_macro_only": bool(bp.is_macro_only),
        "step_types": [str(getattr(s, "step_type", "")) for s in (bp.steps or [])],
    }


def _build_aux_mechanism_cache(
    forbidden: set[str],
    out_path: Path,
    *,
    max_aux: int = 3500,
    seed: int = 42,
) -> None:
    """Build Track A auxiliary mechanism + counterfactual corpus cache."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    ext_base = ROOT / "data" / "external"
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add_rec(rid: str, subs: list[str], reags: list[str], prod: str, ome_types: list[str] | None = None) -> None:
        subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
        reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
        prod_c = canon_no_map(prod)
        if not subs_c or not prod_c:
            return
        if _is_forbidden(forbidden, subs_c, reags_c):
            return
        k = ".".join(sorted(subs_c)) + ">>" + prod_c
        if k in seen_keys:
            return
        seen_keys.add(k)
        mech_vec = infer_mechanism_family_labels(subs_c, reags_c, prod_c, ome_step_types=ome_types)
        records.append(
            {
                "id": rid,
                "subs": subs_c,
                "reags": reags_c,
                "prod": prod_c,
                "mech_vec": mech_vec,
            }
        )

    with suppress_rdkit_warnings():
        # 1. oMe Silver (explicit mechanism step types!)
        ome_p = ext_base / "ReactionMechanismReasoning" / "data_prep" / "sources" / "oMe_Combined_mapped.json"
        if ome_p.exists():
            ome_all = json.loads(ome_p.read_text(encoding="utf-8"))["data"]
            for entry in ome_all:
                if str(entry.get("source", "")).lower() == "gold":
                    continue
                ext = extract_rxn_from_entry(entry)
                if ext is None:
                    continue
                subs, reags, prods = ext
                tset = _target_set(subs, prods)
                if not tset:
                    continue
                ome_types = [str(m.get("type", "")) for m in entry.get("mechanism", []) if m.get("type")]
                _add_rec(f"AUX_OME_{entry.get('id', '')}", subs, reags, max(tset, key=len), ome_types=ome_types)

        # 2. RSI-Explore[:400]
        rsi_p = ROOT / "data" / "splits" / "rsi_train_pool.jsonl"
        if rsi_p.exists():
            for row in [json.loads(l) for l in rsi_p.read_text(encoding="utf-8").splitlines() if l.strip()][:400]:
                subs = row.get("substrate_smiles", [])
                reags = row.get("reagent_smiles", [])
                tset = _target_set(subs, row.get("answer_product_smiles", []))
                if tset:
                    _add_rec(f"AUX_RSI_{row.get('id', '')}", subs, reags, max(tset, key=len))

        # 3. mech_uspto_31k_train & pmechdb_elem_train (sampled up to max_aux)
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
                lhs = str(tbl["elem_reac_min"][i].as_py() or "")
                rhs = str(tbl["rxn_prod_min"][i].as_py() or "")
                subs = [s for s in lhs.split(".") if s.strip()]
                prods = [s for s in rhs.split(".") if s.strip()]
                tset = _target_set(subs, prods)
                if tset:
                    _add_rec(f"AUX_{pq_name[:6]}_{ridx}", subs, [], max(tset, key=len))
                    added += 1

        rng.shuffle(records)
        if max_aux > 0:
            records = records[:max_aux]

        # Build lookup pool by primary mechanism class for cross-reaction distractors
        by_mech: dict[int, list[tuple[str, int]]] = defaultdict(list)
        for rec in records:
            pm = Chem.MolFromSmiles(rec["prod"])
            hv = pm.GetNumHeavyAtoms() if pm is not None else 0
            if hv >= 4:
                for m_i, v in enumerate(rec["mech_vec"]):
                    if v > 0.5:
                        by_mech[m_i].append((rec["prod"], hv))

        # Synthesize contrastive counterfactual groups (1 pos + 2-3 counterfactual negs)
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
                _SyntheticPathwayStub(
                    pathway_id="aux_gt",
                    reactant_smiles=".".join(subs),
                    major_product_smiles=gt_prod,
                    all_product_smiles=gt_prod,
                )
            ]
            cand_labels = [1.0]
            cand_flag_targets = [[0.0] * len(RED_FLAG_CLASSES)]
            used_cands = {gt_prod}

            # CF1: Aromatic ring shuffle
            cf_shuf = _cf_ring_shuffle(gt_prod)
            if cf_shuf and cf_shuf not in used_cands:
                used_cands.add(cf_shuf)
                stub = _SyntheticPathwayStub("cf_shuf", ".".join(subs), cf_shuf, cf_shuf)
                cand_stubs.append(stub)
                cand_labels.append(0.0)
                fl = [0.0] * len(RED_FLAG_CLASSES)
                fl[FLAG_TO_IDX["SCAFFOLD_OR_RING_HALLUCINATION"]] = 1.0
                cand_flag_targets.append(fl)

            # CF2: Atom/charge corruption
            cf_atom = _cf_atom_or_charge_corrupt(gt_prod, rng)
            if cf_atom and cf_atom not in used_cands:
                used_cands.add(cf_atom)
                stub = _SyntheticPathwayStub("cf_atom", ".".join(subs), cf_atom, cf_atom)
                cand_stubs.append(stub)
                cand_labels.append(0.0)
                fl = [0.0] * len(RED_FLAG_CLASSES)
                fl[FLAG_TO_IDX["ATOM_OR_CHARGE_VIOLATION"]] = 1.0
                cand_flag_targets.append(fl)

            # CF3: Cross-mechanism product distractor
            gt_m = Chem.MolFromSmiles(gt_prod)
            gt_hv = gt_m.GetNumHeavyAtoms() if gt_m is not None else 10
            other_classes = [i for i, v in enumerate(rec["mech_vec"]) if v < 0.5 and by_mech.get(i)]
            if other_classes:
                pick_cls = rng.choice(other_classes)
                c_pool = by_mech[pick_cls]
                for _ in range(6):
                    cand_sw, chv = rng.choice(c_pool)
                    if cand_sw not in used_cands and 0.55 * gt_hv <= chv <= 1.75 * gt_hv:
                        used_cands.add(cand_sw)
                        stub = _SyntheticPathwayStub("cf_swap", ".".join(subs), cand_sw, cand_sw)
                        cand_stubs.append(stub)
                        cand_labels.append(0.0)
                        fl = [0.0] * len(RED_FLAG_CLASSES)
                        fl[FLAG_TO_IDX["MECHANISM_OR_CONDITION_MISMATCH"]] = 1.0
                        cand_flag_targets.append(fl)
                        break

            # CF4: Unchanged main substrate (premature stop / false no-reaction)
            main_sub = max(subs, key=lambda s: (Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0))
            if main_sub not in used_cands:
                used_cands.add(main_sub)
                stub = _SyntheticPathwayStub("cf_noop", ".".join(subs), main_sub, main_sub)
                cand_stubs.append(stub)
                cand_labels.append(0.0)
                fl = [0.0] * len(RED_FLAG_CLASSES)
                fl[FLAG_TO_IDX["PREMATURE_STOP_OR_OVER_DISSOCIATION"]] = 1.0
                cand_flag_targets.append(fl)

            if len(cand_stubs) < 2:
                continue

            feats_64, _ = extract_dual_track_v3_features(
                cand_stubs, init_frags, reagent_smiles_str=reag_str, v6_scores=[(0.5, 0.5)] * len(cand_stubs)
            )
            for st in cand_stubs:
                all_unique_smiles.add(st.major_product_smiles)
            groups_meta.append(
                {
                    "id": rec["id"],
                    "ctx_str": ctx_str,
                    "cand_strs": [st.major_product_smiles for st in cand_stubs],
                    "feats_64": feats_64,
                    "labels": np.asarray(cand_labels, dtype=np.float32),
                    "mech_vec": np.asarray(rec["mech_vec"], dtype=np.float32),
                    "flag_targets": np.asarray(cand_flag_targets, dtype=np.float32),
                }
            )

    smiles_list = sorted(all_unique_smiles)
    print(f"Encoding {len(smiles_list):,} unique Track A SMILES via frozen L5 encoder...", flush=True)
    embs = encode_smiles_pooled_l5(smiles_list, batch_size=128, to_cpu_fp16=True)
    if embs is None:
        raise RuntimeError("L5 Macro Transformer checkpoint unavailable for encoding Track A!")
    smi_to_idx = {s: i for i, s in enumerate(smiles_list)}

    compact_groups = []
    for g in groups_meta:
        compact_groups.append(
            {
                "id": g["id"],
                "ctx_idx": smi_to_idx[g["ctx_str"]],
                "cand_idx": [smi_to_idx[s] for s in g["cand_strs"]],
                "feats_64": torch.from_numpy(g["feats_64"]),
                "labels": torch.from_numpy(g["labels"]),
                "mech_vec": torch.from_numpy(g["mech_vec"]),
                "flag_targets": torch.from_numpy(g["flag_targets"]),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeddings": embs, "groups": compact_groups}, str(out_path))
    print(
        f"Saved Track A auxiliary cache ({len(compact_groups)} groups, {embs.shape}) -> {out_path} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def _collect_raw_beam_groups(
    rows: list[dict[str, Any]],
    raw_jsonl_path: Path,
    *,
    tag: str,
) -> list[dict[str, Any]]:
    """Incrementally collect and resume real Dual-Track beam groups (L2 + L5 + v6)."""
    existing: dict[str, dict[str, Any]] = {}
    if raw_jsonl_path.exists():
        for line in raw_jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[str(obj["id"])] = obj
    print(f"[{tag}] Resuming from {len(existing)}/{len(rows)} cached rows in {raw_jsonl_path}", flush=True)

    raw_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with suppress_rdkit_warnings(), raw_jsonl_path.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(rows, start=1):
            rid = str(row.get("id", f"{tag}_{idx}"))
            if rid in existing:
                ordered_results.append(existing[rid])
                continue

            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            cond_str = ".".join(reags)
            tgts = sorted(_target_set(subs, row.get("answer_product_smiles", [])))
            if not subs or not tgts:
                continue

            bps = run_elementary_beam_search(
                subs,
                cond_str,
                beam_width=6,
                max_depth=6,
                max_results=14,
                use_l4c_pathway_reranker=True,
                use_l4c_dual_reranker=False,
                use_l6_chem_jev=False,
                admit_low_conf_macro=True,
                use_l5_macro=True,
            )
            if len(bps) < 2:
                continue

            init_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
            for rf in _extract_initial_reagent_frags(cond_str):
                if rf not in init_frags:
                    init_frags.append(rf)

            v6_scores = compute_v6_terminal_scores(bps, cond_str)
            feats_64, _ = extract_dual_track_v3_features(
                bps, init_frags, reagent_smiles_str=cond_str, v6_scores=v6_scores
            )
            in_set = {_canon(s) for s in subs if s}
            ys = [1.0 if _matches(bp, set(tgts), in_set) else 0.0 for bp in bps]
            rec = {
                "id": rid,
                "kind": row.get("kind", ""),
                "subs": [_canon(s) for s in subs],
                "reags": [_canon(s) for s in reags],
                "targets": tgts,
                "init_frags": init_frags,
                "v6_scores": [[float(a), float(b)] for a, b in v6_scores],
                "candidates": [_serialize_bp_raw(bp) for bp in bps],
                "feats_64": feats_64.tolist(),
                "labels": ys,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ordered_results.append(rec)
            if idx % 25 == 0 or idx == len(rows):
                fout.flush()
                print(
                    f"  [{tag}] {idx}/{len(rows)} collected ({len(ordered_results)} groups, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    return ordered_results


def _build_oof_cache(
    forbidden: set[str],
    out_dir: Path,
    *,
    max_oof: int = 0,
    max_val: int = 0,
    seed: int = 42,
) -> None:
    """Build Track B OOF + Validation cache with counterfactual negatives (train only) & L5 embeddings."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    splits_dir = ROOT / "data" / "splits"

    oof_rows = [json.loads(l) for l in (splits_dir / "l4c_dual_oof_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Strictly assert zero leakage on OOF pool
    for r in oof_rows:
        if _is_forbidden(forbidden, r.get("substrate_smiles", []), r.get("reagent_smiles", [])):
            raise AssertionError(f"Zero-leakage violation detected in l4c_dual_oof_pool: {r.get('id')}")
    if max_oof > 0:
        oof_rows = oof_rows[:max_oof]

    rsi_rows = [json.loads(l) for l in (splits_dir / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = rsi_rows[400:500]
    if max_val > 0:
        val_rows = val_rows[:max_val]

    tr_raw = _collect_raw_beam_groups(oof_rows, out_dir / "jev_phase1_oof_raw.jsonl", tag="OOF")
    val_raw = _collect_raw_beam_groups(val_rows, out_dir / "jev_phase1_val_raw.jsonl", tag="VAL")

    all_unique_smiles: set[str] = set()

    def _prepare_group(rec: dict[str, Any], *, add_counterfactuals: bool) -> dict[str, Any] | None:
        ys = list(rec["labels"])
        if add_counterfactuals and (sum(ys) <= 0.0 or sum(ys) >= len(ys)):
            # Only keep contrastive real groups for OOF training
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

        # Optionally append 2 generator-agnostic counterfactual negatives on OOF train groups
        if add_counterfactuals:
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
                extra_stubs = []
                extra_v6 = []
                extra_flags = []
                for cf_smi, flag_name in cf_items[:2]:
                    decoy_idx = rng.choice(neg_indices) if neg_indices else 0
                    decoy = stubs[decoy_idx]
                    st_new = _SyntheticPathwayStub(
                        pathway_id=f"cf_{flag_name.lower()}",
                        reactant_smiles=".".join(subs),
                        major_product_smiles=cf_smi,
                        all_product_smiles=cf_smi,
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
                    extra_stubs.append(st_new)
                    extra_v6.append(v6_sc[decoy_idx])
                    fl = [0.0] * len(RED_FLAG_CLASSES)
                    fl[FLAG_TO_IDX[flag_name]] = 1.0
                    extra_flags.append(fl)

                combined_stubs = stubs + extra_stubs
                combined_v6 = v6_sc + extra_v6
                combined_feats_64, _ = extract_dual_track_v3_features(
                    combined_stubs, init_frags, reagent_smiles_str=reag_str, v6_scores=combined_v6
                )
                # Preserve exact step-trajectory features (0..49) computed with real `bp.steps`
                combined_feats_64[: len(stubs), :50] = feats_64[:, :50]
                feats_64 = combined_feats_64
                stubs = combined_stubs
                ys.extend([0.0] * len(extra_stubs))
                flag_targets.extend(extra_flags)

        cand_strs = [_canon(st.major_product_smiles) for st in stubs]
        for s in cand_strs:
            all_unique_smiles.add(s)
        raw_scores = np.array([float(st.total_score) for st in stubs], dtype=np.float32)

        return {
            "id": rec["id"],
            "ctx_str": ctx_str,
            "cand_strs": cand_strs,
            "feats_64": feats_64,
            "raw_scores": raw_scores,
            "labels": np.asarray(ys, dtype=np.float32),
            "mech_vec": np.asarray(mech_vec, dtype=np.float32),
            "flag_targets": np.asarray(flag_targets, dtype=np.float32),
        }

    with suppress_rdkit_warnings():
        tr_prepared = [g for r in tr_raw if (g := _prepare_group(r, add_counterfactuals=True)) is not None]
        val_prepared = [g for r in val_raw if (g := _prepare_group(r, add_counterfactuals=False)) is not None]

    smiles_list = sorted(all_unique_smiles)
    print(f"Encoding {len(smiles_list):,} unique Track B SMILES via frozen L5 encoder...", flush=True)
    embs = encode_smiles_pooled_l5(smiles_list, batch_size=128, to_cpu_fp16=True)
    if embs is None:
        raise RuntimeError("L5 Macro Transformer checkpoint unavailable for encoding Track B!")
    smi_to_idx = {s: i for i, s in enumerate(smiles_list)}

    def _compact(gs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for g in gs:
            out.append(
                {
                    "id": g["id"],
                    "ctx_idx": smi_to_idx[g["ctx_str"]],
                    "cand_idx": [smi_to_idx[s] for s in g["cand_strs"]],
                    "feats_64": torch.from_numpy(g["feats_64"]),
                    "raw_scores": torch.from_numpy(g["raw_scores"]),
                    "labels": torch.from_numpy(g["labels"]),
                    "mech_vec": torch.from_numpy(g["mech_vec"]),
                    "flag_targets": torch.from_numpy(g["flag_targets"]),
                }
            )
        return out

    cache_path = out_dir / "jev_phase1_oof_cache.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": embs,
            "train_groups": _compact(tr_prepared),
            "val_groups": _compact(val_prepared),
        },
        str(cache_path),
    )
    print(
        f"Saved Track B OOF cache ({len(tr_prepared)} train groups, {len(val_prepared)} val groups, {embs.shape}) "
        f"-> {cache_path} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out/tmp")
    ap.add_argument("--max-aux", type=int, default=3500)
    ap.add_argument("--max-oof", type=int, default=0, help="0 = full 1200 OOF pool")
    ap.add_argument("--max-val", type=int, default=0, help="0 = full 100 RSI-Holdout")
    ap.add_argument("--skip-aux", action="store_true")
    ap.add_argument("--skip-oof", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    forbidden = build_sealed_forbidden()
    print(f"Constructed sealed_forbidden set: {len(forbidden):,} keys", flush=True)

    if not args.skip_aux:
        _build_aux_mechanism_cache(
            forbidden, out_dir / "jev_phase1_aux_mech_cache.pt", max_aux=args.max_aux, seed=args.seed
        )
    if not args.skip_oof:
        _build_oof_cache(forbidden, out_dir, max_oof=args.max_oof, max_val=args.max_val, seed=args.seed)


if __name__ == "__main__":
    main()
