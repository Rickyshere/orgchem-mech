"""L4c: Learned Pathway-Level Neural Reranker (Non-LLM, Pure-NumPy).

Reranks candidate multi-step `BeamSearchPathway` outcomes at the end of L2 Beam Search
using 36 physical-organic, thermodynamic, trajectory, v6 terminal Stop/Value, and
group-relative comparison features.

Weights are stored in `models/l4c_pathway_reranker.json` (< 80 KB, < 0.2 ms CPU per reaction).
Trained strictly on disjoint `data/splits/rsi_train_pool.jsonl[:400]` (+ optional disjoint
training splits) with ZERO overlap with RSI-Holdout or ANY of the 5 Sealed Blind Suites.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from .rdkit_utils import suppress_rdkit_warnings


_STABLE_EXPELLED = {
    "O", "O=C=O", "N#N", "CO", "CCO", "Cl", "Br", "I", "N",
    "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
}


def _mol_profile(smi: str) -> dict[str, Any]:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return {
            "heavy": 0, "abs_q": 0, "arom": 0, "rings": 0, "strained": 0,
            "co": 0, "cn": 0, "dbl": 0, "het": 0, "c_chg": 0, "gem": 0,
            "sp3_frac": 0.0, "fp": None,
        }
    heavy = m.GetNumHeavyAtoms()
    abs_q = 0
    arom = 0
    het = 0
    c_chg = 0
    sp3 = 0
    gem = 0
    strained = 0
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        q = a.GetFormalCharge()
        abs_q += abs(q)
        if a.GetIsAromatic():
            arom += 1
        if z in (7, 8, 9, 15, 16, 17, 35, 53):
            het += 1
        if z == 6 and q != 0:
            c_chg += 1
        if a.GetHybridization() == Chem.HybridizationType.SP3:
            sp3 += 1
            if z == 6:
                nbs = a.GetNeighbors()
                n_on = sum(1 for nb in nbs if nb.GetAtomicNum() in (7, 8))
                n_oh = sum(1 for nb in nbs if nb.GetAtomicNum() == 8 and int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1)
                n_hal = sum(1 for nb in nbs if nb.GetAtomicNum() in (17, 35, 53))
                if (n_on >= 1 and n_hal >= 1) or n_oh >= 2:
                    gem = 1
        if a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4)):
            strained += 1

    co = cn = dbl = 0
    for b in m.GetBonds():
        if not b.GetIsAromatic() and b.GetBondTypeAsDouble() >= 1.9:
            dbl += 1
            z1, z2 = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
            if {z1, z2} == {6, 8}:
                co += 1
            elif {z1, z2} == {6, 7}:
                cn += 1

    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
    except Exception:
        fp = None

    return {
        "heavy": heavy,
        "abs_q": abs_q,
        "arom": arom,
        "rings": m.GetRingInfo().NumRings(),
        "strained": strained,
        "co": co,
        "cn": cn,
        "dbl": dbl,
        "het": het,
        "c_chg": c_chg,
        "gem": gem,
        "sp3_frac": float(sp3) / max(1.0, float(heavy)),
        "fp": fp,
    }


def _reactant_group_profile(init_frags: list[str]) -> dict[str, Any]:
    profs = [_mol_profile(s) for s in init_frags]
    profs = [p for p in profs if p["heavy"] > 0]
    if not profs:
        return {
            "max_heavy": 1, "tot_heavy": 1, "abs_q": 0, "arom": 0, "rings": 0,
            "strained": 0, "co": 0, "cn": 0, "dbl": 0, "het": 0,
            "n_frags": len(init_frags), "main_fp": None, "main_sp3": 0.0,
            "frag_set": set(init_frags),
        }
    main_p = max(profs, key=lambda p: p["heavy"])
    return {
        "max_heavy": main_p["heavy"],
        "tot_heavy": sum(p["heavy"] for p in profs),
        "abs_q": sum(p["abs_q"] for p in profs),
        "arom": sum(p["arom"] for p in profs),
        "rings": sum(p["rings"] for p in profs),
        "strained": sum(p["strained"] for p in profs),
        "co": sum(p["co"] for p in profs),
        "cn": sum(p["cn"] for p in profs),
        "dbl": sum(p["dbl"] for p in profs),
        "het": main_p["het"],
        "n_frags": len(init_frags),
        "main_fp": main_p["fp"],
        "main_sp3": main_p["sp3_frac"],
        "frag_set": set(init_frags),
    }


def extract_pathway_group_features(
    pathways: list[Any],
    init_frags: list[str],
    v6_scores: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Extract `[K, 36]` float32 feature matrix for a group of K candidate pathways."""
    with suppress_rdkit_warnings():
        r_prof = _reactant_group_profile(init_frags)
        k = len(pathways)
        if v6_scores is None:
            v6_scores = [(0.5, 0.5)] * k

        prod_profs = [_mol_profile(bp.major_product_smiles) for bp in pathways]
        raw_scores = np.array([float(bp.total_score) for bp in pathways], dtype=np.float32)
        p_stops = np.array([float(vs[1]) for vs in v6_scores], dtype=np.float32)
        v_progs = np.array([float(vs[0]) for vs in v6_scores], dtype=np.float32)
        heavies = np.array([float(pp["heavy"]) for pp in prod_profs], dtype=np.float32)

        max_sc = float(np.max(raw_scores)) if k else 0.0
        mean_sc = float(np.mean(raw_scores)) if k else 0.0
        max_ps = float(np.max(p_stops)) if k else 0.5
        max_hv = max(1.0, float(np.max(heavies))) if k else 1.0

        # Rank order by raw_score descending
        order = np.argsort(-raw_scores)
        ranks = np.empty(k, dtype=np.float32)
        for r_i, idx in enumerate(order):
            ranks[idx] = float(r_i) / max(1.0, float(k - 1))

        feats = np.zeros((k, 36), dtype=np.float32)
        for i, bp in enumerate(pathways):
            pp = prod_profs[i]
            steps = bp.steps or []
            s_scores = [float(s.score) for s in steps] if steps else [float(bp.total_score)]
            avg_s = sum(s_scores) / len(s_scores)
            min_s = min(s_scores)
            max_s = max(s_scores)
            last_s = s_scores[-1]
            n_st = max(1, len(steps))
            frac_gnn = sum(1 for s in steps if str(s.step_type).startswith("l4b_")) / n_st
            frac_pt = sum(1 for s in steps if "proton_transfer" in str(s.step_type)) / n_st
            has_workup = 1.0 if "后处理质子中和" in (bp.rationale_zh or "") else 0.0

            all_toks = [t.strip() for t in (bp.all_product_smiles or "").split(".") if t.strip()]
            n_expelled = sum(1 for t in all_toks if t in _STABLE_EXPELLED and t not in r_prof["frag_set"])

            sim = 0.0
            if pp["fp"] is not None and r_prof["main_fp"] is not None:
                try:
                    sim = float(DataStructs.TanimotoSimilarity(pp["fp"], r_prof["main_fp"]))
                except Exception:
                    sim = 0.0

            feats[i] = [
                # Trajectory & search features (0..11)
                (float(bp.total_score) - 8.0) / 3.0,
                float(bp.depth) / 6.0,
                1.0 if bp.depth == 1 else 0.0,
                1.0 if bp.depth == 2 else 0.0,
                1.0 if bp.depth >= 3 else 0.0,
                (avg_s - 8.0) / 3.0,
                (min_s - 8.0) / 3.0,
                (max_s - 8.0) / 3.0,
                (last_s - 8.0) / 3.0,
                float(frac_gnn),
                float(frac_pt),
                has_workup,
                # Terminal product thermodynamic & v6 neural signals (12..24)
                1.0 if bp.is_closed_shell_neutral else 0.0,
                float(p_stops[i]),
                float(v_progs[i]),
                float(bp.charge_neutralized) / 2.0,
                float(bp.aromaticity_gain) / 6.0,
                float(pp["abs_q"] - r_prof["abs_q"]) / 2.0,
                float(pp["rings"] - r_prof["rings"]),
                float(pp["co"] - r_prof["co"]),
                float(pp["cn"] - r_prof["cn"]),
                float(pp["dbl"] - r_prof["dbl"]) / 2.0,
                float(len(all_toks) - r_prof["n_frags"]),
                float(pp["heavy"]) / max(1.0, float(r_prof["max_heavy"])),
                float(pp["heavy"]) / max(1.0, float(r_prof["tot_heavy"])),
                # Structural edit & stability features (25..30)
                float(n_expelled),
                sim,
                float(pp["sp3_frac"] - r_prof["main_sp3"]),
                float(pp["gem"]),
                float(pp["strained"] - r_prof["strained"]) / 3.0,
                float(pp["c_chg"]),
                # Group-relative ranking features (31..35)
                float(ranks[i]),
                float(raw_scores[i] - max_sc) / 3.0,
                float(raw_scores[i] - mean_sc) / 3.0,
                float(p_stops[i] - max_ps),
                float(heavies[i]) / max_hv,
            ]
        return feats


def _reactant_element_counts(init_frags: list[str]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for smi in init_frags:
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        for a in m.GetAtoms():
            z = a.GetAtomicNum()
            if z > 1:
                counts[z] += 1
    return counts


def _is_heavy_element_subset(prod_smi: str, rct_elem_counts: Counter[int]) -> bool:
    if not rct_elem_counts:
        return True
    m = Chem.MolFromSmiles(prod_smi) if prod_smi else None
    if m is None:
        return False
    pc = Counter(a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    return all(pc[z] <= rct_elem_counts[z] for z in pc)


def extract_dual_track_group_features(
    pathways: list[Any],
    init_frags: list[str],
    v6_scores: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Extract `[K, 50]` float32 feature matrix for Unified Post-Fusion Dual-Track Reranking.

    Combines the 36 base physical-organic/trajectory/v6 features with 14 dual-track
    L5 confidence, multi-view vote fraction, consensus/A* provenance, relative margin,
    and heavy-atom element conservation features.
    """
    base = extract_pathway_group_features(pathways, init_frags, v6_scores=v6_scores)
    k = len(pathways)
    out = np.zeros((k, 50), dtype=np.float32)
    if k == 0:
        return out
    out[:, :36] = base

    with suppress_rdkit_warnings():
        rct_elems = _reactant_element_counts(init_frags)
        l5_probs = np.array([float(getattr(bp, "l5_prob", 0.0)) for bp in pathways], dtype=np.float32)
        sorted_l5 = np.sort(l5_probs)[::-1]
        max_l5 = float(sorted_l5[0])
        second_l5 = float(sorted_l5[1]) if k >= 2 else 0.0

        for i, bp in enumerate(pathways):
            lp = float(l5_probs[i])
            lp_max = float(getattr(bp, "l5_max_prob", lp))
            lp_vote = float(getattr(bp, "l5_vote_frac", 0.0))
            l5_rank = int(getattr(bp, "l5_rank", -1))
            bu_raw = float(getattr(bp, "bu_raw_score", 0.0))
            bu_rank = int(getattr(bp, "bu_rank", -1))
            is_cons = 1.0 if getattr(bp, "is_consensus", False) else 0.0
            is_astar = 1.0 if getattr(bp, "is_astar_unfolded", False) else 0.0
            is_macro = 1.0 if getattr(bp, "is_macro_only", False) else 0.0

            elem_ok = 1.0 if _is_heavy_element_subset(getattr(bp, "major_product_smiles", ""), rct_elems) else 0.0
            margin_other = max_l5 if i != int(np.argmax(l5_probs)) else second_l5

            out[i, 36] = lp
            out[i, 37] = (math.log(max(lp, 1e-4)) / 5.0) if lp > 0.0 else -2.0
            out[i, 38] = lp_max
            out[i, 39] = lp_vote
            out[i, 40] = (1.0 / (1.0 + float(l5_rank))) if l5_rank >= 0 else 0.0
            out[i, 41] = 1.0 if l5_rank == 0 else 0.0
            out[i, 42] = is_cons
            out[i, 43] = is_astar
            out[i, 44] = is_macro
            out[i, 45] = ((bu_raw - 8.0) / 3.0) if bu_rank >= 0 else -1.5
            out[i, 46] = (1.0 / (1.0 + float(bu_rank))) if bu_rank >= 0 else 0.0
            out[i, 47] = lp - max_l5
            out[i, 48] = lp - margin_other
            out[i, 49] = elem_ok

    return out


def extract_dual_track_v3_features(
    pathways: list[Any],
    init_frags: list[str],
    reagent_smiles_str: str = "",
    v6_scores: list[tuple[float, float]] | None = None,
    parsed_cond_json: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[Any]]:
    """Extract `[K, 64]` float32 feature matrix (50 dual-track + 14 macro conservation features).

    Returns `(features_64, macro_conservation_reports)`.
    """
    from .macro_conservation_audit import audit_pathway_group_conservation

    k = len(pathways)
    if k == 0:
        return np.zeros((0, 64), dtype=np.float32), []
    base50 = extract_dual_track_group_features(pathways, init_frags, v6_scores=v6_scores)
    reports = audit_pathway_group_conservation(
        init_frags, reagent_smiles_str, pathways, parsed_cond_json=parsed_cond_json
    )
    out = np.zeros((k, 64), dtype=np.float32)
    out[:, :50] = base50
    for i, rep in enumerate(reports):
        out[i, 50:64] = np.asarray(rep.feature_vector, dtype=np.float32)
    return out, reports


class L4cPathwayReranker:
    """Pure-NumPy MLP reranker loaded from `models/l4c_pathway_reranker.json` or dual-track JSON."""

    def __init__(self, weights_path: Path) -> None:
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        self.mean = np.array(data["mean"], dtype=np.float32)
        self.std = np.array(data["std"], dtype=np.float32)
        self.layers = [
            (np.array(ly["w"], dtype=np.float32), np.array(ly["b"], dtype=np.float32))
            for ly in data["layers"]
        ]
        self.blend_alpha = float(data.get("blend_alpha", 0.5))
        self.raw_weight = float(data.get("raw_weight", 1.0))

    def score_batch(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / np.maximum(self.std, 1e-5)
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if idx < len(self.layers) - 1:
                h = np.maximum(0.0, h)
        return h.reshape(-1)


_L4C_SINGLETON: L4cPathwayReranker | None = None
_L4C_LOADED = False

_L4C_DUAL_SINGLETON: L4cPathwayReranker | None = None
_L4C_DUAL_LOADED = False


def reload_l4c_pathway_reranker() -> L4cPathwayReranker | None:
    global _L4C_SINGLETON, _L4C_LOADED
    _L4C_SINGLETON = None
    _L4C_LOADED = False
    return get_l4c_pathway_reranker()


def get_l4c_pathway_reranker() -> L4cPathwayReranker | None:
    global _L4C_SINGLETON, _L4C_LOADED
    if _L4C_LOADED:
        return _L4C_SINGLETON
    _L4C_LOADED = True
    override = os.environ.get("ORGCHEM_L4C_MODEL")
    p = Path(override).expanduser() if override else Path(__file__).resolve().parents[3] / "models" / "l4c_pathway_reranker.json"
    if not p.is_absolute() and override:
        p = Path.cwd() / p
    if not p.exists():
        return None
    try:
        _L4C_SINGLETON = L4cPathwayReranker(p)
    except Exception:
        _L4C_SINGLETON = None
    return _L4C_SINGLETON


def reload_l4c_dual_track_reranker() -> L4cPathwayReranker | None:
    global _L4C_DUAL_SINGLETON, _L4C_DUAL_LOADED
    _L4C_DUAL_SINGLETON = None
    _L4C_DUAL_LOADED = False
    return get_l4c_dual_track_reranker()


def get_l4c_dual_track_reranker() -> L4cPathwayReranker | None:
    global _L4C_DUAL_SINGLETON, _L4C_DUAL_LOADED
    if _L4C_DUAL_LOADED:
        return _L4C_DUAL_SINGLETON
    _L4C_DUAL_LOADED = True
    override = os.environ.get("ORGCHEM_L4C_DUAL_MODEL")
    if override and override.strip().lower() in ("off", "none", "disable"):
        return None
    p = Path(override).expanduser() if override else Path(__file__).resolve().parents[3] / "models" / "l4c_dual_track_reranker.json"
    if not p.is_absolute() and override:
        p = Path.cwd() / p
    if not p.exists():
        return None
    try:
        _L4C_DUAL_SINGLETON = L4cPathwayReranker(p)
    except Exception:
        _L4C_DUAL_SINGLETON = None
    return _L4C_DUAL_SINGLETON
