"""L4a: Learned Pure-Local Physical-Organic Pairwise Neural Reranker (Non-LLM).

Replaces brittle manual scoring constants in `polar_elementary_engine.py` with
a trained 2-layer MLP pairwise ranker (40 physical-organic transition features ->
64 -> 32 -> 1 scalar log-odds score), stored as pure-NumPy JSON weights in
`models/l4a_polar_reranker.json` (< 60 KB, < 0.1 ms CPU inference per candidate).

Trained strictly on `data/splits/l4_train_elementary.jsonl` (ZERO overlap with
Dev 600-Set or Sealed Blind Test Set).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


STEP_TYPE_VOCAB: tuple[str, ...] = (
    "proton_transfer",
    "intramolecular_proton_transfer",
    "pi_addition",
    "sn2_substitution",
    "cation_capture",
    "tetrahedral_collapse",
    "lone_pair_assisted_expulsion",
    "heterolytic_dissociation",
    "carbocation_e1_deprotonation",
    "e2_elimination",
    "enolization_deprotonation",
    "alkene_protonation",
    "hydride_transfer",
    "adduct_dissociation",
    "hypervalent_dissociation",
    "octet_completion_pi_push",
    "intramolecular_cyclization",
    "intramolecular_sn2_cyclization",
    "intramolecular_friedel_crafts",
    "intramolecular_cation_capture",
    "intramolecular_enolate_aldol",
    "enolate_aldol_addition",
    "enolate_c_alkylation",
    "e1cb_elimination",
    "beta_elimination",
    "electrophilic_pi_attack",
    "diazonium_12_shift",
    "vinylogous_enolate_shift",
)
_STEP_TYPE_TO_IDX = {k: i for i, k in enumerate(STEP_TYPE_VOCAB)}

_STABLE_SMALL_NEUTRALS = {
    "O", "O=C=O", "N#N", "CO", "CCO", "Cl", "Br", "I", "N",
    "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
}


def _side_stats(smi: str) -> dict[str, float]:
    """Compute physical-organic topological & electrostatic statistics for a dot-separated SMILES side."""
    abs_q = 0
    net_q = 0
    n_pos = 0
    n_neg = 0
    n_arom = 0
    n_rings = 0
    n_dbl = 0
    n_co = 0
    n_het_pi = 0
    n_frags = 0
    n_heavy = 0
    max_heavy = 0
    has_dication = 0
    has_gem_unstable = 0
    frags: set[str] = set()

    with suppress_rdkit_warnings():
        for tok in smi.split("."):
            t = tok.strip()
            if not t:
                continue
            m = Chem.MolFromSmiles(t)
            if m is None:
                continue
            n_frags += 1
            cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            frags.add(cs)
            h = m.GetNumHeavyAtoms()
            n_heavy += h
            if h > max_heavy:
                max_heavy = h
            m_pos = 0
            n_rings += m.GetRingInfo().NumRings()
            for a in m.GetAtoms():
                q = a.GetFormalCharge()
                z = a.GetAtomicNum()
                abs_q += abs(q)
                net_q += q
                if q > 0:
                    n_pos += 1
                    m_pos += 1
                elif q < 0:
                    n_neg += 1
                if a.GetIsAromatic():
                    n_arom += 1
                if z == 6 and a.GetHybridization() == Chem.HybridizationType.SP3:
                    nbs = a.GetNeighbors()
                    n_on = sum(1 for nb in nbs if nb.GetAtomicNum() in (7, 8))
                    n_oh = sum(1 for nb in nbs if nb.GetAtomicNum() == 8 and int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1)
                    n_hal = sum(1 for nb in nbs if nb.GetAtomicNum() in (17, 35, 53))
                    if (n_on >= 1 and n_hal >= 1) or n_oh >= 2:
                        has_gem_unstable = 1
            if m_pos >= 2:
                has_dication = 1
            for b in m.GetBonds():
                if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                    n_dbl += 1
                    z1, z2 = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
                    q1, q2 = b.GetBeginAtom().GetFormalCharge(), b.GetEndAtom().GetFormalCharge()
                    if {z1, z2} == {6, 8} and q1 == 0 and q2 == 0:
                        n_co += 1
                    elif 6 in (z1, z2) and ({z1, z2} & {7, 8}) and (q1 > 0 or q2 > 0):
                        n_het_pi += 1

    return {
        "abs_q": float(abs_q),
        "net_q": float(net_q),
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "n_arom": float(n_arom),
        "n_rings": float(n_rings),
        "n_dbl": float(n_dbl),
        "n_co": float(n_co),
        "n_het_pi": float(n_het_pi),
        "n_frags": float(n_frags),
        "n_heavy": float(n_heavy),
        "max_heavy": float(max_heavy),
        "has_dication": float(has_dication),
        "has_gem_unstable": float(has_gem_unstable),
        "frags": frags,
    }


def extract_elementary_step_features(
    cand: Any,
    lhs_stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Extract a 46-dimensional physical-organic transition feature vector for one elementary candidate."""
    if lhs_stats is None:
        lhs_stats = _side_stats(cand.reactant_smiles)
    rhs_stats = _side_stats(cand.all_product_smiles)

    # 1. Step type one-hot (len = 28 + 1 other = 29)
    st_vec = np.zeros(len(STEP_TYPE_VOCAB) + 1, dtype=np.float32)
    idx = _STEP_TYPE_TO_IDX.get(cand.step_type, len(STEP_TYPE_VOCAB))
    st_vec[idx] = 1.0

    # 2. Continuous physical-organic transition deltas (len = 17)
    d_abs_q = (rhs_stats["abs_q"] - lhs_stats["abs_q"]) / 2.0
    d_pos = (rhs_stats["n_pos"] - lhs_stats["n_pos"]) / 2.0
    d_neg = (rhs_stats["n_neg"] - lhs_stats["n_neg"]) / 2.0
    d_arom = (rhs_stats["n_arom"] - lhs_stats["n_arom"]) / 6.0
    d_rings = rhs_stats["n_rings"] - lhs_stats["n_rings"]
    d_dbl = (rhs_stats["n_dbl"] - lhs_stats["n_dbl"]) / 2.0
    d_co = rhs_stats["n_co"] - lhs_stats["n_co"]
    d_het_pi = rhs_stats["n_het_pi"] - lhs_stats["n_het_pi"]
    d_frags = rhs_stats["n_frags"] - lhs_stats["n_frags"]
    charge_conserved = 1.0 if rhs_stats["net_q"] == lhs_stats["net_q"] else 0.0
    creates_dication = 1.0 if (rhs_stats["has_dication"] > lhs_stats["has_dication"]) else 0.0
    expelled_neutral = 1.0 if any(
        f in _STABLE_SMALL_NEUTRALS and f not in lhs_stats["frags"] for f in rhs_stats["frags"]
    ) else 0.0
    d_gem_unstable = rhs_stats["has_gem_unstable"] - lhs_stats["has_gem_unstable"]
    lhs_has_charge = 1.0 if lhs_stats["abs_q"] > 0 else 0.0
    rhs_is_neutral = 1.0 if rhs_stats["abs_q"] == 0 else 0.0
    raw_sc_norm = (float(cand.score) - 8.5) / 3.0
    heavy_ratio = rhs_stats["max_heavy"] / max(1.0, lhs_stats["max_heavy"])

    phys_vec = np.array(
        [
            raw_sc_norm,
            d_abs_q,
            d_pos,
            d_neg,
            d_arom,
            d_rings,
            d_dbl,
            d_co,
            d_het_pi,
            d_frags,
            charge_conserved,
            creates_dication,
            expelled_neutral,
            d_gem_unstable,
            lhs_has_charge,
            rhs_is_neutral,
            heavy_ratio,
        ],
        dtype=np.float32,
    )
    return np.concatenate([st_vec, phys_vec])


class L4aNeuralReranker:
    """Pure-NumPy multi-layer MLP pairwise ranker loaded from `models/l4a_polar_reranker.json`."""

    def __init__(self, weights_path: Path) -> None:
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        self.mean = np.array(data["mean"], dtype=np.float32)
        self.std = np.array(data["std"], dtype=np.float32)
        # Support arbitrary depth via `layers: [{w, b}, ...]` OR legacy w1/w2/w3 format
        if "layers" in data:
            self.layers = [
                (np.array(ly["w"], dtype=np.float32), np.array(ly["b"], dtype=np.float32))
                for ly in data["layers"]
            ]
        else:
            self.layers = [
                (np.array(data["w1"], dtype=np.float32), np.array(data["b1"], dtype=np.float32)),
                (np.array(data["w2"], dtype=np.float32), np.array(data["b2"], dtype=np.float32)),
                (np.array(data["w3"], dtype=np.float32), np.array(data["b3"], dtype=np.float32)),
            ]
        self.blend_alpha = float(data.get("blend_alpha", 0.55))

    def score_batch(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / np.maximum(self.std, 1e-5)
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if idx < len(self.layers) - 1:
                h = np.maximum(0.0, h)
        return h.reshape(-1)


_RERANKER_SINGLETON: L4aNeuralReranker | None = None
_RERANKER_LOADED = False


def reload_l4a_reranker() -> L4aNeuralReranker | None:
    """Force reload of `models/l4a_polar_reranker.json` after RSI promotion."""
    global _RERANKER_SINGLETON, _RERANKER_LOADED
    _RERANKER_SINGLETON = None
    _RERANKER_LOADED = False
    return get_l4a_reranker()


def get_l4a_reranker() -> L4aNeuralReranker | None:
    global _RERANKER_SINGLETON, _RERANKER_LOADED
    if _RERANKER_LOADED:
        return _RERANKER_SINGLETON
    _RERANKER_LOADED = True
    model_path = Path(__file__).resolve().parents[3] / "models" / "l4a_polar_reranker.json"
    if model_path.exists():
        try:
            _RERANKER_SINGLETON = L4aNeuralReranker(model_path)
        except Exception:
            _RERANKER_SINGLETON = None
    return _RERANKER_SINGLETON


def rerank_elementary_candidates(cands: list[Any]) -> list[Any]:
    """Blend learned L4a neural pairwise log-odds with physics scores to rank elementary candidates."""
    reranker = get_l4a_reranker()
    if reranker is None or len(cands) <= 1:
        return cands

    lhs_stats = _side_stats(cands[0].reactant_smiles)
    feats = np.stack([extract_elementary_step_features(c, lhs_stats) for c in cands], axis=0)
    nn_scores = reranker.score_batch(feats)
    alpha = reranker.blend_alpha
    for c, ns in zip(cands, nn_scores):
        # Preserve physical score scale while adding learned pairwise preference
        c.score = round(float(c.score) * (1.0 - 0.35 * alpha) + float(ns) * 2.2 * alpha, 4)
    cands.sort(key=lambda c: c.score, reverse=True)
    return cands
