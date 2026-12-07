"""Pure-NumPy Multi-Step Reaction-Center, Bond-Change & Intermediate Predictor (#2).

Lazy-loads `models/rc_multistep_predictor.json` trained strictly on Tier-1
elementary/multi-step corpora + unsealed non-blind Fukuyama/ART chains (0 overlap
with Tier-2 Dev-918 and Tier-3 `sealed_vault_v2`).
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


ATOM_MODEL_DIM = 30
INTERM_FEAT_DIM = 7

_DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "rc_multistep_predictor.json"
_MODEL_CACHE: dict[str, Any] | None = None
_MODEL_LOADED = False


def reload_rc_multistep_predictor() -> dict[str, Any] | None:
    global _MODEL_CACHE, _MODEL_LOADED
    _MODEL_CACHE = None
    _MODEL_LOADED = False
    return get_rc_multistep_predictor()


def get_rc_multistep_predictor() -> dict[str, Any] | None:
    global _MODEL_CACHE, _MODEL_LOADED
    if _MODEL_LOADED:
        return _MODEL_CACHE
    _MODEL_LOADED = True
    override = os.environ.get("ORGCHEM_RC_MULTISTEP_MODEL", "").strip()
    path = Path(override) if override else _DEFAULT_MODEL_PATH
    if not path.exists():
        _MODEL_CACHE = None
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        atom_w = data.get("atom_mlp") or {}
        int_w = data.get("intermediate_head") or {}
        _MODEL_CACHE = {
            "w1": np.asarray(atom_w["w1"], dtype=np.float32),
            "b1": np.asarray(atom_w["b1"], dtype=np.float32),
            "w2": np.asarray(atom_w["w2"], dtype=np.float32),
            "b2": np.asarray(atom_w["b2"], dtype=np.float32),
            "int_w": np.asarray(int_w["w"], dtype=np.float32),
            "int_b": float(int_w.get("b", 0.0)),
            "bond_priors": data.get("bond_priors") or {},
            "meta": data.get("meta") or {},
        }
    except Exception:
        _MODEL_CACHE = None
    return _MODEL_CACHE


def _cond_flags_8(parsed_cond_json: dict[str, Any] | None) -> np.ndarray:
    parsed = parsed_cond_json if isinstance(parsed_cond_json, dict) else {}
    sw = parsed.get("switches") if isinstance(parsed.get("switches"), dict) else {}
    has_cat = 1.0 if (parsed.get("catalyst_smiles") or []) else 0.0
    return np.array(
        [
            1.0 if sw.get("is_strong_acid") else 0.0,
            1.0 if sw.get("is_lewis_acid") else 0.0,
            1.0 if sw.get("is_strong_base") or sw.get("is_bulky_base") else 0.0,
            1.0 if sw.get("is_radical_or_photo") else 0.0,
            1.0 if sw.get("has_oxidant") else 0.0,
            1.0 if sw.get("has_reductant") else 0.0,
            1.0 if sw.get("is_heated") else 0.0,
            has_cat,
        ],
        dtype=np.float32,
    )


def featurize_mol_atoms_for_rc(
    mol: Chem.Mol,
    parsed_cond_json: dict[str, Any] | None = None,
) -> np.ndarray:
    """Return `[N, 30]` float32 feature matrix for all atoms in `mol`."""
    n = mol.GetNumAtoms()
    if n == 0:
        return np.zeros((0, ATOM_MODEL_DIM), dtype=np.float32)

    c8 = _cond_flags_8(parsed_cond_json)
    ri = mol.GetRingInfo()
    atom_ring_sizes: dict[int, int] = {}
    for ring in ri.AtomRings():
        sz = len(ring)
        for idx in ring:
            prev = atom_ring_sizes.get(idx)
            if prev is None or sz < prev:
                atom_ring_sizes[idx] = sz

    feats = np.zeros((n, ATOM_MODEL_DIM), dtype=np.float32)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        z = a.GetAtomicNum()
        is_hal = 1.0 if z in (9, 17, 35, 53) else 0.0
        if z == 6:
            feats[i, 0] = 1.0
        elif z == 7:
            feats[i, 1] = 1.0
        elif z == 8:
            feats[i, 2] = 1.0
        elif z == 16:
            feats[i, 3] = 1.0
        elif z == 15:
            feats[i, 4] = 1.0
        elif z == 14:
            feats[i, 5] = 1.0
        elif is_hal > 0.0:
            feats[i, 6] = 1.0
        elif z > 1:
            feats[i, 7] = 1.0

        is_arom = 1.0 if a.GetIsAromatic() else 0.0
        q_sign = float(max(-1, min(1, a.GetFormalCharge())))
        hs = min(3.0, float(a.GetTotalNumHs())) / 3.0
        deg = min(4.0, float(a.GetDegree())) / 4.0
        has_dbl = 0.0
        has_trp = 0.0
        for b in a.GetBonds():
            bo = b.GetBondTypeAsDouble()
            if not b.GetIsAromatic():
                if bo >= 2.8:
                    has_trp = 1.0
                elif bo >= 1.8:
                    has_dbl = 1.0
        in_ring = 1.0 if i in atom_ring_sizes else 0.0
        in_small = 1.0 if atom_ring_sizes.get(i, 99) in (3, 4) else 0.0
        het_nbs = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 9, 14, 15, 16, 17, 35, 53))
        ewg_nb = 1.0 if any(
            nb.GetAtomicNum() == 6
            and any((not bb.GetIsAromatic()) and bb.GetBondTypeAsDouble() >= 1.9 and bb.GetOtherAtom(nb).GetAtomicNum() in (7, 8, 16) for bb in nb.GetBonds())
            for nb in a.GetNeighbors()
        ) else 0.0

        feats[i, 8:18] = (
            is_arom,
            q_sign,
            hs,
            deg,
            has_dbl,
            has_trp,
            in_ring,
            in_small,
            min(3.0, float(het_nbs)) / 3.0,
            ewg_nb,
        )
        feats[i, 18:26] = c8

        is_het = 1.0 if z in (7, 8, 14, 15, 16) else 0.0
        is_unsat = max(has_dbl, has_trp)
        feats[i, 26] = is_het * max(c8[0], c8[1])
        feats[i, 27] = is_het * c8[2]
        feats[i, 28] = is_unsat * max(c8[3], c8[4], c8[5])
        feats[i, 29] = is_hal * c8[7]
    return feats


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def predict_atom_rc_probs(
    mol: Chem.Mol | None,
    parsed_cond_json: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Predict `[N]` reaction-center probabilities in `[0, 1]` using the trained MLP."""
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    bundle = get_rc_multistep_predictor()
    if bundle is None:
        return None
    x = featurize_mol_atoms_for_rc(mol, parsed_cond_json=parsed_cond_json)
    h = np.maximum(0.0, x @ bundle["w1"] + bundle["b1"])
    logits = (h @ bundle["w2"]).reshape(-1) + bundle["b2"].reshape(-1)[0]
    return _sigmoid(logits).astype(np.float32)


def _bond_hist(mol: Chem.Mol) -> Counter[str]:
    hist: Counter[str] = Counter()
    for b in mol.GetBonds():
        z1 = b.GetBeginAtom().GetAtomicNum()
        z2 = b.GetEndAtom().GetAtomicNum()
        if z1 <= 1 or z2 <= 1:
            continue
        bo2 = int(round(b.GetBondTypeAsDouble() * 2.0))
        key = f"{min(z1, z2)}-{max(z1, z2)}:{bo2}"
        hist[key] += 1
    return hist


def predict_bond_change_prior(
    init_sub_frags: list[str],
    prod_smi: str,
    family: str = "other",
    parsed_cond_json: dict[str, Any] | None = None,
) -> float:
    """Score `[0, 1]` how well observed bond-type breaks/formations match learned family priors."""
    bundle = get_rc_multistep_predictor()
    if bundle is None or not prod_smi or not init_sub_frags:
        return 0.5
    priors = bundle.get("bond_priors") or {}
    fam_table = priors.get(family) or priors.get("_global") or {}
    if not fam_table:
        return 0.5
    with suppress_rdkit_warnings():
        pm = Chem.MolFromSmiles(prod_smi)
        sub_mols = [Chem.MolFromSmiles(s) for s in init_sub_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        if pm is None or not sub_mols:
            return 0.3
        sh: Counter[str] = Counter()
        for m in sub_mols:
            sh.update(_bond_hist(m))
        ph = _bond_hist(pm)
        broken = sh - ph
        formed = ph - sh
        if not broken and not formed:
            return 0.35
        vals: list[float] = []
        for k, cnt in broken.items():
            p_b = float((fam_table.get(k) or {}).get("break", 0.05))
            vals.extend([p_b] * min(cnt, 3))
        for k, cnt in formed.items():
            p_f = float((fam_table.get(k) or {}).get("form", 0.05))
            vals.extend([p_f] * min(cnt, 3))
        if not vals:
            return 0.4
        return round(float(max(0.05, min(1.0, 0.25 + 0.75 * (sum(vals) / len(vals))))), 4)


def featurize_intermediate_state(
    abs_q: int,
    init_abs_q: int,
    arom_gain: int,
    ring_delta: int,
    heavy_delta_ratio: float,
    depth: int,
    is_neutral: bool,
) -> np.ndarray:
    return np.array(
        [
            min(3.0, float(abs_q)) / 3.0,
            max(-2.0, min(2.0, float(init_abs_q - abs_q))) / 2.0,
            max(-2.0, min(2.0, float(arom_gain))) / 2.0,
            max(-2.0, min(2.0, float(ring_delta))) / 2.0,
            max(-1.0, min(1.0, float(heavy_delta_ratio))),
            min(8.0, float(depth)) / 8.0,
            1.0 if is_neutral else 0.0,
        ],
        dtype=np.float32,
    )


def predict_intermediate_progress(
    abs_q: int,
    init_abs_q: int,
    arom_gain: int,
    ring_delta: int,
    heavy_delta_ratio: float,
    depth: int,
    is_neutral: bool,
) -> float:
    """Predict `[0, 1]` multi-step progression score for an intermediate beam state."""
    bundle = get_rc_multistep_predictor()
    if bundle is None:
        return 0.5
    fv = featurize_intermediate_state(
        abs_q, init_abs_q, arom_gain, ring_delta, heavy_delta_ratio, depth, is_neutral
    )
    logit = float(np.dot(fv, bundle["int_w"]) + bundle["int_b"])
    return float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, logit)))))
