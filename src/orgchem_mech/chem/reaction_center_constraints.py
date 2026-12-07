"""Explicit Reaction-Center Priors & Soft L2/L4b Constraints (#4).

Scores every heavy atom and bond in a molecule for reaction-center likelihood by
combining functional-group SMARTS, condition switches/roles, routed reaction families,
and (when available) the learned `rc_multistep_predictor` model (#2).

Provides:
  - `compute_reaction_center_priors(...)`
  - `score_candidate_rc_alignment(...)`
  - `modulate_l4b_matrices_with_rc_prior(...)` (soft modulation, never hard-zeroing!)
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


def _sm(pat: str) -> Chem.Mol | None:
    try:
        return Chem.MolFromSmarts(pat)
    except Exception:
        return None


_FG_PATTERNS: list[tuple[str, Chem.Mol | None, float, tuple[str, ...]]] = [
    ("carbonyl_co", _sm("[CX3]=[OX1]"), 0.80, ("nucleophilic_addition", "redox_oxidation_reduction", "reductive_amination", "acyl_substitution_condensation")),
    ("imine_cn", _sm("[CX3]=[NX2]"), 0.85, ("reductive_amination", "nucleophilic_addition", "deprotection_hydrolysis")),
    ("oxime", _sm("[CX3]=[NX2][OX2H1]"), 0.85, ("rearrangement_isomerization", "redox_oxidation_reduction")),
    ("nitrile", _sm("[CX2]#[NX1]"), 0.72, ("nucleophilic_addition", "redox_oxidation_reduction", "deprotection_hydrolysis")),
    ("silyl_ether", _sm("[OX2][Si]"), 0.90, ("deprotection_hydrolysis",)),
    ("boc_carbamate", _sm("CC(C)(C)OC(=O)[NX3]"), 0.85, ("deprotection_hydrolysis",)),
    ("acetal_ketal", _sm("[CX4]([OX2,SX2])[OX2,SX2]"), 0.78, ("deprotection_hydrolysis", "thiol_thio_reaction")),
    ("epoxide", _sm("[OX2r3]1[#6r3][#6r3]1"), 0.92, ("nucleophilic_substitution", "rearrangement_isomerization", "cyclization_pericyclic")),
    ("azide", _sm("[NX2]=[NX2+]=[NX1-],[NX1-]=[NX2+]=[NX1]"), 0.88, ("cyclization_pericyclic", "reductive_amination", "redox_oxidation_reduction")),
    ("aryl_vinyl_halide", _sm("[c,CX3][Cl,Br,I]"), 0.82, ("cross_coupling_organometallic", "nucleophilic_substitution")),
    ("alkyl_halide", _sm("[CX4][Cl,Br,I]"), 0.85, ("nucleophilic_substitution", "elimination_dehydration", "cross_coupling_organometallic")),
    ("alcohol", _sm("[OX2H1][#6;!$(C=O)]"), 0.68, ("acyl_substitution_condensation", "redox_oxidation_reduction", "elimination_dehydration", "nucleophilic_substitution")),
    ("amine", _sm("[NX3;H2,H1,H0;!$(NC=O);!$(N[N,O])]"), 0.70, ("reductive_amination", "acyl_substitution_condensation", "nucleophilic_substitution")),
    ("thiol_thio", _sm("[SX2H1,SX2]-[#6],[#6]=[SX1]"), 0.84, ("thiol_thio_reaction",)),
    ("alkene", _sm("[CX3]=[CX3]"), 0.65, ("cyclization_pericyclic", "redox_oxidation_reduction", "cross_coupling_organometallic")),
    ("alkyne", _sm("[CX2]#[CX2]"), 0.68, ("cross_coupling_organometallic", "redox_oxidation_reduction")),
]


def _atom_env_sig(mol: Chem.Mol, a: Chem.Atom) -> tuple[int, int, int, int]:
    return (
        a.GetAtomicNum(),
        int(a.GetIsAromatic()),
        a.GetTotalNumHs(),
        sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 9, 14, 15, 16, 17, 35, 53)),
    )


def compute_reaction_center_priors(
    mol: Chem.Mol | None,
    conditions_text: str = "",
    parsed_cond_json: dict[str, Any] | None = None,
    family_weights: list[tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute atom-level and bond-level soft reaction-center priors in `[0, 1]`."""
    if mol is None or mol.GetNumAtoms() == 0:
        return {
            "atom_scores": np.zeros(0, dtype=np.float32),
            "bond_scores": {},
            "top_sites": [],
            "reactive_env_counts": Counter(),
        }

    n = mol.GetNumAtoms()
    atom_scores = np.full(n, 0.08, dtype=np.float32)
    fam_map = dict(family_weights or [])
    parsed = parsed_cond_json if isinstance(parsed_cond_json, dict) else {}
    sw = parsed.get("switches") if isinstance(parsed.get("switches"), dict) else {}
    tags = {str(t).strip().lower() for t in (parsed.get("detected_reagent_tags") or []) if t}

    with suppress_rdkit_warnings():
        # 1. Functional-group & family-weighted atom scoring
        for fg_name, pat, base_w, pref_fams in _FG_PATTERNS:
            if pat is None:
                continue
            matches = mol.GetSubstructMatches(pat)
            if not matches:
                continue
            fam_boost = sum(fam_map.get(pf, 0.0) for pf in pref_fams)
            score_val = min(0.98, base_w * (0.65 + 0.55 * fam_boost))
            for match in matches:
                for a_idx in match:
                    if 0 <= a_idx < n:
                        atom_scores[a_idx] = max(float(atom_scores[a_idx]), score_val)
                        # Alpha atoms to carbonyl/halide/epoxide get moderate activation
                        for nb in mol.GetAtomWithIdx(a_idx).GetNeighbors():
                            nb_idx = nb.GetIdx()
                            if nb.GetAtomicNum() == 6 and nb_idx not in match:
                                alpha_w = 0.48 if fg_name in ("carbonyl_co", "alkyl_halide", "imine_cn") else 0.30
                                atom_scores[nb_idx] = max(float(atom_scores[nb_idx]), alpha_w)

        # 2. Condition-specific boosts
        if sw.get("is_strong_base") or sw.get("is_bulky_base"):
            for a in mol.GetAtoms():
                if a.GetAtomicNum() in (7, 8, 16) and a.GetTotalNumHs() > 0:
                    atom_scores[a.GetIdx()] = max(float(atom_scores[a.GetIdx()]), 0.85)
        if sw.get("is_strong_acid") or sw.get("is_lewis_acid"):
            for a in mol.GetAtoms():
                if a.GetAtomicNum() in (7, 8, 16) and not a.GetIsAromatic():
                    atom_scores[a.GetIdx()] = max(float(atom_scores[a.GetIdx()]), 0.82)
        if any(t in tags for t in ("nitration", "sear_bromination")):
            for a in mol.GetAtoms():
                if a.GetIsAromatic() and a.GetTotalNumHs() > 0:
                    atom_scores[a.GetIdx()] = max(float(atom_scores[a.GetIdx()]), 0.82)

        # 3. Blend optional learned multi-step RC model (#2)
        try:
            from .rc_multistep_predictor import predict_atom_rc_probs

            learned = predict_atom_rc_probs(mol, parsed_cond_json=parsed)
            if learned is not None and len(learned) == n:
                atom_scores = np.clip(0.68 * atom_scores + 0.32 * learned.astype(np.float32), 0.05, 1.0)
        except Exception:
            pass

        # Propagate damped prior onto explicit H atoms if present
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 1 and a.GetDegree() == 1:
                parent_idx = a.GetNeighbors()[0].GetIdx()
                atom_scores[a.GetIdx()] = max(float(atom_scores[a.GetIdx()]), 0.72 * float(atom_scores[parent_idx]))

        # 4. Bond scores = max/mean of endpoint atom scores + polar/pi bonus
        bond_scores: dict[tuple[int, int], float] = {}
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            key = (min(u, v), max(u, v))
            au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
            base_b = 0.55 * max(float(atom_scores[u]), float(atom_scores[v])) + 0.45 * min(float(atom_scores[u]), float(atom_scores[v]))
            if au.GetAtomicNum() != av.GetAtomicNum() or b.GetBondTypeAsDouble() >= 1.9:
                base_b = min(1.0, base_b + 0.10)
            bond_scores[key] = round(float(base_b), 4)

        top_indices = np.argsort(-atom_scores)[:6]
        top_sites = [
            {
                "atom_idx": int(idx),
                "symbol": mol.GetAtomWithIdx(int(idx)).GetSymbol(),
                "score": round(float(atom_scores[int(idx)]), 4),
            }
            for idx in top_indices
        ]

        # Build high-prior atom-environment signature multiset for RC alignment scoring
        env_counts: Counter[tuple[int, int, int, int]] = Counter()
        for a in mol.GetAtoms():
            if a.GetAtomicNum() > 1 and float(atom_scores[a.GetIdx()]) >= 0.45:
                env_counts[_atom_env_sig(mol, a)] += 1

    return {
        "atom_scores": atom_scores,
        "bond_scores": bond_scores,
        "top_sites": top_sites,
        "reactive_env_counts": env_counts,
    }


def score_candidate_rc_alignment(
    init_sub_frags: list[str],
    cand_prod_smi: str,
    rc_priors: dict[str, Any] | None,
) -> float:
    """Measure `[0, 1]` whether candidate changes match high-prior reactive functional sites."""
    if not cand_prod_smi or not init_sub_frags:
        return 0.5
    with suppress_rdkit_warnings():
        pm = Chem.MolFromSmiles(cand_prod_smi)
        sub_mols = [Chem.MolFromSmiles(s) for s in init_sub_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        if pm is None or not sub_mols:
            return 0.3

        sub_envs: Counter[tuple[int, int, int, int]] = Counter()
        for m in sub_mols:
            for a in m.GetAtoms():
                if a.GetAtomicNum() > 1:
                    sub_envs[_atom_env_sig(m, a)] += 1

        prod_envs: Counter[tuple[int, int, int, int]] = Counter()
        for a in pm.GetAtoms():
            if a.GetAtomicNum() > 1:
                prod_envs[_atom_env_sig(pm, a)] += 1

        # Environments that changed (consumed or created)
        consumed = sub_envs - prod_envs
        if not consumed:
            return 0.45

        reactive_envs = (rc_priors or {}).get("reactive_env_counts") or Counter()
        if not reactive_envs:
            # Fallback: reward heteroatom/unsaturated-carbon changes over inert C(sp3) changes
            n_tot = sum(consumed.values())
            n_het_or_unsat = sum(
                cnt for (z, arom, _, het_nb), cnt in consumed.items() if z != 6 or het_nb > 0 or arom
            )
            return round(max(0.15, min(1.0, 0.30 + 0.70 * (n_het_or_unsat / max(1, n_tot)))), 4)

        n_tot = sum(consumed.values())
        n_aligned = sum(min(cnt, reactive_envs.get(sig, 0)) for sig, cnt in consumed.items())
        n_inert_c = sum(
            cnt for sig, cnt in consumed.items() if sig[0] == 6 and not sig[1] and sig[3] == 0 and sig not in reactive_envs
        )
        raw = 0.25 + 0.75 * (n_aligned / max(1, n_tot)) - 0.25 * (n_inert_c / max(1, n_tot))
        return round(float(max(0.05, min(1.0, raw))), 4)


def modulate_l4b_matrices_with_rc_prior(
    mol_h: Chem.Mol,
    brk_p: np.ndarray,
    frm_p: np.ndarray,
    rc_priors: dict[str, Any] | None = None,
    *,
    conditions_text: str = "",
    parsed_cond_json: dict[str, Any] | None = None,
    family_weights: list[tuple[str, float]] | None = None,
    strength: float = 0.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply soft reaction-center prior boost to L4b break/form probability matrices.

    Never zeros out non-prior entries so non-typical rearrangements remain reachable.
    """
    n = mol_h.GetNumAtoms()
    if brk_p.shape[0] != n or frm_p.shape[0] != n or n == 0:
        return brk_p, frm_p

    atom_scores: np.ndarray | None = None
    if isinstance(rc_priors, dict) and isinstance(rc_priors.get("atom_scores"), np.ndarray):
        arr = rc_priors["atom_scores"]
        if len(arr) == n:
            atom_scores = arr
    if atom_scores is None:
        comp = compute_reaction_center_priors(
            mol_h,
            conditions_text=conditions_text,
            parsed_cond_json=parsed_cond_json,
            family_weights=family_weights,
        )
        atom_scores = comp["atom_scores"]

    if atom_scores is None or len(atom_scores) != n:
        return brk_p, frm_p

    s = max(0.0, min(0.6, float(strength)))
    # Pairwise score in [0, 1] for atom pair (u, v)
    a = np.clip(atom_scores.reshape(n, 1), 0.0, 1.0)
    b = np.clip(atom_scores.reshape(1, n), 0.0, 1.0)
    pair_prior = 0.55 * np.maximum(a, b) + 0.45 * np.minimum(a, b)

    # Soft multiplicative reweighting around 1.0 (range ~ [1 - 0.5*s, 1 + 1.1*s])
    mult = (1.0 - 0.45 * s) + (1.55 * s) * pair_prior
    brk_mod = np.clip(brk_p * mult + (0.06 * s) * pair_prior * (brk_p > 1e-4), 0.0, 1.0)
    frm_mod = np.clip(frm_p * mult + (0.06 * s) * pair_prior * (frm_p > 1e-4), 0.0, 1.0)
    return brk_mod, frm_mod
