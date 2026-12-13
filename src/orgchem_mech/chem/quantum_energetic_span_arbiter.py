"""CGR-BiBE-ESM Pillar 3: Sub-ms Quantum-Local Klopman-Salem & Kozuch-Shaik Energetic-Span Arbiter.

Combines:
  1. Sub-millisecond heteroatom Streitwieser Hückel + Gasteiger + steric buried-volume
     CDFT site descriptors (`compute_fast_cdft_site_profile`, < 0.2 ms/mol, zero subprocesses).
  2. Unmapped CGR local Klopman-Salem orbital/electrostatic matching & regioselectivity regret.
  3. Marcus-BEP step barriers & Kozuch-Shaik Energetic Span (delta_E_span) across unfolded
     elementary chains or CGR lower-bound reaction coordinates.
  4. Tier-1 empirical CGR bond-transition log-odds + OOF-trained contrastive Top-K arbitrator
     with automatic kill-switch protection (`models/cgr_bibe_esm_arbiter.json`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges

from .cgr_bidirectional_be import CGRDecomposition, reconstruct_unmapped_cgr
from .polar_elementary_engine import (
    _estimate_acid_pka,
    _estimate_base_pka_and_nucleophilicity,
    _leaving_group_score,
)
from .rdkit_utils import suppress_rdkit_warnings
from .site_quantum_reranker import compute_site_buried_volume


ARB_FEATURE_NAMES: tuple[str, ...] = (
    "s1_gap_to_best",
    "verified_elem_bridge_adv",
    "isomer_least_motion_violation",
    "co_sub_incorporation_adv",
    "zero_workup_mass_loss_pen",
    "isomer_cdft_ks_adv",
    "energetic_span_adv",
    "delta_g_adv",
    "tier1_bond_logodds_adv",
    "unconsumed_strong_reagent_pen",
)

_DEFAULT_ARBITER_PATH = (
    Path(__file__).resolve().parents[3] / "models" / "cgr_bibe_esm_arbiter.json"
)
_CDFT_CACHE: dict[str, "FastCDFTProfile"] = {}
_CDFT_CACHE_MAX = 4096
_ARBITER_CACHE: "CGRBiBEESMArbiter | None" = None
_ARBITER_LOADED = False

# Approximate gas/solution-phase bond dissociation energies (kcal/mol) for thermochemical ΔG_rxn
_BOND_ENERGY_KCAL: dict[tuple[int, int, int], float] = {
    (6, 6, 2): 83.0,
    (6, 6, 3): 118.0,
    (6, 6, 4): 146.0,
    (6, 6, 6): 200.0,
    (6, 7, 2): 73.0,
    (6, 7, 3): 112.0,
    (6, 7, 4): 147.0,
    (6, 7, 6): 213.0,
    (6, 8, 2): 86.0,
    (6, 8, 3): 132.0,
    (6, 8, 4): 178.0,
    (6, 16, 2): 65.0,
    (6, 16, 4): 128.0,
    (6, 9, 2): 116.0,
    (6, 17, 2): 81.0,
    (6, 35, 2): 68.0,
    (6, 53, 2): 52.0,
    (7, 7, 2): 39.0,
    (7, 7, 4): 100.0,
    (7, 7, 6): 226.0,
    (8, 8, 2): 35.0,
}

# Intrinsic Marcus-BEP reorganization barriers ΔG0‡ (kcal/mol) by elementary step class
_MARCUS_G0_BY_STEP: dict[str, float] = {
    "proton_transfer": 4.5,
    "workup_proton_transfer": 4.0,
    "retro_tautomerization_forward": 7.0,
    "enolization_deprotonation": 8.5,
    "tetrahedral_collapse": 9.5,
    "retro_tetrahedral_collapse_forward": 9.5,
    "cation_capture": 7.5,
    "pi_addition": 11.5,
    "enolate_aldol_addition": 12.0,
    "sn2_substitution": 14.5,
    "retro_ring_closure_forward": 13.0,
    "elimination_dehydration": 15.0,
    "retro_elimination_forward": 15.0,
    "heterolysis": 16.5,
    "l4b_v5_explicit_h": 12.5,
}


@dataclass(frozen=True)
class FastCDFTProfile:
    """Sub-millisecond heteroatom-HMO + Gasteiger + steric buried-volume site profile."""

    canon_smiles: str
    num_atoms: int
    fukui_minus: tuple[float, ...]
    fukui_plus: tuple[float, ...]
    dual_descriptor: tuple[float, ...]
    eff_charge: tuple[float, ...]
    steric_access: tuple[float, ...]
    base_score: tuple[float, ...]
    acid_score: tuple[float, ...]
    lg_score: tuple[float, ...]


def _canon(smi: str) -> str:
    if not smi:
        return ""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            for a in m.GetAtoms():
                a.SetAtomMapNum(0)
            return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        pass
    return smi.strip()


def _huckel_alpha(atom: Chem.Atom) -> float:
    z = atom.GetAtomicNum()
    q = atom.GetFormalCharge()
    is_arom = atom.GetIsAromatic()
    base = 0.0
    if z == 6:
        base = 0.0
    elif z == 7:
        base = 0.55 if is_arom or any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()) else 1.45
    elif z == 8:
        base = 1.05 if any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()) else 1.95
    elif z == 16:
        base = 0.85
    elif z == 15:
        base = 0.40
    elif z in (9, 17, 35, 53):
        base = {9: 2.6, 17: 2.0, 35: 1.7, 53: 1.4}[z]
    elif z in (5, 14):
        base = -0.5
    return -(base + 0.65 * float(q))


def compute_fast_cdft_site_profile(smi: str) -> FastCDFTProfile:
    """Compute local HOMO/LUMO condensed Fukui, effective charge, steric & pKa profiles (< 0.2 ms)."""
    cs = _canon(smi)
    cached = _CDFT_CACHE.get(cs)
    if cached is not None:
        return cached

    with suppress_rdkit_warnings():
        mol = Chem.MolFromSmiles(cs) if cs else None
        if mol is None or mol.GetNumAtoms() == 0:
            return FastCDFTProfile(cs, 0, (), (), (), (), (), (), (), ())

        n = mol.GetNumAtoms()
        mol_c = Chem.Mol(mol)
        try:
            rdPartialCharges.ComputeGasteigerCharges(mol_c)
        except Exception:
            pass

        eff_q = np.zeros(n, dtype=np.float64)
        steric_acc = np.zeros(n, dtype=np.float64)
        base_sc = np.zeros(n, dtype=np.float64)
        acid_sc = np.zeros(n, dtype=np.float64)
        lg_sc = np.zeros(n, dtype=np.float64)

        for i in range(n):
            a = mol_c.GetAtomWithIdx(i)
            try:
                gq = float(a.GetDoubleProp("_GasteigerCharge"))
                if math.isnan(gq) or math.isinf(gq):
                    gq = 0.0
            except Exception:
                gq = 0.0
            eff_q[i] = 0.65 * gq + 0.75 * float(a.GetFormalCharge())
            vbur = compute_site_buried_volume(mol_c, i)
            steric_acc[i] = max(0.05, min(1.0, 1.0 - float(vbur)))

            bs = _estimate_base_pka_and_nucleophilicity(mol_c, a)
            if bs is not None:
                base_sc[i] = max(0.0, min(1.0, (float(bs[1]) - 2.0) / 8.0))
            apka = _estimate_acid_pka(mol_c, a)
            if apka is not None:
                acid_sc[i] = max(0.0, min(1.0, (26.0 - float(apka)) / 32.0))
            lg_val = _leaving_group_score(a)
            if lg_val is not None:
                lg_sc[i] = max(0.0, min(1.0, float(lg_val) / 10.0))

        # Build heavy-atom heteroatom-Streitwieser Hückel matrix
        h_mat = np.zeros((n, n), dtype=np.float64)
        elec_count = 0
        for i in range(n):
            a = mol_c.GetAtomWithIdx(i)
            z = a.GetAtomicNum()
            q = a.GetFormalCharge()
            h_mat[i, i] = _huckel_alpha(a) - 0.45 * eff_q[i]
            if z in (7, 8, 16) and q <= 0 and not a.GetIsAromatic():
                elec_count += 2 if not any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()) else 1
            elif z in (9, 17, 35, 53):
                elec_count += 2
            elif q > 0 and z in (5, 6):
                elec_count += 0
            else:
                elec_count += 1

        for b in mol_c.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if b.GetIsAromatic():
                k_uv = 1.0
            else:
                bt = b.GetBondTypeAsDouble()
                if bt >= 2.8:
                    k_uv = 1.35
                elif bt >= 1.8:
                    k_uv = 1.15
                else:
                    k_uv = 0.35
            h_mat[u, v] = -k_uv
            h_mat[v, u] = -k_uv

        if n >= 2:
            evals, evecs = np.linalg.eigh(h_mat)
            n_occ = max(1, min(n - 1, elec_count // 2))
            homo_idx = n_occ - 1
            lumo_idx = n_occ
            e_homo = float(evals[homo_idx])
            e_lumo = float(evals[lumo_idx])

            kt = 0.35
            occ_win = list(range(max(0, homo_idx - 2), homo_idx + 1))
            occ_w = np.array([math.exp((float(evals[m]) - e_homo) / kt) for m in occ_win], dtype=np.float64)
            occ_w /= max(1e-9, float(np.sum(occ_w)))

            virt_win = list(range(lumo_idx, min(n, lumo_idx + 3)))
            virt_w = np.array([math.exp((e_lumo - float(evals[m])) / kt) for m in virt_win], dtype=np.float64)
            virt_w /= max(1e-9, float(np.sum(virt_w)))

            fm = (evecs[:, occ_win] ** 2) @ occ_w
            fp = (evecs[:, virt_win] ** 2) @ virt_w
            fm_sum = max(1e-9, float(np.sum(fm)))
            fp_sum = max(1e-9, float(np.sum(fp)))
            fm = fm / fm_sum
            fp = fp / fp_sum
        else:
            fm = np.ones(n, dtype=np.float64) / max(1, n)
            fp = np.ones(n, dtype=np.float64) / max(1, n)

        dual = fp - fm
        prof = FastCDFTProfile(
            canon_smiles=cs,
            num_atoms=n,
            fukui_minus=tuple(round(float(x), 5) for x in fm),
            fukui_plus=tuple(round(float(x), 5) for x in fp),
            dual_descriptor=tuple(round(float(x), 5) for x in dual),
            eff_charge=tuple(round(float(x), 4) for x in eff_q),
            steric_access=tuple(round(float(x), 4) for x in steric_acc),
            base_score=tuple(round(float(x), 4) for x in base_sc),
            acid_score=tuple(round(float(x), 4) for x in acid_sc),
            lg_score=tuple(round(float(x), 4) for x in lg_sc),
        )

    if len(_CDFT_CACHE) >= _CDFT_CACHE_MAX:
        _CDFT_CACHE.clear()
    _CDFT_CACHE[cs] = prof
    return prof


def _estimate_cgr_thermodynamics(cgr: CGRDecomposition, init_sub_frags: list[str], prod_canon: str) -> float:
    """Estimate net reaction free energy ΔG_rxn (kcal/mol) from broken/formed bonds + aromaticity/strain."""
    broken_e = 0.0
    for z1, z2, b0, b1, _in_ring, _unact in cgr.broken_bonds:
        bo_i = int(round(max(1.0, b0) * 2.0))
        bo_f = int(round(max(0.0, b1) * 2.0))
        e0 = _BOND_ENERGY_KCAL.get((min(z1, z2), max(z1, z2), bo_i), 78.0)
        e1 = _BOND_ENERGY_KCAL.get((min(z1, z2), max(z1, z2), bo_f), 0.0) if bo_f > 0 else 0.0
        broken_e += max(0.0, e0 - e1)

    formed_e = 0.0
    for z1, z2, b0, b1, _in_ring in cgr.formed_bonds:
        bo_i = int(round(max(0.0, b0) * 2.0))
        bo_f = int(round(max(1.0, b1) * 2.0))
        e0 = _BOND_ENERGY_KCAL.get((min(z1, z2), max(z1, z2), bo_i), 0.0) if bo_i > 0 else 0.0
        e1 = _BOND_ENERGY_KCAL.get((min(z1, z2), max(z1, z2), bo_f), 78.0)
        formed_e += max(0.0, e1 - e0)

    # Aromaticity & small-ring strain corrections
    sub_arom = 0
    sub_strain = 0
    for s in init_sub_frags:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        sub_arom += sum(1 for a in m.GetAtoms() if a.GetIsAromatic())
        sub_strain += sum(1 for a in m.GetAtoms() if a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4)))

    pm = Chem.MolFromSmiles(prod_canon) if prod_canon else None
    prod_arom = sum(1 for a in pm.GetAtoms() if a.GetIsAromatic()) if pm is not None else 0
    prod_strain = (
        sum(1 for a in pm.GetAtoms() if a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4)))
        if pm is not None
        else 0
    )

    dh_rxn = (broken_e - formed_e) * 0.35
    dh_rxn -= 5.0 * (prod_arom - sub_arom)
    dh_rxn += 6.5 * (prod_strain - sub_strain)
    # Expelling stable small molecules gives favorable T*dS
    if any(w in ("O", "O=C=O", "N#N", "CSC", "CO", "CCO") for w in cgr.inferred_byproducts):
        dh_rxn -= 3.0
    return float(max(-35.0, min(45.0, dh_rxn)))


def _compute_kozuch_shaik_energetic_span(
    pathway: Any,
    cgr: CGRDecomposition,
    delta_g_net: float,
) -> float:
    """Compute Kozuch-Shaik Energetic Span δE_span (kcal/mol) via Marcus-BEP kinetics."""
    is_macro = bool(getattr(pathway, "is_macro_only", False))
    steps = list(getattr(pathway, "steps", []) or [])

    if is_macro or not steps:
        # Un-unfolded macro jump: lower-bound effective span + reorganization + unverified penalty
        base_g0 = 13.5 + 2.8 * max(0.0, cgr.be_edit_l1 - 2.0) + 12.0 * float(cgr.unactivated_cc_sigma_broken)
        dg = delta_g_net
        bar = base_g0 + 0.5 * dg + (dg * dg) / max(1.0, 16.0 * base_g0)
        return float(max(6.0, min(85.0, bar + 3.0)))

    # Step-by-step free energy profile G_0 = 0 -> I_1 -> ... -> P
    n_steps = len(steps)
    g_states = [0.0]
    g_ts: list[float] = []

    def _mol_stability_proxy(smi_all: str) -> float:
        toks = [t.strip() for t in str(smi_all or "").split(".") if t.strip()]
        pen = 0.0
        for t in toks:
            m = Chem.MolFromSmiles(t)
            if m is None:
                continue
            for a in m.GetAtoms():
                q = abs(a.GetFormalCharge())
                if q > 0:
                    pen += 7.5 * q
                if a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4)):
                    pen += 4.5
        return pen

    init_pen = _mol_stability_proxy(getattr(steps[0], "reactant_smiles", ""))
    for idx, st in enumerate(steps):
        st_type = str(getattr(st, "step_type", "") or "").lower()
        g0 = _MARCUS_G0_BY_STEP.get(st_type, 12.0)
        if idx == n_steps - 1:
            g_next = delta_g_net
        else:
            cur_pen = _mol_stability_proxy(getattr(st, "all_product_smiles", ""))
            frac = float(idx + 1) / float(n_steps)
            g_next = delta_g_net * frac + max(0.0, cur_pen - init_pen)
        dg_step = g_next - g_states[-1]
        bar_step = g0 + 0.5 * dg_step + (dg_step * dg_step) / max(1.0, 16.0 * g0)
        bar_step = max(2.5, max(dg_step + 1.5, bar_step))
        g_ts.append(g_states[-1] + bar_step)
        g_states.append(g_next)

    # Kozuch-Shaik definition: max_{i <= j} (G_j^TS - G_i) for i in 0..L-1, j in i..L-1
    span = 0.0
    for i in range(n_steps):
        g_tdi = g_states[i]
        for j in range(i, n_steps):
            cand_span = g_ts[j] - g_tdi
            if cand_span > span:
                span = cand_span
    span += 12.0 * float(cgr.unactivated_cc_sigma_broken)
    return float(max(4.0, min(85.0, span)))


def _compute_klopman_salem_and_regio(
    cgr: CGRDecomposition,
    sub_profiles: list[FastCDFTProfile],
    parsed_cond_json: dict[str, Any] | None,
) -> tuple[float, float]:
    """Evaluate local Klopman-Salem perturbation match and regioselectivity Fukui regret."""
    if not cgr.reacting_sub_atoms or not sub_profiles:
        return 0.0, 0.0

    sw = (parsed_cond_json or {}).get("switches") if isinstance(parsed_cond_json, dict) else {}
    sw = sw if isinstance(sw, dict) else {}
    is_acidic = bool(sw.get("is_strong_acid") or sw.get("is_lewis_acid"))
    is_basic = bool(sw.get("is_strong_base") or sw.get("is_bulky_base"))

    donors: list[tuple[float, float]] = []
    acceptors: list[tuple[float, float]] = []
    regrets: list[float] = []

    for sub_idx, atom_idx, _dbo, _dh, _dq, role in cgr.reacting_sub_atoms:
        if sub_idx < 0 or sub_idx >= len(sub_profiles):
            continue
        prof = sub_profiles[sub_idx]
        if atom_idx < 0 or atom_idx >= prof.num_atoms:
            continue
        fm = prof.fukui_minus[atom_idx]
        fp = prof.fukui_plus[atom_idx]
        q_eff = prof.eff_charge[atom_idx]
        acc = prof.steric_access[atom_idx]
        b_sc = prof.base_score[atom_idx]
        lg_s = prof.lg_score[atom_idx]

        if role == "donor_like":
            # Soft orbital + hard electrostatic/basicity + steric access
            score_d = (2.8 * fm + 0.6 * b_sc - 0.5 * q_eff) * (0.45 + 0.55 * acc)
            if is_basic:
                score_d += 0.35 * prof.acid_score[atom_idx]
            donors.append((score_d, fm))
            max_fm = max(prof.fukui_minus) if prof.fukui_minus else fm
            regrets.append(max(0.0, max_fm - fm))
        elif role == "leaving_anchor":
            score_a = (2.2 * fp + 0.8 * lg_s + 0.6 * q_eff) * (0.45 + 0.55 * acc)
            acceptors.append((score_a, fp))
        else:
            score_a = (2.8 * fp + 0.7 * q_eff + 0.4 * lg_s) * (0.45 + 0.55 * acc)
            if is_acidic:
                score_a += 0.30 * max(0.0, q_eff)
            acceptors.append((score_a, fp))
            max_fp = max(prof.fukui_plus) if prof.fukui_plus else fp
            regrets.append(max(0.0, max_fp - fp))

    ks_match = 0.0
    if donors and acceptors:
        ks_match = max(d[0] for d in donors) + max(a[0] for a in acceptors)
    elif donors:
        ks_match = max(d[0] for d in donors)
    elif acceptors:
        ks_match = max(a[0] for a in acceptors)

    avg_regret = sum(regrets) / len(regrets) if regrets else 0.0
    return round(float(ks_match), 4), round(float(avg_regret), 4)


def bond_transition_signature(cgr: CGRDecomposition) -> str:
    """Canonical compact signature of `(broken_bonds | formed_bonds)` for Tier-1 CGR priors."""
    brk = sorted(
        f"{z1}-{z2}:{int(round(b0 * 2))}->{int(round(b1 * 2))}"
        for z1, z2, b0, b1, _r, _u in cgr.broken_bonds
    )[:5]
    frm = sorted(
        f"{z1}-{z2}:{int(round(b0 * 2))}->{int(round(b1 * 2))}"
        for z1, z2, b0, b1, _r in cgr.formed_bonds
    )[:5]
    return "|".join(brk) + "=>" + "|".join(frm)


def _has_strong_stoich_reagent(
    reagent_smiles_str: str,
    parsed_cond_json: dict[str, Any] | None,
) -> bool:
    """Detect strong organometallic / hydride / Wittig / Appel-type stoichiometric reagents."""
    low = (reagent_smiles_str or "").lower()
    if any(
        tok in low
        for tok in ("[li]", "[alh4-]", "[bh4-]", "[h-]", "c1ccc(p(", "brc(br)(br)br", "n-buli", "lialh4", "nabh4")
    ):
        return True
    if isinstance(parsed_cond_json, dict):
        tags = {str(t).lower() for t in (parsed_cond_json.get("detected_reagent_tags") or []) if t}
        if tags & {"lialh4", "nabh4", "wittig", "organolithium", "grignard"}:
            return True
        reag_smi = ".".join(str(x) for x in (parsed_cond_json.get("active_reagent_smiles") or [])).lower()
        if any(tok in reag_smi for tok in ("[li]", "[alh4-]", "[bh4-]", "[h-]", "brc(br)(br)br")):
            return True
    return False


def _compute_pool_contrastive_features(
    pathways: list[Any],
    base_comb: np.ndarray,
    init_sub_frags: list[str],
    reagent_smiles_str: str,
    parsed_cond_json: dict[str, Any] | None,
    cgr_bond_logodds: dict[str, float],
    *,
    top_k_arbitrate: int = 6,
) -> tuple[list[int], np.ndarray, list[dict[str, float]]]:
    """Extract Top-K raw dicts and `[len(top_idx), 10]` contrastive feature matrix."""
    n = len(pathways)
    sub_profiles = [compute_fast_cdft_site_profile(s) for s in init_sub_frags]
    order = np.argsort(-base_comb)
    top_idx = [int(i) for i in order[: min(top_k_arbitrate, n)]]
    no_reag_mode = not (reagent_smiles_str or "").strip()
    if isinstance(parsed_cond_json, dict):
        has_act = bool(
            (parsed_cond_json.get("active_reagent_smiles") or [])
            or (parsed_cond_json.get("workup_smiles") or [])
            or (parsed_cond_json.get("raw_conditions") or "").strip()
        )
        no_reag_mode = no_reag_mode and (not has_act)
    strong_reag = _has_strong_stoich_reagent(reagent_smiles_str, parsed_cond_json)

    raw_feats: dict[int, dict[str, float]] = {}
    for idx in top_idx:
        bp = pathways[idx]
        p_smi = str(getattr(bp, "major_product_smiles", "") or "")
        cgr = reconstruct_unmapped_cgr(
            init_sub_frags,
            reagent_smiles_str,
            p_smi,
            parsed_cond_json=parsed_cond_json,
        )
        dg_net = _estimate_cgr_thermodynamics(cgr, init_sub_frags, cgr.product_canon)
        e_span = _compute_kozuch_shaik_energetic_span(bp, cgr, dg_net)
        ks_match, regio_reg = _compute_klopman_salem_and_regio(
            cgr, sub_profiles, parsed_cond_json
        )
        sig = bond_transition_signature(cgr)
        logodds = float(cgr_bond_logodds.get(sig, 0.0))
        verified = 1.0 if ((not bool(getattr(bp, "is_macro_only", False))) and len(getattr(bp, "steps", []) or []) >= 1) else 0.0
        mass_keep = (
            float(cgr.prod_heavy) / float(max(1, cgr.sub_heavy_sum))
            if cgr.sub_heavy_sum > 0
            else 1.0
        )
        raw_feats[idx] = {
            "s1_comb": float(base_comb[idx]),
            "verified_elem_bridge": verified,
            "unact_cc": float(cgr.unactivated_cc_sigma_broken),
            "be_edit_l1": float(cgr.be_edit_l1),
            "co_sub_ratio": float(cgr.co_sub_incorporated_ratio),
            "prod_formula": cgr.prod_formula,
            "mass_keep": mass_keep,
            "sub_heavy_sum": float(cgr.sub_heavy_sum),
            "prod_heavy": float(cgr.prod_heavy),
            "klopman_salem_match": ks_match,
            "regio_fukui_regret": regio_reg,
            "energetic_span_kcal": e_span,
            "delta_g_net_kcal": dg_net,
            "tier1_bond_logodds": logodds,
            "is_consensus": 1.0 if bool(getattr(bp, "is_consensus", False)) else 0.0,
        }

    best_s1 = max(raw_feats[i]["s1_comb"] for i in top_idx)
    max_verified = max(raw_feats[i]["verified_elem_bridge"] for i in top_idx)
    max_co_sub = max(raw_feats[i]["co_sub_ratio"] for i in top_idx)
    max_mass_keep = max(raw_feats[i]["mass_keep"] for i in top_idx)
    min_span = min(raw_feats[i]["energetic_span_kcal"] for i in top_idx)
    min_dg = min(raw_feats[i]["delta_g_net_kcal"] for i in top_idx)
    max_lo = max(raw_feats[i]["tier1_bond_logodds"] for i in top_idx)
    max_be = max(raw_feats[i]["be_edit_l1"] for i in top_idx)

    # Group by exact molecular formula to isolate constitutional isomers
    by_formula: dict[str, list[int]] = {}
    for idx in top_idx:
        pf = str(raw_feats[idx]["prod_formula"] or "")
        if pf:
            by_formula.setdefault(pf, []).append(idx)

    feat_mat = np.zeros((len(top_idx), len(ARB_FEATURE_NAMES)), dtype=np.float32)
    feat_list_out: list[dict[str, float]] = [{} for _ in range(n)]

    for row_i, idx in enumerate(top_idx):
        rf = raw_feats[idx]
        pf = str(rf["prod_formula"] or "")
        iso_group = by_formula.get(pf, [idx])

        # Law 1: Isomer-conditioned Principle of Least Electronic Motion
        iso_least_motion_viol = 0.0
        iso_ks_adv = 0.0
        if len(iso_group) >= 2:
            clean_iso_be = [
                raw_feats[j]["be_edit_l1"]
                for j in iso_group
                if raw_feats[j]["unact_cc"] == 0.0 and raw_feats[j]["be_edit_l1"] <= 4.5
            ]
            if clean_iso_be and rf["unact_cc"] >= 1.0:
                min_clean_be = max(1.0, min(clean_iso_be))
                if rf["be_edit_l1"] >= max(7.0, 2.5 * min_clean_be):
                    iso_least_motion_viol = min(2.0, rf["unact_cc"])
            best_iso_ks = max(raw_feats[j]["klopman_salem_match"] for j in iso_group)
            iso_ks_adv = rf["klopman_salem_match"] - best_iso_ks

        # Law 2: Zero-workup mass loss penalty (e.g. OOF_OME_NR-115 dropping 10 heavy atoms with no reagents)
        zero_workup_loss_pen = 0.0
        if no_reag_mode and rf["sub_heavy_sum"] >= 8.0 and max_mass_keep >= 0.90:
            loss_frac = max(0.0, max_mass_keep - rf["mass_keep"])
            if loss_frac >= 0.20:
                zero_workup_loss_pen = loss_frac

        # Law 3: Unconsumed strong stoichiometric reagent intermediate trap (e.g. Corey-Fuchs stopping at CBr2)
        unconsumed_reag_pen = 0.0
        if strong_reag and rf["be_edit_l1"] >= 6.0 and rf["prod_heavy"] > 0:
            # Heuristic: check if another Top-K candidate consumed more heavy atoms / reached cleaner product
            if any(
                raw_feats[j]["be_edit_l1"] <= rf["be_edit_l1"] - 2.0 and raw_feats[j]["prod_heavy"] + 2 <= rf["prod_heavy"]
                for j in top_idx
            ):
                unconsumed_reag_pen = 1.0

        rf["isomer_least_motion_violation"] = round(iso_least_motion_viol, 4)
        rf["co_sub_incorporation_adv"] = round(rf["co_sub_ratio"] - max_co_sub, 4)
        rf["zero_workup_mass_loss_pen"] = round(zero_workup_loss_pen, 4)
        rf["isomer_cdft_ks_adv"] = round(iso_ks_adv, 4)
        rf["unconsumed_strong_reagent_pen"] = round(unconsumed_reag_pen, 4)

        vec = np.array(
            [
                rf["s1_comb"] - best_s1,
                rf["verified_elem_bridge"] - max_verified,
                iso_least_motion_viol,
                rf["co_sub_ratio"] - max_co_sub,
                zero_workup_loss_pen,
                iso_ks_adv,
                (min_span - rf["energetic_span_kcal"]) / 15.0,
                (min_dg - rf["delta_g_net_kcal"]) / 15.0,
                rf["tier1_bond_logodds"] - max_lo,
                unconsumed_reag_pen,
            ],
            dtype=np.float32,
        )
        feat_mat[row_i] = vec
        feat_list_out[idx] = rf

    return top_idx, feat_mat, feat_list_out


@dataclass
class CGRBiBEESMArbiter:
    """Contrastive Top-K arbitrator combining CGR, BiBE unfolding, CDFT KS, & Energetic Span."""

    schema: str = "orgchem_mech.cgr_bibe_esm_arbiter.v1"
    enabled: bool = True
    feature_names: tuple[str, ...] = ARB_FEATURE_NAMES
    feature_mean: list[float] = field(default_factory=lambda: [0.0] * len(ARB_FEATURE_NAMES))
    feature_std: list[float] = field(default_factory=lambda: [1.0] * len(ARB_FEATURE_NAMES))
    weights: list[float] = field(default_factory=lambda: [0.0] * len(ARB_FEATURE_NAMES))
    alpha_scale: float = 0.45
    max_delta: float = 1.50
    margin_gate: float = 1.60
    hard_cc_penalty: float = 1.15
    calib_temp: float = 1.0
    calib_bias: float = 0.0
    cgr_bond_logodds: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def extract_contrastive_features(
        self,
        pathways: list[Any],
        base_comb: np.ndarray,
        init_sub_frags: list[str],
        reagent_smiles_str: str = "",
        parsed_cond_json: dict[str, Any] | None = None,
        *,
        top_k_arbitrate: int = 6,
    ) -> tuple[list[int], np.ndarray, list[dict[str, float]]]:
        return _compute_pool_contrastive_features(
            pathways,
            np.asarray(base_comb, dtype=np.float32),
            init_sub_frags,
            reagent_smiles_str,
            parsed_cond_json,
            self.cgr_bond_logodds,
            top_k_arbitrate=top_k_arbitrate,
        )

    def score_pool(
        self,
        pathways: list[Any],
        base_comb: np.ndarray,
        init_sub_frags: list[str],
        reagent_smiles_str: str = "",
        parsed_cond_json: dict[str, Any] | None = None,
        *,
        elec_ok: list[bool] | None = None,
        top_k_arbitrate: int = 6,
    ) -> tuple[np.ndarray, list[dict[str, float]]]:
        """Compute CGR-BiBE-ESM features and arbitrated score adjustments on Top-K candidates."""
        comb = np.asarray(base_comb, dtype=np.float32).copy()
        n = len(pathways)
        if n == 0:
            return comb, []

        top_idx, feat_mat, feat_list_out = self.extract_contrastive_features(
            pathways,
            comb,
            init_sub_frags,
            reagent_smiles_str,
            parsed_cond_json,
            top_k_arbitrate=top_k_arbitrate,
        )

        if not self.enabled or not top_idx:
            return comb, feat_list_out

        w = np.asarray(self.weights, dtype=np.float32)
        mean = np.asarray(self.feature_mean, dtype=np.float32)
        std = np.maximum(np.asarray(self.feature_std, dtype=np.float32), 1e-4)

        if len(w) == len(ARB_FEATURE_NAMES) and len(mean) == len(ARB_FEATURE_NAMES):
            x_std = np.clip((feat_mat - mean) / std, -4.5, 4.5)
            raw_delta = float(self.alpha_scale) * (x_std @ w)
        else:
            raw_delta = np.zeros(len(top_idx), dtype=np.float32)

        best_s1 = max(float(comb[i]) for i in top_idx)
        for row_i, idx in enumerate(top_idx):
            if elec_ok is not None and not elec_ok[idx]:
                continue
            rf = feat_list_out[idx]
            gap = best_s1 - float(comb[idx])
            # Principle of Least Electronic Motion applies ONLY to same-formula skeleton-teleport isomers
            iso_pen = -float(self.hard_cc_penalty) * float(rf.get("isomer_least_motion_violation", 0.0))
            delta = float(np.clip(float(raw_delta[row_i]) + iso_pen, -float(self.max_delta), float(self.max_delta)))
            if gap <= float(self.margin_gate) or iso_pen < 0.0:
                comb[idx] = float(comb[idx]) + delta

        return comb, feat_list_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "enabled": bool(self.enabled),
            "feature_names": list(self.feature_names),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "weights": [float(v) for v in self.weights],
            "alpha_scale": float(self.alpha_scale),
            "max_delta": float(self.max_delta),
            "margin_gate": float(self.margin_gate),
            "hard_cc_penalty": float(self.hard_cc_penalty),
            "calib_temp": float(self.calib_temp),
            "calib_bias": float(self.calib_bias),
            "cgr_bond_logodds": dict(self.cgr_bond_logodds),
            "metadata": dict(self.metadata),
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CGRBiBEESMArbiter":
        return cls(
            schema=str(data.get("schema", "orgchem_mech.cgr_bibe_esm_arbiter.v1")),
            enabled=bool(data.get("enabled", True)),
            feature_names=tuple(data.get("feature_names") or ARB_FEATURE_NAMES),
            feature_mean=[float(v) for v in (data.get("feature_mean") or [0.0] * len(ARB_FEATURE_NAMES))],
            feature_std=[float(v) for v in (data.get("feature_std") or [1.0] * len(ARB_FEATURE_NAMES))],
            weights=[float(v) for v in (data.get("weights") or [0.0] * len(ARB_FEATURE_NAMES))],
            alpha_scale=float(data.get("alpha_scale", 0.55)),
            max_delta=float(data.get("max_delta", 1.60)),
            margin_gate=float(data.get("margin_gate", 1.80)),
            hard_cc_penalty=float(data.get("hard_cc_penalty", 1.35)),
            calib_temp=float(data.get("calib_temp", 1.0)),
            calib_bias=float(data.get("calib_bias", 0.0)),
            cgr_bond_logodds={str(k): float(v) for k, v in (data.get("cgr_bond_logodds") or {}).items()},
            metadata=dict(data.get("metadata") or {}),
        )


def reload_cgr_bibe_esm_arbiter() -> CGRBiBEESMArbiter | None:
    global _ARBITER_CACHE, _ARBITER_LOADED
    _ARBITER_CACHE = None
    _ARBITER_LOADED = False
    return get_cgr_bibe_esm_arbiter()


def get_cgr_bibe_esm_arbiter() -> CGRBiBEESMArbiter | None:
    global _ARBITER_CACHE, _ARBITER_LOADED
    override = os.environ.get("ORGCHEM_CGR_BIBE_ARBITER", "").strip()
    if override.lower() in ("off", "none", "disable", "0"):
        return None
    if _ARBITER_LOADED and not override:
        return _ARBITER_CACHE
    path = Path(override).expanduser() if override else _DEFAULT_ARBITER_PATH
    if not path.is_absolute():
        path = Path.cwd() / path
    if not override:
        _ARBITER_LOADED = True
    if not path.exists():
        if not override:
            _ARBITER_CACHE = None
        return None
    try:
        arb = CGRBiBEESMArbiter.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if not arb.enabled and not override:
            _ARBITER_CACHE = None
            return None
        if not override:
            _ARBITER_CACHE = arb
        return arb
    except Exception:
        if not override:
            _ARBITER_CACHE = None
        return None
