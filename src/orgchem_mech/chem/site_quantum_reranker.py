"""L1: Site-Level Quantum & Steric Regio-/Chemoselectivity Reranker.

For any reaction operator (medchem_operators, general_operators, or 6-Gate) that
matches multiple competing reactive sites on a substrate (e.g., two phenols, a
primary vs. secondary amine, multiple aromatic C-H positions, or two carbonyls),
this module extracts the exact reacting atoms from RDKit's `RunReactants`
provenance (`react_atom_idx`) and scores each regioisomer/site using:
  1. Local condensed Fukui indices (f_k^-, f_k^+, dual descriptor) & effective
     atomic charges from `MoleculeQuantumProfile` (3D EHT / future GFN2-xTB).
  2. 3D spherical buried volume (%V_bur) & local steric cone accessibility.
  3. Quantitative local Bronsted acidity (pKa) & conjugate-acid basicity (conj_pKa)
     + leaving-group nucleofugality from `polar_elementary_engine`.

100% pure-local, deterministic, millisecond-level CPU execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from rdkit import Chem

from .polar_elementary_engine import (
    _estimate_acid_pka,
    _estimate_base_pka_and_nucleophilicity,
    _leaving_group_score,
)
from .quantum_eht import AtomElectronicDescriptor, MoleculeQuantumProfile


@dataclass(frozen=True)
class SiteQuantumAssessment:
    """Per-site quantum, steric, and acid-base selectivity score for one match."""

    site_delta: float
    fukui_minus: float
    fukui_plus: float
    effective_charge: float
    buried_volume_pct: float
    steric_access: float
    local_pka: float | None
    local_conj_pka: float | None
    reacting_atom_summary: str


def _canon(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        pass
    return smi


def compute_site_buried_volume(mol: Chem.Mol, atom_idx: int, radius: float = 3.5) -> float:
    """Compute local steric burial (%V_bur proxy in [0.0, 1.0]) around `atom_idx`.

    Uses actual 3D coordinates when a conformer is attached to `mol` (fast radial
    occupancy of heavy atoms within `radius` Angstroms), and combines/falls back
    to an exact topological alpha/beta/ortho steric-cone model when 3D coords
    are not attached.
    """
    atom = mol.GetAtomWithIdx(atom_idx)
    # 1. Topological steric-cone estimate (always available, ~0.02 ms)
    heavy_nbs = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() != 1]
    alpha_deg = len(heavy_nbs)
    beta_crowd = 0.0
    ortho_crowd = 0.0
    for nb in heavy_nbs:
        nb_heavy = sum(1 for nb2 in nb.GetNeighbors() if nb2.GetAtomicNum() != 1 and nb2.GetIdx() != atom_idx)
        beta_crowd += nb_heavy
        # Ortho substitution on aromatic ring strongly hinders ortho attack / ortho OH
        if nb.GetIsAromatic():
            for nb2 in nb.GetNeighbors():
                if nb2.GetIdx() != atom_idx and nb2.GetIsAromatic():
                    sub_deg = sum(1 for nb3 in nb2.GetNeighbors() if nb3.GetAtomicNum() != 1 and not nb3.IsInRing())
                    if sub_deg > 0:
                        ortho_crowd += 0.35 * sub_deg

    # Normalize topological burial to [0.08, 0.95]
    topo_vbur = min(0.95, 0.12 * alpha_deg + 0.065 * beta_crowd + 0.18 * ortho_crowd)

    # 2. If 3D conformer exists, compute true radial spherical occupancy within `radius` A
    if mol.GetNumConformers() > 0:
        conf = mol.GetConformer()
        if conf.Is3D():
            pos = conf.GetAtomPosition(atom_idx)
            occ = 0.0
            r2_max = radius * radius
            for other in mol.GetAtoms():
                oi = other.GetIdx()
                if oi == atom_idx or other.GetAtomicNum() == 1:
                    continue
                op = conf.GetAtomPosition(oi)
                dx = op.x - pos.x
                dy = op.y - pos.y
                dz = op.z - pos.z
                d2 = dx * dx + dy * dy + dz * dz
                if 0.01 < d2 < r2_max:
                    d = math.sqrt(d2)
                    # Smooth van der Waals sphere contribution weighted by (1 - d/R)^1.5
                    vdw_w = 1.0 + 0.15 * max(0, other.GetAtomicNum() - 6)
                    occ += vdw_w * ((1.0 - d / radius) ** 1.5)
            vbur_3d = min(0.96, 1.0 - math.exp(-0.32 * occ))
            return 0.60 * vbur_3d + 0.40 * topo_vbur

    return topo_vbur


def extract_reacting_atoms(
    r_tup: tuple[Chem.Mol, ...],
    pmol: Chem.Mol,
) -> list[tuple[int, int]]:
    """Extract `(reactant_mol_idx, reactant_atom_idx)` pairs that changed during `RunReactants`.

    RDKit stamps `react_atom_idx` (and `old_mapno` for mapped atoms) onto every
    atom in `pmol`. An atom is considered a reacting site if its heavy-atom
    degree, total H count, formal charge, or aromaticity changed relative to its
    origin atom in `r_tup`.
    """
    # Map reactant atom indices unambiguously when possible
    # Note: RDKit RunReactants sets 'react_atom_idx' relative to the specific reactant
    # molecule it came from, and 'old_mapno' if mapped. To know which reactant in r_tup
    # it came from when len(r_tup) > 1, we check bond/symbol/degree consistency.
    changed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for patom in pmol.GetAtoms():
        if not patom.HasProp("react_atom_idx"):
            continue
        try:
            r_aidx = int(patom.GetProp("react_atom_idx"))
        except Exception:
            continue

        pz = patom.GetAtomicNum()
        p_deg = sum(1 for nb in patom.GetNeighbors() if nb.GetAtomicNum() != 1)
        p_hs = int(patom.GetTotalNumHs(includeNeighbors=True))
        p_q = patom.GetFormalCharge()
        p_arom = patom.GetIsAromatic()

        # Find matching reactant mol in r_tup
        matched_mol_idx: int | None = None
        if len(r_tup) == 1:
            if 0 <= r_aidx < r_tup[0].GetNumAtoms() and r_tup[0].GetAtomWithIdx(r_aidx).GetAtomicNum() == pz:
                matched_mol_idx = 0
        else:
            # Prefer reactant whose atom at r_aidx has identical atomic number
            candidates_m = [
                mi for mi, rm in enumerate(r_tup)
                if 0 <= r_aidx < rm.GetNumAtoms() and rm.GetAtomWithIdx(r_aidx).GetAtomicNum() == pz
            ]
            if len(candidates_m) == 1:
                matched_mol_idx = candidates_m[0]
            elif len(candidates_m) > 1:
                # Disambiguate using old_mapno or local neighbor atomic numbers
                p_nb_zs = sorted(nb.GetAtomicNum() for nb in patom.GetNeighbors() if nb.GetAtomicNum() != 1)
                best_mi = candidates_m[0]
                best_overlap = -1
                for mi in candidates_m:
                    ra = r_tup[mi].GetAtomWithIdx(r_aidx)
                    r_nb_zs = sorted(nb.GetAtomicNum() for nb in ra.GetNeighbors() if nb.GetAtomicNum() != 1)
                    overlap = sum(min(p_nb_zs.count(z), r_nb_zs.count(z)) for z in set(p_nb_zs))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_mi = mi
                matched_mol_idx = best_mi

        if matched_mol_idx is None:
            continue

        ra = r_tup[matched_mol_idx].GetAtomWithIdx(r_aidx)
        r_deg = sum(1 for nb in ra.GetNeighbors() if nb.GetAtomicNum() != 1)
        r_hs = int(ra.GetTotalNumHs(includeNeighbors=True))
        r_q = ra.GetFormalCharge()
        r_arom = ra.GetIsAromatic()

        if (p_deg != r_deg) or (p_hs != r_hs) or (p_q != r_q) or (p_arom != r_arom):
            key = (matched_mol_idx, r_aidx)
            if key not in seen:
                seen.add(key)
                changed.append(key)

    return changed


def score_operator_site_selectivity(
    op: Any,
    r_tup: tuple[Chem.Mol, ...],
    pmol: Chem.Mol,
    q_profile_by_smi: dict[str, MoleculeQuantumProfile],
    cond_prof: Any,
) -> SiteQuantumAssessment:
    """Compute bounded site-level quantum + steric + pKa selectivity adjustment.

    Returns a `SiteQuantumAssessment` whose `site_delta` is in [-0.65, +0.65],
    designed to cleanly rank competing regioisomers and chemoselective sites
    (e.g., two phenols, primary vs. secondary amine, ortho vs. para SEAr,
    unhindered vs. hindered alcohol/ketone) without overriding strong
    reaction-family condition matching.
    """
    changed = extract_reacting_atoms(r_tup, pmol)
    if not changed:
        return SiteQuantumAssessment(
            site_delta=0.0,
            fukui_minus=0.35,
            fukui_plus=0.35,
            effective_charge=0.0,
            buried_volume_pct=0.30,
            steric_access=0.70,
            local_pka=None,
            local_conj_pka=None,
            reacting_atom_summary="",
        )

    # Resolve quantum profile for each reactant molecule in r_tup
    r_profs: list[MoleculeQuantumProfile | None] = []
    for rm in r_tup:
        cs = _canon(Chem.MolToSmiles(rm, isomericSmiles=False, canonical=True))
        r_profs.append(q_profile_by_smi.get(cs))

    family = (getattr(op, "family", "") or "").lower()
    op_id = (getattr(op, "op_id", "") or "").lower()
    is_basic = bool(getattr(cond_prof, "has_base", False)) or any(
        k in (getattr(cond_prof, "raw_conditions", "") or "").lower()
        for k in ("[h-]", "nah", "k2co3", "cs2co3", "[oh-]", "naoh", "koh", "et3n", "ccn(cc)cc")
    )
    is_sear = ("亲电取代" in family) or any(k in op_id for k in ("fc_", "vilsmeier", "mannich", "nitration", "bromination", "sear"))
    is_sn_or_acylation = (
        ("亲核取代" in family)
        or ("缩合" in family)
        or any(k in op_id for k in ("williamson", "dcc", "amide", "ester", "sn2", "snar", "mitsunobu", "sulfonyl", "isocyanate", "acyl"))
    )

    best_f_minus = 0.0
    best_f_plus = 0.0
    best_q = 0.0
    vbur_list: list[float] = []
    pka_list: list[float] = []
    conj_pka_list: list[float] = []
    summary_parts: list[str] = []

    site_score = 0.0

    for mi, aidx in changed:
        rm = r_tup[mi]
        atom = rm.GetAtomWithIdx(aidx)
        z = atom.GetAtomicNum()
        vbur = compute_site_buried_volume(rm, aidx)
        vbur_list.append(vbur)
        steric_acc = max(0.05, 1.0 - vbur)

        desc: AtomElectronicDescriptor | None = None
        prof = r_profs[mi]
        if prof is not None and 0 <= aidx < len(prof.atoms):
            # Look up by atom_idx safely
            for a_d in prof.atoms:
                if a_d.atom_idx == aidx:
                    desc = a_d
                    break

        fm = desc.fukui_minus if desc is not None else 0.20
        fp = desc.fukui_plus if desc is not None else 0.20
        qe = desc.effective_charge if desc is not None else 0.0
        best_f_minus = max(best_f_minus, fm)
        best_f_plus = max(best_f_plus, fp)
        if abs(qe) > abs(best_q):
            best_q = qe

        pka = _estimate_acid_pka(rm, atom)
        bpka_nuc = _estimate_base_pka_and_nucleophilicity(rm, atom)
        cpka = bpka_nuc[0] if bpka_nuc is not None else None
        if pka is not None:
            pka_list.append(pka)
        if cpka is not None:
            conj_pka_list.append(cpka)

        summary_parts.append(f"{atom.GetSymbol()}{aidx}(f-={fm:.2f},f+={fp:.2f},Vbur={vbur:.2f})")

        # 1. Aromatic SEAr site selectivity: higher f_k^- + less sterically buried (para > ortho)
        if is_sear and z == 6 and atom.GetIsAromatic():
            site_score += 0.45 * fm + 0.35 * steric_acc

        # 2. Nucleophilic heteroatom (O/N/S) in SN2 / Williamson / Acylation / Amide Coupling
        elif is_sn_or_acylation and z in (7, 8, 16):
            # Under basic conditions (Williamson / deprotonation-gated SN2):
            # More acidic X-H (lower pKa, e.g. ortho-halo phenol < phenol < alcohol) deprotonates preferentially!
            if is_basic and pka is not None and pka <= 20.0:
                acidity_term = max(-0.25, min(0.35, (14.0 - pka) * 0.032))
                site_score += acidity_term
                # Mild ortho-halogen inductive acidity boost for phenols (pKa ~8.4 vs ~10.0)
                if z == 8 and any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):
                    c_ar = next((nb for nb in atom.GetNeighbors() if nb.GetIsAromatic()), None)
                    if c_ar is not None:
                        has_ortho_ewg = any(
                            any(nb3.GetAtomicNum() in (9, 17, 35, 53, 7) for nb3 in nb2.GetNeighbors() if not nb3.IsInRing())
                            for nb2 in c_ar.GetNeighbors()
                            if nb2.GetIsAromatic()
                        )
                        if has_ortho_ewg:
                            site_score += 0.16
            # Steric accessibility: less hindered NH2/OH reacts faster than hindered sec-NH / sec-OH
            site_score += 0.45 * (steric_acc - 0.55)
            # Electronic nucleophilicity: higher f_k^- + aliphatic amine over aniline
            site_score += 0.18 * fm
            if z == 7:
                is_aniline = any(nb.GetIsAromatic() for nb in atom.GetNeighbors())
                if is_aniline:
                    site_score -= 0.18
                elif int(atom.GetTotalNumHs(includeNeighbors=True)) >= 2:
                    site_score += 0.16  # Primary unhindered NH2 kinetic advantage

        # 3. Electrophilic carbon (C=O, C-X, Michael beta-C)
        elif z == 6:
            # Less sterically buried electrophilic carbon + higher f_k^+ + better leaving group
            site_score += 0.25 * (steric_acc - 0.55) + 0.22 * fp
            best_lg = max((_leaving_group_score(nb) for nb in atom.GetNeighbors()), default=0.0)
            if best_lg >= 6.0:
                site_score += 0.025 * (best_lg - 6.0)

    # Bound total site_delta cleanly to [-0.65, +0.65]
    site_delta = max(-0.65, min(0.65, site_score))
    avg_vbur = sum(vbur_list) / len(vbur_list) if vbur_list else 0.30

    return SiteQuantumAssessment(
        site_delta=round(site_delta, 4),
        fukui_minus=round(best_f_minus, 4),
        fukui_plus=round(best_f_plus, 4),
        effective_charge=round(best_q, 4),
        buried_volume_pct=round(avg_vbur, 4),
        steric_access=round(max(0.05, 1.0 - avg_vbur), 4),
        local_pka=round(min(pka_list), 2) if pka_list else None,
        local_conj_pka=round(max(conj_pka_list), 2) if conj_pka_list else None,
        reacting_atom_summary="; ".join(summary_parts[:4]),
    )
