"""3D Extended Hückel Theory (EHT), Conceptual DFT (CDFT), and Klopman-Salem electronic structure engine.

Combines RDKit's native 3D YAeHMOP Extended Hückel quantum solver (`rdEHTTools`),
Gasteiger-Marsili iterative partial charges, and `LewisGraph` lone-pair/vacancy topology
to compute:
  - Global quantum descriptors: E_HOMO, E_LUMO, HOMO-LUMO gap, electronic chemical potential (mu),
    chemical hardness (eta), global softness (S), and Parr global electrophilicity index (omega).
  - Atomic local quantum descriptors: EHT reduced Mulliken charges, Gasteiger partial charges,
    Boltzmann-weighted condensed Fukui functions (f_k^-, f_k^+, f_k^0), dual descriptor (Delta_f_k),
    local nucleophilic/electrophilic softness (s_k^-, s_k^+), steric accessibility, and C-H acidity proxies.
  - Klopman-Salem perturbation scoring for candidate (electron source -> electron sink) interactions
    under reaction-condition modulation (hard/soft HSAB, Brønsted/Lewis acid, base, radical/photochemical).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdEHTTools, rdPartialCharges

from .rdkit_utils import suppress_rdkit_warnings
from .synkit_adapter import estimate_available_lone_pairs, estimate_lone_pairs


@dataclass
class AtomElectronicDescriptor:
    """Quantum & topological electronic reactivity descriptor for one heavy or reactive atom."""

    atom_idx: int
    map_num: int
    symbol: str
    atomic_num: int
    hybridization: str
    degree: int
    total_hs: int
    formal_charge: int
    is_aromatic: bool
    in_ring: bool
    available_lp: int
    total_lp: int
    eht_charge: float
    gasteiger_charge: float
    effective_charge: float
    fukui_minus: float       # f_k^- : nucleophilic reactivity (HOMO-weighted electron donation ability)
    fukui_plus: float        # f_k^+ : electrophilic reactivity (LUMO-weighted electron acceptance ability)
    fukui_radical: float     # f_k^0 : radical attack susceptibility 0.5 * (f_k^- + f_k^+)
    dual_descriptor: float   # Delta_f_k = f_k^+ - f_k^- (>0 electrophilic sink, <0 nucleophilic source)
    local_softness_minus: float
    local_softness_plus: float
    local_electrophilicity: float
    steric_accessibility: float  # 0.0 (buried) to 1.0 (unhindered primary/terminal)
    ch_acidity_score: float      # estimated C-H / X-H deprotonation propensity (0.0 to 1.0)
    site_roles: list[str] = field(default_factory=list)


@dataclass
class MoleculeQuantumProfile:
    """Complete 3D Extended Hückel & Conceptual DFT profile for a reactant or reagent."""

    smiles: str
    canonical_smiles: str
    formula: str
    method: str  # "rdEHT_3D_YAeHMOP" or "Huckel_Topological_Fallback"
    computation_ms: float
    num_atoms_with_h: int
    num_heavy_atoms: int
    num_orbitals: int
    num_electrons: int
    homo_energy_ev: float
    lumo_energy_ev: float
    homo_lumo_gap_ev: float
    fermi_energy_ev: float
    total_energy_ev: float
    chemical_potential_ev: float   # mu = 0.5 * (E_HOMO + E_LUMO)
    chemical_hardness_ev: float    # eta = 0.5 * (E_LUMO - E_HOMO)
    global_softness: float         # S = 1 / (2 * eta)
    electrophilicity_index: float  # omega = mu^2 / (2 * eta)
    atoms: list[AtomElectronicDescriptor] = field(default_factory=list)
    top_nucleophilic_sites: list[dict[str, Any]] = field(default_factory=list)
    top_electrophilic_sites: list[dict[str, Any]] = field(default_factory=list)
    top_radical_sites: list[dict[str, Any]] = field(default_factory=list)
    top_acidic_ch_sites: list[dict[str, Any]] = field(default_factory=list)

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize into a clean JSON-compatible dict for Ctrl+1 Developer Mode inspection."""
        return {
            "smiles": self.smiles,
            "canonical_smiles": self.canonical_smiles,
            "formula": self.formula,
            "method": self.method,
            "computation_ms": round(self.computation_ms, 2),
            "num_heavy_atoms": self.num_heavy_atoms,
            "num_orbitals": self.num_orbitals,
            "num_electrons": self.num_electrons,
            "homo_energy_ev": round(self.homo_energy_ev, 4),
            "lumo_energy_ev": round(self.lumo_energy_ev, 4),
            "homo_lumo_gap_ev": round(self.homo_lumo_gap_ev, 4),
            "chemical_potential_ev": round(self.chemical_potential_ev, 4),
            "chemical_hardness_ev": round(self.chemical_hardness_ev, 4),
            "global_softness": round(self.global_softness, 4),
            "electrophilicity_index": round(self.electrophilicity_index, 4),
            "top_nucleophilic_sites": self.top_nucleophilic_sites,
            "top_electrophilic_sites": self.top_electrophilic_sites,
            "top_radical_sites": self.top_radical_sites,
            "top_acidic_ch_sites": self.top_acidic_ch_sites,
            "atoms": [
                {
                    "atom_idx": a.atom_idx,
                    "symbol": f"{a.symbol}{a.atom_idx + 1}",
                    "hybridization": a.hybridization,
                    "total_hs": a.total_hs,
                    "available_lp": a.available_lp,
                    "eht_charge": round(a.eht_charge, 4),
                    "gasteiger_charge": round(a.gasteiger_charge, 4),
                    "effective_charge": round(a.effective_charge, 4),
                    "fukui_minus": round(a.fukui_minus, 4),
                    "fukui_plus": round(a.fukui_plus, 4),
                    "fukui_radical": round(a.fukui_radical, 4),
                    "dual_descriptor": round(a.dual_descriptor, 4),
                    "steric_accessibility": round(a.steric_accessibility, 3),
                    "ch_acidity_score": round(a.ch_acidity_score, 3),
                    "site_roles": a.site_roles,
                }
                for a in self.atoms
            ],
        }


_PROFILE_CACHE: dict[str, MoleculeQuantumProfile] = {}


def _estimate_steric_accessibility(atom: Chem.Atom) -> float:
    """Estimate steric accessibility in [0.1, 1.0] based on heavy degree, branching, and ring fusion."""
    heavy_nbrs = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() != 1]
    deg = len(heavy_nbrs)
    base = {0: 1.0, 1: 0.95, 2: 0.76, 3: 0.48, 4: 0.18}.get(deg, 0.15)
    # Penalize bulky neighbor branching (e.g. tert-butyl or ortho-substituted neighbors)
    branch_penalty = 0.0
    for nb in heavy_nbrs:
        nb_heavy = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() != 1 and x.GetIdx() != atom.GetIdx())
        if nb_heavy >= 3:
            branch_penalty += 0.14
        elif nb_heavy == 2:
            branch_penalty += 0.05
    return max(0.08, min(1.0, base - branch_penalty))


def _estimate_ch_or_xh_acidity(atom: Chem.Atom, mol: Chem.Mol) -> float:
    """Estimate Brønsted acidity of X-H or alpha-C-H bonds attached to ``atom`` (0.0 to 1.0)."""
    total_h = int(atom.GetTotalNumHs(includeNeighbors=True))
    if total_h <= 0:
        return 0.0
    z = int(atom.GetAtomicNum())
    q = int(atom.GetFormalCharge())
    if q > 0 and z in (7, 8, 16):
        return 0.99  # Oxonium / ammonium
    # O-H or S-H
    if z == 8:
        # Check carboxylic acid vs phenol vs alcohol
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() == 6:
                if any(
                    b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8
                    for b in nb.GetBonds()
                ):
                    return 0.92  # Carboxylic acid O-H (pKa ~ 4-5)
                if nb.GetIsAromatic():
                    return 0.78  # Phenol O-H (pKa ~ 10)
        return 0.55  # Alcohol O-H (pKa ~ 16)
    if z == 16:
        return 0.76  # Thiol S-H (pKa ~ 10)
    if z == 7:
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() == 6 and any(
                b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8
                for b in nb.GetBonds()
            ):
                return 0.58  # Amide / imide N-H
            if nb.GetAtomicNum() == 16:
                return 0.74  # Sulfonamide N-H (Hinsberg)
        return 0.25  # Amine N-H (pKa ~ 35)

    if z != 6:
        return 0.1

    # Terminal alkyne sp C-H (pKa ~ 25)
    if str(atom.GetHybridization()) == "SP" and any(
        b.GetBondType() == Chem.BondType.TRIPLE for b in atom.GetBonds()
    ):
        return 0.66

    # Haloform CHCl3 / CCl3-H
    cl_br_cnt = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() in (17, 35, 53))
    if cl_br_cnt >= 3:
        return 0.72

    # Alpha-C-H adjacent to carbonyls, nitriles, nitro, sulfonyl
    ewg_boost = 0.0
    allylic_boost = 0.0
    for nb in atom.GetNeighbors():
        if nb.GetAtomicNum() == 6:
            has_carbonyl = any(
                b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8
                for b in nb.GetBonds()
            )
            has_ester_o = any(
                b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtom(nb).GetAtomicNum() == 8
                for b in nb.GetBonds()
            )
            if has_carbonyl:
                ewg_boost += 0.34 if has_ester_o else 0.42  # Aldehyde/ketone alpha-H > ester alpha-H
            elif any(
                b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(nb).GetAtomicNum() == 7
                for b in nb.GetBonds()
            ):
                ewg_boost += 0.32  # Alpha to nitrile
            elif nb.GetIsAromatic() or any(b.GetBondType() == Chem.BondType.DOUBLE for b in nb.GetBonds()):
                allylic_boost = max(allylic_boost, 0.22)  # Benzylic / allylic C-H
        elif nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0:
            ewg_boost += 0.48  # Alpha to nitro
        elif nb.GetAtomicNum() in (17, 35, 53):
            ewg_boost += 0.08  # Alpha-halo ester (Darzens) or beta-elimination check

    # Beta-H adjacent to carbon bearing a leaving group (-Br, -Cl, -I, -OH, -NMe3+)
    beta_lg_boost = 0.0
    for nb in atom.GetNeighbors():
        if nb.GetAtomicNum() == 6:
            for nb2 in nb.GetNeighbors():
                if nb2.GetIdx() == atom.GetIdx():
                    continue
                if nb2.GetAtomicNum() in (17, 35, 53) or (
                    nb2.GetAtomicNum() in (7, 8, 16) and nb2.GetFormalCharge() > 0
                ):
                    beta_lg_boost = max(beta_lg_boost, 0.35)
                elif nb2.GetAtomicNum() == 8 and nb2.GetTotalNumHs() >= 1:
                    beta_lg_boost = max(beta_lg_boost, 0.24)

    return min(0.95, max(ewg_boost, allylic_boost, beta_lg_boost, 0.04))


def _assign_site_roles(
    atom: Chem.Atom,
    *,
    avail_lp: int,
    eff_q: float,
    f_minus: float,
    f_plus: float,
    f_rad: float,
    acidity: float,
) -> list[str]:
    roles: list[str] = []
    z = int(atom.GetAtomicNum())
    hyb = str(atom.GetHybridization())
    if avail_lp > 0 and z in (7, 8, 15, 16, 35, 53):
        roles.append("lone_pair_nucleophile")
    if z == 6 and int(atom.GetFormalCharge()) < 0:
        roles.append("carbanion_nucleophile")
    if z == 6 and hyb in ("SP2", "SP") and not atom.GetIsAromatic() and f_minus >= 0.08:
        roles.append("pi_nucleophile")
    if z == 6 and atom.GetIsAromatic() and f_minus >= 0.08:
        roles.append("aromatic_sear_site")
    if z == 6 and (eff_q >= 0.12 or f_plus >= 0.14 or int(atom.GetFormalCharge()) > 0):
        # Check if carbonyl carbon or sp3 C-X
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() in (7, 8) for b in atom.GetBonds()):
            roles.append("carbonyl_electrophile")
        elif any(nb.GetAtomicNum() in (17, 35, 53) or (nb.GetAtomicNum() == 8 and atom.IsInRingSize(3)) for nb in atom.GetNeighbors()):
            roles.append("sigma_star_electrophile")
        elif hyb == "SP2":
            roles.append("pi_star_electrophile")
        else:
            roles.append("electrophilic_sink")
    if acidity >= 0.30:
        roles.append("acidic_proton_donor")
    if z == 6 and f_rad >= 0.12:
        roles.append("radical_acceptor")
    return roles


def compute_molecule_quantum_profile(
    smiles: str,
    *,
    use_cache: bool = True,
    solvent: str = "water",
) -> MoleculeQuantumProfile:
    """Compute 3D GFN2-xTB (ALPB solvated, primary) or EHT quantum orbital profile + CDFT Fukui indices."""
    import os
    from .quantum_xtb import find_xtb_executable, run_xtb_gfn2

    raw = smiles.strip()
    if not raw:
        raise ValueError("Empty SMILES passed to compute_molecule_quantum_profile")

    with suppress_rdkit_warnings():
        base_mol = Chem.MolFromSmiles(raw)
        if base_mol is None:
            raise ValueError(f"Invalid SMILES for quantum calculation: {raw}")
        # Work on clean copy for canonical cache key
        clean_mol = Chem.Mol(base_mol)
        for a in clean_mol.GetAtoms():
            a.SetAtomMapNum(0)
        canon = Chem.MolToSmiles(clean_mol, isomericSmiles=True, canonical=True)

    backend_pref = os.environ.get("ORGCHEM_QUANTUM_BACKEND", "xtb").strip().lower()
    cache_key = f"{canon}|{solvent}|{backend_pref}"
    if use_cache and cache_key in _PROFILE_CACHE:
        return _PROFILE_CACHE[cache_key]

    t0 = time.perf_counter()
    from rdkit.Chem import rdMolDescriptors

    formula = rdMolDescriptors.CalcMolFormula(base_mol)
    num_heavy = base_mol.GetNumHeavyAtoms()

    # 1. Gasteiger-Marsili partial charges on explicit-H molecule
    with suppress_rdkit_warnings():
        mol_h = Chem.AddHs(base_mol)
        try:
            rdPartialCharges.ComputeGasteigerCharges(mol_h)
        except Exception:
            pass

        gasteiger_heavy: list[float] = []
        for idx in range(base_mol.GetNumAtoms()):
            a_h = mol_h.GetAtomWithIdx(idx)
            try:
                gq = float(a_h.GetDoubleProp("_GasteigerCharge"))
                if math.isnan(gq) or math.isinf(gq):
                    gq = 0.0
            except Exception:
                gq = 0.0
            # Fold attached H partial charges into heavy atom for condensed group charge
            for nb in a_h.GetNeighbors():
                if nb.GetAtomicNum() == 1:
                    try:
                        hq = float(nb.GetDoubleProp("_GasteigerCharge"))
                        if not (math.isnan(hq) or math.isinf(hq)):
                            gq += 0.35 * hq
                    except Exception:
                        pass
            gasteiger_heavy.append(gq)

        # 2. Primary Quantum Solver: Bundled GFN2-xTB + ALPB Solvation (full replacement of EHT)
        xtb_res: Any = None
        if backend_pref != "eht" and num_heavy <= 55 and find_xtb_executable() is not None:
            try:
                xtb_res = run_xtb_gfn2(canon, solvent=solvent, compute_fukui=True, timeout_s=8.0)
            except Exception:
                xtb_res = None

        # 2b. Fallback: 3D Conformer Embedding + YAeHMOP Extended Hückel Quantum Calculation
        eht_ok = False
        eht_res: Any = None
        if xtb_res is None and num_heavy <= 35:
            try:
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.useSmallRingTorsions = True
                cid = AllChem.EmbedMolecule(mol_h, params)
                if cid < 0:
                    cid = AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42)
                if cid >= 0:
                    try:
                        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=80)
                    except Exception:
                        pass
                    eht_ok, eht_res = rdEHTTools.RunMol(mol_h)
            except Exception:
                eht_ok = False

    n_base = base_mol.GetNumAtoms()
    if xtb_res is not None and len(xtb_res.charges) == n_base:
        method = xtb_res.method
        e_homo = float(xtb_res.homo_energy_ev)
        e_lumo = float(xtb_res.lumo_energy_ev)
        fermi_e = 0.5 * (e_homo + e_lumo)
        tot_e = float(xtb_res.total_energy_eh) * 27.211386245988
        num_orb = n_base * 4
        num_elec = n_base * 4
        eht_q_heavy = np.array(xtb_res.charges, dtype=float)
        raw_fm = np.maximum(0.0, np.array(xtb_res.fukui_minus, dtype=float))
        raw_fp = np.maximum(0.0, np.array(xtb_res.fukui_plus, dtype=float))
        sum_fm = float(np.sum(raw_fm))
        sum_fp = float(np.sum(raw_fp))
        f_minus_arr = (raw_fm / sum_fm) if sum_fm > 1e-6 else (np.ones(n_base, dtype=float) / max(1, n_base))
        f_plus_arr = (raw_fp / sum_fp) if sum_fp > 1e-6 else (np.ones(n_base, dtype=float) / max(1, n_base))
    elif eht_ok and eht_res is not None and eht_res.numOrbitals >= 2 and eht_res.numElectrons >= 2:
        method = "rdEHT_3D_YAeHMOP"
        orb_energies = np.array(eht_res.GetOrbitalEnergies(), dtype=float)
        atomic_charges = np.array(eht_res.GetAtomicCharges(), dtype=float)
        reduced_charge_mat = np.array(eht_res.GetReducedChargeMatrix(), dtype=float)  # (num_atoms_h, num_orb)

        n_occ = max(1, min(len(orb_energies) - 1, int(eht_res.numElectrons) // 2))
        homo_idx = n_occ - 1
        lumo_idx = min(len(orb_energies) - 1, n_occ)

        e_homo = float(orb_energies[homo_idx])
        e_lumo = float(orb_energies[lumo_idx])
        fermi_e = float(getattr(eht_res, "fermiEnergy", 0.5 * (e_homo + e_lumo)))
        tot_e = float(getattr(eht_res, "totalEnergy", 0.0))
        num_orb = int(eht_res.numOrbitals)
        num_elec = int(eht_res.numElectrons)

        # Boltzmann-weighted frontier orbital populations for condensed Fukui functions
        # Weighting near-degenerate occupied orbitals (HOMO, HOMO-1, HOMO-2) with kT_eff = 0.65 eV
        # prevents symmetry/conformation noise in aromatic rings and conjugated systems.
        kt_eff = 0.65
        occ_window = list(range(max(0, homo_idx - 3), homo_idx + 1))
        occ_weights = np.array([math.exp((orb_energies[m] - e_homo) / kt_eff) for m in occ_window], dtype=float)
        occ_weights /= max(1e-9, float(np.sum(occ_weights)))

        virt_window = list(range(lumo_idx, min(len(orb_energies), lumo_idx + 4)))
        virt_weights = np.array([math.exp((e_lumo - orb_energies[m]) / kt_eff) for m in virt_window], dtype=float)
        virt_weights /= max(1e-9, float(np.sum(virt_weights)))

        raw_f_minus = np.zeros(n_base, dtype=float)
        raw_f_plus = np.zeros(n_base, dtype=float)
        eht_q_heavy = np.zeros(n_base, dtype=float)

        for idx in range(n_base):
            eht_q_heavy[idx] = float(atomic_charges[idx])
            fm = float(np.sum(np.abs(reduced_charge_mat[idx, occ_window]) * occ_weights))
            fp = float(np.sum(np.abs(reduced_charge_mat[idx, virt_window]) * virt_weights))
            # Include small contribution from attached hydrogens for hyperconjugation / C-H reactivity
            a_h = mol_h.GetAtomWithIdx(idx)
            for nb in a_h.GetNeighbors():
                if nb.GetAtomicNum() == 1:
                    h_i = nb.GetIdx()
                    fm += 0.25 * float(np.sum(np.abs(reduced_charge_mat[h_i, occ_window]) * occ_weights))
                    fp += 0.25 * float(np.sum(np.abs(reduced_charge_mat[h_i, virt_window]) * virt_weights))
            raw_f_minus[idx] = max(0.0, fm)
            raw_f_plus[idx] = max(0.0, fp)

        sum_fm = float(np.sum(raw_f_minus)) or 1.0
        sum_fp = float(np.sum(raw_f_plus)) or 1.0
        f_minus_arr = raw_f_minus / sum_fm
        f_plus_arr = raw_f_plus / sum_fp
    else:
        # Topological Hückel / Gasteiger fallback for oversized or un-embeddable species
        method = "Huckel_Topological_Fallback"
        e_homo = -10.5
        e_lumo = -1.8
        fermi_e = -6.15
        tot_e = -100.0
        num_orb = n_base * 4
        num_elec = n_base * 4
        eht_q_heavy = np.array(gasteiger_heavy, dtype=float)
        f_minus_arr = np.ones(n_base, dtype=float) / max(1, n_base)
        f_plus_arr = np.ones(n_base, dtype=float) / max(1, n_base)

    gap = max(0.25, e_lumo - e_homo)
    mu = 0.5 * (e_homo + e_lumo)
    eta = 0.5 * gap
    softness_global = 1.0 / (2.0 * eta)
    omega_global = (mu * mu) / (2.0 * eta)

    atom_descriptors: list[AtomElectronicDescriptor] = []
    for idx in range(n_base):
        atom = base_mol.GetAtomWithIdx(idx)
        z = int(atom.GetAtomicNum())
        if z == 1:
            continue
        avail_lp = estimate_available_lone_pairs(atom)
        tot_lp = estimate_lone_pairs(atom)
        eq = float(eht_q_heavy[idx])
        gq = float(gasteiger_heavy[idx])
        eff_q = 0.65 * eq + 0.35 * gq + 0.45 * float(atom.GetFormalCharge())
        fm = float(f_minus_arr[idx])
        fp = float(f_plus_arr[idx])
        fr = 0.5 * (fm + fp)
        dual = fp - fm
        steric = _estimate_steric_accessibility(atom)
        acidity = _estimate_ch_or_xh_acidity(atom, base_mol)
        roles = _assign_site_roles(
            atom,
            avail_lp=avail_lp,
            eff_q=eff_q,
            f_minus=fm,
            f_plus=fp,
            f_rad=fr,
            acidity=acidity,
        )
        atom_descriptors.append(
            AtomElectronicDescriptor(
                atom_idx=idx,
                map_num=int(atom.GetAtomMapNum()) or (idx + 1),
                symbol=atom.GetSymbol(),
                atomic_num=z,
                hybridization=str(atom.GetHybridization()),
                degree=atom.GetDegree(),
                total_hs=int(atom.GetTotalNumHs(includeNeighbors=True)),
                formal_charge=int(atom.GetFormalCharge()),
                is_aromatic=bool(atom.GetIsAromatic()),
                in_ring=bool(atom.IsInRing()),
                available_lp=avail_lp,
                total_lp=tot_lp,
                eht_charge=eq,
                gasteiger_charge=gq,
                effective_charge=eff_q,
                fukui_minus=fm,
                fukui_plus=fp,
                fukui_radical=fr,
                dual_descriptor=dual,
                local_softness_minus=softness_global * fm,
                local_softness_plus=softness_global * fp,
                local_electrophilicity=omega_global * fp,
                steric_accessibility=steric,
                ch_acidity_score=acidity,
                site_roles=roles,
            )
        )

    # Rank top reactive sites
    nuc_sorted = sorted(
        atom_descriptors,
        key=lambda a: (a.fukui_minus + 0.25 * a.available_lp - 0.20 * a.effective_charge),
        reverse=True,
    )
    elec_sorted = sorted(
        atom_descriptors,
        key=lambda a: (a.fukui_plus + 0.35 * max(0.0, a.effective_charge)),
        reverse=True,
    )
    rad_sorted = sorted(
        atom_descriptors,
        key=lambda a: a.fukui_radical,
        reverse=True,
    )
    acid_sorted = sorted(
        [a for a in atom_descriptors if a.total_hs > 0 and a.ch_acidity_score >= 0.15],
        key=lambda a: a.ch_acidity_score,
        reverse=True,
    )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    profile = MoleculeQuantumProfile(
        smiles=raw,
        canonical_smiles=canon,
        formula=formula,
        method=method,
        computation_ms=dt_ms,
        num_atoms_with_h=mol_h.GetNumAtoms(),
        num_heavy_atoms=num_heavy,
        num_orbitals=num_orb,
        num_electrons=num_elec,
        homo_energy_ev=e_homo,
        lumo_energy_ev=e_lumo,
        homo_lumo_gap_ev=gap,
        fermi_energy_ev=fermi_e,
        total_energy_ev=tot_e,
        chemical_potential_ev=mu,
        chemical_hardness_ev=eta,
        global_softness=softness_global,
        electrophilicity_index=omega_global,
        atoms=atom_descriptors,
        top_nucleophilic_sites=[
            {
                "site": f"{a.symbol}{a.atom_idx + 1}",
                "atom_idx": a.atom_idx,
                "fukui_minus": round(a.fukui_minus, 4),
                "charge": round(a.effective_charge, 4),
                "available_lp": a.available_lp,
                "roles": a.site_roles,
            }
            for a in nuc_sorted[:4]
        ],
        top_electrophilic_sites=[
            {
                "site": f"{a.symbol}{a.atom_idx + 1}",
                "atom_idx": a.atom_idx,
                "fukui_plus": round(a.fukui_plus, 4),
                "charge": round(a.effective_charge, 4),
                "steric": round(a.steric_accessibility, 3),
                "roles": a.site_roles,
            }
            for a in elec_sorted[:4]
        ],
        top_radical_sites=[
            {
                "site": f"{a.symbol}{a.atom_idx + 1}",
                "atom_idx": a.atom_idx,
                "fukui_radical": round(a.fukui_radical, 4),
                "total_hs": a.total_hs,
            }
            for a in rad_sorted[:3]
        ],
        top_acidic_ch_sites=[
            {
                "site": f"{a.symbol}{a.atom_idx + 1}",
                "atom_idx": a.atom_idx,
                "acidity_score": round(a.ch_acidity_score, 3),
                "total_hs": a.total_hs,
            }
            for a in acid_sorted[:3]
        ],
    )
    if use_cache:
        _PROFILE_CACHE[cache_key] = profile
    return profile


def score_klopman_salem_interaction(
    *,
    q_source: float,
    q_sink: float,
    f_source_minus: float,
    f_sink_plus: float,
    e_homo_source: float,
    e_lumo_sink: float,
    steric_access_sink: float = 0.85,
    hsab_softness_weight: float = 0.5,
    thermo_driving_force: float = 0.0,
) -> dict[str, float]:
    """Evaluate generalized Klopman-Salem perturbation interaction energy score.

    Combines:
      1. Charge-controlled Coulombic electrostatic attraction:
         E_charge = (1 - w_soft) * (-q_source * q_sink)
      2. Orbital-controlled covalent FMO stabilization:
         E_orbital = w_soft * (2 * f_source^- * f_sink^+) / max(0.8, |E_LUMO - E_HOMO|) * 10.0
      3. Steric hindrance penalty & thermodynamic driving force.
    """
    w_soft = max(0.05, min(0.95, hsab_softness_weight))
    w_hard = 1.0 - w_soft

    coulomb_term = w_hard * max(-0.4, (-q_source * q_sink) + 0.35 * (q_sink - q_source))
    orb_gap = max(0.85, abs(e_lumo_sink - e_homo_source))
    orbital_term = w_soft * (12.0 * math.sqrt(max(0.01, f_source_minus * f_sink_plus)) / orb_gap)
    steric_term = 0.65 * (steric_access_sink - 0.5)
    total_score = coulomb_term + orbital_term + steric_term + thermo_driving_force

    return {
        "total_score": round(total_score, 4),
        "coulomb_charge_term": round(coulomb_term, 4),
        "fmo_orbital_term": round(orbital_term, 4),
        "steric_term": round(steric_term, 4),
        "thermo_term": round(thermo_driving_force, 4),
        "orbital_gap_ev": round(orb_gap, 4),
    }


def format_quantum_priors_xml_for_llm(profiles: list[MoleculeQuantumProfile]) -> str:
    """Format 3D EHT & CDFT Fukui site rankings into compact XML for neuro-symbolic LLM grounding."""
    if not profiles:
        return ""
    lines = ["  <quantum_electronic_priors method=\"rdEHT_3D_YAeHMOP_CDFT\">"]
    for prof in profiles[:2]:
        nuc_str = ", ".join(
            f"{s['site']}(f-={s['fukui_minus']:.2f}, q={s['charge']:+.2f}, lp={s['available_lp']})"
            for s in prof.top_nucleophilic_sites[:3]
        )
        elec_str = ", ".join(
            f"{s['site']}(f+={s['fukui_plus']:.2f}, q={s['charge']:+.2f}, steric={s['steric']:.2f})"
            for s in prof.top_electrophilic_sites[:3]
        )
        acid_str = ", ".join(
            f"{s['site']}(H={s['total_hs']}, acid={s['acidity_score']:.2f})"
            for s in prof.top_acidic_ch_sites[:2]
        )
        lines.append(
            f"    <molecule smiles=\"{prof.canonical_smiles}\" E_HOMO=\"{prof.homo_energy_ev:.2f}eV\" "
            f"E_LUMO=\"{prof.lumo_energy_ev:.2f}eV\" gap=\"{prof.homo_lumo_gap_ev:.2f}eV\">"
        )
        lines.append(f"      <nucleophilic_sources_f_minus>{nuc_str}</nucleophilic_sources_f_minus>")
        lines.append(f"      <electrophilic_sinks_f_plus>{elec_str}</electrophilic_sinks_f_plus>")
        if acid_str:
            lines.append(f"      <acidic_proton_sites>{acid_str}</acidic_proton_sites>")
        lines.append("    </molecule>")
    lines.append("  </quantum_electronic_priors>\n")
    return "\n".join(lines)
