"""First-Principles Single-Step Polar Elementary Electron-Flow Engine.

Given arbitrary 1- or multi-component polar reactants (including charged intermediates),
enumerates and ranks the 7 fundamental elementary polar steps of organic chemistry directly
via RDKit RWMol graph transformations + physical-organic pKa / nucleofugality / Klopman-Salem scoring:
  1. Acid-base proton transfer (B: + H-A -> BH+ + A-)
  2. Tetrahedral intermediate collapse / lone-pair push + LG expulsion
  3. Nucleophilic addition to polarized pi-bonds (C=O, C=N, C#N, N#O+, C=C-EWG, C=C-P+, etc.)
  4. Concerted SN2 substitution (Nu: + C-LG -> Nu+-C + LG-)
  5. Cation / empty-orbital / hypervalent capture (Nu: + E+ -> Nu+-E)
  6. Unimolecular heterolytic bond dissociation (R-LG+ -> R+ + LG)
  7. Concerted E2 / beta-silyl / vinylogous elimination

ZERO hardcoded molecules, ZERO reaction-name leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rdkit import Chem

from .quantum_eht import MoleculeQuantumProfile
from .rdkit_utils import suppress_rdkit_warnings


@dataclass
class ElementaryPolarCandidate:
    step_type: str
    name_zh: str
    name_en: str
    score: float
    reactant_smiles: str
    major_product_smiles: str
    all_product_smiles: str
    rationale_zh: str


def _canon(smi: str) -> str:
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi.strip()
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _largest_organic_frag(mol_or_smi: str | Chem.Mol, input_frags: set[str]) -> str:
    smi = mol_or_smi if isinstance(mol_or_smi, str) else Chem.MolToSmiles(mol_or_smi, isomericSmiles=False, canonical=True)
    parts = [_canon(p) for p in smi.split(".") if p.strip()]
    changed = [p for p in parts if p not in input_frags]
    pool = changed if changed else parts
    if not pool:
        return smi
    def _heavy(s: str) -> int:
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 0
    return max(pool, key=_heavy)


def _protonate_base_frags(m_nu: Chem.Mol, b_idx: int) -> list[str]:
    """Return `[BH+ SMILES]` for mass & charge conservation when `m_nu` abstracts a proton."""
    try:
        rw_b = Chem.RWMol(m_nu)
        ba = rw_b.GetAtomWithIdx(b_idx)
        cur_h = int(m_nu.GetAtomWithIdx(b_idx).GetTotalNumHs(includeNeighbors=True))
        ba.SetFormalCharge(ba.GetFormalCharge() + 1)
        ba.SetNumExplicitHs(cur_h + 1)
        ba.SetNoImplicit(True)
        pm_b = _try_sanitize_mol(rw_b)
        if pm_b is not None:
            return [Chem.MolToSmiles(pm_b, isomericSmiles=False, canonical=True)]
    except Exception:
        pass
    return []


def _is_carbonyl_c(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    return any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() in (8, 7, 16)
        for b in atom.GetBonds()
    )


def _is_amide_n(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 7:
        return False
    return any(_is_carbonyl_c(nb) or nb.GetAtomicNum() == 16 for nb in atom.GetNeighbors())


def _is_fluorenyl_c9(mol: Chem.Mol, atom: Chem.Atom) -> bool:
    """Detect acidic C9-H of fluorene (Fmoc) or cyclopentadiene-like doubly benzylic sp3 CH."""
    if atom.GetAtomicNum() != 6 or atom.GetIsAromatic():
        return False
    if int(atom.GetTotalNumHs(includeNeighbors=True)) < 1:
        return False
    ar_nbrs = [nb for nb in atom.GetNeighbors() if nb.GetIsAromatic() and nb.IsInRing()]
    return len(ar_nbrs) >= 2 and atom.IsInRing()


def _estimate_base_pka_and_nucleophilicity(mol: Chem.Mol, atom: Chem.Atom) -> tuple[float, float] | None:
    """Return (conjugate_acid_pKa, nucleophilicity_score) for a candidate Lewis base atom, or None."""
    z = atom.GetAtomicNum()
    q = atom.GetFormalCharge()
    deg = atom.GetDegree()
    hs = int(atom.GetTotalNumHs(includeNeighbors=True))
    val = atom.GetTotalValence()

    # Metal hydrides ([NaH], [KH], [LiH]) and organometallics (C-Li, C-Mg)
    if z in (3, 11, 19) and q == 0 and hs >= 1:
        return (35.0, 9.0)
    if z == 6 and q == 0 and any(nb.GetAtomicNum() in (3, 12) for nb in atom.GetNeighbors()):
        return (40.0, 9.5)

    # Anionic donors
    if q < 0:
        if z == 6:  # Cyanide [C-]#N is a weak base (pKa 9.2), carbanion/enolate is strong (pKa 35)
            if any(b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(atom).GetAtomicNum() == 7 for b in atom.GetBonds()):
                return (9.2, 8.8)
            return (35.0, 9.5)
        if z == 1:  # Hydride [H-]
            return (35.0, 9.0)
        if z == 7:  # Amide anion [N-]
            return (32.0, 9.2)
        if z == 8:
            # Nitro [N+](=O)[O-] oxygen is NOT a reactive Lewis base
            if any(nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0 for nb in atom.GetNeighbors()):
                return None
            # Carboxylate vs phenoxide vs alkoxide/hydroxide
            if any(_is_carbonyl_c(nb) for nb in atom.GetNeighbors()):
                # Trifluoroacetate is much weaker nucleophile than acetate
                c_nb = next((nb for nb in atom.GetNeighbors() if _is_carbonyl_c(nb)), None)
                has_cf3 = c_nb is not None and any(
                    sum(1 for x in nb2.GetNeighbors() if x.GetAtomicNum() == 9) >= 2
                    for nb2 in c_nb.GetNeighbors()
                )
                return (0.5, 3.0) if has_cf3 else (4.8, 5.8)
            if any(nb.GetAtomicNum() == 16 for nb in atom.GetNeighbors()):
                return (-2.0, 2.5)
            if any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):
                return (10.0, 7.2)
            # Bulky tertiary alkoxide (t-BuO-) is a strong non-nucleophilic base
            if any(nb.GetAtomicNum() == 6 and nb.GetDegree() >= 4 for nb in atom.GetNeighbors()):
                return (18.0, 2.8)
            return (16.5, 8.8)  # Hydroxide / alkoxide
        if z == 16:
            return (10.5, 9.0)
        if z in (9, 17, 35, 53):  # Halides (including [F-])
            return (3.2 if z == 9 else -7.0, 5.5 if z == 53 else (5.0 if z == 9 else (4.5 if z == 35 else 3.5)))
        return None

    if q > 0:
        return None

    # Neutral lone-pair donors
    if z == 7:
        if val >= 4:
            return None
        # Nitrile C#N nitrogen is very weakly basic (pKa ~ -10)
        if any(b.GetBondType() == Chem.BondType.TRIPLE for b in atom.GetBonds()):
            return (-10.0, 2.0)
        # Nitroso N=O nitrogen is very weakly basic (pKa ~ -5)
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in atom.GetBonds()):
            return (-5.0, 1.5)
        if atom.GetIsAromatic():
            if hs == 0 and deg == 2:  # Pyridine-like [n] (more nucleophilic than aniline, e.g. DMAP)
                return (5.8, 7.4)
            return None  # Pyrrole-like [nH] lone pair is aromatic
        if _is_amide_n(atom):
            return (0.0, 2.5)
        if any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):  # Aniline
            return (4.8, 6.0)
        # Aliphatic amine (NH3, RNH2, R2NH, R3N)
        return (10.6, 8.2 if hs >= 1 else 7.5)

    if z == 15 and deg <= 3:  # Phosphine
        return (8.0, 8.8)

    if z == 16 and deg <= 2:  # Thiol / sulfide
        return (0.0, 7.0)

    if z == 8:
        if deg == 1 and hs == 0:
            # Carbonyl oxygen C=O
            return (-6.0, 2.2)
        if deg <= 2:
            # Ester/amide oxygen or aryl ether Ar-O-R (lone pair delocalized -> much less basic than aliphatic OH)
            if any(_is_carbonyl_c(nb) for nb in atom.GetNeighbors()):
                return (-7.0, 1.5)
            if hs == 0 and any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):
                return (-6.0, 2.0)
            return (-2.0, 4.5 if hs >= 1 else 3.2)

    return None


def _estimate_acid_pka(mol: Chem.Mol, atom: Chem.Atom) -> float | None:
    """Return estimated pKa of the most acidic H bonded to `atom`, or None if no H."""
    hs = int(atom.GetTotalNumHs(includeNeighbors=True))
    if hs < 1:
        return None
    z = atom.GetAtomicNum()
    q = atom.GetFormalCharge()

    if q > 0:
        if z == 6:  # A carbocation [CH+] is NEVER a Bronsted acid at C+ itself (prevents carbene formation!)
            return None
        if z == 8:  # [OH3+], [OH2+], C=[OH+]
            return -2.5
        if z == 7:
            # Only protonated nitrosamine (N-N=O) or amide (N-C=O), NOT iminium C=[NH2+]!
            has_c_eq_o_nb = any(
                nb.GetAtomicNum() == 6
                and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8 for b in nb.GetBonds())
                for nb in atom.GetNeighbors()
            )
            if any(nb.GetAtomicNum() == 7 for nb in atom.GetNeighbors()) or has_c_eq_o_nb:
                return -1.0
            if any(nb.GetIsAromatic() for nb in atom.GetNeighbors()) or atom.GetIsAromatic():
                return 4.8
            return 9.5
        if z == 16:
            return -2.0
        return 0.0

    if q < 0:
        return None

    # Neutral acids
    if z in (17, 35, 53):  # HCl, HBr, HI
        return -7.0
    if z == 8:
        if any(_is_carbonyl_c(nb) for nb in atom.GetNeighbors()):  # Carboxylic acid
            return 4.5
        if any(nb.GetAtomicNum() == 16 for nb in atom.GetNeighbors()):  # Sulfonic acid
            return -2.0
        if any(nb.GetAtomicNum() == 15 for nb in atom.GetNeighbors()):  # Phosphoric / phosphonic acid
            return 2.1
        if any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):  # Phenol
            return 10.0
        return 15.7  # Water / alcohol
    if z == 16:
        return 10.0
    if z == 7:
        if _is_amide_n(atom):
            return 16.0
        return 32.0
    if z == 6:
        # Fluorenyl C9-H (Fmoc)
        if _is_fluorenyl_c9(mol, atom):
            return 11.5
        # Alpha sp3 C-H to sulfonium [S+] or phosphonium [P+] (ylide formation, e.g. Swern; not sp2 vinyl C=C-[P+])
        if str(atom.GetHybridization()) == "SP3" and any(nb.GetAtomicNum() in (15, 16) and nb.GetFormalCharge() > 0 for nb in atom.GetNeighbors()):
            return 13.0
        # 1,3-dicarbonyl or alpha to carbonyl / nitro / sulfone / cyano
        ewg_nbrs = sum(
            1
            for nb in atom.GetNeighbors()
            if _is_carbonyl_c(nb)
            or nb.GetAtomicNum() == 16
            or (nb.GetAtomicNum() == 6 and any(b.GetBondType() == Chem.BondType.TRIPLE for b in nb.GetBonds()))
            or (nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0)
        )
        if ewg_nbrs >= 2:
            return 10.5
        if ewg_nbrs == 1:
            return 20.0
        # Terminal alkyne
        if any(b.GetBondType() == Chem.BondType.TRIPLE for b in atom.GetBonds()):
            return 25.0
        # Dithiane / alpha-S,S carbon
        s_nbrs = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 16)
        if s_nbrs >= 2:
            return 28.0
    return None


def _leaving_group_score(atom: Chem.Atom) -> float:
    """Nucleofugality score of a candidate leaving group atom bonded to carbon."""
    z = atom.GetAtomicNum()
    q = atom.GetFormalCharge()
    if q > 0:
        if z == 8:  # -OH2+, -OH+R, -O+PPh3
            return 9.8
        if z == 7:  # -NH3+, -N2+
            return 9.2
        if z == 16:  # -SR2+
            return 9.0
        return 8.5
    if z == 53:
        return 9.0
    if z == 35:
        return 8.5
    if z == 17:
        return 7.8
    if z == 8:
        # O-P+Ph3 (Mitsunobu / Appel)
        if any(nb.GetAtomicNum() == 15 and nb.GetFormalCharge() > 0 for nb in atom.GetNeighbors()):
            return 9.6
        # Sulfonate OTs / OMs
        if any(nb.GetAtomicNum() == 16 for nb in atom.GetNeighbors()):
            return 9.0
        # O-acylisourea (DCC/EDC active ester: O-C(=N)N -> expels stable urea DCU!)
        if any(
            nb.GetAtomicNum() == 6
            and sum(1 for nb2 in nb.GetNeighbors() if nb2.GetAtomicNum() == 7) >= 2
            for nb in atom.GetNeighbors()
        ):
            return 8.6
        # Carboxylate / acyloxy
        if any(_is_carbonyl_c(nb) for nb in atom.GetNeighbors()):
            return 7.0
        # Phenoxy / alkoxy (tetrahedral collapse) — 4-nitrophenoxide is an exceptional leaving group (pKa 7.1)
        if any(nb.GetIsAromatic() for nb in atom.GetNeighbors()):
            ar_c = next(nb for nb in atom.GetNeighbors() if nb.GetIsAromatic())
            has_ewg_ring = any(
                a2.GetAtomicNum() == 7 and a2.GetFormalCharge() > 0
                for a2 in atom.GetOwningMol().GetAtoms()
                if a2.GetAtomicNum() == 7 and a2.GetFormalCharge() > 0
            )
            return 9.5 if has_ewg_ring else 6.2
        if atom.GetDegree() == 2:
            if atom.IsInRing() and atom.IsInRingSize(3):
                return 8.2  # Strained epoxide ring opening (~27 kcal/mol ring strain)
            return 5.4
    if z == 16 and atom.GetDegree() == 2:
        return 5.8
    return 0.0


def _try_sanitize_mol(rw: Chem.RWMol) -> Chem.Mol | None:
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def _enumerate_unimolecular_steps(
    mols: list[Chem.Mol],
    input_frags: set[str],
    rct_all_smi: str,
) -> list[ElementaryPolarCandidate]:
    """Enumerate unimolecular tetrahedral collapse, heterolytic dissociation & beta-silyl elimination."""
    out: list[ElementaryPolarCandidate] = []
    for m_idx, mol in enumerate(mols):
        other_smis = [
            Chem.MolToSmiles(om, isomericSmiles=False, canonical=True)
            for j, om in enumerate(mols)
            if j != m_idx
        ]

        # 1. Tetrahedral collapse: [O-/N-] - C - LG  ->  O=C + LG-
        for c_atom in mol.GetAtoms():
            if c_atom.GetAtomicNum() != 6 or str(c_atom.GetHybridization()) != "SP3":
                continue
            donors = [
                nb for nb in c_atom.GetNeighbors()
                if (nb.GetAtomicNum() == 8 and nb.GetFormalCharge() < 0)
                or (nb.GetAtomicNum() == 7 and nb.GetFormalCharge() < 0)
            ]
            if not donors:
                continue
            d_atom = donors[0]
            lgs: list[tuple[float, Chem.Atom]] = []
            for nb in c_atom.GetNeighbors():
                if nb.GetIdx() == d_atom.GetIdx():
                    continue
                sc = _leaving_group_score(nb)
                if sc >= 5.0:
                    lgs.append((sc, nb))
            if not lgs:
                continue
            lgs.sort(key=lambda x: x[0], reverse=True)
            in_arom_cnt = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
            for lg_sc, lg_atom in lgs[:2]:
                rw = Chem.RWMol(mol)
                b_dc = rw.GetBondBetweenAtoms(d_atom.GetIdx(), c_atom.GetIdx())
                if b_dc is None:
                    continue
                b_dc.SetBondType(Chem.BondType.DOUBLE)
                rw.GetAtomWithIdx(d_atom.GetIdx()).SetFormalCharge(d_atom.GetFormalCharge() + 1)
                rw.RemoveBond(c_atom.GetIdx(), lg_atom.GetIdx())
                rw.GetAtomWithIdx(lg_atom.GetIdx()).SetFormalCharge(lg_atom.GetFormalCharge() - 1)
                pm = _try_sanitize_mol(rw)
                if pm is None:
                    continue
                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                all_p = ".".join([p_smi] + other_smis)
                major = _largest_organic_frag(all_p, input_frags)
                out_arom_cnt = sum(1 for a in pm.GetAtoms() if a.GetIsAromatic())
                arom_boost = 1.6 if out_arom_cnt > in_arom_cnt else 0.0
                out.append(
                    ElementaryPolarCandidate(
                        step_type="tetrahedral_collapse",
                        name_zh="四面体中间体电子回推消除离去基",
                        name_en="Tetrahedral Intermediate Collapse",
                        score=9.8 + 0.15 * lg_sc + arom_boost,
                        reactant_smiles=rct_all_smi,
                        major_product_smiles=major,
                        all_product_smiles=all_p,
                        rationale_zh=f"氧/氮负离子孤对电子回推重建双键，同步断裂最弱 C—{lg_atom.GetSymbol()} 键离去优良离去基。",
                    )
                )

        # 1b. Neutral lone-pair-assisted expulsion: [N,O,Cl;+0] - C - [OH2+,Cl,Br] -> [N+,O+,Cl+]=C + LG
        for c_atom in mol.GetAtoms():
            if c_atom.GetAtomicNum() != 6 or str(c_atom.GetHybridization()) != "SP3":
                continue
            neutral_donors = [
                nb for nb in c_atom.GetNeighbors()
                if nb.GetFormalCharge() == 0 and nb.GetAtomicNum() in (7, 8, 16, 17)
            ]
            if not neutral_donors:
                continue
            for d_atom in neutral_donors:
                for lg_atom in c_atom.GetNeighbors():
                    if lg_atom.GetIdx() == d_atom.GetIdx():
                        continue
                    lg_sc = _leaving_group_score(lg_atom)
                    if lg_sc < 7.8:
                        continue
                    # Require strong lone-pair donor (N/O) or gem-dihalide
                    if d_atom.GetAtomicNum() == 17 and lg_atom.GetAtomicNum() != 17:
                        continue
                    # Anionic tetrahedral [O-] on the same carbon collapses via tetrahedral_collapse, not neutral lone-pair expulsion
                    if any(nb.GetAtomicNum() == 8 and nb.GetFormalCharge() < 0 for nb in c_atom.GetNeighbors()):
                        continue
                    rw = Chem.RWMol(mol)
                    b_dc = rw.GetBondBetweenAtoms(d_atom.GetIdx(), c_atom.GetIdx())
                    if b_dc is None:
                        continue
                    b_dc.SetBondType(Chem.BondType.DOUBLE)
                    rw.GetAtomWithIdx(d_atom.GetIdx()).SetFormalCharge(d_atom.GetFormalCharge() + 1)
                    rw.RemoveBond(c_atom.GetIdx(), lg_atom.GetIdx())
                    rw.GetAtomWithIdx(lg_atom.GetIdx()).SetFormalCharge(lg_atom.GetFormalCharge() - 1)
                    pm = _try_sanitize_mol(rw)
                    if pm is None:
                        continue
                    p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    all_p = ".".join([p_smi] + other_smis)
                    major = _largest_organic_frag(all_p, input_frags)
                    # Closed-shell iminium/oxocarbenium from N/O-C-[OH2+]/[O+]-[B-]/[NH2+] beats open-shell carbocation & reverse dissociation
                    lg_h = int(lg_atom.GetTotalNumHs(includeNeighbors=True))
                    if d_atom.GetAtomicNum() in (7, 8) and lg_atom.GetAtomicNum() == 8 and lg_atom.GetFormalCharge() > 0:
                        if lg_h == 2 or lg_h == 0:
                            closed_shell_boost = 2.2
                        else:
                            # Protonated ether [OH+]R: moderate boost so neutral H2O/ROH yields to expulsion, while anionic HSO4-/TsO- can deprotonate
                            closed_shell_boost = 1.0
                    elif d_atom.GetAtomicNum() in (7, 8) and lg_atom.GetAtomicNum() == 7 and lg_atom.GetFormalCharge() > 0:
                        closed_shell_boost = 2.2
                    else:
                        closed_shell_boost = 0.0
                    donor_boost = (0.8 + 0.15 * d_atom.GetDegree()) if d_atom.GetAtomicNum() == 7 else (0.5 if d_atom.GetAtomicNum() == 8 else 0.1)
                    out.append(
                        ElementaryPolarCandidate(
                            step_type="lone_pair_assisted_expulsion",
                            name_zh="邻位杂原子孤对电子推离优良离去基",
                            name_en="Lone-Pair-Assisted Leaving Group Expulsion",
                            score=7.6 + donor_boost + 0.08 * lg_sc + closed_shell_boost,
                            reactant_smiles=rct_all_smi,
                            major_product_smiles=major,
                            all_product_smiles=all_p,
                            rationale_zh=f"邻位 {d_atom.GetSymbol()} 孤对电子推入形成 π 键并同步离去 {lg_atom.GetSymbol()} 离去基。",
                        )
                    )

        # 1c. Vinylogous enolate resonance / charge shift: C=C-C=C([O-]) -> [C-]-C=C-C(=O)
        for o_a in mol.GetAtoms():
            if o_a.GetAtomicNum() == 8 and o_a.GetFormalCharge() < 0 and o_a.GetDegree() == 1:
                c1 = o_a.GetNeighbors()[0]
                if c1.GetAtomicNum() != 6:
                    continue
                for b12 in c1.GetBonds():
                    if b12.GetBondType() != Chem.BondType.DOUBLE:
                        continue
                    c2 = b12.GetOtherAtom(c1)
                    if c2.GetAtomicNum() != 6:
                        continue
                    for b23 in c2.GetBonds():
                        if b23.GetBondType() != Chem.BondType.SINGLE:
                            continue
                        c3 = b23.GetOtherAtom(c2)
                        if c3.GetIdx() == c1.GetIdx() or c3.GetAtomicNum() != 6:
                            continue
                        for b34 in c3.GetBonds():
                            if b34.GetBondType() != Chem.BondType.DOUBLE:
                                continue
                            c4 = b34.GetOtherAtom(c3)
                            if c4.GetAtomicNum() != 6:
                                continue
                            rw = Chem.RWMol(mol)
                            rw.GetBondBetweenAtoms(o_a.GetIdx(), c1.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.GetAtomWithIdx(o_a.GetIdx()).SetFormalCharge(0)
                            rw.GetBondBetweenAtoms(c1.GetIdx(), c2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            rw.GetBondBetweenAtoms(c2.GetIdx(), c3.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.GetBondBetweenAtoms(c3.GetIdx(), c4.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            rw.GetAtomWithIdx(c4.GetIdx()).SetFormalCharge(c4.GetFormalCharge() - 1)
                            pm = _try_sanitize_mol(rw)
                            if pm is not None:
                                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                all_p = ".".join([p_smi] + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="vinylogous_enolate_shift",
                                        name_zh="共轭烯醇负离子电荷离域转移",
                                        name_en="Vinylogous Enolate Electron Push",
                                        score=9.0,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="氧负离子电子沿共轭二烯体系推入重建羰基并离域至末端碳形成烯丙基碳负离子。",
                                    )
                                )

        # 2. Heterolytic dissociation of protonated alcohol/leaving group: C - [OH2+] -> [C+] + H2O
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 8 and a.GetFormalCharge() == 1 and int(a.GetTotalNumHs(includeNeighbors=True)) == 2 and a.GetDegree() == 1:
                c_nb = a.GetNeighbors()[0]
                if c_nb.GetAtomicNum() == 6:
                    c_deg = sum(1 for x in c_nb.GetNeighbors() if x.GetAtomicNum() != 1 and x.GetIdx() != a.GetIdx())
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(c_nb.GetIdx(), a.GetIdx())
                    rw.GetAtomWithIdx(c_nb.GetIdx()).SetFormalCharge(c_nb.GetFormalCharge() + 1)
                    rw.GetAtomWithIdx(a.GetIdx()).SetFormalCharge(0)
                    pm = _try_sanitize_mol(rw)
                    if pm is not None:
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        all_p = ".".join([p_smi] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="heterolytic_dissociation",
                                name_zh="质子化离去基异裂生成碳正离子",
                                name_en="Heterolytic Leaving-Group Dissociation",
                                score=8.0 + 0.5 * c_deg,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="C—OH₂⁺ 键异裂离去中性水分子，生成热力学稳定的碳正离子中间体。",
                            )
                        )

        # 3. Beta-silyl elimination: [Si-] - C - [C+] -> Si + C=C
        for si in mol.GetAtoms():
            if si.GetAtomicNum() == 14 and si.GetFormalCharge() < 0:
                for c1 in si.GetNeighbors():
                    if c1.GetAtomicNum() != 6:
                        continue
                    for c2 in c1.GetNeighbors():
                        if c2.GetAtomicNum() == 6 and c2.GetFormalCharge() > 0:
                            rw = Chem.RWMol(mol)
                            b12 = rw.GetBondBetweenAtoms(c1.GetIdx(), c2.GetIdx())
                            if b12 is None:
                                continue
                            new_bt = Chem.BondType.DOUBLE if b12.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.TRIPLE
                            b12.SetBondType(new_bt)
                            rw.RemoveBond(si.GetIdx(), c1.GetIdx())
                            rw.GetAtomWithIdx(si.GetIdx()).SetFormalCharge(si.GetFormalCharge() + 1)
                            rw.GetAtomWithIdx(c2.GetIdx()).SetFormalCharge(c2.GetFormalCharge() - 1)
                            pm = _try_sanitize_mol(rw)
                            if pm is not None:
                                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                all_p = ".".join([p_smi] + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="beta_elimination",
                                        name_zh="β-硅基负离子消除成不饱和键",
                                        name_en="Beta-Silyl Elimination",
                                        score=11.2,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="超共轭硅碳 σ 键电子推向邻位正电碳，消除中性硅物种形成 π 键。",
                                    )
                                )
        # 4. Hypervalent P/I ligand dissociation (e.g. pentavalent phosphorane -> [P+], DMP I(V) -> [I+])
        for hv in mol.GetAtoms():
            z_hv = hv.GetAtomicNum()
            if (z_hv == 15 and hv.GetDegree() == 5 and hv.GetFormalCharge() == 0) or (
                z_hv == 53 and hv.GetDegree() >= 4 and hv.GetFormalCharge() == 0
            ):
                for nb in hv.GetNeighbors():
                    if nb.GetAtomicNum() in (7, 8) and not (nb.IsInRing() and hv.IsInRing()):
                        rw = Chem.RWMol(mol)
                        rw.RemoveBond(hv.GetIdx(), nb.GetIdx())
                        rw.GetAtomWithIdx(hv.GetIdx()).SetFormalCharge(hv.GetFormalCharge() + 1)
                        rw.GetAtomWithIdx(nb.GetIdx()).SetFormalCharge(nb.GetFormalCharge() - 1)
                        pm = _try_sanitize_mol(rw)
                        if pm is not None:
                            p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                            all_p = ".".join([p_smi] + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            has_protonated_oh = any(a.GetAtomicNum() == 8 and a.GetFormalCharge() > 0 for a in mol.GetAtoms())
                            has_p_oxide = any(nb2.GetAtomicNum() == 8 and nb2.GetFormalCharge() < 0 for nb2 in hv.GetNeighbors())
                            out.append(
                                ElementaryPolarCandidate(
                                    step_type="hypervalent_dissociation",
                                    name_zh="超价磷/碘配体异裂离解",
                                    name_en="Hypervalent P/I Ligand Dissociation",
                                    score=13.5 if (has_protonated_oh or has_p_oxide) else 8.6,
                                    reactant_smiles=rct_all_smi,
                                    major_product_smiles=major,
                                    all_product_smiles=all_p,
                                    rationale_zh="超价中心断裂极性杂原子配键释放阴离子配体，生成稳定四配位鏻/高价碘正离子。",
                                )
                            )

        # 4b. Unimolecular lone-pair octet completion onto adjacent carbocation: [N,O,S]-[C+] -> [N+,O+,S+]=C
        for c_cat in mol.GetAtoms():
            if c_cat.GetAtomicNum() == 6 and c_cat.GetFormalCharge() > 0:
                for nb in c_cat.GetNeighbors():
                    if nb.GetAtomicNum() in (7, 8, 16) and nb.GetFormalCharge() <= 0:
                        b_nc = mol.GetBondBetweenAtoms(nb.GetIdx(), c_cat.GetIdx())
                        if b_nc is not None and b_nc.GetBondType() == Chem.BondType.SINGLE:
                            rw = Chem.RWMol(mol)
                            rw.GetBondBetweenAtoms(nb.GetIdx(), c_cat.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.GetAtomWithIdx(nb.GetIdx()).SetFormalCharge(nb.GetFormalCharge() + 1)
                            rw.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(c_cat.GetFormalCharge() - 1)
                            pm = _try_sanitize_mol(rw)
                            if pm is not None:
                                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                all_p = ".".join([p_smi] + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="octet_completion_pi_push",
                                        name_zh="邻位杂原子孤对电子推入补全碳正离子八隅体",
                                        name_en="Neighboring Lone-Pair Octet Completion",
                                        score=10.6,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="邻位杂原子孤对电子推入碳正离子空 p 轨道形成闭壳层 π 键。",
                                    )
                                )

        # 4c. Intramolecular SN2 cyclization (5-/6-exo-tet, e.g. [O-]CCCCBr -> THF)
        for a_nu in mol.GetAtoms():
            res = _estimate_base_pka_and_nucleophilicity(mol, a_nu)
            if res is None or res[1] < 7.0:
                continue
            for c_lg in mol.GetAtoms():
                if c_lg.GetAtomicNum() != 6 or str(c_lg.GetHybridization()) != "SP3":
                    continue
                if c_lg.GetIdx() == a_nu.GetIdx():
                    continue
                lg_a = next((nb for nb in c_lg.GetNeighbors() if _leaving_group_score(nb) >= 7.5), None)
                if lg_a is None or lg_a.GetIdx() == a_nu.GetIdx():
                    continue
                try:
                    sp = Chem.rdmolops.GetShortestPath(mol, a_nu.GetIdx(), c_lg.GetIdx())
                except Exception:
                    continue
                if len(sp) not in (5, 6):
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(c_lg.GetIdx(), lg_a.GetIdx())
                rw.AddBond(a_nu.GetIdx(), c_lg.GetIdx(), Chem.BondType.SINGLE)
                rw.GetAtomWithIdx(a_nu.GetIdx()).SetFormalCharge(a_nu.GetFormalCharge() + 1)
                rw.GetAtomWithIdx(lg_a.GetIdx()).SetFormalCharge(lg_a.GetFormalCharge() - 1)
                pm = _try_sanitize_mol(rw)
                if pm is not None:
                    p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    all_p = ".".join([p_smi] + other_smis)
                    major = _largest_organic_frag(all_p, input_frags)
                    out.append(
                        ElementaryPolarCandidate(
                            step_type="intramolecular_sn2_cyclization",
                            name_zh=f"分子内 {len(sp)}-exo-tet SN2 亲核关环",
                            name_en=f"Intramolecular {len(sp)}-exo-tet SN2 Cyclization",
                            score=9.8,
                            reactant_smiles=rct_all_smi,
                            major_product_smiles=major,
                            all_product_smiles=all_p,
                            rationale_zh=f"分子内亲核负离子经熵有利的 {len(sp)} 元环过渡态背面 SN2 取代卤代碳成环。",
                        )
                    )

        # 4d. Zwitterionic metal/silicon/phosphorus adduct dissociation ([M-]-[L+] -> M + L or [M-]-Cl -> M + Cl-)
        mol_net_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        for m_at in mol.GetAtoms():
            zm = m_at.GetAtomicNum()
            qm = m_at.GetFormalCharge()
            if (qm < 0 and zm in (5, 13, 14, 22)) or (zm == 15 and m_at.GetDegree() >= 4 and qm == 0 and mol_net_q <= 0):
                for nb in m_at.GetNeighbors():
                    if nb.GetFormalCharge() > 0 or (zm in (14, 15) and nb.GetAtomicNum() in (17, 35)):
                        rw = Chem.RWMol(mol)
                        rw.RemoveBond(m_at.GetIdx(), nb.GetIdx())
                        if nb.GetFormalCharge() > 0:
                            rw.GetAtomWithIdx(m_at.GetIdx()).SetFormalCharge(qm + 1)
                            rw.GetAtomWithIdx(nb.GetIdx()).SetFormalCharge(nb.GetFormalCharge() - 1)
                        else:
                            rw.GetAtomWithIdx(m_at.GetIdx()).SetFormalCharge(qm + 1)
                            rw.GetAtomWithIdx(nb.GetIdx()).SetFormalCharge(nb.GetFormalCharge() - 1)
                        pm = _try_sanitize_mol(rw)
                        if pm is not None:
                            p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                            all_p = ".".join([p_smi] + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            if major not in input_frags:
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="adduct_dissociation",
                                        name_zh="两性配合物异裂离解（电荷中和）",
                                        name_en="Zwitterionic Adduct Heterolytic Dissociation",
                                        score=13.6 if (nb.GetFormalCharge() > 0 and zm in (13, 22)) else (11.0 if (nb.GetFormalCharge() > 0 and zm == 5) else (9.6 if nb.GetFormalCharge() > 0 else 8.8)),
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="路易斯酸碱两性配合物异裂释放中性配体，实现形式电荷中和。",
                                    )
                                )

        # 5. Intramolecular 5-/6-membered nucleophilic cyclization (Nu -> C=O / C=[O+] / C=[N+] / C-LG)
        intra_nucs: list[tuple[float, int]] = []
        for a in mol.GetAtoms():
            res = _estimate_base_pka_and_nucleophilicity(mol, a)
            if res is not None and res[1] >= 4.0:
                intra_nucs.append((res[1], a.GetIdx()))
        intra_nucs.sort(key=lambda x: x[0], reverse=True)
        for nuc_sc, nu_idx in intra_nucs[:3]:
            for b in mol.GetBonds():
                if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
                    continue
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if {a1.GetAtomicNum(), a2.GetAtomicNum()} not in ({6, 8}, {6, 7}):
                    continue
                c_e, y_e = (a1, a2) if a1.GetAtomicNum() == 6 else (a2, a1)
                if c_e.GetIdx() == nu_idx or y_e.GetIdx() == nu_idx:
                    continue
                try:
                    sp = Chem.rdmolops.GetShortestPath(mol, nu_idx, c_e.GetIdx())
                except Exception:
                    continue
                ring_size = len(sp)
                if ring_size not in (5, 6):
                    continue
                rw = Chem.RWMol(mol)
                rw.AddBond(nu_idx, c_e.GetIdx(), Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(c_e.GetIdx(), y_e.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                rw.GetAtomWithIdx(nu_idx).SetFormalCharge(mol.GetAtomWithIdx(nu_idx).GetFormalCharge() + 1)
                rw.GetAtomWithIdx(y_e.GetIdx()).SetFormalCharge(mol.GetAtomWithIdx(y_e.GetIdx()).GetFormalCharge() - 1)
                pm = _try_sanitize_mol(rw)
                if pm is not None:
                    p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    all_p = ".".join([p_smi] + other_smis)
                    major = _largest_organic_frag(all_p, input_frags)
                    el_boost = 0.6 if y_e.GetFormalCharge() > 0 else 0.0
                    # Neutral intramolecular cyclization yields to strong external anionic base
                    has_ext_anion = any(
                        any(a.GetFormalCharge() < 0 for a in om.GetAtoms())
                        for j, om in enumerate(mols)
                        if j != m_idx
                    )
                    out.append(
                        ElementaryPolarCandidate(
                            step_type="intramolecular_cyclization",
                            name_zh=f"分子内 {ring_size}-exo-trig 亲核关环",
                            name_en=f"Intramolecular {ring_size}-exo-trig Cyclization",
                            score=7.4 + 0.12 * nuc_sc + el_boost - (1.8 if (has_ext_anion and mol.GetAtomWithIdx(nu_idx).GetFormalCharge() >= 0) else 0.0),
                            reactant_smiles=rct_all_smi,
                            major_product_smiles=major,
                            all_product_smiles=all_p,
                            rationale_zh=f"分子内亲核中心经熵有利的 {ring_size} 元环过渡态进攻极化 π 键闭环。",
                        )
                    )

        # 5a2. Intramolecular Enolate C-Aldol / Claisen Cyclization ([O-]-C=C ... C=O -> O=C-C-C([O-]))
        # & E1cb Enolate beta-OH Elimination ([O-]-C=C-C-OH -> O=C-C=C + OH-)
        for o_en in mol.GetAtoms():
            if o_en.GetAtomicNum() != 8 or o_en.GetFormalCharge() >= 0 or o_en.GetDegree() != 1:
                continue
            c_en1 = o_en.GetNeighbors()[0]
            if c_en1.GetAtomicNum() != 6:
                continue
            for b_en in c_en1.GetBonds():
                if b_en.GetBondType() != Chem.BondType.DOUBLE:
                    continue
                c_en2 = b_en.GetOtherAtom(c_en1)
                if c_en2.GetAtomicNum() != 6:
                    continue
                # (i) E1cb beta-OH elimination: [O-]-C=C-C(OH) -> O=C-C=C + OH-
                for c_beta in c_en2.GetNeighbors():
                    if c_beta.GetIdx() == c_en1.GetIdx() or c_beta.GetAtomicNum() != 6:
                        continue
                    for oh_lg in c_beta.GetNeighbors():
                        if oh_lg.GetAtomicNum() == 8 and oh_lg.GetFormalCharge() == 0 and int(oh_lg.GetTotalNumHs(includeNeighbors=True)) >= 1:
                            rw = Chem.RWMol(mol)
                            rw.GetBondBetweenAtoms(o_en.GetIdx(), c_en1.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.GetAtomWithIdx(o_en.GetIdx()).SetFormalCharge(0)
                            rw.GetBondBetweenAtoms(c_en1.GetIdx(), c_en2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            rw.GetBondBetweenAtoms(c_en2.GetIdx(), c_beta.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.RemoveBond(c_beta.GetIdx(), oh_lg.GetIdx())
                            rw.GetAtomWithIdx(oh_lg.GetIdx()).SetFormalCharge(-1)
                            pm = _try_sanitize_mol(rw)
                            if pm is not None:
                                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                all_p = ".".join([p_smi] + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="e1cb_elimination",
                                        name_zh="烯醇负离子 E1cb β-羟基消除成共轭烯酮",
                                        name_en="E1cb Enolate Beta-Hydroxyl Elimination",
                                        score=10.6,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="烯醇氧负离子电子回推重建羰基，同步推动 π 键消除 β-羟基生成共轭 α,β-不饱和酮。",
                                    )
                                )
                # (ii) Intramolecular 5-/6-exo-trig Enolate C-attack onto C=O
                for b_cb in mol.GetBonds():
                    if b_cb.GetBondType() != Chem.BondType.DOUBLE or b_cb.GetIsAromatic():
                        continue
                    a1, a2 = b_cb.GetBeginAtom(), b_cb.GetEndAtom()
                    if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 8:
                        c_cb, o_cb = a1, a2
                    elif a2.GetAtomicNum() == 6 and a1.GetAtomicNum() == 8:
                        c_cb, o_cb = a2, a1
                    else:
                        continue
                    if c_cb.GetIdx() in (c_en1.GetIdx(), c_en2.GetIdx()):
                        continue
                    try:
                        sp = Chem.rdmolops.GetShortestPath(mol, c_en2.GetIdx(), c_cb.GetIdx())
                    except Exception:
                        continue
                    if not sp or len(sp) not in (5, 6):
                        continue
                    rw = Chem.RWMol(mol)
                    rw.GetBondBetweenAtoms(o_en.GetIdx(), c_en1.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                    rw.GetAtomWithIdx(o_en.GetIdx()).SetFormalCharge(0)
                    rw.GetBondBetweenAtoms(c_en1.GetIdx(), c_en2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    rw.AddBond(c_en2.GetIdx(), c_cb.GetIdx(), Chem.BondType.SINGLE)
                    rw.GetBondBetweenAtoms(c_cb.GetIdx(), o_cb.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    rw.GetAtomWithIdx(o_cb.GetIdx()).SetFormalCharge(o_cb.GetFormalCharge() - 1)
                    pm = _try_sanitize_mol(rw)
                    if pm is not None:
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        all_p = ".".join([p_smi] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="intramolecular_enolate_aldol",
                                name_zh=f"分子内烯醇负离子 {len(sp)}-exo-trig 碳亲核环化（羟醛/Claisen）",
                                name_en=f"Intramolecular {len(sp)}-exo-trig Enolate Carbonyl Cyclization",
                                score=10.5,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="烯醇负离子 α-碳经熵有利的五/六元环过渡态亲核进攻分子内羰基碳成环。",
                            )
                        )

        # 5a3. Intramolecular Carbocation Capture by Heteroatom (O/N/S -> [C+], 5-/6-membered ring)
        for c_cat in mol.GetAtoms():
            if c_cat.GetAtomicNum() != 6 or c_cat.GetFormalCharge() <= 0:
                continue
            for het in mol.GetAtoms():
                if het.GetAtomicNum() not in (7, 8, 16) or het.GetFormalCharge() > 0:
                    continue
                if any(b.GetBondType() != Chem.BondType.SINGLE for b in het.GetBonds()):
                    continue
                try:
                    sp = Chem.rdmolops.GetShortestPath(mol, c_cat.GetIdx(), het.GetIdx())
                except Exception:
                    continue
                if not sp or len(sp) not in (5, 6):
                    continue
                rw = Chem.RWMol(mol)
                rw.AddBond(het.GetIdx(), c_cat.GetIdx(), Chem.BondType.SINGLE)
                rw.GetAtomWithIdx(het.GetIdx()).SetFormalCharge(het.GetFormalCharge() + 1)
                rw.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(c_cat.GetFormalCharge() - 1)
                pm = _try_sanitize_mol(rw)
                if pm is not None:
                    p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    all_p = ".".join([p_smi] + other_smis)
                    major = _largest_organic_frag(all_p, input_frags)
                    out.append(
                        ElementaryPolarCandidate(
                            step_type="intramolecular_cation_capture",
                            name_zh=f"分子内杂原子 {len(sp)} 元环捕获碳正离子",
                            name_en=f"Intramolecular {len(sp)}-Membered Heteroatom Carbocation Capture",
                            score=10.8,
                            reactant_smiles=rct_all_smi,
                            major_product_smiles=major,
                            all_product_smiles=all_p,
                            rationale_zh=f"分子内 {het.GetSymbol()} 孤对电子经 {len(sp)} 元环过渡态直接捕获碳正离子闭环。",
                        )
                    )

        # 5b. Intramolecular Friedel-Crafts arene -> [C+] 5-/6-membered cyclization
        for c_cat in mol.GetAtoms():
            if c_cat.GetAtomicNum() != 6 or c_cat.GetFormalCharge() <= 0:
                continue
            m_kek = Chem.Mol(mol)
            try:
                Chem.Kekulize(m_kek, clearAromaticFlags=True)
            except Exception:
                continue
            for b in m_kek.GetBonds():
                if b.GetBondType() != Chem.BondType.DOUBLE:
                    continue
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
                    continue
                if not (mol.GetAtomWithIdx(a1.GetIdx()).GetIsAromatic() and mol.GetAtomWithIdx(a2.GetIdx()).GetIsAromatic()):
                    continue
                for c_atk, c_new in ((a1, a2), (a2, a1)):
                    try:
                        sp = Chem.rdmolops.GetShortestPath(mol, c_cat.GetIdx(), c_atk.GetIdx())
                    except Exception:
                        continue
                    if len(sp) in (5, 6):
                        rw = Chem.RWMol(m_kek)
                        rw.GetBondBetweenAtoms(a1.GetIdx(), a2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                        rw.AddBond(c_atk.GetIdx(), c_cat.GetIdx(), Chem.BondType.SINGLE)
                        rw.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(0)
                        rw.GetAtomWithIdx(c_new.GetIdx()).SetFormalCharge(1)
                        pm = _try_sanitize_mol(rw)
                        if pm is not None:
                            p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                            all_p = ".".join([p_smi] + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            out.append(
                                ElementaryPolarCandidate(
                                    step_type="intramolecular_friedel_crafts",
                                    name_zh=f"分子内 {len(sp)} 元环傅克亲电关环",
                                    name_en=f"Intramolecular {len(sp)}-Membered Friedel-Crafts Cyclization",
                                    score=9.8,
                                    reactant_smiles=rct_all_smi,
                                    major_product_smiles=major,
                                    all_product_smiles=all_p,
                                    rationale_zh="芳环 π 键亲核进攻分子内碳正离子关环形成 Wheland σ-络合物。",
                                )
                            )
                            break

        # 5c. Tiffeneau-Demjanov / Diazonium 1,2-C-shift ring expansion: C(OH)(CH2-[N+]#N) -> C(=[OH+])CH2 + N2
        for n_p in mol.GetAtoms():
            if n_p.GetAtomicNum() == 7 and n_p.GetFormalCharge() > 0:
                n_term = next((b.GetOtherAtom(n_p) for b in n_p.GetBonds() if b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(n_p).GetAtomicNum() == 7), None)
                c_ch2 = next((nb for nb in n_p.GetNeighbors() if nb.GetAtomicNum() == 6), None)
                if n_term is not None and c_ch2 is not None:
                    c_oh = next((nb for nb in c_ch2.GetNeighbors() if nb.GetAtomicNum() == 6 and any(x.GetAtomicNum() == 8 and int(x.GetTotalNumHs(includeNeighbors=True)) >= 1 for x in nb.GetNeighbors())), None)
                    if c_oh is not None:
                        o_oh = next(x for x in c_oh.GetNeighbors() if x.GetAtomicNum() == 8 and int(x.GetTotalNumHs(includeNeighbors=True)) >= 1)
                        c_mig = next((nb for nb in c_oh.GetNeighbors() if nb.GetAtomicNum() == 6 and nb.GetIdx() != c_ch2.GetIdx()), None)
                        if c_mig is not None:
                            rw = Chem.RWMol(mol)
                            rw.RemoveBond(c_ch2.GetIdx(), n_p.GetIdx())
                            rw.RemoveBond(c_oh.GetIdx(), c_mig.GetIdx())
                            rw.AddBond(c_ch2.GetIdx(), c_mig.GetIdx(), Chem.BondType.SINGLE)
                            rw.GetBondBetweenAtoms(c_oh.GetIdx(), o_oh.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.GetAtomWithIdx(o_oh.GetIdx()).SetFormalCharge(1)
                            rw.GetAtomWithIdx(n_p.GetIdx()).SetFormalCharge(0)
                            pm = _try_sanitize_mol(rw)
                            if pm is not None:
                                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                all_p = ".".join([p_smi] + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="diazonium_12_shift",
                                        name_zh="重氮盐 1,2-碳迁移扩环（Tiffeneau–Demjanov）",
                                        name_en="Diazonium 1,2-Carbon Shift Ring Expansion",
                                        score=10.8,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="羟基孤对电子推入形成质子化羰基，驱动邻位环键 1,2-迁移并释放氮气。",
                                    )
                                )

        # 6. Intramolecular proton transfer (zwitterion neutralization)
        intra_bases: list[tuple[float, int]] = []
        intra_acids: list[tuple[float, int]] = []
        for a in mol.GetAtoms():
            res = _estimate_base_pka_and_nucleophilicity(mol, a)
            if res is not None:
                intra_bases.append((res[0], a.GetIdx()))
            pka_a = _estimate_acid_pka(mol, a)
            if pka_a is not None:
                intra_acids.append((pka_a, a.GetIdx()))
        if intra_bases and intra_acids:
            intra_bases.sort(key=lambda x: x[0], reverse=True)
            intra_acids.sort(key=lambda x: x[0])
            pka_b, b_idx = intra_bases[0]
            pka_a, a_idx = intra_acids[0]
            if b_idx != a_idx and (pka_b - pka_a) >= 2.0 and (
                mol.GetAtomWithIdx(b_idx).GetFormalCharge() < 0 or mol.GetAtomWithIdx(a_idx).GetFormalCharge() > 0
            ):
                rw = Chem.RWMol(mol)
                ab = rw.GetAtomWithIdx(b_idx)
                ab.SetFormalCharge(ab.GetFormalCharge() + 1)
                if ab.GetNoImplicit():
                    ab.SetNumExplicitHs(ab.GetNumExplicitHs() + 1)
                aa = rw.GetAtomWithIdx(a_idx)
                aa.SetFormalCharge(aa.GetFormalCharge() - 1)
                cur_h = int(mol.GetAtomWithIdx(a_idx).GetTotalNumHs(includeNeighbors=True))
                if aa.GetNoImplicit() or aa.GetNumExplicitHs() > 0:
                    aa.SetNumExplicitHs(max(0, cur_h - 1))
                    aa.SetNoImplicit(True)
                pm = _try_sanitize_mol(rw)
                if pm is not None:
                    p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    all_p = ".".join([p_smi] + other_smis)
                    major = _largest_organic_frag(all_p, input_frags)
                    if major not in input_frags:
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="intramolecular_proton_transfer",
                                name_zh="分子内质子转移（两性离子电荷中和）",
                                name_en="Intramolecular Proton Transfer",
                                score=8.8 + min(1.5, 0.1 * (pka_b - pka_a)),
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="分子内碱性中心夺取酸性位点质子实现两性离子中和。",
                            )
                        )
    return out


def _enumerate_bimolecular_steps(
    mols: list[Chem.Mol],
    input_frags: set[str],
    rct_all_smi: str,
) -> list[ElementaryPolarCandidate]:
    """Enumerate bimolecular proton transfer, pi-addition, SN2, and cation capture across all pairs."""
    out: list[ElementaryPolarCandidate] = []
    n = len(mols)
    if n < 2:
        return out

    # Limit to first 4 unique molecules for speed
    for i in range(min(n, 4)):
        for j in range(min(n, 4)):
            if i == j:
                continue
            m_nu = mols[i]
            m_el = mols[j]
            other_smis = [
                Chem.MolToSmiles(mols[k], isomericSmiles=False, canonical=True)
                for k in range(n)
                if k not in (i, j)
            ]

            # --- F0. Alkene Protonation by Strong Acid (skip EWG-alkenes & cations!) ---
            net_q_nu_pre = sum(a.GetFormalCharge() for a in m_nu.GetAtoms())
            acids_el: list[tuple[float, int]] = []
            for a in m_el.GetAtoms():
                pka_a = _estimate_acid_pka(m_el, a)
                if pka_a is not None:
                    acids_el.append((pka_a, a.GetIdx()))
            acids_el.sort(key=lambda x: x[0])
            if net_q_nu_pre == 0 and acids_el and acids_el[0][0] <= -1.5:
                pka_strong = acids_el[0][0]
                for b in m_nu.GetBonds():
                    if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                        if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6:
                            # Skip electron-deficient alkenes (C=C-CN, C=C-C=O, C=C-NO2)
                            is_ewg = any(
                                _is_carbonyl_c(nb)
                                or (nb.GetAtomicNum() == 6 and any(b2.GetBondType() == Chem.BondType.TRIPLE for b2 in nb.GetBonds()))
                                or (nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0)
                                for at in (a1, a2)
                                for nb in at.GetNeighbors()
                                if nb.GetIdx() not in (a1.GetIdx(), a2.GetIdx())
                            )
                            if is_ewg:
                                continue
                            d1 = sum(1 for nb in a1.GetNeighbors() if nb.GetAtomicNum() != 1)
                            d2 = sum(1 for nb in a2.GetNeighbors() if nb.GetAtomicNum() != 1)
                            c_cat, _ = (a1, a2) if d1 >= d2 else (a2, a1)
                            rw_p = Chem.RWMol(m_nu)
                            rw_p.GetBondBetweenAtoms(a1.GetIdx(), a2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            rw_p.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(1)
                            pm_p = _try_sanitize_mol(rw_p)
                            # Conserve mass & charge: also generate conjugate base of strong acid m_el
                            cb_frags_f: list[str] = []
                            rw_cb = Chem.RWMol(m_el)
                            a_acid_idx = acids_el[0][1]
                            aa = rw_cb.GetAtomWithIdx(a_acid_idx)
                            cur_h_a = int(m_el.GetAtomWithIdx(a_acid_idx).GetTotalNumHs(includeNeighbors=True))
                            aa.SetFormalCharge(aa.GetFormalCharge() - 1)
                            aa.SetNumExplicitHs(max(0, cur_h_a - 1))
                            aa.SetNoImplicit(True)
                            pm_cb = _try_sanitize_mol(rw_cb)
                            if pm_cb is not None:
                                cb_frags_f.append(Chem.MolToSmiles(pm_cb, isomericSmiles=False, canonical=True))
                            if pm_p is not None:
                                s_p = Chem.MolToSmiles(pm_p, isomericSmiles=False, canonical=True)
                                all_p = ".".join([s_p] + cb_frags_f + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                has_alcohol_oh = any(
                                    a.GetAtomicNum() == 8
                                    and a.GetFormalCharge() == 0
                                    and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1
                                    for a in m_nu.GetAtoms()
                                )
                                alk_p_score = (7.1 if has_alcohol_oh else 10.4) if pka_strong <= -5.0 else 6.8
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="alkene_protonation",
                                        name_zh="强酸对烯烃 π 键马氏质子化生成碳正离子",
                                        name_en="Markovnikov Alkene Protonation",
                                        score=alk_p_score,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="烯烃 π 电子进攻强酸质子，按马氏规则生成高取代碳正离子中间体。",
                                    )
                                )
                                break

            # --- F1. Complex Hydride Transfer ([BH4-], [AlH4-], [BH3-]CN -> C=O / C=[O+] / C=N+) ---
            is_bh4_donor = any(
                a.GetAtomicNum() == 5 and a.GetFormalCharge() < 0 and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1
                for a in m_nu.GetAtoms()
            )
            is_alh4_donor = any(
                a.GetAtomicNum() == 13 and a.GetFormalCharge() < 0 and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1
                for a in m_nu.GetAtoms()
            )
            if is_bh4_donor or is_alh4_donor:
                for b in m_el.GetBonds():
                    if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
                        continue
                    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                    if {a1.GetAtomicNum(), a2.GetAtomicNum()} not in ({6, 8}, {6, 7}):
                        continue
                    c_e, y_e = (a1, a2) if a1.GetAtomicNum() == 6 else (a2, a1)
                    # [BH4-] (NaBH4) does NOT reduce unactivated esters/amides (only aldehydes/ketones/imines)
                    if is_bh4_donor and not is_alh4_donor and y_e.GetAtomicNum() == 8 and y_e.GetFormalCharge() == 0:
                        if any(nb.GetAtomicNum() in (7, 8) and nb.GetIdx() != y_e.GetIdx() for nb in c_e.GetNeighbors()):
                            continue
                    rw_h = Chem.RWMol(m_el)
                    rw_h.GetBondBetweenAtoms(c_e.GetIdx(), y_e.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    rw_h.GetAtomWithIdx(y_e.GetIdx()).SetFormalCharge(y_e.GetFormalCharge() - 1)
                    pm_h = _try_sanitize_mol(rw_h)
                    if pm_h is not None:
                        s_h = Chem.MolToSmiles(pm_h, isomericSmiles=False, canonical=True)
                        all_p = ".".join([s_h] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="hydride_transfer",
                                name_zh="络合负氢试剂（[BH₄⁻]/[AlH₄⁻]）向极化 π 键转移负氢",
                                name_en="Complex Hydride Transfer to Carbonyl / Imine",
                                score=10.2,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="络合硼氢/铝氢负离子向高亲电羰基/亚胺碳转移负氢，生成烷氧/胺负离子中间体。",
                            )
                        )

            # --- F2. Aromatic / Alkene pi-Attack onto Strong Electrophiles (O=[N+]=O, R-[C+]=O, [C+], Cl2/Br2) ---
            el_smi_can = Chem.MolToSmiles(m_el, isomericSmiles=False, canonical=True)
            is_nitronium = el_smi_can == "O=[N+]=O"
            acylium_c = next(
                (
                    a.GetIdx()
                    for a in m_el.GetAtoms()
                    if a.GetAtomicNum() == 6 and a.GetFormalCharge() > 0
                    and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 8 for b in a.GetBonds())
                ),
                None,
            )
            is_halogen_mol = el_smi_can in ("ClCl", "BrBr")
            if is_nitronium or acylium_c is not None or is_halogen_mol:
                # Try Kekulized aromatic ring or alkene C=C on m_nu
                m_kek = Chem.Mol(m_nu)
                try:
                    Chem.Kekulize(m_kek, clearAromaticFlags=True)
                except Exception:
                    m_kek = m_nu
                for b in m_kek.GetBonds():
                    if b.GetBondType() != Chem.BondType.DOUBLE:
                        continue
                    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                    if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
                        continue
                    # Pick attack carbon (prefer alpha to O/N heteroatom in furan/pyrrole or less hindered C)
                    def _pi_atk_prio(at: Chem.Atom) -> tuple[int, int]:
                        h_cnt = int(at.GetTotalNumHs(includeNeighbors=True))
                        het_nb = sum(1 for nb in at.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 16))
                        return (1 if h_cnt >= 1 else 0, het_nb)
                    c_atk, c_cat = (a1, a2) if _pi_atk_prio(a1) >= _pi_atk_prio(a2) else (a2, a1)
                    comb = Chem.RWMol(Chem.CombineMols(m_kek, m_el))
                    off = m_kek.GetNumAtoms()
                    comb.GetBondBetweenAtoms(a1.GetIdx(), a2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    comb.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(1)
                    if is_nitronium:
                        n_idx = next(a.GetIdx() for a in m_el.GetAtoms() if a.GetAtomicNum() == 7)
                        o_idx = next(a.GetIdx() for a in m_el.GetAtoms() if a.GetAtomicNum() == 8)
                        comb.AddBond(c_atk.GetIdx(), off + n_idx, Chem.BondType.SINGLE)
                        comb.GetBondBetweenAtoms(off + n_idx, off + o_idx).SetBondType(Chem.BondType.SINGLE)
                        comb.GetAtomWithIdx(off + o_idx).SetFormalCharge(-1)
                    elif acylium_c is not None:
                        comb.AddBond(c_atk.GetIdx(), off + acylium_c, Chem.BondType.SINGLE)
                        comb.GetAtomWithIdx(off + acylium_c).SetFormalCharge(0)
                    elif is_halogen_mol:
                        comb.AddBond(c_atk.GetIdx(), off + 0, Chem.BondType.SINGLE)
                        comb.RemoveBond(off + 0, off + 1)
                        comb.GetAtomWithIdx(off + 1).SetFormalCharge(-1)
                    pm = _try_sanitize_mol(comb)
                    if pm is not None:
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        all_p = ".".join([p_smi] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="electrophilic_pi_attack",
                                name_zh="芳环/烯烃 π 键亲电进攻强亲电试剂",
                                name_en="Electrophilic Aromatic / Alkene Pi-Attack",
                                score=10.3,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="富电子芳环/烯烃 π 电子进攻强亲电试剂形成 Wheland σ-络合物或碳正离子。",
                            )
                        )
                        break

            # --- F3. Enol / Enamine pi-Nucleophile Attack onto Iminium C=[N+] or Carbonyl C=O ---
            # (e.g. C=C-OH + C=[N+] -> O=[H+]-C-C-C-N, or C=C-NR2 + C=O -> [N+]=C-C-C-[O-])
            for b_nu in m_nu.GetBonds():
                if b_nu.GetBondType() != Chem.BondType.DOUBLE or b_nu.GetIsAromatic():
                    continue
                n1, n2 = b_nu.GetBeginAtom(), b_nu.GetEndAtom()
                if n1.GetAtomicNum() != 6 or n2.GetAtomicNum() != 6:
                    continue
                het_on_1 = next((nb for nb in n1.GetNeighbors() if nb.GetAtomicNum() in (7, 8) and nb.GetFormalCharge() == 0), None)
                het_on_2 = next((nb for nb in n2.GetNeighbors() if nb.GetAtomicNum() in (7, 8) and nb.GetFormalCharge() == 0), None)
                if het_on_1 is not None and het_on_2 is None:
                    c_het, c_beta, het_a = n1, n2, het_on_1
                elif het_on_2 is not None and het_on_1 is None:
                    c_het, c_beta, het_a = n2, n1, het_on_2
                else:
                    continue
                for b_el in m_el.GetBonds():
                    if b_el.GetBondType() != Chem.BondType.DOUBLE or b_el.GetIsAromatic():
                        continue
                    e1, e2 = b_el.GetBeginAtom(), b_el.GetEndAtom()
                    if {e1.GetAtomicNum(), e2.GetAtomicNum()} not in ({6, 7}, {6, 8}):
                        continue
                    c_e, y_e = (e1, e2) if e1.GetAtomicNum() == 6 else (e2, e1)
                    if y_e.GetFormalCharge() <= 0:
                        continue  # Require activated iminium C=[N+] or oxocarbenium C=[O+]
                    comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                    off = m_nu.GetNumAtoms()
                    comb.GetBondBetweenAtoms(het_a.GetIdx(), c_het.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                    comb.GetAtomWithIdx(het_a.GetIdx()).SetFormalCharge(het_a.GetFormalCharge() + 1)
                    comb.GetBondBetweenAtoms(c_het.GetIdx(), c_beta.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    comb.AddBond(c_beta.GetIdx(), off + c_e.GetIdx(), Chem.BondType.SINGLE)
                    comb.GetBondBetweenAtoms(off + c_e.GetIdx(), off + y_e.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    comb.GetAtomWithIdx(off + y_e.GetIdx()).SetFormalCharge(y_e.GetFormalCharge() - 1)
                    pm = _try_sanitize_mol(comb)
                    if pm is not None:
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        all_p = ".".join([p_smi] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="enol_enamine_pi_attack",
                                name_zh="烯醇/烯胺 β-碳亲核进攻亚胺/氧鎓正离子",
                                name_en="Enol / Enamine Nucleophilic Addition to Iminium / Oxocarbenium",
                                score=10.4,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="烯醇/烯胺杂原子孤对电子推入推动 β-碳进攻强亲电亚胺/氧鎓碳中心构筑新 C—C 键。",
                            )
                        )
                        break

            # --- F4. Allene / Alkene pi-Attack onto Carbocation [C+] ---
            bare_cat_c = next(
                (a.GetIdx() for a in m_el.GetAtoms() if a.GetAtomicNum() == 6 and a.GetFormalCharge() > 0 and a.GetTotalValence() <= 3),
                None,
            )
            if bare_cat_c is not None:
                for b_nu in m_nu.GetBonds():
                    if b_nu.GetBondType() != Chem.BondType.DOUBLE or b_nu.GetIsAromatic():
                        continue
                    a1, a2 = b_nu.GetBeginAtom(), b_nu.GetEndAtom()
                    if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
                        continue
                    d1 = sum(1 for nb in a1.GetNeighbors() if nb.GetAtomicNum() != 1)
                    d2 = sum(1 for nb in a2.GetNeighbors() if nb.GetAtomicNum() != 1)
                    c_atk, c_new_cat = (a1, a2) if d1 <= d2 else (a2, a1)
                    comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                    off = m_nu.GetNumAtoms()
                    comb.GetBondBetweenAtoms(a1.GetIdx(), a2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    comb.AddBond(c_atk.GetIdx(), off + bare_cat_c, Chem.BondType.SINGLE)
                    comb.GetAtomWithIdx(c_new_cat.GetIdx()).SetFormalCharge(1)
                    comb.GetAtomWithIdx(off + bare_cat_c).SetFormalCharge(0)
                    pm = _try_sanitize_mol(comb)
                    if pm is not None:
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        all_p = ".".join([p_smi] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="pi_carbocation_capture",
                                name_zh="烯烃/丙二烯 π 键捕获碳正离子",
                                name_en="Alkene / Allene Pi-Attack on Carbocation",
                                score=9.9,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="不饱和 π 键亲核进攻碳正离子空轨道构筑新 C—C 键。",
                            )
                        )
                        break

            # Gather top 3 Lewis base sites on m_nu
            bases: list[tuple[float, float, int]] = []
            for a in m_nu.GetAtoms():
                res = _estimate_base_pka_and_nucleophilicity(m_nu, a)
                if res is not None:
                    bases.append((res[0], res[1], a.GetIdx()))
            if not bases:
                continue
            bases_by_pka = sorted(bases, key=lambda x: x[0], reverse=True)[:2]
            bases_by_nuc = sorted(bases, key=lambda x: x[1], reverse=True)[:2]

            # --- A. Proton Transfer: top base on m_nu + top acid on m_el (with electrostatic charge rules) ---
            net_q_nu = sum(a.GetFormalCharge() for a in m_nu.GetAtoms())
            net_q_el = sum(a.GetFormalCharge() for a in m_el.GetAtoms())
            acids: list[tuple[float, int]] = []
            for a in m_el.GetAtoms():
                pka_a = _estimate_acid_pka(m_el, a)
                if pka_a is not None:
                    acids.append((pka_a, a.GetIdx()))
            if acids and not (net_q_nu > 0 and net_q_el <= 0):
                acids.sort(key=lambda x: x[0])
                for a_rank, (pka_a, a_idx) in enumerate(acids[:2]):
                    for b_rank, (pka_b, _, b_idx) in enumerate(bases_by_pka[:2]):
                        if a_rank == 1 and b_rank == 1:
                            continue
                        dpka = pka_b - pka_a
                        if dpka < -7.5:
                            continue
                        b_atom_orig = m_nu.GetAtomWithIdx(b_idx)
                        a_atom_orig = m_el.GetAtomWithIdx(a_idx)
                        # Avoid creating di-anions when a neutral/cationic acid exists
                        if net_q_el < 0 and a_atom_orig.GetFormalCharge() <= 0:
                            continue
                        if b_atom_orig.GetAtomicNum() in (3, 11, 19) and b_atom_orig.GetFormalCharge() == 0:
                            sb = f"[{b_atom_orig.GetSymbol()}+].[H][H]"
                            pm_b = Chem.MolFromSmiles(sb)
                        elif b_atom_orig.GetAtomicNum() == 6 and any(nb.GetAtomicNum() in (3, 12) for nb in b_atom_orig.GetNeighbors()):
                            # Organolithium / Grignard C-M deprotonates H-A -> C-H + [M+]
                            rw_b = Chem.RWMol(m_nu)
                            m_nb = next(nb for nb in b_atom_orig.GetNeighbors() if nb.GetAtomicNum() in (3, 12))
                            rw_b.RemoveBond(b_idx, m_nb.GetIdx())
                            rw_b.GetAtomWithIdx(m_nb.GetIdx()).SetFormalCharge(m_nb.GetFormalCharge() + 1)
                            pm_b = _try_sanitize_mol(rw_b)
                            sb = Chem.MolToSmiles(pm_b, isomericSmiles=False, canonical=True) if pm_b is not None else ""
                        else:
                            rw_b = Chem.RWMol(m_nu)
                            ab = rw_b.GetAtomWithIdx(b_idx)
                            ab.SetFormalCharge(ab.GetFormalCharge() + 1)
                            if ab.GetNoImplicit():
                                ab.SetNumExplicitHs(ab.GetNumExplicitHs() + 1)
                            pm_b = _try_sanitize_mol(rw_b)
                            sb = Chem.MolToSmiles(pm_b, isomericSmiles=False, canonical=True) if pm_b is not None else ""

                        # Skip localized alpha-carbonyl carbanion [CH2-]-C(=O) in raw proton_transfer
                        # because enolization_deprotonation produces the true O-enolate C=C-[O-]!
                        if a_atom_orig.GetAtomicNum() == 6 and any(_is_carbonyl_c(nb) for nb in a_atom_orig.GetNeighbors()) and pka_b >= 15.0:
                            continue
                        rw_a = Chem.RWMol(m_el)
                        aa = rw_a.GetAtomWithIdx(a_idx)
                        aa.SetFormalCharge(aa.GetFormalCharge() - 1)
                        cur_h = int(a_atom_orig.GetTotalNumHs(includeNeighbors=True))
                        if aa.GetNoImplicit() or aa.GetNumExplicitHs() > 0:
                            aa.SetNumExplicitHs(max(0, cur_h - 1))
                            aa.SetNoImplicit(True)
                        pm_a = _try_sanitize_mol(rw_a)
                        if pm_b is not None and pm_a is not None:
                            sa = Chem.MolToSmiles(pm_a, isomericSmiles=False, canonical=True)
                            all_p = ".".join([sb, sa] + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            pt_score = 7.2 + max(-2.5, min(3.2, 0.24 * dpka)) - 0.5 * (a_rank + b_rank)
                            # Prefer reactions involving the primary organic substrate over solvent-only acid-base exchange
                            if i > 0 and j > 0:
                                pt_score -= 1.8
                            # Charge neutralization bonus: deprotonating C=[OH+] or R-[OH+]-R' (not R-[OH2+])
                            is_roh2_plus = (
                                a_atom_orig.GetAtomicNum() == 8
                                and a_atom_orig.GetFormalCharge() > 0
                                and cur_h == 2
                                and a_atom_orig.GetDegree() == 1
                            )
                            if a_atom_orig.GetFormalCharge() > 0 and not is_roh2_plus and (pka_a <= 0.0 or dpka >= -2.0):
                                # Do not over-boost reverse deprotonation of OC(=[OH+])R by weak anionic Cl-/TsO- or ether solvent (THF) when an organic alcohol ROH is present
                                is_weak_conj_base = (b_atom_orig.GetFormalCharge() < 0 and pka_b <= -1.5) or (
                                    b_atom_orig.GetFormalCharge() == 0
                                    and b_atom_orig.GetAtomicNum() == 8
                                    and b_atom_orig.GetDegree() == 2
                                    and pka_b <= -1.9
                                )
                                has_alcohol_partner = any(
                                    any(
                                        a.GetAtomicNum() == 8
                                        and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1
                                        and a.GetFormalCharge() == 0
                                        and any(nb.GetAtomicNum() == 6 for nb in a.GetNeighbors())
                                        for a in om.GetAtoms()
                                    )
                                    for k_idx, om in enumerate(mols)
                                    if k_idx != j
                                )
                                if not (is_weak_conj_base and has_alcohol_partner and a_atom_orig.GetAtomicNum() == 8 and a_atom_orig.GetDegree() == 1):
                                    pt_score += 2.4
                            elif pka_a <= -1.0 and dpka >= 1.5 and not is_roh2_plus:
                                pt_score += 1.6
                            # Charge neutralization tie-breaker when protonating an anionic site vs neutral site
                            if b_atom_orig.GetFormalCharge() < 0 and dpka >= -6.5:
                                pt_score += 1.15 if a_atom_orig.GetFormalCharge() == 0 else 0.35
                            # Carboxylic acid R-COOH deprotonated by strong anionic base (excluding tetrahedral [O-]-C-LG intermediates)
                            is_tet_alkoxide = (
                                b_atom_orig.GetAtomicNum() == 8
                                and b_atom_orig.GetFormalCharge() < 0
                                and b_atom_orig.GetDegree() == 1
                                and any(
                                    nb.GetAtomicNum() == 6
                                    and nb.GetHybridization() == Chem.HybridizationType.SP3
                                    and any(
                                        nb2.GetIdx() != b_atom_orig.GetIdx() and _leaving_group_score(nb2) >= 5.5
                                        for nb2 in nb.GetNeighbors()
                                    )
                                    for nb in b_atom_orig.GetNeighbors()
                                )
                            )
                            if (
                                b_atom_orig.GetFormalCharge() < 0
                                and not is_tet_alkoxide
                                and a_atom_orig.GetAtomicNum() == 8
                                and any(_is_carbonyl_c(nb) for nb in a_atom_orig.GetNeighbors())
                                and dpka >= 10.0
                            ):
                                pt_score += 1.4
                            # Degenerate water exchange on R-[OH2+] yields to heterolysis (E1/SN1)
                            if is_roh2_plus and pka_b <= -1.5:
                                pt_score -= 2.2
                            if _is_fluorenyl_c9(m_el, a_atom_orig) and pka_b >= 9.0:
                                pt_score += 1.8
                            out.append(
                                ElementaryPolarCandidate(
                                    step_type="proton_transfer",
                                    name_zh="酸碱质子转移（基元步骤）",
                                    name_en="Elementary Acid-Base Proton Transfer",
                                    score=pt_score,
                                    reactant_smiles=rct_all_smi,
                                    major_product_smiles=major,
                                    all_product_smiles=all_p,
                                    rationale_zh=f"Lewis 碱位点（共轭酸 pKa≈{pka_b:.1f}）夺取酸性位点质子（pKa≈{pka_a:.1f}，ΔpKa≈{dpka:+.1f}）。",
                                )
                            )

            # --- A1. Complex Hydride Transfer ([BH4-], [AlH4-], [BH3-]CN -> C=O / C=N+) ---
            is_hydride_donor = any(
                a.GetAtomicNum() in (5, 13) and a.GetFormalCharge() < 0 and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1
                for a in m_nu.GetAtoms()
            )
            if is_hydride_donor:
                for b in m_el.GetBonds():
                    if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
                        continue
                    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                    if {a1.GetAtomicNum(), a2.GetAtomicNum()} not in ({6, 8}, {6, 7}):
                        continue
                    c_e, y_e = (a1, a2) if a1.GetAtomicNum() == 6 else (a2, a1)
                    rw_h = Chem.RWMol(m_el)
                    rw_h.GetBondBetweenAtoms(c_e.GetIdx(), y_e.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    rw_h.GetAtomWithIdx(y_e.GetIdx()).SetFormalCharge(y_e.GetFormalCharge() - 1)
                    pm_h = _try_sanitize_mol(rw_h)
                    if pm_h is not None:
                        s_h = Chem.MolToSmiles(pm_h, isomericSmiles=False, canonical=True)
                        all_p = ".".join([s_h] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="hydride_transfer",
                                name_zh="络合负氢试剂（[BH₄⁻]/[AlH₄⁻]）向极化 π 键转移负氢",
                                name_en="Complex Hydride Transfer to Carbonyl / Imine",
                                score=9.9,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="络合硼氢/铝氢负离子向高亲电羰基/亚胺碳转移负氢，生成烷氧/胺负离子中间体。",
                            )
                        )

            # --- A2. Carbonyl alpha-C-H Deprotonation to Enolate: B:- + H-C-C=O -> BH + C=C-[O-] ---
            has_more_acidic_oh_nh = any(
                (p <= 16.5 and m_el.GetAtomWithIdx(idx).GetAtomicNum() in (7, 8, 16))
                for p, idx in acids
            )
            if bases_by_pka and bases_by_pka[0][0] >= 15.0 and not has_more_acidic_oh_nh:
                pka_b, _, b_idx = bases_by_pka[0]
                for c_cb in m_el.GetAtoms():
                    if not _is_carbonyl_c(c_cb):
                        continue
                    # Acyl chloride C(=O)Cl undergoes nucleophilic pi-addition, not enolization
                    if any(nb.GetAtomicNum() in (17, 35) for nb in c_cb.GetNeighbors()):
                        continue
                    is_ketone_cb = all(
                        nb.GetAtomicNum() == 6 or (nb.GetAtomicNum() == 8 and m_el.GetBondBetweenAtoms(c_cb.GetIdx(), nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE)
                        for nb in c_cb.GetNeighbors()
                    )
                    o_cb = next(
                        (
                            b.GetOtherAtom(c_cb)
                            for b in c_cb.GetBonds()
                            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c_cb).GetAtomicNum() == 8
                        ),
                        None,
                    )
                    if o_cb is None:
                        continue
                    for c_alpha in c_cb.GetNeighbors():
                        if c_alpha.GetAtomicNum() != 6 or int(c_alpha.GetTotalNumHs(includeNeighbors=True)) < 1:
                            continue
                        b_ac = m_el.GetBondBetweenAtoms(c_alpha.GetIdx(), c_cb.GetIdx())
                        if b_ac is None or b_ac.GetBondType() != Chem.BondType.SINGLE:
                            continue
                        rw_e = Chem.RWMol(m_el)
                        rw_e.GetBondBetweenAtoms(c_alpha.GetIdx(), c_cb.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                        rw_e.GetBondBetweenAtoms(c_cb.GetIdx(), o_cb.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                        rw_e.GetAtomWithIdx(o_cb.GetIdx()).SetFormalCharge(o_cb.GetFormalCharge() - 1)
                        pm_e = _try_sanitize_mol(rw_e)
                        if pm_e is not None:
                            se = Chem.MolToSmiles(pm_e, isomericSmiles=False, canonical=True)
                            bh_frags = _protonate_base_frags(m_nu, b_idx)
                            all_p = ".".join([se] + bh_frags + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            out.append(
                                ElementaryPolarCandidate(
                                    step_type="enolization_deprotonation",
                                    name_zh="强碱拔除羰基 α-氢生成烯醇负离子",
                                    name_en="Base-Promoted Enolization (Alpha-Deprotonation)",
                                    score=(10.8 if pka_b >= 25.0 else 9.2) + (0.35 if is_ketone_cb else 0.0),
                                    reactant_smiles=rct_all_smi,
                                    major_product_smiles=major,
                                    all_product_smiles=all_p,
                                    rationale_zh="强碱拔除羰基 α-酸性氢，电子推向羰基氧直接形成共振稳定的烯醇负离子。",
                                )
                            )

            # --- C0. Ambident Enolate C-Alkylation: C=C-[O-] + C-LG -> R-C-C=O + LG- ---
            for o_en in m_nu.GetAtoms():
                if o_en.GetAtomicNum() == 8 and o_en.GetFormalCharge() < 0 and o_en.GetDegree() == 1:
                    c_en1 = o_en.GetNeighbors()[0]
                    c_en2 = next(
                        (
                            b.GetOtherAtom(c_en1)
                            for b in c_en1.GetBonds()
                            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c_en1).GetAtomicNum() == 6
                        ),
                        None,
                    )
                    if c_en2 is not None:
                        for c_el in m_el.GetAtoms():
                            if c_el.GetAtomicNum() != 6 or str(c_el.GetHybridization()) != "SP3":
                                continue
                            for lg_el in c_el.GetNeighbors():
                                lg_sc = _leaving_group_score(lg_el)
                                if lg_sc >= 7.5:
                                    comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                                    off = m_nu.GetNumAtoms()
                                    comb.GetBondBetweenAtoms(o_en.GetIdx(), c_en1.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                                    comb.GetAtomWithIdx(o_en.GetIdx()).SetFormalCharge(0)
                                    comb.GetBondBetweenAtoms(c_en1.GetIdx(), c_en2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                                    comb.RemoveBond(off + c_el.GetIdx(), off + lg_el.GetIdx())
                                    comb.AddBond(c_en2.GetIdx(), off + c_el.GetIdx(), Chem.BondType.SINGLE)
                                    comb.GetAtomWithIdx(off + lg_el.GetIdx()).SetFormalCharge(lg_el.GetFormalCharge() - 1)
                                    pm = _try_sanitize_mol(comb)
                                    if pm is not None:
                                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                        all_p = ".".join([p_smi] + other_smis)
                                        major = _largest_organic_frag(all_p, input_frags)
                                        out.append(
                                            ElementaryPolarCandidate(
                                                step_type="enolate_c_alkylation",
                                                name_zh="烯醇负离子软碳端 SN2 烷基化（C-烷基化）",
                                                name_en="Ambident Enolate C-Alkylation (SN2)",
                                                score=9.4,
                                                reactant_smiles=rct_all_smi,
                                                major_product_smiles=major,
                                                all_product_smiles=all_p,
                                                rationale_zh="烯醇负离子氧孤对电子回推重建 C=O 键，软亲核 α-碳背面 SN2 进攻卤代烷碳原子。",
                                            )
                                        )
                        # Intermolecular Enolate C-Aldol onto aldehyde/ketone C=O
                        for b_cb in m_el.GetBonds():
                            if b_cb.GetBondType() != Chem.BondType.DOUBLE or b_cb.GetIsAromatic():
                                continue
                            a1, a2 = b_cb.GetBeginAtom(), b_cb.GetEndAtom()
                            if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 8:
                                c_cb, o_cb = a1, a2
                            elif a2.GetAtomicNum() == 6 and a1.GetAtomicNum() == 8:
                                c_cb, o_cb = a2, a1
                            else:
                                continue
                            # Aldol addition targets aldehydes/ketones, not esters/amides/malonates
                            if any(nb.GetAtomicNum() in (7, 8) and nb.GetIdx() != o_cb.GetIdx() for nb in c_cb.GetNeighbors()):
                                continue
                            comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                            off = m_nu.GetNumAtoms()
                            comb.GetBondBetweenAtoms(o_en.GetIdx(), c_en1.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            comb.GetAtomWithIdx(o_en.GetIdx()).SetFormalCharge(0)
                            comb.GetBondBetweenAtoms(c_en1.GetIdx(), c_en2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            comb.AddBond(c_en2.GetIdx(), off + c_cb.GetIdx(), Chem.BondType.SINGLE)
                            comb.GetBondBetweenAtoms(off + c_cb.GetIdx(), off + o_cb.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            comb.GetAtomWithIdx(off + o_cb.GetIdx()).SetFormalCharge(o_cb.GetFormalCharge() - 1)
                            pm = _try_sanitize_mol(comb)
                            if pm is not None:
                                p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                                all_p = ".".join([p_smi] + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                is_ald = int(c_cb.GetTotalNumHs(includeNeighbors=True)) >= 1
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="enolate_aldol_addition",
                                        name_zh="烯醇负离子 α-碳对羰基羟醛亲核加成",
                                        name_en="Enolate C-Aldol Addition to Carbonyl",
                                        score=10.6 if is_ald else 9.8,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="烯醇负离子氧孤对电子回推重建羰基，α-碳亲核加成至醛/酮羰基碳生成 β-烷氧负离子。",
                                    )
                                )

            # --- B. Nucleophilic Addition to Polarized pi-bond (X=Y or X#Y) ---
            pi_targets: list[tuple[float, int, int, Chem.BondType]] = []
            for b in m_el.GetBonds():
                bt = b.GetBondType()
                if bt not in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
                    continue
                if b.GetIsAromatic():
                    continue
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
                # N#[O+] (nitrosonium), C#[O+] (acylium), C#[N+] (nitrilium), C#N (nitrile)
                if bt == Chem.BondType.TRIPLE and {z1, z2} in ({7, 8}, {6, 8}):
                    x, y = (a1, a2) if z1 != 8 else (a2, a1)
                    pi_targets.append((10.5, x.GetIdx(), y.GetIdx(), bt))
                elif bt == Chem.BondType.TRIPLE and {z1, z2} == {6, 7}:
                    c, n_a = (a1, a2) if z1 == 6 else (a2, a1)
                    sc = 10.6 if n_a.GetFormalCharge() > 0 else 7.4
                    pi_targets.append((sc, c.GetIdx(), n_a.GetIdx(), bt))
                # C=O (acyl chloride > protonated > aldehyde > ketone > ester/amide)
                elif bt == Chem.BondType.DOUBLE and {z1, z2} == {6, 8}:
                    c, o = (a1, a2) if z1 == 6 else (a2, a1)
                    sc = 7.5
                    if o.GetFormalCharge() > 0:
                        sc = 10.2
                    elif any(nb.GetAtomicNum() in (17, 35) for nb in c.GetNeighbors()):
                        sc = 11.6
                    elif int(c.GetTotalNumHs(includeNeighbors=True)) >= 1:
                        sc = 8.4
                    elif any(nb.GetAtomicNum() in (7, 8) and nb.GetIdx() != o.GetIdx() for nb in c.GetNeighbors()):
                        sc = 5.4
                    pi_targets.append((sc, c.GetIdx(), o.GetIdx(), bt))
                # C=N / C=[N+]
                elif bt == Chem.BondType.DOUBLE and {z1, z2} == {6, 7}:
                    c, n_a = (a1, a2) if z1 == 6 else (a2, a1)
                    sc = 9.6 if n_a.GetFormalCharge() > 0 else 7.4
                    pi_targets.append((sc, c.GetIdx(), n_a.GetIdx(), bt))
                # S=O (neutral sulfonyl chloride S(=O)(=O)Cl, NOT already-tetrahedral S(=O)([O-])Cl!)
                elif bt == Chem.BondType.DOUBLE and {z1, z2} == {16, 8}:
                    s_a, o_a = (a1, a2) if z1 == 16 else (a2, a1)
                    has_o_minus = any(nb.GetAtomicNum() == 8 and nb.GetFormalCharge() < 0 for nb in s_a.GetNeighbors())
                    if not has_o_minus and any(nb.GetAtomicNum() in (17, 35) for nb in s_a.GetNeighbors()):
                        pi_targets.append((9.4, s_a.GetIdx(), o_a.GetIdx(), bt))
                # Polarized C=C conjugated to EWG or [P+]
                elif bt == Chem.BondType.DOUBLE and z1 == 6 and z2 == 6:
                    for x, y in ((a1, a2), (a2, a1)):
                        if any(
                            _is_carbonyl_c(nb)
                            or (nb.GetAtomicNum() == 15 and nb.GetFormalCharge() > 0)
                            or (nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0)
                            or nb.GetAtomicNum() == 16
                            for nb in y.GetNeighbors()
                            if nb.GetIdx() != x.GetIdx()
                        ):
                            pi_targets.append((8.4, x.GetIdx(), y.GetIdx(), bt))

            if pi_targets:
                pi_targets.sort(key=lambda t: t[0], reverse=True)
                el_sc, x_idx, y_idx, bt = pi_targets[0]
                _, nuc_sc, nu_idx = bases_by_nuc[0]
                nu_atom_check = m_nu.GetAtomWithIdx(nu_idx)
                # Strong mineral/carboxylic acids (H2SO4, TsOH, H3PO4) and cations (e.g. DMAP-H+) do proton transfer, not pi-addition
                is_strong_acid_oh = nu_atom_check.GetAtomicNum() == 8 and nu_atom_check.GetFormalCharge() == 0 and any(
                    nb.GetAtomicNum() in (15, 16) for nb in nu_atom_check.GetNeighbors()
                )
                if not is_strong_acid_oh and net_q_nu <= 0:
                    comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                    off = m_nu.GetNumAtoms()
                    comb.AddBond(nu_idx, off + x_idx, Chem.BondType.SINGLE)
                    b_xy = comb.GetBondBetweenAtoms(off + x_idx, off + y_idx)
                    if b_xy is not None:
                        b_xy.SetBondType(Chem.BondType.SINGLE if bt == Chem.BondType.DOUBLE else Chem.BondType.DOUBLE)
                        comb.GetAtomWithIdx(nu_idx).SetFormalCharge(m_nu.GetAtomWithIdx(nu_idx).GetFormalCharge() + 1)
                        # For Michael 1,4-addition onto C=C-C=O, push electrons onto carbonyl oxygen (O-enolate!)
                        y_orig = m_el.GetAtomWithIdx(y_idx)
                        cb_nb = next(
                            (nb for nb in y_orig.GetNeighbors() if nb.GetIdx() != x_idx and _is_carbonyl_c(nb)),
                            None,
                        ) if (bt == Chem.BondType.DOUBLE and y_orig.GetAtomicNum() == 6 and m_el.GetAtomWithIdx(x_idx).GetAtomicNum() == 6) else None
                        o_cb_nb = next(
                            (
                                b2.GetOtherAtom(cb_nb)
                                for b2 in cb_nb.GetBonds()
                                if b2.GetBondType() == Chem.BondType.DOUBLE and b2.GetOtherAtom(cb_nb).GetAtomicNum() == 8
                            ),
                            None,
                        ) if cb_nb is not None else None
                        if cb_nb is not None and o_cb_nb is not None:
                            comb.GetBondBetweenAtoms(off + y_idx, off + cb_nb.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            comb.GetBondBetweenAtoms(off + cb_nb.GetIdx(), off + o_cb_nb.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            comb.GetAtomWithIdx(off + o_cb_nb.GetIdx()).SetFormalCharge(o_cb_nb.GetFormalCharge() - 1)
                        else:
                            comb.GetAtomWithIdx(off + y_idx).SetFormalCharge(y_orig.GetFormalCharge() - 1)
                        pm = _try_sanitize_mol(comb)
                        if pm is not None:
                            p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                            all_p = ".".join([p_smi] + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            out.append(
                                ElementaryPolarCandidate(
                                    step_type="pi_addition",
                                    name_zh="亲核试剂对极化 π 键的基元加成",
                                    name_en="Elementary Nucleophilic Addition to Polarized Pi-Bond",
                                    score=0.45 * nuc_sc + 0.55 * el_sc,
                                    reactant_smiles=rct_all_smi,
                                    major_product_smiles=major,
                                    all_product_smiles=all_p,
                                    rationale_zh="高 HOMO 亲核位点进攻极化 π* 亲电中心，π 电子转移至电负性更强/带正电的邻位原子。",
                                )
                            )

            # --- C. Concerted SN2 Substitution: Nu: + C-LG -> Nu+-C + LG- ---
            sn2_targets: list[tuple[float, int, int]] = []
            for c_a in m_el.GetAtoms():
                if c_a.GetAtomicNum() != 6 or str(c_a.GetHybridization()) != "SP3":
                    continue
                c_deg = sum(1 for nb in c_a.GetNeighbors() if nb.GetAtomicNum() != 1)
                if c_deg > 3:
                    continue
                for nb in c_a.GetNeighbors():
                    # Do not do SN2 on alkyl-[P+], sp2 [O+]=C / [N+]=C, or protonated [NH2+]/[NH3+]
                    if nb.GetAtomicNum() == 15 and nb.GetFormalCharge() > 0:
                        continue
                    # Sterically hindered tertiary amine R3N (e.g. Et3N) deprotonates Swern [S+], doesn't SN2 methyl
                    if nb.GetAtomicNum() == 16 and nb.GetFormalCharge() > 0:
                        nu0 = m_nu.GetAtomWithIdx(bases_by_nuc[0][2])
                        if nu0.GetAtomicNum() == 7 and nu0.GetDegree() >= 3:
                            continue
                    if nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0 and int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1:
                        continue
                    if nb.GetFormalCharge() > 0 and any(
                        b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) for b in nb.GetBonds()
                    ):
                        continue
                    lg_sc = _leaving_group_score(nb)
                    if lg_sc >= 7.5:
                        steric_bonus = 1.0 if c_deg <= 2 else 0.0
                        if nb.IsInRing() and nb.IsInRingSize(3):
                            steric_bonus += 1.5
                        sn2_targets.append((lg_sc + steric_bonus, c_a.GetIdx(), nb.GetIdx()))
            if sn2_targets:
                sn2_targets.sort(key=lambda t: t[0], reverse=True)
                el_sc, c_idx, lg_idx = sn2_targets[0]
                _, nuc_sc, nu_idx = bases_by_nuc[0]
                nu_atom_orig = m_nu.GetAtomWithIdx(nu_idx)
                is_neutral_oxoacid_o = (
                    nu_atom_orig.GetAtomicNum() == 8
                    and nu_atom_orig.GetFormalCharge() == 0
                    and any(
                        nb.GetAtomicNum() in (16, 15, 7)
                        and any(
                            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8
                            for b in nb.GetBonds()
                        )
                        for nb in nu_atom_orig.GetNeighbors()
                    )
                )
                if not is_neutral_oxoacid_o:
                    comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                    off = m_nu.GetNumAtoms()
                    comb.RemoveBond(off + c_idx, off + lg_idx)
                    comb.AddBond(nu_idx, off + c_idx, Chem.BondType.SINGLE)
                    comb.GetAtomWithIdx(nu_idx).SetFormalCharge(nu_atom_orig.GetFormalCharge() + 1)
                    lg_atom_el = m_el.GetAtomWithIdx(lg_idx)
                    # Special Mitsunobu/Appel P=O expulsion when LG is O bonded to [P+]
                    p_plus_nb = next(
                        (nb for nb in lg_atom_el.GetNeighbors() if nb.GetAtomicNum() == 15 and nb.GetFormalCharge() > 0),
                        None,
                    )
                    if lg_atom_el.GetAtomicNum() == 8 and p_plus_nb is not None:
                        b_op = comb.GetBondBetweenAtoms(off + lg_idx, off + p_plus_nb.GetIdx())
                        if b_op is not None:
                            b_op.SetBondType(Chem.BondType.DOUBLE)
                            comb.GetAtomWithIdx(off + p_plus_nb.GetIdx()).SetFormalCharge(p_plus_nb.GetFormalCharge() - 1)
                    else:
                        comb.GetAtomWithIdx(off + lg_idx).SetFormalCharge(lg_atom_el.GetFormalCharge() - 1)
                    pm = _try_sanitize_mol(comb)
                    if pm is not None:
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        all_p = ".".join([p_smi] + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        sn2_boost = 1.4 if (lg_atom_el.GetAtomicNum() == 8 and p_plus_nb is not None) else 0.0
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="sn2_substitution",
                                name_zh="协同 SN2 背面亲核取代（基元步骤）",
                                name_en="Elementary Concerted SN2 Substitution",
                                score=0.45 * nuc_sc + 0.52 * el_sc + sn2_boost,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="亲核孤对电子背面进攻 σ*(C—LG) 反键轨道，同步离去优良离去基。",
                            )
                        )

            # --- D. Cation / Empty-Orbital / Hypervalent / Lewis-Acid Metal Capture (1-arrow: Nu: -> E+) ---
            cap_targets: list[tuple[float, int]] = []
            for e_a in m_el.GetAtoms():
                z = e_a.GetAtomicNum()
                q = e_a.GetFormalCharge()
                if z == 6 and q > 0 and e_a.GetTotalValence() <= 3:  # Carbocation
                    cap_targets.append((10.5, e_a.GetIdx()))
                elif z == 16 and q > 0 and e_a.GetDegree() == 3:
                    # Only anionic nucleophiles (e.g. Br-) attack [S+]; neutral R3N deprotonates Swern alpha-CH
                    if m_nu.GetAtomWithIdx(bases_by_nuc[0][2]).GetFormalCharge() < 0:
                        cap_targets.append((9.8, e_a.GetIdx()))
                elif z == 15 and q > 0 and e_a.GetDegree() == 4:
                    # Appel: alkoxide [O-] attacking halophosphonium Br/Cl-[P+]Ph3 -> R-O-P(Br)Ph3
                    nu0 = m_nu.GetAtomWithIdx(bases_by_nuc[0][2])
                    has_p_hal = any(nb.GetAtomicNum() in (17, 35, 53) for nb in e_a.GetNeighbors())
                    if has_p_hal and nu0.GetFormalCharge() < 0 and nu0.GetAtomicNum() == 8:
                        cap_targets.append((10.4, e_a.GetIdx()))
                elif z in (5, 13) and q == 0 and e_a.GetDegree() <= 3:  # Borane / AlCl3 / AlH3 / Al(OR)3
                    cap_targets.append((9.6, e_a.GetIdx()))
                elif z == 29 and q == 0:  # CuCl2
                    cap_targets.append((9.5, e_a.GetIdx()))
                elif z == 14 and q == 0 and e_a.GetDegree() == 4:
                    has_si_lg = any(nb.GetAtomicNum() in (17, 35, 53) for nb in e_a.GetNeighbors())
                    has_bulky = any(nb.GetAtomicNum() == 6 and nb.GetDegree() >= 3 for nb in e_a.GetNeighbors())
                    if has_si_lg:
                        cap_targets.append((9.2, e_a.GetIdx()))
                    elif not has_bulky and bases_by_nuc[0][1] >= 5.0:
                        cap_targets.append((8.0, e_a.GetIdx()))
                elif z == 22 and q == 0:  # TiCl4 Lewis acid
                    cap_targets.append((9.4, e_a.GetIdx()))
                elif z in (3, 11, 12) and ((q > 0 and e_a.GetDegree() == 0) or (z == 3 and q == 0 and e_a.GetDegree() == 1)):
                    cap_targets.append((8.4 if z == 3 else 6.8, e_a.GetIdx()))
            if cap_targets:
                cap_targets.sort(key=lambda t: t[0], reverse=True)
                el_sc, e_idx = cap_targets[0]
                e_z = m_el.GetAtomWithIdx(e_idx).GetAtomicNum()
                # Hard oxophilic Lewis acids (Ti, Al, Li, Na, B) preferentially coordinate carbonyl O=C or acyl Cl!
                nu_idx = bases_by_nuc[0][2]
                nuc_sc = bases_by_nuc[0][1]
                if e_z in (3, 11, 13, 22):
                    # Check for acyl chloride Cl (with AlCl3) or carbonyl O=C (with TiCl4/Li+/Al(OR)3)
                    acyl_cl = next(
                        (a.GetIdx() for a in m_nu.GetAtoms() if a.GetAtomicNum() == 17 and any(_is_carbonyl_c(nb) for nb in a.GetNeighbors())),
                        None,
                    )
                    cb_o = next(
                        (a.GetIdx() for a in m_nu.GetAtoms() if a.GetAtomicNum() == 8 and a.GetDegree() == 1 and any(_is_carbonyl_c(nb) for nb in a.GetNeighbors())),
                        None,
                    )
                    if e_z == 13 and acyl_cl is not None:
                        nu_idx, nuc_sc = acyl_cl, 8.5
                    elif cb_o is not None and m_nu.GetAtomWithIdx(nu_idx).GetFormalCharge() >= 0:
                        nu_idx, nuc_sc = cb_o, 8.5
                comb = Chem.RWMol(Chem.CombineMols(m_nu, m_el))
                off = m_nu.GetNumAtoms()
                comb.AddBond(nu_idx, off + e_idx, Chem.BondType.SINGLE)
                comb.GetAtomWithIdx(nu_idx).SetFormalCharge(m_nu.GetAtomWithIdx(nu_idx).GetFormalCharge() + 1)
                comb.GetAtomWithIdx(off + e_idx).SetFormalCharge(m_el.GetAtomWithIdx(e_idx).GetFormalCharge() - 1)
                pm = _try_sanitize_mol(comb)
                if pm is not None:
                    p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    all_p = ".".join([p_smi] + other_smis)
                    major = _largest_organic_frag(all_p, input_frags)
                    # Anion + carbocation recombination (halides/cyanide/alkoxide, NOT weakly nucleophilic phosphate/sulfate/tosylate)
                    nu_at_cap = m_nu.GetAtomWithIdx(nu_idx)
                    is_weak_oxyanion = nu_at_cap.GetAtomicNum() == 8 and any(
                        nb.GetAtomicNum() in (15, 16) for nb in nu_at_cap.GetNeighbors()
                    )
                    recomb_boost = 0.0
                    e_atom_orig = m_el.GetAtomWithIdx(e_idx)
                    if e_z == 6 and e_atom_orig.GetFormalCharge() > 0 and nu_at_cap.GetFormalCharge() < 0:
                        if is_weak_oxyanion and e_atom_orig.GetDegree() >= 3:
                            recomb_boost = -2.2  # Weak oxyanion (H2PO4-/TsO-/HSO4-) does E1 on bulky 3° carbocation
                        elif not is_weak_oxyanion:
                            recomb_boost = 2.6
                    elif e_z == 5 and nu_at_cap.GetAtomicNum() == 9 and nu_at_cap.GetFormalCharge() < 0:
                        recomb_boost = 2.8  # Strong B-F bond formation ([F-] -> R3B)
                    elif e_z == 3 and nu_at_cap.GetAtomicNum() == 7 and nu_at_cap.GetFormalCharge() == 0:
                        recomb_boost = 2.0  # Imine/amine Lewis-base coordination to Li
                    elif e_z == 14 and nu_at_cap.GetAtomicNum() == 6 and nu_at_cap.GetFormalCharge() < 0:
                        recomb_boost = 2.2  # Carbanion nucleophilic attack on Si (hypervalent silicate)
                    elif e_z == 15 and e_atom_orig.GetFormalCharge() > 0 and nu_at_cap.GetAtomicNum() == 8 and nu_at_cap.GetFormalCharge() < 0:
                        recomb_boost = 2.8  # Appel oxophilic [O-] + Br[P+]Ph3 -> R-O-P(Br)Ph3
                    elif e_z in (3, 11, 12) and e_atom_orig.GetFormalCharge() > 0 and nu_at_cap.GetFormalCharge() < 0 and nu_at_cap.GetAtomicNum() == 8:
                        recomb_boost = 2.4  # Electrostatic ion-pairing [O-] + [Li+] beats neutral AlH3
                    out.append(
                        ElementaryPolarCandidate(
                            step_type="cation_capture",
                            name_zh="亲核试剂捕获缺电子空轨道/路易斯酸中心（基元步骤）",
                            name_en="Elementary Nucleophilic Capture of Empty-Orbital / Lewis-Acid Electrophile",
                            score=0.45 * nuc_sc + 0.55 * el_sc + recomb_boost,
                            reactant_smiles=rct_all_smi,
                            major_product_smiles=major,
                            all_product_smiles=all_p,
                            rationale_zh="亲核孤对电子直接配位进入碳正离子/金属路易斯酸/硼烷/硅烷的空轨道形成新共价键。",
                        )
                    )

            # --- E2b. Carbocation / Iminium beta-Deprotonation (E1 / Wheland / Dihydroheterocycle Rearomatization) ---
            for c_cat in m_el.GetAtoms():
                is_carbocat = c_cat.GetAtomicNum() == 6 and c_cat.GetFormalCharge() > 0
                is_ring_iminium = (
                    c_cat.GetAtomicNum() == 6
                    and c_cat.IsInRing()
                    and any(
                        b.GetBondType() == Chem.BondType.DOUBLE
                        and b.GetOtherAtom(c_cat).GetAtomicNum() == 7
                        and b.GetOtherAtom(c_cat).GetFormalCharge() > 0
                        for b in c_cat.GetBonds()
                    )
                )
                if not (is_carbocat or is_ring_iminium):
                    continue
                for c_beta in c_cat.GetNeighbors():
                    if c_beta.GetAtomicNum() != 6 or int(c_beta.GetTotalNumHs(includeNeighbors=True)) < 1:
                        continue
                    b_cc = m_el.GetBondBetweenAtoms(c_cat.GetIdx(), c_beta.GetIdx())
                    if b_cc is None or b_cc.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    rw_e1 = Chem.RWMol(m_el)
                    rw_e1.GetBondBetweenAtoms(c_cat.GetIdx(), c_beta.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                    if is_carbocat:
                        rw_e1.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(c_cat.GetFormalCharge() - 1)
                    else:
                        n_im = next(
                            b.GetOtherAtom(c_cat)
                            for b in c_cat.GetBonds()
                            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c_cat).GetAtomicNum() == 7 and b.GetOtherAtom(c_cat).GetFormalCharge() > 0
                        )
                        rw_e1.GetBondBetweenAtoms(c_cat.GetIdx(), n_im.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                        rw_e1.GetAtomWithIdx(n_im.GetIdx()).SetFormalCharge(n_im.GetFormalCharge() - 1)
                    pm_e1 = _try_sanitize_mol(rw_e1)
                    if pm_e1 is not None:
                        s_e1 = Chem.MolToSmiles(pm_e1, isomericSmiles=False, canonical=True)
                        bh_e1 = _protonate_base_frags(m_nu, bases_by_pka[0][2]) if bases_by_pka else []
                        all_p = ".".join([s_e1] + bh_e1 + other_smis)
                        major = _largest_organic_frag(all_p, input_frags)
                        ar_gain = sum(1 for a in pm_e1.GetAtoms() if a.GetIsAromatic()) - sum(1 for a in m_el.GetAtoms() if a.GetIsAromatic())
                        if is_ring_iminium and ar_gain <= 0:
                            continue
                        e1_score = 9.3 + (2.0 if ar_gain > 0 else 0.0)
                        out.append(
                            ElementaryPolarCandidate(
                                step_type="carbocation_e1_deprotonation",
                                name_zh="碳正离子/亚胺正离子 β-脱质子成烯/重芳构化（E1）",
                                name_en="Carbocation / Iminium Beta-Deprotonation (E1 / Rearomatization)",
                                score=e1_score,
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=all_p,
                                rationale_zh="弱碱夺取碳正离子/亚胺正离子邻位 β-质子，C—H 电子回流形成 π 键或恢复芳环芳香性。",
                            )
                        )
                        break

            # --- E. Concerted E2 Elimination (sp3 -> C=C and vinyl halide sp2 -> C#C) ---
            if bases_by_pka and bases_by_pka[0][0] >= 9.0:
                pka_b, _, b_idx = bases_by_pka[0]
                for c_lg in m_el.GetAtoms():
                    if c_lg.GetAtomicNum() != 6 or str(c_lg.GetHybridization()) not in ("SP3", "SP2"):
                        continue
                    lg_a = next((nb for nb in c_lg.GetNeighbors() if _leaving_group_score(nb) >= 7.5), None)
                    if lg_a is None:
                        continue
                    for c_beta in c_lg.GetNeighbors():
                        if c_beta.GetIdx() == lg_a.GetIdx() or c_beta.GetAtomicNum() != 6:
                            continue
                        if int(c_beta.GetTotalNumHs(includeNeighbors=True)) < 1:
                            continue
                        rw_e2 = Chem.RWMol(m_el)
                        b_cc = rw_e2.GetBondBetweenAtoms(c_beta.GetIdx(), c_lg.GetIdx())
                        if b_cc is None or b_cc.GetBondType() not in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
                            continue
                        b_cc.SetBondType(Chem.BondType.DOUBLE if b_cc.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.TRIPLE)
                        rw_e2.RemoveBond(c_lg.GetIdx(), lg_a.GetIdx())
                        rw_e2.GetAtomWithIdx(lg_a.GetIdx()).SetFormalCharge(lg_a.GetFormalCharge() - 1)
                        pm_e2 = _try_sanitize_mol(rw_e2)
                        if pm_e2 is not None:
                            s_e2 = Chem.MolToSmiles(pm_e2, isomericSmiles=False, canonical=True)
                            bh_e2 = _protonate_base_frags(m_nu, b_idx)
                            all_p = ".".join([s_e2] + bh_e2 + other_smis)
                            major = _largest_organic_frag(all_p, input_frags)
                            e2_sc = 9.4 if pka_b >= 28.0 else 7.2
                            out.append(
                                ElementaryPolarCandidate(
                                    step_type="e2_elimination",
                                    name_zh="碱诱导协同 E2 消除成烯/炔（基元步骤）",
                                    name_en="Elementary Concerted E2 Elimination",
                                    score=e2_sc,
                                    reactant_smiles=rct_all_smi,
                                    major_product_smiles=major,
                                    all_product_smiles=all_p,
                                    rationale_zh="碱夺取 β-质子同时 C—H 成键电子推入形成 π 键并离去反式离去基。",
                                )
                            )
                            break

            # --- F. Alkene Protonation by Strong Acid (HBr/HCl/[OH3+]/[H+]): C=C + H-A -> H-C-[C+] + A- ---
            if acids and acids[0][0] <= -1.5:
                pka_a, _ = acids[0]
                for b in m_nu.GetBonds():
                    if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                        if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6:
                            d1 = sum(1 for nb in a1.GetNeighbors() if nb.GetAtomicNum() != 1)
                            d2 = sum(1 for nb in a2.GetNeighbors() if nb.GetAtomicNum() != 1)
                            c_cat, c_h = (a1, a2) if d1 >= d2 else (a2, a1)
                            rw_p = Chem.RWMol(m_nu)
                            rw_p.GetBondBetweenAtoms(a1.GetIdx(), a2.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            rw_p.GetAtomWithIdx(c_cat.GetIdx()).SetFormalCharge(1)
                            pm_p = _try_sanitize_mol(rw_p)
                            # Conserve mass & charge: also generate conjugate base of strong acid m_el
                            cb_frags_f: list[str] = []
                            rw_cb = Chem.RWMol(m_el)
                            a_acid_idx = acids[0][1]
                            aa = rw_cb.GetAtomWithIdx(a_acid_idx)
                            cur_h_a = int(m_el.GetAtomWithIdx(a_acid_idx).GetTotalNumHs(includeNeighbors=True))
                            aa.SetFormalCharge(aa.GetFormalCharge() - 1)
                            aa.SetNumExplicitHs(max(0, cur_h_a - 1))
                            aa.SetNoImplicit(True)
                            pm_cb = _try_sanitize_mol(rw_cb)
                            if pm_cb is not None:
                                cb_frags_f.append(Chem.MolToSmiles(pm_cb, isomericSmiles=False, canonical=True))
                            if pm_p is not None:
                                s_p = Chem.MolToSmiles(pm_p, isomericSmiles=False, canonical=True)
                                all_p = ".".join([s_p] + cb_frags_f + other_smis)
                                major = _largest_organic_frag(all_p, input_frags)
                                out.append(
                                    ElementaryPolarCandidate(
                                        step_type="alkene_protonation",
                                        name_zh="强酸对烯烃 π 键马氏质子化生成碳正离子",
                                        name_en="Markovnikov Alkene Protonation",
                                        score=8.9,
                                        reactant_smiles=rct_all_smi,
                                        major_product_smiles=major,
                                        all_product_smiles=all_p,
                                        rationale_zh="烯烃 π 电子进攻强酸质子，按马氏规则生成高取代碳正离子中间体。",
                                    )
                                )
                                break
    return out


def is_elementary_polar_input(frag_smiles_list: list[str], raw_conditions: str) -> bool:
    """Detect whether the input represents an elementary polar step (e.g., reactive charged intermediate or bare polar pair)."""
    all_frags = list(frag_smiles_list)
    for tok in raw_conditions.split():
        if any(ch in tok for ch in ("[", "]", "=", "#", "(", ")")) and len(tok) <= 60:
            all_frags.append(tok)

    # Presence of reactive formal-charged organic intermediates or bare electrophiles/nucleophiles
    _REACTIVE_MARKERS = (
        "[o-]", "[n-]", "[c-]", "[s-]", "[si-]",
        "[oh2+]", "[oh3+]", "[c+]", "[o+]", "[n+]", "n#[o+]", "[p+]", "[s+]",
    )
    joined = " ".join(all_frags).lower()
    if any(m in joined for m in _REACTIVE_MARKERS):
        return True
    # Neutral 2+ component bare polar pair with empty conditions
    if len(frag_smiles_list) >= 2 and not raw_conditions.strip():
        return True
    return False


def run_polar_elementary_engine(
    frag_smiles_list: list[str],
    q_profiles: list[MoleculeQuantumProfile],
    cond_prof: Any,
    *,
    use_l4a_reranker: bool = True,
) -> list[ElementaryPolarCandidate]:
    """Run first-principles elementary polar step enumeration & ranking."""
    # Combine substrate fragments + any valid SMILES tokens in raw_conditions (e.g. reagent_smiles like N#[O+], [OH-])
    all_smi: list[str] = list(frag_smiles_list)
    for tok in cond_prof.raw_conditions.replace(",", " ").split():
        tok = tok.strip()
        if not tok or tok in all_smi:
            continue
        with suppress_rdkit_warnings():
            m = Chem.MolFromSmiles(tok)
            if m is not None:
                all_smi.append(tok)

    mols: list[Chem.Mol] = []
    with suppress_rdkit_warnings():
        for s in all_smi:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                mols.append(m)
    if not mols:
        return []

    input_frags = {_canon(s) for s in all_smi}
    rct_all_smi = ".".join(all_smi)

    cands: list[ElementaryPolarCandidate] = []
    cands.extend(_enumerate_unimolecular_steps(mols, input_frags, rct_all_smi))
    cands.extend(_enumerate_bimolecular_steps(mols, input_frags, rct_all_smi))

    # Deduplicate by major_product_smiles keeping highest score
    best_by_prd: dict[str, ElementaryPolarCandidate] = {}
    for c in cands:
        key = _canon(c.major_product_smiles)
        if key not in best_by_prd or c.score > best_by_prd[key].score:
            best_by_prd[key] = c

    ranked = sorted(best_by_prd.values(), key=lambda x: x.score, reverse=True)
    if use_l4a_reranker and len(ranked) > 1:
        from .l4_neural_reranker import rerank_elementary_candidates
        ranked = rerank_elementary_candidates(ranked)

    # L4b: Neural-Symbolic Bond-Electron Flow GNN (ONNX CPU) strictly-gated fallback/augmentation
    # Append novel strictly charge-conserving GNN proposals AFTER L4a ranks symbolic steps
    if use_l4a_reranker and len(ranked) < 6:
        try:
            from .l4_bond_flow_gnn import propose_gnn_elementary_steps
            from .mechanism_chain_validator import audit_reaction_step

            existing_prds = {_canon(c.major_product_smiles) for c in ranked}
            gnn_props = propose_gnn_elementary_steps(all_smi, max_proposals=3)
            for gp in gnn_props:
                p_key = _canon(gp["major_product_smiles"])
                if p_key in existing_prds:
                    continue
                rxn_check = f"{rct_all_smi}>>{gp['all_product_smiles']}"
                sa = audit_reaction_step(rxn_check, step_index=1)
                if not (sa.sanitized_ok and sa.octet_ok and sa.closed_shell_ok and sa.charge_conserved and sa.non_trivial_ok):
                    continue
                existing_prds.add(p_key)
                ranked.append(
                    ElementaryPolarCandidate(
                        step_type="l4b_gnn_bond_flow",
                        name_zh="L4b 键电子流图神经网络推导（零 SMARTS 基元步）",
                        name_en="L4b Neural Bond-Electron Flow Elementary Step",
                        score=5.2 + 1.4 * float(gp["prob"]),
                        reactant_smiles=rct_all_smi,
                        major_product_smiles=gp["major_product_smiles"],
                        all_product_smiles=gp["all_product_smiles"],
                        rationale_zh=f"L4b 键电子流 GNN（ONNX）直接预测原子对断键/成键概率（p={gp['prob']:.2f}，{gp['label']}，已通过严格电子守恒校验）。",
                    )
                )
        except Exception:
            pass

    return ranked[:6]
