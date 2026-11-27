"""Deterministic symbolic repair, stoichiometric auto-balancer, and RDKit MCS atom-mapper for elementary steps."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from rdkit import Chem
from rdkit.Chem import rdFMCS

from ..schema import StepSpec
from ..validator.gates import validate_step
from .arrow_infer import InferenceResult, infer_arrows_from_mapped_rxn
from .rdkit_utils import suppress_rdkit_warnings

_ALKALI_SPECTATORS_Z = frozenset({3, 11, 19, 37, 55, 12, 20})

# (delta_heavy_tuple, delta_h, delta_q) -> SMILES to add to the deficient side
# delta = product - reactant; positive delta means reactant is missing that species.
_SMALL_BALANCE_SPECIES: dict[tuple[tuple[tuple[int, int], ...], int, int], str] = {
    ((), 1, 1): "[H+]",
    ((), 1, -1): "[H-]",
    ((), 1, 0): "[H]",
    ((), 2, 0): "[H][H]",
    (((8, 1),), 2, 0): "O",
    (((8, 1),), 1, -1): "[OH-]",
    (((8, 1),), 3, 1): "[OH3+]",
    (((7, 1),), 3, 0): "N",
    (((7, 1),), 4, 1): "[NH4+]",
    (((7, 1),), 2, -1): "[NH2-]",
    (((9, 1),), 0, -1): "[F-]",
    (((9, 1),), 1, 0): "F",
    (((17, 1),), 0, -1): "[Cl-]",
    (((17, 1),), 1, 0): "Cl",
    (((35, 1),), 0, -1): "[Br-]",
    (((35, 1),), 1, 0): "Br",
    (((53, 1),), 0, -1): "[I-]",
    (((53, 1),), 1, 0): "I",
    (((7, 2),), 0, 0): "N#N",
    (((6, 1), (8, 2)), 0, 0): "O=C=O",
    (((8, 2), (16, 1)), 0, 0): "O=S=O",
    (((6, 1), (7, 1)), 0, -1): "[C-]#N",
    (((6, 1), (7, 1)), 1, 0): "C#N",
    (((6, 1), (8, 1)), 3, -1): "C[O-]",
    (((6, 1), (8, 1)), 4, 0): "CO",
    (((6, 2), (8, 1)), 5, -1): "CC[O-]",
    (((6, 2), (8, 1)), 6, 0): "CCO",
}


_STD_MAX_VALENCE: dict[int, int] = {
    5: 4,  # B
    6: 4,  # C
    7: 4,  # N (N+ can be 4)
    8: 3,  # O (O+ can be 3)
    9: 1,  # F
    15: 5, # P
    16: 6, # S
    17: 1, # Cl
    35: 1, # Br
    53: 1, # I
}


def _fix_explicit_h_overvalence(side_smi: str) -> str:
    """Repair classic LLM SMILES bugs:
    1) '[CH:3](C)(C)[H:6]' where explicit H is double-counted on C/N/O;
    2) pentavalent nitro '-[N+:10](=[O:11])=[O:12]' or '-N(=O)=O' -> '-[N+:10](=[O:11])[O-:12]';
    3) bonded protonated hydroxyl 'C-[OH3+]' -> 'C-[OH2+]'.
    """
    if not side_smi or Chem.MolFromSmiles(side_smi) is not None:
        return side_smi
    mol = Chem.MolFromSmiles(side_smi, sanitize=False)
    if mol is None:
        return side_smi

    changed = False
    for atom in mol.GetAtoms():
        z = int(atom.GetAtomicNum())
        if z == 1:
            continue
        bo_sum = sum(int(round(b.GetBondTypeAsDouble())) for b in atom.GetBonds())
        expl_h_bracket = int(atom.GetNumExplicitHs())
        q = int(atom.GetFormalCharge())

        # Case A: Pentavalent nitro group (R-N(=O)=O or R-[N+](=O)=O) -> R-[N+](=O)[O-]
        if z == 7 and (bo_sum + expl_h_bracket) >= 5 and expl_h_bracket == 0:
            term_dbl_o = [
                b for b in atom.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(atom).GetAtomicNum() == 8
                and b.GetOtherAtom(atom).GetDegree() == 1
                and b.GetOtherAtom(atom).GetNumExplicitHs() == 0
                and b.GetOtherAtom(atom).GetFormalCharge() == 0
            ]
            if len(term_dbl_o) >= 2:
                b_fix = term_dbl_o[-1]
                o_fix = b_fix.GetOtherAtom(atom)
                b_fix.SetBondType(Chem.BondType.SINGLE)
                o_fix.SetFormalCharge(-1)
                atom.SetFormalCharge(1)
                changed = True
                continue

        # Case B: Bonded [OH3+] (e.g. R-[OH3+] -> R-[OH2+])
        if z == 8 and q == 1 and bo_sum >= 1 and (bo_sum + expl_h_bracket) > 3 and expl_h_bracket > 0:
            atom.SetNumExplicitHs(max(0, 3 - bo_sum))
            changed = True
            continue

        # Case B2: Trivalent neutral oxygen (e.g. C=[O:3][H:6] or R2[OH]) missing formal +1 charge
        if z == 8 and q == 0 and (bo_sum + expl_h_bracket) == 3:
            atom.SetFormalCharge(1)
            changed = True
            continue

        # Case B3: Tetravalent neutral nitrogen (e.g. R4[N] or R3[NH]) missing formal +1 charge
        if z == 7 and q == 0 and (bo_sum + expl_h_bracket) == 4:
            atom.SetFormalCharge(1)
            changed = True
            continue

        # Case C: Double-counted explicit H on C/N/O (e.g. [CH:3](C)(C)[H:6])
        if expl_h_bracket <= 0:
            continue
        bonded_h_cnt = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
        if bonded_h_cnt <= 0:
            continue
        max_v = _STD_MAX_VALENCE.get(z, 4)
        if z == 6:
            max_v = max(1, 4 - abs(q))
        elif z == 7:
            max_v = 4 if q > 0 else (2 if q < 0 else 3)
        elif z == 8:
            max_v = 3 if q > 0 else (1 if q < 0 else 2)
        excess = (bo_sum + expl_h_bracket) - max_v
        if excess > 0:
            new_h = max(0, expl_h_bracket - min(excess, bonded_h_cnt))
            if new_h != expl_h_bracket:
                atom.SetNumExplicitHs(new_h)
                changed = True

    if not changed:
        return side_smi
    try:
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=False)
    except Exception:
        return side_smi


def _fix_broken_aromatic_sigma_complex(side_smi: str) -> str:
    """Repair LLM Wheland/Meisenheimer σ-complexes written with lowercase aromatic 'c'
    in a 6-membered ring that has an sp3 attacked carbon and a charged ortho/para carbon
    (which causes RDKit 'Can't kekulize mol').
    """
    if not side_smi or Chem.MolFromSmiles(side_smi) is not None:
        return side_smi
    mol = Chem.MolFromSmiles(side_smi, sanitize=False)
    if mol is None:
        return side_smi

    try:
        Chem.GetSymmSSSR(mol)
    except Exception:
        return side_smi

    changed = False
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) != 6:
            continue
        ring_atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if not any(a.GetIsAromatic() for a in ring_atoms):
            continue

        # Identify the sp3 attacked atom (degree + explicit_h == 4 and no aromatic double bond needed)
        sp3_positions: list[int] = []
        for pos, a in enumerate(ring_atoms):
            if a.GetAtomicNum() == 6 and a.GetFormalCharge() == 0:
                total_nbr_h = a.GetDegree() + int(a.GetNumExplicitHs())
                if total_nbr_h == 4:
                    sp3_positions.append(pos)
        if len(sp3_positions) != 1:
            continue

        sp3_pos = sp3_positions[0]
        # Ordered 5-atom conjugated chain around the ring excluding sp3_pos:
        # chain[0] = ortho, chain[1] = meta, chain[2] = para, chain[3] = meta, chain[4] = ortho
        chain = [ring[(sp3_pos + 1 + k) % 6] for k in range(5)]
        charged_k = [
            k
            for k, idx in enumerate(chain)
            if mol.GetAtomWithIdx(idx).GetFormalCharge() in (1, -1)
        ]
        # Valid pentadienyl cation/anion charge sits at k in (0, 2, 4)
        valid_k = [k for k in charged_k if k in (0, 2, 4)]
        if len(valid_k) != 1:
            continue
        ck = valid_k[0]
        if ck == 0:
            dbl_pairs = ((chain[1], chain[2]), (chain[3], chain[4]))
        elif ck == 2:
            dbl_pairs = ((chain[0], chain[1]), (chain[3], chain[4]))
        else:
            dbl_pairs = ((chain[0], chain[1]), (chain[2], chain[3]))

        # De-aromatize this broken ring and set exact Kekule single/double bonds
        for idx in ring:
            mol.GetAtomWithIdx(idx).SetIsAromatic(False)
        for pos in range(6):
            u, v = ring[pos], ring[(pos + 1) % 6]
            b = mol.GetBondBetweenAtoms(u, v)
            if b is not None:
                b.SetIsAromatic(False)
                b.SetBondType(Chem.BondType.SINGLE)
        for u, v in dbl_pairs:
            b = mol.GetBondBetweenAtoms(u, v)
            if b is not None:
                b.SetBondType(Chem.BondType.DOUBLE)
        changed = True

    if not changed:
        return side_smi
    try:
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=False)
    except Exception:
        return side_smi


_CONDENSED_BRACKET_MAP: dict[str, str] = {
    "H3O+": "[OH3+]",
    "H2O": "[OH2]",
    "NH3": "[NH3]",
    "CH3CH2O-": "CC[O-]",
    "C2H5O-": "CC[O-]",
    "EtO-": "CC[O-]",
    "OEt-": "CC[O-]",
    "CH3O-": "C[O-]",
    "MeO-": "C[O-]",
    "OMe-": "C[O-]",
    "CH3CH2OH": "CCO",
    "C2H5OH": "CCO",
    "EtOH": "CCO",
    "CH3OH": "CO",
    "MeOH": "CO",
    "CH3I": "CI",
    "CH3Br": "CBr",
    "CH3Cl": "CCl",
    "CH3CH2Br": "CCBr",
    "CH3CH2Cl": "CCCl",
    "CH3CH2I": "CCI",
    "CH3COO-": "CC(=O)[O-]",
    "AcO-": "CC(=O)[O-]",
    "CH3COOH": "CC(=O)O",
    "AcOH": "CC(=O)O",
    "CH3NH2": "CN",
    "HSO4-": "OS(=O)(=O)[O-]",
    "H2SO4": "OS(=O)(=O)O",
    "NO2+": "O=[N+]=O",
    "HCN": "C#N",
    "CN-": "[C-]#N",
    "c1ccccc1": "c1ccccc1",
    "Ph": "c1ccccc1",
    "Me": "C",
    "Et": "CC",
}


_BARE_FRAGMENT_FORMULA_MAP: dict[str, str] = {
    "O3": "[O-][O+]=O",
    "H2O": "O",
    "H3O+": "[OH3+]",
    "OH-": "[OH-]",
    "H+": "[H+]",
    "H2": "[H][H]",
    "N2": "N#N",
    "O2": "O=O",
    "CO2": "O=C=O",
    "SO2": "O=S=O",
    "NH3": "N",
    "NH4+": "[NH4+]",
    "HCl": "Cl",
    "HBr": "Br",
    "HI": "I",
    "Br2": "BrBr",
    "Cl2": "ClCl",
    "I2": "II",
    "NO2+": "O=[N+]=O",
    "CN-": "[C-]#N",
    "HCN": "C#N",
}


def _expand_condensed_brackets(side: str) -> str:
    """Repair LLM quirks where multi-atom formulas or carbonyls are placed inside '[...]' brackets."""
    # Fix formal charge placed AFTER atom map number: '[CH:5+]' -> '[CH+:5]'
    side = re.sub(r"\[([^\[\]:]+):(\d+)([+-]\d*)\]", r"[\1\3:\2]", side)

    # Fix bare trailing 'H' outside a bracketed atom: '[O:2]H' -> '[OH:2]', '[OH:2]H' -> '[OH2:2]'
    def _merge_trailing_h(m: re.Match[str]) -> str:
        elem = m.group(1)
        h_part = m.group(2) or ""
        chg = m.group(3) or ""
        amap = m.group(4) or ""
        if not h_part:
            new_h = "H"
        elif h_part == "H":
            new_h = "H2"
        else:
            new_h = f"H{int(h_part[1:]) + 1}"
        return f"[{elem}{new_h}{chg}{amap}]"

    side = re.sub(
        r"\[([A-Za-z][a-z]?)(H\d*)?([+-]\d*)?(:\d+)?\]H(?![a-z0-9])",
        _merge_trailing_h,
        side,
    )

    # Fix [C(=O:5)] -> C(=[O:5]) and [C(=O)] -> C(=O)
    side = re.sub(
        r"\[C\(=O(?::(\d+))?\)\]",
        lambda m: f"C(=[O:{m.group(1)}])" if m.group(1) else "C(=O)",
        side,
    )
    # Fix radical dot typos inside brackets like [Br.:1] or [CH2.:3] -> [Br:1] / [CH2:3]
    side = re.sub(r"\[([A-Za-z0-9]+)\.(?=[+-]?(?::\d+)?\])", r"[\1", side)
    # Fix parenthesized ring closure digits like '[CH:4](3)' -> '[CH:4]3'
    side = re.sub(r"\(([1-9])\)", r"\1", side)

    def _repl_bracket(m: re.Match[str]) -> str:
        body = m.group(1)
        map_suffix = m.group(2) or ""
        if body in _CONDENSED_BRACKET_MAP:
            repl = _CONDENSED_BRACKET_MAP[body]
            # Attach map number to trailing charged/hetero atom if single-atom map was intended
            if map_suffix and repl.endswith("]"):
                return repl[:-1] + map_suffix + "]"
            return repl
        # Generic unwrapping for long formula-inside-brackets like [CH3CH2OC(=O)C1C(=O)CCC1]
        if len(body) >= 6 and any(ch in body for ch in ("(", "1", "2")) and not body.startswith("C@"):
            unwrapped = re.sub(r"CH[1-3]", "C", body)
            if Chem.MolFromSmiles(unwrapped) is not None:
                return unwrapped
        return m.group(0)

    side = re.sub(r"\[([^\]\[:]+)(:[0-9]+)?\]", _repl_bracket, side)

    # Also unwrap whole-fragment outer brackets and normalize bare inorganic formulas like 'O3' / 'H2O'
    fixed_frags: list[str] = []
    for frag in side.split("."):
        if frag in _BARE_FRAGMENT_FORMULA_MAP and Chem.MolFromSmiles(frag) is None:
            fixed_frags.append(_BARE_FRAGMENT_FORMULA_MAP[frag])
            continue
        if frag.startswith("[") and frag.endswith("]") and len(frag) >= 8 and Chem.MolFromSmiles(frag) is None:
            inner = frag[1:-1]
            unwrapped = re.sub(r"CH[1-3](?![+-:\]])", "C", inner)
            if Chem.MolFromSmiles(unwrapped) is not None:
                fixed_frags.append(unwrapped)
                continue
        fixed_frags.append(frag)
    return ".".join(fixed_frags)


def sanitize_rxn_smiles(raw: str) -> str:
    """Clean common LLM / user formatting quirks into standard RDKit reaction SMILES."""
    s = raw.strip().strip("`").strip()
    if not s:
        return ""
    # Normalize unicode / ASCII reaction arrows to '>>'
    if ">>" not in s:
        s = re.sub(r"\s*(?:⟶|→|=>|->)\s*", ">>", s, count=1)
    if ">>" not in s:
        return s

    lhs, rhs = s.split(">>", 1)

    def _clean_side(side: str) -> str:
        # Replace equation ' + ' with '.' while preserving charges like [OH-], [H+], [N+]
        side = re.sub(r"\s+\+\s+", ".", side.strip())
        side = re.sub(r"\s+", "", side)
        side = _expand_condensed_brackets(side)
        # Strip trailing/leading dots
        side = re.sub(r"\.{2,}", ".", side).strip(".")
        side = _fix_explicit_h_overvalence(side)
        side = _fix_broken_aromatic_sigma_complex(side)
        return side

    return f"{_clean_side(lhs)}>>{_clean_side(rhs)}"


def _heavy_counter(mol: Chem.Mol) -> Counter[int]:
    return Counter(int(a.GetAtomicNum()) for a in mol.GetAtoms() if a.GetAtomicNum() != 1)


def _total_h(mol: Chem.Mol) -> int:
    return sum(
        (1 if a.GetAtomicNum() == 1 else int(a.GetTotalNumHs(includeNeighbors=False)))
        for a in mol.GetAtoms()
    )


def _total_q(mol: Chem.Mol) -> int:
    return sum(int(a.GetFormalCharge()) for a in mol.GetAtoms())


def _strip_unbalanced_alkali_spectators(r_smi: str, p_smi: str) -> tuple[str, str]:
    """Remove lone disconnected alkali/alkaline-earth spectator ions ([Na+], [K+], etc.) when unbalanced."""
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        return r_smi, p_smi

    r_frags = list(Chem.GetMolFrags(r_mol, asMols=True, sanitizeFrags=False))
    p_frags = list(Chem.GetMolFrags(p_mol, asMols=True, sanitizeFrags=False))

    def _is_lone_alkali(f: Chem.Mol) -> bool:
        return f.GetNumAtoms() == 1 and int(f.GetAtomWithIdx(0).GetAtomicNum()) in _ALKALI_SPECTATORS_Z

    r_keep = [f for f in r_frags if not _is_lone_alkali(f)]
    p_keep = [f for f in p_frags if not _is_lone_alkali(f)]
    if not r_keep or not p_keep:
        return r_smi, p_smi
    if len(r_keep) == len(r_frags) and len(p_keep) == len(p_frags):
        return r_smi, p_smi

    nr = ".".join(Chem.MolToSmiles(f, isomericSmiles=True, canonical=False) for f in r_keep)
    np = ".".join(Chem.MolToSmiles(f, isomericSmiles=True, canonical=False) for f in p_keep)
    return nr, np


def _auto_balance_stoichiometry(r_smi: str, p_smi: str) -> tuple[str, str]:
    """Attempt deterministic 1-species stoichiometric balancing for missing H+, OH-, H2O, X-, CO2, N2, etc."""
    r_smi, p_smi = _strip_unbalanced_alkali_spectators(r_smi, p_smi)
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        return r_smi, p_smi

    r_hc = _heavy_counter(r_mol)
    p_hc = _heavy_counter(p_mol)
    dh = _total_h(p_mol) - _total_h(r_mol)
    dq = _total_q(p_mol) - _total_q(r_mol)

    if r_hc == p_hc and dh == 0 and dq == 0:
        return r_smi, p_smi

    all_z = sorted(set(r_hc.keys()) | set(p_hc.keys()))
    pos_diff = [(z, p_hc[z] - r_hc[z]) for z in all_z if p_hc[z] > r_hc[z]]
    neg_diff = [(z, r_hc[z] - p_hc[z]) for z in all_z if r_hc[z] > p_hc[z]]

    # Case 1: Product has extra atoms/H/Q -> add missing species to reactant side
    if not neg_diff:
        key = (tuple(pos_diff), dh, dq)
        add_smi = _SMALL_BALANCE_SPECIES.get(key)
        if add_smi:
            return f"{r_smi}.{add_smi}", p_smi

    # Case 2: Reactant has extra atoms/H/Q -> add missing species to product side
    if not pos_diff:
        key = (tuple(neg_diff), -dh, -dq)
        add_smi = _SMALL_BALANCE_SPECIES.get(key)
        if add_smi:
            return r_smi, f"{p_smi}.{add_smi}"

    # Case 3: Missing H2O on one side + H+ difference -> e.g. protonated dehydration where OH- vs H2O mismatch
    # Check 2-step balance: e.g. reactant missing [H+] AND product missing [OH-] is just reactant missing H2O (already covered).
    return r_smi, p_smi


def _clear_maps(mol: Chem.Mol) -> Chem.Mol:
    copy = Chem.Mol(mol)
    for a in copy.GetAtoms():
        a.SetAtomMapNum(0)
    return copy


def _unmapped_explicit_h_folded(mol: Chem.Mol) -> Chem.Mol:
    """Fold explicit Hs bonded to heavy atoms back into implicit H counts without noisy RDKit warnings."""
    rw = Chem.RWMol(mol)
    remove_idxs: list[int] = []
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetDegree() == 1 and atom.GetIsotope() == 0:
            nbr = atom.GetNeighbors()[0]
            if nbr.GetAtomicNum() != 1:
                remove_idxs.append(atom.GetIdx())
    if not remove_idxs:
        return mol
    for idx in sorted(remove_idxs, reverse=True):
        h_atom = rw.GetAtomWithIdx(idx)
        nbr_idx = h_atom.GetNeighbors()[0].GetIdx()
        cur_expl = int(rw.GetAtomWithIdx(nbr_idx).GetNumExplicitHs())
        rw.RemoveAtom(idx)
        new_nbr_idx = nbr_idx - 1 if idx < nbr_idx else nbr_idx
        rw.GetAtomWithIdx(new_nbr_idx).SetNumExplicitHs(cur_expl + 1)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return mol


def auto_map_reaction(r_smi: str, p_smi: str, *, preserve_existing: bool = True) -> str | None:
    """Deterministically build a clean 1-to-1 heavy-atom mapping via existing valid maps + RDKit MCS."""
    r_mol_raw = Chem.MolFromSmiles(r_smi)
    p_mol_raw = Chem.MolFromSmiles(p_smi)
    if r_mol_raw is None or p_mol_raw is None:
        return None

    r_mol = Chem.Mol(r_mol_raw)
    p_mol = Chem.Mol(p_mol_raw)

    # Fold non-standalone Hs so we cleanly map heavy atoms first (arrow_infer materializes reacting Hs)
    if not preserve_existing:
        for a in r_mol.GetAtoms():
            a.SetAtomMapNum(0)
        for a in p_mol.GetAtoms():
            a.SetAtomMapNum(0)
    r_mol = _unmapped_explicit_h_folded(r_mol)
    p_mol = _unmapped_explicit_h_folded(p_mol)

    if _heavy_counter(r_mol) != _heavy_counter(p_mol):
        return None
    if _total_h(r_mol) != _total_h(p_mol) or _total_q(r_mol) != _total_q(p_mol):
        return None

    r_heavy = [a.GetIdx() for a in r_mol.GetAtoms() if a.GetAtomicNum() != 1]
    p_heavy = [a.GetIdx() for a in p_mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(r_heavy) != len(p_heavy):
        return None

    paired_r_to_p: dict[int, int] = {}
    used_p: set[int] = set()

    # Step 1: Preserve valid non-duplicate existing heavy atom map pairs if requested
    if preserve_existing:
        r_by_map: dict[int, list[int]] = {}
        p_by_map: dict[int, list[int]] = {}
        for idx in r_heavy:
            m = r_mol.GetAtomWithIdx(idx).GetAtomMapNum()
            if m > 0:
                r_by_map.setdefault(m, []).append(idx)
        for idx in p_heavy:
            m = p_mol.GetAtomWithIdx(idx).GetAtomMapNum()
            if m > 0:
                p_by_map.setdefault(m, []).append(idx)

        for m, r_idxs in r_by_map.items():
            p_idxs = p_by_map.get(m, [])
            if len(r_idxs) == 1 and len(p_idxs) == 1:
                ri, pi = r_idxs[0], p_idxs[0]
                if r_mol.GetAtomWithIdx(ri).GetAtomicNum() == p_mol.GetAtomWithIdx(pi).GetAtomicNum():
                    paired_r_to_p[ri] = pi
                    used_p.add(pi)

    # Step 2: Iterative fragment-level MCS matching for unmapped heavy atoms
    rem_r = [i for i in r_heavy if i not in paired_r_to_p]
    rem_p = [i for i in p_heavy if i not in used_p]

    if rem_r:
        r_clean = _clear_maps(r_mol)
        p_clean = _clear_maps(p_mol)

        # Build induced sub-molecules or fragment pairs for MCS
        r_frags_idx = Chem.GetMolFrags(r_clean, asMols=False)
        p_frags_idx = Chem.GetMolFrags(p_clean, asMols=False)

        # Sort fragments largest-first so main organic scaffolds align first
        r_frag_mols = [
            (idxs, Chem.PathToSubmol(r_clean, [b.GetIdx() for b in r_clean.GetBonds() if b.GetBeginAtomIdx() in idxs and b.GetEndAtomIdx() in idxs], atomMap={})
             if len(idxs) > 1 else None)
            for idxs in sorted(r_frags_idx, key=len, reverse=True)
        ]

        # Run global MCS on whole molecules first (ignoring already paired atoms via scoring)
        try:
            mcs = rdFMCS.FindMCS(
                [r_clean, p_clean],
                atomCompare=rdFMCS.AtomCompare.CompareElements,
                bondCompare=rdFMCS.BondCompare.CompareAny,
                ringMatchesRingOnly=False,
                completeRingsOnly=False,
                timeout=1,
            )
            if mcs and mcs.numAtoms >= 2 and mcs.smartsString:
                # Relax bond-order tokens in MCS SMARTS to any-bond '~' so pi-bond shifts (e.g. Diels-Alder,
                # enolate, Cope/Claisen) can align the carbon skeleton with zero H-count distortion.
                relaxed_smarts = re.sub(r"(?<!\[)[=#:-](?:,[=#:-])*(?![0-9+-]*\])", "~", mcs.smartsString)
                patt = Chem.MolFromSmarts(relaxed_smarts) or Chem.MolFromSmarts(mcs.smartsString)
                if patt is not None:
                    r_matches = r_clean.GetSubstructMatches(patt, uniquify=True)
                    p_matches = p_clean.GetSubstructMatches(patt, uniquify=False)
                    # Pick the match pair with maximum compatibility with already-paired atoms and H-count preservation
                    best_score = -10**9
                    best_pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None
                    for rm in r_matches[:12]:
                        for pm in p_matches[:32]:
                            conflict = False
                            compat = 0
                            same_deg = 0
                            h_diff_sum = 0
                            q_same = 0
                            for ri, pi in zip(rm, pm):
                                if ri in paired_r_to_p:
                                    if paired_r_to_p[ri] != pi:
                                        conflict = True
                                        break
                                    compat += 3
                                elif pi in used_p:
                                    conflict = True
                                    break
                                ra = r_mol.GetAtomWithIdx(ri)
                                pa = p_mol.GetAtomWithIdx(pi)
                                if ra.GetAtomicNum() != pa.GetAtomicNum():
                                    conflict = True
                                    break
                                if ra.GetDegree() == pa.GetDegree():
                                    same_deg += 1
                                h_diff_sum += abs(ra.GetTotalNumHs() - pa.GetTotalNumHs())
                                if ra.GetFormalCharge() == pa.GetFormalCharge():
                                    q_same += 1
                            if conflict:
                                continue
                            sc = compat * 20 - h_diff_sum * 12 + same_deg * 2 + q_same
                            if sc > best_score:
                                best_score = sc
                                best_pair = (rm, pm)
                    if best_pair is not None:
                        for ri, pi in zip(*best_pair):
                            if ri not in paired_r_to_p and pi not in used_p:
                                if r_mol.GetAtomWithIdx(ri).GetAtomicNum() != 1:
                                    paired_r_to_p[ri] = pi
                                    used_p.add(pi)
        except Exception:
            pass

    # Step 3: Graph-neighborhood greedy propagation + element-wise fallback for remaining heavy atoms
    for _ in range(len(r_heavy) + 1):
        rem_r = [i for i in r_heavy if i not in paired_r_to_p]
        rem_p = [i for i in p_heavy if i not in used_p]
        if not rem_r:
            break
        best_choice: tuple[int, int, int] | None = None  # (score, ri, pi)
        for ri in rem_r:
            ra = r_mol.GetAtomWithIdx(ri)
            rz = ra.GetAtomicNum()
            r_mapped_nbrs = {paired_r_to_p[nb.GetIdx()] for nb in ra.GetNeighbors() if nb.GetIdx() in paired_r_to_p}
            for pi in rem_p:
                pa = p_mol.GetAtomWithIdx(pi)
                if pa.GetAtomicNum() != rz:
                    continue
                p_nbrs = {nb.GetIdx() for nb in pa.GetNeighbors()}
                shared_nbrs = len(r_mapped_nbrs & p_nbrs)
                same_h = 1 if ra.GetTotalNumHs() == pa.GetTotalNumHs() else 0
                same_q = 1 if ra.GetFormalCharge() == pa.GetFormalCharge() else 0
                same_ring = 1 if ra.IsInRing() == pa.IsInRing() else 0
                sc = shared_nbrs * 20 + same_ring * 4 + same_h * 2 + same_q
                if best_choice is None or sc > best_choice[0]:
                    best_choice = (sc, ri, pi)
        if best_choice is None:
            return None
        _, ri, pi = best_choice
        paired_r_to_p[ri] = pi
        used_p.add(pi)

    if len(paired_r_to_p) != len(r_heavy):
        return None

    # Assign clean sequential map numbers 1..N to heavy atoms; clear stale H maps so arrow_infer materializes cleanly
    for a in r_mol.GetAtoms():
        a.SetAtomMapNum(0)
    for a in p_mol.GetAtoms():
        a.SetAtomMapNum(0)

    next_map = 1
    for ri in sorted(paired_r_to_p.keys()):
        pi = paired_r_to_p[ri]
        r_mol.GetAtomWithIdx(ri).SetAtomMapNum(next_map)
        p_mol.GetAtomWithIdx(pi).SetAtomMapNum(next_map)
        next_map += 1

    r_mol, p_mol, next_map = _materialize_free_h_pairs(r_mol, p_mol, next_map)
    out_r = Chem.MolToSmiles(r_mol, isomericSmiles=True, canonical=False)
    out_p = Chem.MolToSmiles(p_mol, isomericSmiles=True, canonical=False)
    return f"{out_r}>>{out_p}"


def _attach_mapped_explicit_h(rw: Chem.RWMol, heavy_idx: int, map_num: int) -> None:
    """Detach 1 implicit/explicit H from ``heavy_idx`` and attach explicit ``[H:map_num]``."""
    h_parent = rw.GetAtomWithIdx(heavy_idx)
    cur_expl = int(h_parent.GetNumExplicitHs())
    if cur_expl > 0:
        h_parent.SetNumExplicitHs(cur_expl - 1)
    h_parent.SetNoImplicit(True)
    h_new = Chem.Atom(1)
    h_new.SetAtomMapNum(map_num)
    h_new.SetNoImplicit(True)
    h_idx = rw.AddAtom(h_new)
    rw.AddBond(heavy_idx, h_idx, Chem.BondType.SINGLE)


def _materialize_free_h_pairs(
    r_mol: Chem.Mol,
    p_mol: Chem.Mol,
    next_map: int,
) -> tuple[Chem.Mol, Chem.Mol, int]:
    """Map unmapped standalone/diatomic Hs (e.g. [H][H], [H+], [H-]) onto reacting heavy atoms whose H-count changed."""
    r_free_h = [a.GetIdx() for a in r_mol.GetAtoms() if a.GetAtomicNum() == 1 and a.GetAtomMapNum() == 0]
    p_free_h = [a.GetIdx() for a in p_mol.GetAtoms() if a.GetAtomicNum() == 1 and a.GetAtomMapNum() == 0]
    if not r_free_h and not p_free_h:
        return r_mol, p_mol, next_map

    r_rw = Chem.RWMol(r_mol)
    p_rw = Chem.RWMol(p_mol)

    # First pair free Hs directly across sides if both have free Hs
    direct = min(len(r_free_h), len(p_free_h))
    for i in range(direct):
        r_rw.GetAtomWithIdx(r_free_h[i]).SetAtomMapNum(next_map)
        p_rw.GetAtomWithIdx(p_free_h[i]).SetAtomMapNum(next_map)
        next_map += 1

    rem_r_h = r_free_h[direct:]
    rem_p_h = p_free_h[direct:]

    # Build heavy-atom map -> (r_idx, p_idx, r_h_count, p_h_count)
    r_by_map = {a.GetAtomMapNum(): a.GetIdx() for a in r_rw.GetAtoms() if a.GetAtomicNum() != 1 and a.GetAtomMapNum() > 0}
    p_by_map = {a.GetAtomMapNum(): a.GetIdx() for a in p_rw.GetAtoms() if a.GetAtomicNum() != 1 and a.GetAtomMapNum() > 0}

    if rem_r_h:
        # Reactant has extra free Hs (e.g. H2 hydrogenation / hydrogenolysis) -> attach to product heavy atoms that gained H
        gainers: list[int] = []
        for m in sorted(r_by_map.keys()):
            if m not in p_by_map:
                continue
            rh = int(r_rw.GetAtomWithIdx(r_by_map[m]).GetTotalNumHs(includeNeighbors=False))
            ph = int(p_rw.GetAtomWithIdx(p_by_map[m]).GetTotalNumHs(includeNeighbors=False))
            if ph > rh:
                gainers.extend([p_by_map[m]] * (ph - rh))
        if len(gainers) >= len(rem_r_h):
            # Convert remaining implicit Hs on each targeted gainer to explicit count before detaching
            for p_idx in set(gainers[: len(rem_r_h)]):
                pa = p_rw.GetAtomWithIdx(p_idx)
                pa.SetNumExplicitHs(int(pa.GetTotalNumHs(includeNeighbors=False)))
            for h_idx, p_idx in zip(rem_r_h, gainers[: len(rem_r_h)]):
                r_rw.GetAtomWithIdx(h_idx).SetAtomMapNum(next_map)
                _attach_mapped_explicit_h(p_rw, p_idx, next_map)
                next_map += 1

    if rem_p_h:
        # Product has extra free Hs (e.g. alcohol dehydrogenation -> H2) -> attach to reactant heavy atoms that lost H
        losers: list[int] = []
        for m in sorted(r_by_map.keys()):
            if m not in p_by_map:
                continue
            rh = int(r_rw.GetAtomWithIdx(r_by_map[m]).GetTotalNumHs(includeNeighbors=False))
            ph = int(p_rw.GetAtomWithIdx(p_by_map[m]).GetTotalNumHs(includeNeighbors=False))
            if rh > ph:
                losers.extend([r_by_map[m]] * (rh - ph))
        if len(losers) >= len(rem_p_h):
            for r_idx in set(losers[: len(rem_p_h)]):
                ra = r_rw.GetAtomWithIdx(r_idx)
                ra.SetNumExplicitHs(int(ra.GetTotalNumHs(includeNeighbors=False)))
            for h_idx, r_idx in zip(rem_p_h, losers[: len(rem_p_h)]):
                p_rw.GetAtomWithIdx(h_idx).SetAtomMapNum(next_map)
                _attach_mapped_explicit_h(r_rw, r_idx, next_map)
                next_map += 1

    try:
        out_r = r_rw.GetMol()
        out_p = p_rw.GetMol()
        Chem.SanitizeMol(out_r)
        Chem.SanitizeMol(out_p)
        return out_r, out_p, next_map
    except Exception:
        return r_mol, p_mol, next_map


def _reverse_reactant_fragments(rxn: str) -> str | None:
    if ">>" not in rxn:
        return None
    lhs, rhs = rxn.split(">>", 1)
    parts = [p for p in lhs.split(".") if p]
    if len(parts) < 2:
        return None
    rev = ".".join(reversed(parts))
    return f"{rev}>>{rhs}" if rev != lhs else None


def _swap_symmetric_unmapped_bond_pair(rxn: str) -> str | None:
    """For cycloadditions with a symmetric 2-atom fragment (e.g. C=C), try flipping its two atom maps to untwist arrows."""
    if ">>" not in rxn:
        return None
    lhs, rhs = rxn.split(">>", 1)
    r_mol = Chem.MolFromSmiles(lhs)
    if r_mol is None:
        return None
    frags = Chem.GetMolFrags(r_mol, asMols=False)
    for f in frags:
        heavy = [i for i in f if r_mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
        if len(heavy) == 2:
            a0, a1 = r_mol.GetAtomWithIdx(heavy[0]), r_mol.GetAtomWithIdx(heavy[1])
            if a0.GetAtomicNum() == a1.GetAtomicNum() and a0.GetTotalNumHs() == a1.GetTotalNumHs():
                m0, m1 = a0.GetAtomMapNum(), a1.GetAtomMapNum()
                if m0 > 0 and m1 > 0:
                    a0.SetAtomMapNum(m1)
                    a1.SetAtomMapNum(m0)
                    return f"{Chem.MolToSmiles(r_mol, isomericSmiles=True, canonical=False)}>>{rhs}"
    return None


def _canonical_layout_variant(rxn: str) -> str | None:
    """Produce a canonical atom-traversal SMILES variant to help RDKit CoordGen pick a tighter 2D layout."""
    if ">>" not in rxn:
        return None
    lhs, rhs = rxn.split(">>", 1)
    r_mol = Chem.MolFromSmiles(lhs)
    p_mol = Chem.MolFromSmiles(rhs)
    if r_mol is None or p_mol is None:
        return None
    c_rxn = f"{Chem.MolToSmiles(r_mol, isomericSmiles=True, canonical=True)}>>{Chem.MolToSmiles(p_mol, isomericSmiles=True, canonical=True)}"
    return c_rxn if c_rxn != rxn else None


def generate_repaired_rxn_candidates(raw_rxn: str) -> list[str]:
    """Produce ordered candidate mapped_rxn strings from raw input (sanitized -> auto-balanced -> MCS-remapped)."""
    sanitized = sanitize_rxn_smiles(raw_rxn)
    if ">>" not in sanitized:
        return []

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(rxn: str | None) -> None:
        if rxn and ">>" in rxn and rxn not in seen:
            seen.add(rxn)
            candidates.append(rxn)

    # Candidate 1: As-is sanitized (fast path when LLM/user already gave exact valid mapping)
    _add(sanitized)

    lhs, rhs = sanitized.split(">>", 1)
    bal_lhs, bal_rhs = _auto_balance_stoichiometry(lhs, rhs)

    # Candidate 2: Balanced + preserve valid existing maps + fill missing maps via MCS
    c2 = auto_map_reaction(bal_lhs, bal_rhs, preserve_existing=True)
    _add(c2)

    # Candidate 3: Balanced + fresh RDKit MCS full remap (rescues duplicate/scrambled LLM map numbers)
    c3 = auto_map_reaction(bal_lhs, bal_rhs, preserve_existing=False)
    _add(c3)

    # Candidate 4–6: Layout/orientation variants (canonical traversal, untwist symmetric cycloaddition, reverse fragment order)
    base = c2 or c3 or sanitized
    _add(_canonical_layout_variant(base))
    _add(_swap_symmetric_unmapped_bond_pair(base))
    _add(_reverse_reactant_fragments(base))
    if base:
        swapped = _swap_symmetric_unmapped_bond_pair(base)
        if swapped:
            _add(_reverse_reactant_fragments(swapped))

    return candidates


@dataclass
class RepairedStepResult:
    ok: bool
    step_spec: StepSpec | None = None
    repaired_rxn: str = ""
    repair_method: str = ""
    diagnostics: list[str] | None = None


def _explain_smiles_parse_error(smi: str) -> str:
    """Return a concise RDKit valence/parse diagnostic for an invalid SMILES string."""
    raw = Chem.MolFromSmiles(smi, sanitize=False)
    if raw is None:
        return f"语法非法无法解析：{smi}"
    try:
        Chem.SanitizeMol(raw)
        return f"无法解析：{smi}"
    except Exception as exc:
        return f"{exc} ({smi})"


def _diagnose_stoichiometry(lhs: str, rhs: str) -> str | None:
    """Return an explicit stoichiometry or valence diagnostic if heavy atoms, H, or formal charge do not balance."""
    r_mol = Chem.MolFromSmiles(lhs)
    p_mol = Chem.MolFromSmiles(rhs)
    if r_mol is None:
        return f"反应物 SMILES 价态/语法错误：{_explain_smiles_parse_error(lhs)}"
    if p_mol is None:
        return f"产物 SMILES 价态/语法错误：{_explain_smiles_parse_error(rhs)}"
    r_hc = _heavy_counter(r_mol)
    p_hc = _heavy_counter(p_mol)
    dh = _total_h(p_mol) - _total_h(r_mol)
    dq = _total_q(p_mol) - _total_q(r_mol)
    parts: list[str] = []
    if r_hc != p_hc:
        pt = Chem.GetPeriodicTable()
        diffs = []
        for z in sorted(set(r_hc) | set(p_hc)):
            d = p_hc[z] - r_hc[z]
            if d != 0:
                diffs.append(f"{pt.GetElementSymbol(z)}:{d:+d}")
        parts.append("重原子不守恒(" + ", ".join(diffs) + ")")
    if dh != 0:
        parts.append(f"氢原子总数不守恒(delta_H={dh:+d})")
    if dq != 0:
        parts.append(f"总电荷不守恒(delta_Q={dq:+d})")
    return "；".join(parts) if parts else None


def _reroot_layout_variants(rxn: str, max_variants: int = 6) -> list[str]:
    """Generate deterministic alternative SMILES atom-traversal roots to rescue Gate-6 2D arrow span/collision."""
    if ">>" not in rxn:
        return []
    lhs, rhs = rxn.split(">>", 1)
    r_mol = Chem.MolFromSmiles(lhs)
    p_mol = Chem.MolFromSmiles(rhs)
    if r_mol is None or p_mol is None:
        return []
    n_r = r_mol.GetNumAtoms()
    if n_r < 3:
        return []
    out: list[str] = []
    step = max(1, n_r // (max_variants + 1))
    for root in range(step, n_r, step):
        try:
            r_alt = Chem.MolToSmiles(r_mol, isomericSmiles=True, canonical=True, rootedAtAtom=root)
            cand = f"{r_alt}>>{rhs}"
            if cand != rxn and cand not in out:
                out.append(cand)
                if len(out) >= max_variants:
                    break
        except Exception:
            continue
    return out


def count_arrow_components(step: StepSpec) -> int:
    """Count connected components of curved arrows sharing at least one atom-map number.

    Every genuine single elementary organic step forms exactly 1 connected electron-flow chain/cycle;
    >= 2 disconnected components proves multiple independent chemical events were crammed into one step.
    """
    arrows = step.arrows or []
    n = len(arrows)
    if n <= 1:
        return n
    atom_sets = [set(a.referenced_maps()) for a in arrows]
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if atom_sets[i] & atom_sets[j]:
                adj[i].add(j)
                adj[j].add(i)
    seen: set[int] = set()
    comps = 0
    for i in range(n):
        if i in seen:
            continue
        comps += 1
        stack = [i]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(adj[u] - seen)
    return comps


def check_step_arrow_simplicity(step: StepSpec, *, max_arrows: int = 4) -> str | None:
    """Reject overcrowded multi-event steps (e.g. 5–8 curved arrows or disconnected arrow chains)."""
    n_arrows = len(step.arrows or [])
    if n_arrows > max_arrows:
        return (
            f"[too_many_arrows] 本基元步包含 {n_arrows} 根弯箭头，超过单步清晰可读上限（最多 {max_arrows} 根，建议 1–3 根）！"
            "请将该步拆分为 2–3 个更简洁的独立基元步（例如先脱质子重芳构化、再质子化脱水消除、最后氧化脱氢），确保每步只画 1–3 根弯箭头。"
        )
    comps = count_arrow_components(step)
    if comps >= 2:
        return (
            f"[multi_event_step] 本基元步同时包含 {comps} 组互不相连的电子推动事件（共 {n_arrows} 根弯箭头），违反单步基元性！"
            "请拆分为多个顺序基元步，每步只完成 1 个连续电子流事件（1–3 根弯箭头）。"
        )
    if n_arrows == 4 and step.reaction_class == "polar":
        frag_cnt = len([p for p in step.reactants_smiles.split(".") if p.strip()])
        if frag_cnt >= 3:
            return (
                f"[too_many_arrows] 本极性基元步同时涉及 {frag_cnt} 个独立反应物分子且含 4 根弯箭头，过于拥挤！"
                "请拆分为两个清晰的双分子基元步（每步 1–3 根弯箭头）。"
            )
    return None


def repair_and_validate_step(
    raw_rxn: str,
    *,
    step_index: int = 1,
    title: str = "",
    conditions: str = "",
    description: str = "",
    run_visual_gate: bool = True,
    enforce_elementary_simplicity: bool = False,
    max_arrows: int = 4,
) -> RepairedStepResult:
    """Try sanitized, auto-balanced, MCS-remapped, and multi-root layout candidates until one passes all 6 Gates."""
    candidates = generate_repaired_rxn_candidates(raw_rxn)
    if not candidates:
        return RepairedStepResult(ok=False, diagnostics=["反应 SMILES 缺少 '>>' 分隔符或格式为空。"])

    sanitized = candidates[0]
    stoich_err: str | None = None
    if ">>" in sanitized:
        lhs, rhs = sanitized.split(">>", 1)
        bal_lhs, bal_rhs = _auto_balance_stoichiometry(lhs, rhs)
        stoich_err = _diagnose_stoichiometry(bal_lhs, bal_rhs)

    method_names = ["direct", "balanced_partial_map", "balanced_mcs_remap", "canonical_layout"]
    last_diags: list[str] = []
    simplicity_diag: str | None = None
    visual_rescue_seeds: list[str] = []
    with suppress_rdkit_warnings():
        for idx, cand in enumerate(candidates):
            method = method_names[idx] if idx < len(method_names) else f"cand_{idx}"
            inferred: InferenceResult = infer_arrows_from_mapped_rxn(
                cand,
                step_index=step_index,
                title=title,
                conditions=conditions,
            )
            if inferred.status != "IN_SCOPE" or inferred.step_spec is None:
                last_diags = [f"[{method}] 无法推导电子箭头：{inferred.reason}"]
                continue
            spec = inferred.step_spec.model_copy(
                update={"title": title or inferred.step_spec.title, "conditions": conditions, "description": description}
            )
            if enforce_elementary_simplicity:
                simp_err = check_step_arrow_simplicity(spec, max_arrows=max_arrows)
                if simp_err is not None:
                    simplicity_diag = simp_err
                    last_diags = [simp_err]
                    continue
            trace = validate_step(spec, balance_mode="strict", run_visual_gate=run_visual_gate)
            if trace.valid and not trace.blocked_for_publication:
                return RepairedStepResult(
                    ok=True,
                    step_spec=spec,
                    repaired_rxn=cand,
                    repair_method=method,
                    diagnostics=[],
                )
            if trace.valid and trace.blocked_for_publication and len(visual_rescue_seeds) < 2:
                visual_rescue_seeds.append(cand)
            last_diags = [f"[{method}] {d.code}: {d.message}" for d in trace.diagnostics]

        # Multi-root 2D layout rescue when Gates 1-5 passed chemically and only Gate 6 layout blocked
        for seed_rxn in visual_rescue_seeds:
            for alt_rxn in _reroot_layout_variants(seed_rxn, max_variants=8):
                inferred = infer_arrows_from_mapped_rxn(
                    alt_rxn,
                    step_index=step_index,
                    title=title,
                    conditions=conditions,
                )
                if inferred.status != "IN_SCOPE" or inferred.step_spec is None:
                    continue
                spec = inferred.step_spec.model_copy(
                    update={"title": title or inferred.step_spec.title, "conditions": conditions, "description": description}
                )
                if enforce_elementary_simplicity and check_step_arrow_simplicity(spec, max_arrows=max_arrows) is not None:
                    continue
                trace = validate_step(spec, balance_mode="strict", run_visual_gate=run_visual_gate)
                if trace.valid and not trace.blocked_for_publication:
                    return RepairedStepResult(
                        ok=True,
                        step_spec=spec,
                        repaired_rxn=alt_rxn,
                        repair_method="reroot_2d_layout",
                        diagnostics=[],
                    )

    if simplicity_diag:
        return RepairedStepResult(ok=False, diagnostics=[simplicity_diag])
    if stoich_err:
        last_diags = [f"[stoichiometry] {stoich_err}", *last_diags]
    return RepairedStepResult(ok=False, diagnostics=last_diags)
