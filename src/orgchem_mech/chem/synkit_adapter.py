"""Verified adapter isolating SynKit imports and lone-pair/EPD interoperability."""

from __future__ import annotations

from typing import Any

from rdkit import Chem

try:
    from synkit.IO.mol_to_graph import MolToGraph as _SynKitMolToGraph
except Exception:  # pragma: no cover - defensive fallback
    _SynKitMolToGraph = None

try:
    from synkit.IO.conversion import (
        ef_smirks_to_epd as _synkit_ef_smirks_to_epd,
        epd_to_ef_smirks as _synkit_epd_to_ef_smirks,
    )
except Exception:  # pragma: no cover - defensive fallback
    _synkit_ef_smirks_to_epd = None
    _synkit_epd_to_ef_smirks = None


def synkit_available() -> bool:
    """Return True if SynKit's MolToGraph chemistry helper is importable."""
    return _SynKitMolToGraph is not None


def _is_aromatic_pi_lone_pair_donor(atom: Chem.Atom) -> bool:
    """Detect aromatic heteroatoms whose lone pair is committed to the aromatic sextet.

    Only 5-membered aromatic heterocycles (pyrrole, N-methylpyrrole, indole,
    carbazole, furan, thiophene, pyrrolide) commit an sp2/p lone pair into a
    4n+2 sextet. 6-membered aromatic lactams (e.g. 2-pyridone) retain localized
    carbonyl-conjugated lone pairs rather than an aromatic 6pi pyrrole ring.
    """
    if not atom.GetIsAromatic():
        return False

    atomic_num = int(atom.GetAtomicNum())
    formal_charge = int(atom.GetFormalCharge())
    heavy_degree = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() != 1)
    total_h = int(atom.GetTotalNumHs(includeNeighbors=True))

    if atomic_num == 7:
        if not atom.IsInRingSize(5):
            return False
        aromatic_bonds = sum(1 for b in atom.GetBonds() if b.GetIsAromatic())
        if formal_charge <= 0 and aromatic_bonds >= 2:
            if total_h > 0 and heavy_degree == 2:
                return True
            if total_h == 0 and heavy_degree == 3:
                return True
            if formal_charge < 0 and heavy_degree <= 2:
                return True
        return False

    if atomic_num in {8, 16, 34, 52} and formal_charge <= 0 and heavy_degree <= 2:
        return bool(atom.IsInRingSize(5))
    return False


def is_singlet_sextet_diradical(atom: Chem.Atom) -> bool:
    """Return True when RDKit represents a closed-shell singlet carbene, nitrene, or halonium as rad=2."""
    if int(atom.GetNumRadicalElectrons()) != 2:
        return False
    z = int(atom.GetAtomicNum())
    q = int(atom.GetFormalCharge())
    if z in (6, 7) and q == 0:
        return True
    if z in (9, 17, 35, 53) and q == 1:
        return True
    return False


def estimate_lone_pairs(atom: Chem.Atom) -> int:
    """Estimate total lone pairs on an RDKit atom via SynKit when available."""
    singlet_pair = 1 if is_singlet_sextet_diradical(atom) else 0
    pt = Chem.GetPeriodicTable()
    ve = int(pt.GetNOuterElecs(atom.GetAtomicNum()))
    q = int(atom.GetFormalCharge())
    rad = 0 if singlet_pair else int(atom.GetNumRadicalElectrons())
    if atom.GetIsAromatic():
        bo_sum = float(atom.GetTotalValence() - atom.GetTotalNumHs(includeNeighbors=False))
    else:
        bo_sum = sum(float(b.GetBondTypeAsDouble()) for b in atom.GetBonds())
    non_nb_h = float(atom.GetTotalNumHs(includeNeighbors=False))
    nonbonding = ve - q - rad - bo_sum - non_nb_h
    exact_lp = max(0, int((nonbonding + 1e-8) // 2))
    if _SynKitMolToGraph is not None:
        return max(exact_lp, int(_SynKitMolToGraph.estimate_lone_pairs(atom)) + singlet_pair)
    return exact_lp


def estimate_available_lone_pairs(atom: Chem.Atom) -> int:
    """Estimate locally available lone pairs for nucleophilic / basic donation.

    Uses SynKit's ``MolToGraph.estimate_available_lone_pairs`` and ensures
    5-membered aromatic pi-sextet lone pairs (pyrrolic N, N-alkylpyrrole N,
    furan/thiophene pi-donating LP, pyrrolide pi-LP) cannot be consumed as
    localized pairs, while not falsely blocking 6-membered aromatic lactams
    (e.g. 2-pyridone).
    """
    total_lp = estimate_lone_pairs(atom)
    if total_lp <= 0:
        return 0
    if int(atom.GetFormalCharge()) > 0:
        return 0
    if is_singlet_sextet_diradical(atom):
        return total_lp

    if _is_aromatic_pi_lone_pair_donor(atom):
        synkit_avail = (
            int(_SynKitMolToGraph.estimate_available_lone_pairs(atom))
            if _SynKitMolToGraph is not None
            else total_lp
        )
        return max(0, min(synkit_avail, total_lp - 1))

    # 6-membered aromatic N (e.g., pyridine or 2-pyridone NH lactam resonance):
    if int(atom.GetAtomicNum()) == 7 and atom.GetIsAromatic() and not atom.IsInRingSize(5):
        return total_lp

    synkit_avail = (
        int(_SynKitMolToGraph.estimate_available_lone_pairs(atom))
        if _SynKitMolToGraph is not None
        else total_lp
    )
    return synkit_avail


def epd_to_ef_smirks(complete_aam: str, epd: list[list[Any]]) -> str:
    """Bridge to ``synkit.IO.conversion.epd_to_ef_smirks``."""
    if _synkit_epd_to_ef_smirks is None:  # pragma: no cover
        raise RuntimeError("synkit.IO.conversion.epd_to_ef_smirks is not available.")
    return _synkit_epd_to_ef_smirks(complete_aam, epd)


def ef_smirks_to_epd(
    ef_smirks: str,
    orbital_class: str | None = None,
    strict_bond_lookup: bool = True,
) -> dict[str, Any]:
    """Bridge to ``synkit.IO.conversion.ef_smirks_to_epd``."""
    if _synkit_ef_smirks_to_epd is None:  # pragma: no cover
        raise RuntimeError("synkit.IO.conversion.ef_smirks_to_epd is not available.")
    return _synkit_ef_smirks_to_epd(
        ef_smirks,
        orbital_class=orbital_class,
        strict_bond_lookup=strict_bond_lookup,
    )
