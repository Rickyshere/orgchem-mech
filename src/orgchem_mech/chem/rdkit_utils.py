"""RDKit utilities preserving explicit hydrogens, Kekule bond orders, and stereochemistry."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
import threading
from typing import Iterator

from rdkit import Chem, RDLogger


class SmilesParseError(ValueError):
    """Raised when RDKit cannot parse a SMILES string."""


_SUPPRESS_DEPTH = threading.local()


@contextmanager
def suppress_rdkit_warnings() -> Iterator[None]:
    """Temporarily silence non-fatal RDKit warnings during canonical normalization."""
    depth = getattr(_SUPPRESS_DEPTH, "depth", 0)
    if depth == 0:
        RDLogger.DisableLog("rdApp.warning")
    _SUPPRESS_DEPTH.depth = depth + 1
    try:
        yield
    finally:
        _SUPPRESS_DEPTH.depth = depth
        if depth == 0:
            RDLogger.EnableLog("rdApp.warning")


def default_valence_electrons(atomic_num: int) -> int:
    """Return outer-shell valence electron count for an atomic number."""
    pt = Chem.GetPeriodicTable()
    return int(pt.GetNOuterElecs(int(atomic_num)))


def parse_mapped_mol(smiles: str) -> tuple[Chem.Mol, bool]:
    """Parse dot-separated mapped SMILES while preserving explicit hydrogens.

    Returns ``(mol, kekulize_skipped)``.
    When standard Kekulization fails (e.g., unusual heteroaromatic intermediates),
    sanitization retries with ``SANITIZE_ALL ^ SANITIZE_KEKULIZE`` and sets
    ``kekulize_skipped=True``.
    """
    if not smiles or not smiles.strip():
        raise SmilesParseError("Empty SMILES string.")

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = False

    mol = Chem.MolFromSmiles(smiles.strip(), params)
    if mol is None:
        raise SmilesParseError(f"Failed to parse SMILES: {smiles!r}")

    kekulize_skipped = False
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
    except Chem.KekulizeException:
        kekulize_skipped = True
        mol = Chem.MolFromSmiles(smiles.strip(), params)
        if mol is None:
            raise SmilesParseError(f"Failed to re-parse SMILES: {smiles!r}")
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
    except Exception as exc:
        raise SmilesParseError(f"Sanitization failed for {smiles!r}: {exc}") from exc

    return mol, kekulize_skipped


def make_kekule_working_copy(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Return a copy with explicit integer single/double Kekule bond orders.

    Preserves aromatic flags via ``clearAromaticFlags=False`` so downstream
    checks can still identify aromatic heteroatoms (e.g., pyrrolic nitrogen).
    """
    copy = Chem.Mol(mol)
    try:
        Chem.Kekulize(copy, clearAromaticFlags=False)
        return copy, True
    except Exception:
        return copy, False


def sanitize_reconstructed_mol(rwmol: Chem.RWMol) -> tuple[Chem.Mol, bool]:
    """Sanitize an RWMol reconstructed from a LewisGraph.

    Falls back to skipping ``SANITIZE_KEKULIZE`` if aromatic Kekulization raises.
    """
    candidate = rwmol.GetMol()
    try:
        candidate.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(candidate)
        return candidate, False
    except Chem.KekulizeException:
        copy = Chem.Mol(rwmol.GetMol())
        copy.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            copy,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
        return copy, True


def normalize_smiles_for_state_hash(smiles: str) -> str:
    """Return canonical map-stripped SMILES + net charge + radical signature."""
    mol, _ = parse_mapped_mol(smiles)
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    with suppress_rdkit_warnings():
        try:
            copy = Chem.RemoveHs(copy, sanitize=False)
            copy.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(
                copy,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
            )
        except Exception:
            pass
    frags = Chem.GetMolFrags(copy, asMols=True, sanitizeFrags=False)
    frag_smiles: list[str] = []
    total_charge = 0
    total_rad = 0
    for frag in frags:
        total_charge += sum(a.GetFormalCharge() for a in frag.GetAtoms())
        total_rad += sum(
            0
            if (
                int(a.GetNumRadicalElectrons()) == 2
                and (
                    (int(a.GetAtomicNum()) in (6, 7) and int(a.GetFormalCharge()) == 0)
                    or (int(a.GetAtomicNum()) in (9, 17, 35, 53) and int(a.GetFormalCharge()) == 1)
                )
            )
            else int(a.GetNumRadicalElectrons())
            for a in frag.GetAtoms()
        )
        try:
            frag_smiles.append(Chem.MolToSmiles(frag, isomericSmiles=True, canonical=True))
        except Exception:
            frag_smiles.append(Chem.MolToSmiles(frag, canonical=False))
    frag_smiles.sort()
    return f"{'.'.join(frag_smiles)}|q={total_charge}|r={total_rad}"


def canonical_state_hash(smiles: str) -> str:
    """Compute a deterministic SHA-256 hash of a molecular state (ignoring atom maps)."""
    sig = normalize_smiles_for_state_hash(smiles)
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]


def extract_stereo_snapshot(mol: Chem.Mol) -> dict[str, dict[str, str]]:
    """Extract CIP stereochemistry descriptors keyed by atom-map number and bond."""
    copy = Chem.Mol(mol)
    try:
        Chem.AssignStereochemistry(copy, force=True, cleanIt=True)
    except Exception:
        return {"atoms": {}, "bonds": {}}

    atom_stereo: dict[str, str] = {}
    for atom in copy.GetAtoms():
        amap = atom.GetAtomMapNum()
        if amap <= 0:
            continue
        if atom.HasProp("_CIPCode"):
            atom_stereo[str(amap)] = atom.GetProp("_CIPCode")
        elif atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            atom_stereo[str(amap)] = str(atom.GetChiralTag())

    bond_stereo: dict[str, str] = {}
    for bond in copy.GetBonds():
        st = bond.GetStereo()
        if st not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY):
            u = bond.GetBeginAtom().GetAtomMapNum()
            v = bond.GetEndAtom().GetAtomMapNum()
            if u > 0 and v > 0:
                key = f"{min(u, v)}-{max(u, v)}"
                bond_stereo[key] = str(st)

    return {"atoms": atom_stereo, "bonds": bond_stereo}
