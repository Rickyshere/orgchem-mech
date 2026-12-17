"""CPU-only graph construction and exact reaction replay shared by training and inference."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges, rdMolDescriptors

ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
_ELEM_INDEX = {e: idx for idx, e in enumerate(ELEMENTS)}
NODE_DIM = len(ELEMENTS) + 12
PAIR_DIM = 12
MAX_EDITS = 10
SCHEMA = 'orgchem_mech.polar_edit.v1'


def canonical(mol: Chem.Mol) -> str:
    clean = Chem.Mol(mol)
    for atom in clean.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(clean)
    return Chem.MolToSmiles(Chem.RemoveHs(clean), canonical=True)


@dataclass
class EditGraph:
    smiles: str
    mol: Chem.Mol  # All hydrogens are frozen. Only equivalent H on a single parent share a prediction.
    nodes: tuple[int, ...]
    x: np.ndarray
    pairs: np.ndarray
    edges: np.ndarray
    orders: np.ndarray
    charge_missing: int
    formal_charge: int | None = None
    formula: str | None = None
    has_aromatic: bool | None = None


def make_graph(smiles: str) -> EditGraph:
    raw = Chem.MolFromSmiles(smiles)
    if raw is None or not 1 <= raw.GetNumAtoms() <= 96:
        raise ValueError('Invalid or oversized reactant graph')
    has_maps_or_stereo = any(
        a.GetAtomMapNum() or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        for a in raw.GetAtoms()
    ) or any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in raw.GetBonds())
    if has_maps_or_stereo:
        text = canonical(raw)
        mol = Chem.AddHs(Chem.MolFromSmiles(text))
    else:
        has_explicit_h = any(a.GetAtomicNum() == 1 for a in raw.GetAtoms())
        base = Chem.RemoveHs(raw) if has_explicit_h else raw
        text = Chem.MolToSmiles(base, canonical=True)
        mol = Chem.AddHs(base if text == smiles else Chem.MolFromSmiles(text))
    nodes, attached = [], set()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1 and not a.GetIsotope() and a.GetDegree() == 1:
            parent = a.GetNeighbors()[0].GetIdx()
            if parent in attached:
                continue
            attached.add(parent)
        nodes.append(a.GetIdx())
    if len(nodes) < 2:
        raise ValueError('No atom pairs')
    rdPartialCharges.ComputeGasteigerCharges(mol)
    x = np.zeros((len(nodes), NODE_DIM), dtype=np.float32)
    missing = 0
    elem_base = len(ELEMENTS)
    for row_idx, i in enumerate(nodes):
        a = mol.GetAtomWithIdx(i)
        z = a.GetAtomicNum()
        q = a.GetDoubleProp('_GasteigerCharge')
        q_finite = bool(np.isfinite(q))
        missing += int(not q_finite)
        e_idx = _ELEM_INDEX.get(z)
        if e_idx is not None:
            x[row_idx, e_idx] = 1.0
        x[row_idx, elem_base] = z / 53
        x[row_idx, elem_base + 1] = a.GetFormalCharge()
        x[row_idx, elem_base + 2] = a.GetDegree() / 4
        x[row_idx, elem_base + 3] = a.GetTotalValence() / 4
        x[row_idx, elem_base + 4] = sum(b.GetAtomicNum() == 1 for b in a.GetNeighbors()) / 4
        x[row_idx, elem_base + 5] = a.GetIsAromatic()
        x[row_idx, elem_base + 6] = a.IsInRing()
        x[row_idx, elem_base + 7] = a.IsInRingSize(3)
        x[row_idx, elem_base + 8] = a.GetNumRadicalElectrons()
        x[row_idx, elem_base + 9] = sum(b.GetIsConjugated() for b in a.GetBonds()) / 3
        x[row_idx, elem_base + 10] = float(np.clip(q, -2, 2)) if q_finite else 0.0
        x[row_idx, elem_base + 11] = int(q_finite)
    u, v = np.triu_indices(len(nodes), 1)
    node_arr = np.asarray(nodes)
    ii, jj = node_arr[u], node_arr[v]
    distance = Chem.GetDistanceMatrix(mol)[ii, jj]
    orders = Chem.GetAdjacencyMatrix(mol, useBO=True)[ii, jj].copy()
    edges = np.empty((len(u), PAIR_DIM), dtype=np.float32)
    for col_idx, k in enumerate((0, 1, 1.5, 2, 3)):
        edges[:, col_idx] = (orders == k)
    for col_idx, k in enumerate(range(1, 6), 5):
        edges[:, col_idx] = (distance == k)
    edges[:, 10] = (distance > 5)
    edges[:, 11] = (distance > 1e5)
    return EditGraph(
        text,
        mol,
        tuple(nodes),
        x,
        np.stack([u, v]),
        edges,
        orders,
        missing,
        formal_charge=Chem.GetFormalCharge(mol),
        formula=rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True),
        has_aromatic=any(b.GetIsAromatic() for b in mol.GetBonds()),
    )


def _assign_aromatic_bonds(rw, changes):
    """Find a Kekulé form compatible with the predicted pi shifts, preserving each valence."""
    aromatic = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                for b in rw.GetBonds() if b.GetIsAromatic()}
    Chem.Kekulize(rw, clearAromaticFlags=True)
    need = Counter(i for edge in aromatic if rw.GetBondBetweenAtoms(*edge).GetBondTypeAsDouble() == 2
                   for i in edge)
    fixed = {tuple(sorted((i, j))): sign for i, j, sign in changes if tuple(sorted((i, j))) in aromatic}
    selected = {key for key, sign in fixed.items() if sign < 0}
    need.subtract(i for edge in selected for i in edge)
    if any(x < 0 or x > 1 for x in need.values()):
        return False
    neighbors = defaultdict(set)
    for i, j in aromatic - fixed.keys():
        neighbors[i].add(j)
        neighbors[j].add(i)

    def match(remaining):
        if not remaining:
            return True
        i = min(remaining, key=lambda k: (len(neighbors[k] & remaining), k))
        for j in sorted(neighbors[i] & remaining):
            if match(remaining - {i, j}):
                selected.add(tuple(sorted((i, j))))
                return True
        return False

    if not match({i for i, count in need.items() if count}):
        return False
    for key in aromatic:
        rw.GetBondBetweenAtoms(*key).SetBondType(Chem.BondType.DOUBLE if key in selected else Chem.BondType.SINGLE)
    return True


def materialize(graph, edits, charges, *, counts):
    """Apply the complete edit set simultaneously. Never neutralize or infer missing atoms."""
    result = replay_molecule(graph, edits, charges, counts=counts)
    if result is None:
        return None
    try:
        if not any(a.GetAtomMapNum() for a in result.GetAtoms()):
            return Chem.MolToSmiles(Chem.RemoveHs(result), canonical=True)
        return canonical(result)
    except Chem.MolSanitizeException:
        counts['remove_hs_sanitization'] += 1
        return None


def replay_molecule(graph, edits, charges, *, counts):
    """Replay on a copy, preserving atom indices for trajectory label projection."""
    if not edits or sum(dq for _, dq in charges):
        counts['charge_or_empty'] += 1
        return None
    rw = Chem.RWMol(graph.mol)
    # A Kekulé assignment is required if the arrow affects an aromatic bond.
    changes = [(graph.nodes[i], graph.nodes[j], delta) for i, j, delta in edits]
    if graph.has_aromatic is not False and any((b := rw.GetBondBetweenAtoms(i, j)) and b.GetIsAromatic() for i, j, _ in changes):
        if not _assign_aromatic_bonds(rw, changes):
            counts['aromatic_assignment'] += 1
            return None
    for i, j, delta in changes:
        rw.GetAtomWithIdx(i).SetNoImplicit(True)
        rw.GetAtomWithIdx(j).SetNoImplicit(True)
        bond = rw.GetBondBetweenAtoms(i, j)
        order = (int(bond.GetBondTypeAsDouble()) if bond else 0) + delta
        if order < 0 or order > 3:
            counts['bond_range'] += 1
            return None
        if order == 0:
            rw.RemoveBond(i, j)
        elif bond:
            bond.SetBondType(Chem.BondType.values[order])
        else:
            rw.AddBond(i, j, Chem.BondType.values[order])
    for idx, dq in charges:
        atom = rw.GetAtomWithIdx(graph.nodes[idx])
        atom.SetFormalCharge(atom.GetFormalCharge() + dq)
    if Chem.SanitizeMol(rw, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        counts['sanitization'] += 1
        return None
    if any(a.GetNumRadicalElectrons() or not a.GetAtomicNum() for a in rw.GetAtoms()):
        counts['open_shell_or_dummy'] += 1
        return None
    expected_q = graph.formal_charge if graph.formal_charge is not None else Chem.GetFormalCharge(graph.mol)
    expected_formula = (
        graph.formula
        if graph.formula is not None
        else rdMolDescriptors.CalcMolFormula(graph.mol, separateIsotopes=True)
    )
    if (Chem.GetFormalCharge(rw) != expected_q
            or rdMolDescriptors.CalcMolFormula(rw, separateIsotopes=True) != expected_formula):
        counts['conservation'] += 1
        return None
    return rw
