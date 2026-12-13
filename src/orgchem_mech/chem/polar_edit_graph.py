"""CPU-only graph construction and exact reaction replay shared by training and inference."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges, rdMolDescriptors

ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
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


def make_graph(smiles: str) -> EditGraph:
    raw = Chem.MolFromSmiles(smiles)
    if raw is None or not 1 <= raw.GetNumAtoms() <= 96:
        raise ValueError('Invalid or oversized reactant graph')
    text = canonical(raw)
    mol = Chem.AddHs(Chem.MolFromSmiles(text))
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
    x, missing = [], 0
    for i in nodes:
        a = mol.GetAtomWithIdx(i)
        z = a.GetAtomicNum()
        q = a.GetDoubleProp('_GasteigerCharge')
        missing += int(not np.isfinite(q))
        x.append([int(z == elem) for elem in ELEMENTS] + [
            z / 53, a.GetFormalCharge(), a.GetDegree() / 4, a.GetTotalValence() / 4,
            sum(b.GetAtomicNum() == 1 for b in a.GetNeighbors()) / 4,
            a.GetIsAromatic(), a.IsInRing(), a.IsInRingSize(3), a.GetNumRadicalElectrons(),
            sum(b.GetIsConjugated() for b in a.GetBonds()) / 3,
            float(np.clip(q, -2, 2)) if np.isfinite(q) else 0.0, int(np.isfinite(q)),
        ])
    u, v = np.triu_indices(len(nodes), 1)
    ii, jj = np.asarray(nodes)[u], np.asarray(nodes)[v]
    distance = Chem.GetDistanceMatrix(mol)[ii, jj]
    orders = Chem.GetAdjacencyMatrix(mol, useBO=True)[ii, jj].copy()
    edges = np.stack([*(orders == k for k in (0, 1, 1.5, 2, 3)),
                      *(distance == k for k in range(1, 6)), distance > 5, distance > 1e5], axis=1)
    return EditGraph(text, mol, tuple(nodes), np.asarray(x, np.float32), np.stack([u, v]),
                     edges.astype(np.float32), orders, missing)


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
    return canonical(result) if result is not None else None


def replay_molecule(graph, edits, charges, *, counts):
    """Replay on a copy, preserving atom indices for trajectory label projection."""
    if not edits or sum(dq for _, dq in charges):
        counts['charge_or_empty'] += 1
        return None
    rw = Chem.RWMol(graph.mol)
    # A Kekulé assignment is required if the arrow affects an aromatic bond.
    changes = [(graph.nodes[i], graph.nodes[j], delta) for i, j, delta in edits]
    if any((b := rw.GetBondBetweenAtoms(i, j)) and b.GetIsAromatic() for i, j, _ in changes):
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
    if (Chem.GetFormalCharge(rw) != Chem.GetFormalCharge(graph.mol)
            or rdMolDescriptors.CalcMolFormula(rw, separateIsotopes=True) != rdMolDescriptors.CalcMolFormula(graph.mol, separateIsotopes=True)):
        counts['conservation'] += 1
        return None
    return rw
