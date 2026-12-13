"""Recover mapped electron-flow supervision only for the audited Tier-1 SynEPD subset."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from orgchem_mech.chem.polar_edit_graph import EditGraph, MAX_EDITS, canonical, make_graph

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'data/splits/jev_10x_oof_pool.jsonl'
SOURCE = ROOT / 'data/external/synepd/polar.json'


@dataclass
class Example:
    key: str
    graph: EditGraph
    products: str
    targets: tuple[str, ...]
    families: tuple[str, ...]
    scaffold: str
    bond_y: np.ndarray | None = None
    charge_y: np.ndarray | None = None
    excluded: str = ''


def scaffold_key(smiles: str) -> str:
    # Only the primary scaffold defines this split. Treat all acyclic primaries as one group.
    parts = Chem.GetMolFrags(Chem.MolFromSmiles(smiles), asMols=True)
    mol = max(parts, key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m)))
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or '<acyclic>'


def _read_mapped(s):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    return Chem.MolFromSmiles(s, params)


def _project_maps(left, graph):
    # Recover labels after canonicalization. Neither atom maps nor selectively explicit
    # H atoms enter graph features. Collapse H permutations on each parent only.
    heavy = Chem.RemoveHs(left)
    labels = [a.GetAtomMapNum() for a in heavy.GetAtoms()]
    for atom in heavy.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(heavy)
    if Chem.MolToSmiles(heavy) != graph.smiles:
        return {}
    order = json.loads(heavy.GetProp('_smilesAtomOutputOrder'))
    idx = {labels[original]: pos for pos, original in enumerate(order)}
    h_by_parent = {graph.mol.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx(): pos
                   for pos, i in enumerate(graph.nodes)
                   if i >= len(order) and graph.mol.GetAtomWithIdx(i).GetDegree() == 1}
    for atom in left.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetDegree() == 1:
            parent = idx.get(atom.GetNeighbors()[0].GetAtomMapNum())
            if parent in h_by_parent:
                idx[atom.GetAtomMapNum()] = h_by_parent[parent]
    return idx


def attach_labels(ex: Example, record: dict) -> str:
    left, right = map(_read_mapped, record['rsmi'].split('>>'))
    if left is None or right is None:
        return 'invalid_mapping'
    def elements(m):
        return {a.GetAtomMapNum(): a.GetAtomicNum() for a in m.GetAtoms()}
    elements_l = elements(left)
    if (0 in elements_l or len(elements_l) != left.GetNumAtoms() or elements_l != elements(right)
            or right.GetNumAtoms() != left.GetNumAtoms()):
        return 'incomplete_mapping'
    idx = _project_maps(left, ex.graph)
    if not idx:
        return 'map_projection'
    diff = Counter()
    for _, source, sink in record['epd']:
        for sign, atoms in ((-1, source), (1, sink)):
            if len(atoms) == 1:
                continue
            if len(atoms) != 2 or any(i not in idx for i in atoms):
                return 'unsupported_arrow'
            diff[tuple(sorted(idx[i] for i in atoms))] += sign
    diff = {pair: delta for pair, delta in diff.items() if delta}
    if not 1 <= len(diff) <= MAX_EDITS or any(abs(v) > 1 for v in diff.values()):
        return 'edit_range'
    charge = Counter()
    for sign, side in ((-1, left), (1, right)):
        for a in side.GetAtoms():
            charge[idx[a.GetAtomMapNum()]] += sign * a.GetFormalCharge()
    if sum(charge.values()) or any(abs(v) > 1 for v in charge.values()):
        return 'charge_range'
    targets = np.zeros(len(ex.graph.edges), dtype=np.int64)
    n = len(ex.graph.nodes)
    for (i, j), sign in diff.items():
        if i == j:
            return 'collapsed_pair'
        pair_id = i * (2 * n - i - 1) // 2 + j - i - 1
        if sign < 0 and not ex.graph.orders[pair_id]:
            return 'nonexistent_break'
        targets[pair_id] = 1 if sign < 0 else 2
    ex.bond_y = targets
    ex.charge_y = np.array([0 if not charge[i] else (1 if charge[i] < 0 else 2) for i in range(n)])
    return ''


def load_examples():
    rows = [json.loads(line) for line in POOL.read_text(encoding='utf-8').splitlines() if line.strip()]
    selected = [r for r in rows if r['domain'] == 'synepd' or r['kind'] == 'elementary_synepd']
    allowed = {int(r['id'].split('_')[-1]): r for r in selected}
    if len(allowed) != len(selected) or not allowed:
        raise ValueError('Empty or duplicated Tier-1 allowlist')
    examples, exclusions, keys = [], Counter(), set()
    for record in json.loads(SOURCE.read_text(encoding='utf-8'))['records']:
        if record['id'] not in allowed:
            continue
        row = allowed[record['id']]
        left, right = record['rsmi'].split('>>')
        graph = make_graph('.'.join(row['substrate_smiles']))
        if canonical(Chem.MolFromSmiles(left)) != graph.smiles or graph.smiles in keys:
            raise ValueError(f"Mismatched or duplicated Tier-1 reactants: {row['id']}")
        keys.add(graph.smiles)
        products = canonical(Chem.MolFromSmiles(right))
        targets = tuple(canonical(Chem.MolFromSmiles(p)) for p in row['answer_product_smiles'])
        if not targets or not set(targets) <= set(products.split('.')):
            raise ValueError(f"Target fragment mismatch: {row['id']}")
        families = tuple(sorted({'.'.join(t.split('.')[:3]) for t in record['tax_codes']}))
        if not families:
            raise ValueError('Missing family labels')
        ex = Example(row['id'], graph, products, targets, families, scaffold_key(graph.smiles))
        ex.excluded = attach_labels(ex, record)
        if ex.excluded:
            exclusions[ex.excluded] += 1
        examples.append(ex)
    if len(examples) != len(allowed):
        raise ValueError('Missing Tier-1 labels')
    return examples, {'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                      'pool_sha256': hashlib.sha256(POOL.read_bytes()).hexdigest(),
                      'pool_size': len(rows), 'selected': len(examples), 'excluded_training_only': dict(exclusions),
                      'domains_not_used': dict(Counter(r['domain'] for r in rows if r['kind'] != 'elementary_synepd' and r['domain'] != 'synepd')),
                      'missing_partial_charge_atoms': sum(e.graph.charge_missing for e in examples),
                      'all_atoms': sum(len(e.graph.nodes) for e in examples),
                      'scaffolds': len({e.scaffold for e in examples}),
                      'acyclic': sum(e.scaffold == '<acyclic>' for e in examples),
                      'families': len({f for e in examples for f in e.families})}


def family_groups(examples):
    # Connected components prevent multi-labelled records from straddling folds.
    names = {f: f for e in examples for f in e.families}
    for e in examples:
        merge = {names[f] for f in e.families}
        if len(merge) > 1:
            names = {f: min(merge) if group in merge else group for f, group in names.items()}
    return [names[e.families[0]] for e in examples]


def group_folds(examples, split: str, folds: int):
    from sklearn.model_selection import GroupKFold

    if split == 'scaffold':
        groups = [e.scaffold for e in examples]
    elif split == 'family':
        groups = family_groups(examples)
    else:
        raise ValueError(split)
    for train, test in GroupKFold(folds).split(examples, groups=groups):
        a = [examples[i] for i in train]
        b = [examples[i] for i in test]
        if {e.graph.smiles for e in a} & {e.graph.smiles for e in b}:
            raise ValueError('Duplicate reactants across folds')
        def keys(rows):
            return {e.scaffold for e in rows} if split == 'scaffold' else {f for e in rows for f in e.families}
        if keys(a) & keys(b):
            raise ValueError(f'{split} leakage')
        yield train, test
