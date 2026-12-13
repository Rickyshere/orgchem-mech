"""Decode connected, alternating electron-pair shifts under atom and charge conservation."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nlargest
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from .mechanism_chain_validator import audit_predicted_pathway
from .polar_edit_graph import _assign_aromatic_bonds, materialize
from .polar_edit_model import EditGraph, EditScores, MAX_EDITS, canonical, load_policy, make_graph, score_graphs
from .rdkit_utils import suppress_rdkit_warnings


@dataclass(frozen=True)
class Proposal:
    product: str
    major: str
    edits: tuple[tuple[int, int, int], ...]
    charges: tuple[tuple[int, int], ...]
    score: float
    macro_flags: tuple[str, ...]
    is_macro_only: bool = True


def paths(graph: EditGraph, scores: EditScores, width: int):
    """Enumerate open chains and even cycles. No functional-group or named-reaction rules."""
    adjacency = defaultdict(list)
    frontier = []
    u, v = graph.pairs
    # Keep a bounded edge set per sign. Never add a second bond to an H unless
    # its original bond can also be removed in the same edit sequence.
    for col, sign in enumerate((-1, 1)):
        allowed = (graph.orders > 0) if sign < 0 else (graph.orders < 3)
        indices = np.flatnonzero(allowed)
        best = indices[np.argsort(-scores.bonds[indices, col], kind='stable')[:width]]
        for k in best:
            a, b = int(u[k]), int(v[k])
            val = float(scores.bonds[k, col])
            for i, j in ((a, b), (b, a)):
                adjacency[i, sign].append((j, val))
                frontier.append((val, (i, j), sign))
    seen = set()
    for length in range(1, MAX_EDITS + 1):
        next_steps = []
        for value, walk, sign in frontier:
            first, last = walk[0], walk[-1]
            cycle = first == last
            if cycle or first < last:
                edits = tuple(sorted((min(i, j), max(i, j), sign if (length-k) % 2 else -sign)
                                     for k, (i, j) in enumerate(zip(walk, walk[1:]))))
                if edits not in seen:
                    seen.add(edits)
                    score = value + float(scores.lengths[length - 1])
                    if cycle:
                        yield score, edits, ()
                    else:
                        # One electron pair changes ownership, the interior atoms
                        # have zero net change of bond order and formal charge.
                        for col, delta in enumerate((-1, 1)):
                            charge = float(scores.charges[first, col] + scores.charges[last, 1-col])
                            yield score + charge, edits, ((first, delta), (last, -delta))
            if cycle or length == MAX_EDITS:
                continue
            for j, val in adjacency[last, -sign]:
                if j in walk and not (j == first and length >= 3 and length % 2 == 1):
                    continue
                next_steps.append((value + val, walk + (j,), -sign))
        frontier = nlargest(width * 2, next_steps)
        if not frontier:
            break


def decode(graph: EditGraph, scores: EditScores, *, width=16, limit=4, counts=None,
           compute_plausibility=True):
    if width < 1 or limit < 1:
        raise ValueError('width and limit must be positive')
    counts = Counter() if counts is None else counts
    proposed = []
    seen = {graph.smiles}
    inputs = Counter(graph.smiles.split('.'))
    with suppress_rdkit_warnings():
        for value, edits, charges in nlargest(6 * width, paths(graph, scores, width)):
            counts['attempts'] += 1
            product = materialize(graph, edits, charges, counts=counts)
            if not product:
                continue
            if product in seen:
                counts['duplicate_or_noop'] += 1
                continue
            seen.add(product)
            changed = Counter(product.split('.')) - inputs
            major = max(changed, key=lambda s: (Chem.MolFromSmiles(s).GetNumHeavyAtoms(), s))
            step = ('', '', f'{graph.smiles}>>{product}', '')
            candidate = SimpleNamespace(pathway_id='polar_edit_proposal', reactant_smiles=graph.smiles,
                                        major_product_smiles=major, steps_raw=[step], is_macro_only=True)
            audit = audit_predicted_pathway(candidate, raise_on_macro_error=True,
                                            compute_plausibility=compute_plausibility)
            if (not audit.passed_strict_gate or len(audit.step_audits) != 1 or
                    not all(a.charge_conserved and a.electron_parity_ok and a.non_trivial_ok for a in audit.step_audits)):
                counts['gate_rejected'] += 1
                continue
            counts['macro_warnings'] += int(not audit.macro_conservation_ok)
            proposed.append(Proposal(product, major, edits, charges, value, tuple(audit.macro_conservation_issues)))
            counts['accepted'] += 1
            if len(proposed) >= limit:
                break
    return proposed


def propose_polar_edits(smiles: str, model_path: str, *, limit: int = 4, counts=None) -> list[Proposal]:
    """Predict balanced 2D product sets. The score is an uncalibrated log weight."""
    graph = make_graph(smiles)
    scores, = score_graphs(load_policy(model_path), [graph])
    return decode(graph, scores, limit=limit, counts=counts)
