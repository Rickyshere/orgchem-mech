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

_ORIG_AUDIT = audit_predicted_pathway


@dataclass(frozen=True)
class Proposal:
    product: str
    major: str
    edits: tuple[tuple[int, int, int], ...]
    charges: tuple[tuple[int, int], ...]
    score: float
    macro_flags: tuple[str, ...]
    is_macro_only: bool = True


def paths(
    graph: EditGraph,
    scores: EditScores,
    width: int,
    *,
    pos_edges: tuple[int, ...] | list[int] | None = None,
):
    """Enumerate open chains and even cycles. No functional-group or named-reaction rules."""
    adjacency = defaultdict(list)
    frontier = []
    u, v = graph.pairs
    # Keep a bounded edge set per sign. Never add a second bond to an H unless
    # its original bond can also be removed in the same edit sequence.
    for col, sign in enumerate((-1, 1)):
        if sign > 0 and pos_edges is not None:
            if len(pos_edges) > width or len(set(pos_edges)) != len(pos_edges):
                raise ValueError('Explicit pos_edges must be unique and at most width')
            best = []
            for raw_k in pos_edges:
                k = int(raw_k)
                if not 0 <= k < len(graph.orders) or not (graph.orders[k] < 3):
                    raise ValueError(f'Invalid positive edge index {k}')
                best.append(k)
        else:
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


def _frag_heavy_atoms(smiles: str, mol_cache: dict | None) -> int:
    if mol_cache is not None:
        key = ('heavy', smiles)
        val = mol_cache.get(key)
        if val is not None:
            return val
        m = Chem.MolFromSmiles(smiles)
        n = m.GetNumHeavyAtoms() if m is not None else 0
        mol_cache[key] = n
        return n
    return Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()


def decode(graph: EditGraph, scores: EditScores, *, width=16, limit=4, counts=None,
           compute_plausibility=True, mol_cache: dict | None = None,
           perf_counts: Counter | None = None,
           pos_edges: tuple[int, ...] | list[int] | None = None):
    if width < 1 or limit < 1:
        raise ValueError('width and limit must be positive')
    counts = Counter() if counts is None else counts
    proposed = []
    seen = {graph.smiles}
    inputs = Counter(graph.smiles.split('.'))
    use_orig_audit = audit_predicted_pathway is _ORIG_AUDIT
    path_iter = paths(graph, scores, width) if pos_edges is None else paths(graph, scores, width, pos_edges=pos_edges)
    with suppress_rdkit_warnings():
        for value, edits, charges in nlargest(6 * width, path_iter):
            counts['attempts'] += 1
            product = materialize(graph, edits, charges, counts=counts)
            if not product:
                continue
            if product in seen:
                counts['duplicate_or_noop'] += 1
                continue
            seen.add(product)
            changed = Counter(product.split('.')) - inputs
            major = max(changed, key=lambda s: (_frag_heavy_atoms(s, mol_cache), s))
            audit = None
            if mol_cache is not None and use_orig_audit:
                audit_key = ('proposal_audit', graph.smiles, product, major, compute_plausibility)
                audit = mol_cache.get(audit_key)
                if audit is not None and perf_counts is not None:
                    perf_counts['audit_cache_hits'] += 1
            if audit is None:
                step = ('', '', f'{graph.smiles}>>{product}', '')
                candidate = SimpleNamespace(pathway_id='polar_edit_proposal', reactant_smiles=graph.smiles,
                                            major_product_smiles=major, steps_raw=[step], is_macro_only=True)
                if mol_cache is not None and use_orig_audit:
                    audit = audit_predicted_pathway(candidate, raise_on_macro_error=True,
                                                    compute_plausibility=compute_plausibility,
                                                    mol_cache=mol_cache)
                    mol_cache[('proposal_audit', graph.smiles, product, major, compute_plausibility)] = audit
                else:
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


def select_global_pos_edges(graph: EditGraph, scores: EditScores, *, width: int = 8) -> tuple[int, ...]:
    """Select the top-width bond-forming/increasing edge indices from bond logits."""
    allowed = np.flatnonzero(graph.orders < 3)
    return tuple(int(k) for k in allowed[np.argsort(-scores.bonds[allowed, 1], kind='stable')[:width]])


def order_pos_edges_by_scores(pos_edges: tuple[int, ...] | list[int], scores: EditScores) -> tuple[int, ...]:
    """Order an explicit positive edge subset by descending bond score (matching global argsort ties)."""
    return tuple(sorted((int(k) for k in pos_edges), key=lambda k: (-float(scores.bonds[k, 1]), k)))


def select_donor_sink_pos_edges(
    graph: EditGraph,
    scores: EditScores,
    donor_logits: np.ndarray,
    sink_logits: np.ndarray,
    *,
    width: int = 8,
    n_donors: int = 4,
    per_donor: int = 2,
    base_keep: int = 4,
    sink_bond_weight: float = 0.5,
) -> tuple[tuple[int, ...], dict[int, float], np.ndarray]:
    """Select up to `width` positive edges by merging global top-`base_keep` with donor-sink picks."""
    allowed = np.flatnonzero(graph.orders < 3)
    num_pairs = len(graph.orders)
    if len(allowed) <= width:
        return (
            select_global_pos_edges(graph, scores, width=width),
            {},
            np.full(num_pairs, -100.0, dtype=np.float64),
        )

    base_order = allowed[np.argsort(-scores.bonds[allowed, 1], kind='stable')]
    base_top = [int(k) for k in base_order[:width]]

    d_shift = donor_logits - donor_logits.max()
    d_logp = d_shift - np.log(np.exp(d_shift).sum())

    u, v = graph.pairs
    sources = np.r_[u, v]
    edge_ids = np.r_[np.arange(num_pairs), np.arange(num_pairs)]
    nb_mask = graph.orders == 0
    dir_mask = np.r_[nb_mask, nb_mask]

    all_ptr = np.full(num_pairs, -100.0, dtype=np.float64)
    rescued: dict[int, float] = {}
    top_donors = set(int(i) for i in np.argsort(-donor_logits, kind='stable')[:n_donors])

    for d in range(len(donor_logits)):
        ix = np.flatnonzero((sources == d) & dir_mask)
        if len(ix) == 0:
            continue
        c_sub = sink_logits[ix]
        c_shift = c_sub - c_sub.max()
        c_logp = c_shift - np.log(np.exp(c_shift).sum())
        for loc_i, dir_i in enumerate(ix):
            k = int(edge_ids[dir_i])
            joint = float(d_logp[d] + c_logp[loc_i])
            if joint > all_ptr[k]:
                all_ptr[k] = joint
        if d in top_donors:
            comb = c_logp + sink_bond_weight * scores.bonds[edge_ids[ix], 1]
            best_loc = np.argsort(-comb, kind='stable')[:per_donor]
            for loc_i in best_loc:
                k = int(edge_ids[ix[loc_i]])
                joint = float(d_logp[d] + c_logp[loc_i])
                if k not in rescued or joint > rescued[k]:
                    rescued[k] = joint

    chosen = list(base_top[:base_keep])
    for k, _ in sorted(rescued.items(), key=lambda kv: (-kv[1], kv[0])):
        if k not in chosen and len(chosen) < width:
            chosen.append(k)
    for k in base_top:
        if k not in chosen and len(chosen) < width:
            chosen.append(k)
    return tuple(chosen), rescued, all_ptr


def merge_donor_sink_first_scores(
    graph: EditGraph,
    scores: EditScores,
    donor_logits: np.ndarray,
    sink_logits: np.ndarray,
    *,
    width: int = 8,
    n_donors: int = 4,
    per_donor: int = 2,
    base_keep: int = 4,
    sink_bond_weight: float = 0.5,
    alpha: float = 1.0,
) -> EditScores:
    """Compare bond-forming sinks per electron source and merge into the top-width positive edges."""
    allowed = np.flatnonzero(graph.orders < 3)
    if len(allowed) <= width:
        return scores

    base_order = allowed[np.argsort(-scores.bonds[allowed, 1], kind='stable')]
    base_top = [int(k) for k in base_order[:width]]
    top_vals = scores.bonds[base_top, 1]
    ninth_val = float(scores.bonds[base_order[width], 1])

    chosen, rescued, all_ptr = select_donor_sink_pos_edges(
        graph,
        scores,
        donor_logits,
        sink_logits,
        width=width,
        n_donors=n_donors,
        per_donor=per_donor,
        base_keep=base_keep,
        sink_bond_weight=sink_bond_weight,
    )

    mod_bonds = scores.bonds.copy()
    best_ptr = max(rescued.values()) if rescued else -100.0
    anchor = float(top_vals[0]) + min(0.0, best_ptr + 1.5)
    for r_i, k in enumerate(chosen):
        if rescued and all_ptr[k] > -50.0:
            cand_s = anchor + alpha * (all_ptr[k] - best_ptr)
            mod_bonds[k, 1] = max(float(mod_bonds[k, 1]), cand_s, float(top_vals[-1]) - 0.01 * r_i)
        elif mod_bonds[k, 1] <= ninth_val:
            mod_bonds[k, 1] = float(top_vals[-1]) - 0.01 * r_i

    not_chosen = np.setdiff1d(allowed, chosen)
    mod_bonds[not_chosen, 1] = np.minimum(
        mod_bonds[not_chosen, 1], float(np.min(mod_bonds[chosen, 1])) - 0.5
    )
    return EditScores(mod_bonds, scores.charges, scores.lengths)


def propose_polar_edits(smiles: str, model_path: str, *, limit: int = 4, counts=None) -> list[Proposal]:
    """Predict balanced 2D product sets. The score is an uncalibrated log weight."""
    graph = make_graph(smiles)
    scores, = score_graphs(load_policy(model_path), [graph])
    return decode(graph, scores, limit=limit, counts=counts)
