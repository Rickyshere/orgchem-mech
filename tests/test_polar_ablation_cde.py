"""Unit tests for Arm E decoupling (same positive edge set as D, original BC scores as C)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from orgchem_mech.chem.polar_edit_decoder import (  # noqa: E402
    EditScores,
    decode,
    merge_donor_sink_first_scores,
    order_pos_edges_by_scores,
    paths,
    select_donor_sink_pos_edges,
    select_global_pos_edges,
)
from orgchem_mech.chem.polar_edit_graph import make_graph  # noqa: E402
from scripts.ablate_polar_first_rescaling import evaluate_rescaling_hypothesis  # noqa: E402


def test_explicit_pos_edges_prevent_top8_reselection_when_restoring_orig_scores():
    g = make_graph("CCCCC=O.[OH-]")
    num_pairs = len(g.orders)
    bonds = np.full((num_pairs, 2), -6.0, dtype=np.float32)
    allowed_pos = np.flatnonzero(g.orders < 3)
    assert len(allowed_pos) > 12

    # Make the top-8 global positive edges have high scores, while a non-bonded edge has -6.0.
    for rank_i, k in enumerate(allowed_pos[:8]):
        bonds[k, 1] = 2.0 - 0.1 * rank_i
    # Allow at least one bond break so alternating length-2 paths can form and close cleanly.
    allowed_neg = np.flatnonzero(g.orders > 0)
    bonds[allowed_neg[0], 0] = 3.0

    nb_candidates = [int(k) for k in allowed_pos[8:] if g.orders[k] == 0]
    assert nb_candidates
    target_k = nb_candidates[0]
    u, v = g.pairs
    donor_idx = int(u[target_k])

    donor_logits = np.full(len(g.nodes), -10.0, dtype=np.float32)
    donor_logits[donor_idx] = 5.0
    sink_logits = np.full(2 * num_pairs, -10.0, dtype=np.float32)
    sink_logits[target_k] = 6.0

    orig_scores = EditScores(
        bonds,
        np.zeros((len(g.nodes), 2), dtype=np.float32),
        np.zeros(10, dtype=np.float32),
    )
    chosen, _, _ = select_donor_sink_pos_edges(g, orig_scores, donor_logits, sink_logits, width=8)
    assert len(chosen) == 8 and target_k in chosen
    assert target_k not in set(select_global_pos_edges(g, orig_scores, width=8))

    d_scores = merge_donor_sink_first_scores(g, orig_scores, donor_logits, sink_logits, width=8)
    assert set(select_global_pos_edges(g, d_scores, width=8)) == set(chosen)
    assert float(d_scores.bonds[target_k, 1]) > -6.0

    # Arm E uses `chosen` with unmodified `orig_scores`.
    pos_edges_e = order_pos_edges_by_scores(chosen, orig_scores)
    enumerated = list(paths(g, orig_scores, width=8, pos_edges=pos_edges_e))
    target_edge = (int(u[target_k]), int(v[target_k]), 1)
    hits_with_target = [(sc, ed, ch) for sc, ed, ch in enumerated if target_edge in ed]
    assert hits_with_target, "Expected target_k to be explored despite its -6.0 original score"

    # Every enumerated action using target_k must carry the unmodified -6.0 score, not D's rescaled score.
    for sc, ed, _ in hits_with_target:
        # Length-1 positive edit has score = orig_scores.bonds[target_k, 1] + lengths[0] + charges = -6.0
        if len(ed) == 1:
            assert sc == pytest.approx(-6.0, abs=1e-6)

    props = decode(g, orig_scores, width=8, limit=8, counts=Counter(), compute_plausibility=False, pos_edges=pos_edges_e)
    assert all(p.is_macro_only for p in props)


def test_explicit_global_pos_edges_matches_default_paths_exactly():
    g = make_graph("CBr.[OH-]")
    rng = np.random.default_rng(7)
    scores = EditScores(
        rng.normal(size=(len(g.orders), 2)).astype(np.float32),
        rng.normal(size=(len(g.nodes), 2)).astype(np.float32),
        rng.normal(size=10).astype(np.float32),
    )
    global_top = select_global_pos_edges(g, scores, width=8)
    assert list(paths(g, scores, 8, pos_edges=global_top)) == list(paths(g, scores, 8))


def test_hypothesis_evaluation_branches():
    def _mk(top1_map, ece_map, brier_map):
        return {
            str(s): {
                arm: {"top1": top1_map[arm][i], "ece": ece_map[arm], "brier": brier_map[arm]}
                for arm in ("C", "D", "E")
            }
            for i, s in enumerate((42, 7, 123))
        }

    res_sup = evaluate_rescaling_hypothesis(
        _mk({"C": [24, 30, 25], "D": [18, 24, 16], "E": [23, 28, 22]}, {"C": 0.55, "D": 0.61, "E": 0.56}, {"C": 0.50, "D": 0.55, "E": 0.51}),
        [42, 7, 123],
    )
    assert res_sup["hypothesis_supported"] is True and res_sup["attribution"] == "score_rescaling_primary"

    res_edge = evaluate_rescaling_hypothesis(
        _mk({"C": [24, 30, 25], "D": [18, 24, 16], "E": [19, 24, 17]}, {"C": 0.55, "D": 0.61, "E": 0.59}, {"C": 0.50, "D": 0.55, "E": 0.54}),
        [42, 7, 123],
    )
    assert res_edge["hypothesis_supported"] is False and res_edge["attribution"] == "edge_selection_cost"

    res_inc = evaluate_rescaling_hypothesis(
        _mk({"C": [24, 30, 25], "D": [18, 24, 16], "E": [22, 26, 18]}, {"C": 0.55, "D": 0.61, "E": 0.62}, {"C": 0.50, "D": 0.55, "E": 0.54}),
        [42, 7, 123],
    )
    assert res_inc["hypothesis_supported"] is False and res_inc["attribution"] == "inconclusive_evidence"
