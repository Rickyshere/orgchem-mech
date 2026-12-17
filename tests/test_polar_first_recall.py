"""Unit tests for Task 2 donor-sink first-step merger and diagnostic classification."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from orgchem_mech.chem.polar_edit_decoder import EditScores, decode, merge_donor_sink_first_scores  # noqa: E402
from orgchem_mech.chem.polar_edit_graph import make_graph, materialize  # noqa: E402
from orgchem_mech.chem.polar_step_model import PolarStepNet  # noqa: E402
from scripts.eval_polar_first_recall import first_diagnostic_detailed  # noqa: E402
from scripts import eval_polar_steps as ev  # noqa: E402


def test_donor_sink_merger_respects_width_budget_and_rescues_nonbonded_pair():
    # Large enough molecule so len(g.orders < 3) > 8
    g = make_graph("CCCCC=O.[OH-]")
    num_pairs = len(g.orders)
    bonds = np.full((num_pairs, 2), -5.0, dtype=np.float32)
    allowed_pos = np.flatnonzero(g.orders < 3)
    assert len(allowed_pos) > 10
    # Put 8 mediocre pairs at the top globally, and pick a non-bonded pair outside top-8
    for rank_i, k in enumerate(allowed_pos[:8]):
        bonds[k, 1] = 1.0 - 0.05 * rank_i
    nb_candidates = [int(k) for k in allowed_pos[8:] if g.orders[k] == 0]
    assert nb_candidates
    target_k = nb_candidates[0]
    u, v = g.pairs
    donor_idx = int(u[target_k])
    sink_idx = int(v[target_k])

    donor_logits = np.full(len(g.nodes), -10.0, dtype=np.float32)
    donor_logits[donor_idx] = 5.0
    sink_logits = np.full(2 * num_pairs, -10.0, dtype=np.float32)
    # In sources = np.r_[u, v], u[target_k] -> v[target_k] sits at index target_k
    assert int(u[target_k]) == donor_idx and int(v[target_k]) == sink_idx
    sink_logits[target_k] = 6.0

    scores = EditScores(bonds, np.zeros((len(g.nodes), 2), dtype=np.float32), np.zeros(10, dtype=np.float32))
    merged = merge_donor_sink_first_scores(g, scores, donor_logits, sink_logits, width=8)
    top8_after = set(allowed_pos[np.argsort(-merged.bonds[allowed_pos, 1], kind="stable")[:8]].tolist())
    assert len(top8_after) == 8
    assert target_k in top8_after
    # Preserves first 4 baseline positive edges
    assert set(allowed_pos[:4].tolist()).issubset(top8_after)
    # Negative bond-breaking scores are untouched
    np.testing.assert_array_equal(merged.bonds[:, 0], scores.bonds[:, 0])


def test_first_diagnostic_detailed_verifies_macro_flag_and_partitions_stages():
    torch.manual_seed(0)
    model = PolarStepNet().eval()
    smiles = "CBr.[OH-]"
    root = ev.one_step(model, smiles, Counter(), compute_plausibility=False)
    row = {
        "id": "SYNTH_1",
        "states": [smiles, "CO.[Br-]"],
        "steps": [{"b": [[0, 1, -1], [0, 2, 1]], "q": [[1, -1], [2, 1]], "pairs": [[2, 0], [0, 1]]}],
    }
    diag = first_diagnostic_detailed(model, row, root)
    assert diag["stage"] in {
        "in_beam",
        "missing_pos_only",
        "missing_neg_only",
        "missing_both_dirs",
        "valid_state_ranked_gt8",
        "gate_eliminated",
        "edit_not_in_top48",
    }
    assert diag["is_single_step"] is True


def test_materialize_counts_post_remove_hs_kekulize_failure():
    g = make_graph("CI.[H-]=C1C=C(c2cnc3cc4cn[nH]c4cc3n2)S[C+]1Cl")
    counts = Counter()
    prod = materialize(g, ((4, 5, -1), (4, 23, 1)), ((5, -1), (23, 1)), counts=counts)
    assert prod is None
    assert counts["remove_hs_sanitization"] == 1
