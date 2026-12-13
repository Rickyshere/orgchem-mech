"""Generalization, conservation and provenance tests for the optional graph policy."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

torch = pytest.importorskip('torch')
pytest.importorskip('sklearn')
from scripts.polar_edit_data import Example, attach_labels, group_folds, scaffold_key
from scripts.eval_polar_edits import compare, reference, summarize
from scripts.train_polar_edits import conservation_loss
from orgchem_mech.chem import polar_edit_decoder as decoder
from orgchem_mech.chem import elementary_beam_search as beam
from orgchem_mech.chem.polar_edit_model import (
    EditScores, MAX_EDITS, PolarEditNet, canonical, make_graph, pack_graphs, score_graphs,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway


def _example():
    record = {'rsmi': '[Cl-:7].[CH3:3][Br:5]>>[CH3:3][Cl:7].[Br-:5]',
              'epd': [['a', [7], [7, 3]], ['b', [3, 5], [5]]]}
    graph = make_graph('CBr.[Cl-]')
    e = Example('id', graph, 'CCl.[Br-]', ('CCl',), ('group',), '<acyclic>')
    assert not attach_labels(e, record)
    return e


def _scores(e):
    def logits(labels):
        return np.where(labels[:, None] == np.arange(1, 3), 8., -10.)
    return EditScores(logits(e.bond_y), logits(e.charge_y), np.where(np.arange(MAX_EDITS) == 1, 0., -10.))


def test_input_masks_atom_maps_and_selective_hydrogens():
    left = make_graph('[NH3+:2][H:4].[O-:1][CH3:3]')
    right = make_graph('C[O-].[NH4+]')
    assert left.smiles == right.smiles
    for field in ('x', 'edges', 'pairs', 'orders'):
        np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
    assert all(not a.GetAtomMapNum() for a in left.mol.GetAtoms())
    assert scaffold_key('O.CC') == '<acyclic>'
    assert scaffold_key('Cl.Cc1ccccc1') == scaffold_key('OCc1ccccc1')


def test_graph_batches_do_not_mix_reactions():
    torch.manual_seed(7)
    net = PolarEditNet(hidden=16).eval()
    graphs = [make_graph('CCO'), make_graph('[Cl-].CBr')]
    alone, = score_graphs(net, graphs[:1])
    batch, _ = score_graphs(net, graphs)
    for attr in ('bonds', 'charges', 'lengths'):
        np.testing.assert_allclose(getattr(alone, attr), getattr(batch, attr), atol=2e-6)


def test_conservation_regularizer_is_per_reaction_and_differentiable():
    packed = pack_graphs([make_graph('C'), make_graph('C')], 'cpu')
    bond = torch.tensor([[8., 0., 0.], [8., 0., 0.]], requires_grad=True)
    charge = torch.tensor([[0., 8., 0.], [8., 0., 0.], [0., 0., 8.], [8., 0., 0.]], requires_grad=True)
    loss = conservation_loss(bond, charge, packed)
    assert loss.item() > 0.9
    loss.backward()
    assert charge.grad.abs().sum() > 0


def test_replay_edits_and_keep_all_fragments():
    ex = _example()
    counts = Counter()
    props = decoder.decode(ex.graph, _scores(ex), limit=1, counts=counts)
    assert props[0].product == ex.products and props[0].major == 'CCl'
    assert (props[0].edits, props[0].charges) == reference(ex)
    assert props[0].is_macro_only and counts['accepted'] == 1
    assert decoder.materialize(ex.graph, props[0].edits, [(0, 1)], counts=counts) is None
    assert counts['charge_or_empty'] == 1


def test_explicit_h_transfer_and_invariant_labels():
    record = {'rsmi': '[NH3+:2][H:4].[O-:1][CH3:3]>>[NH3:2].[O:1]([CH3:3])[H:4]',
              'epd': [['a', [1], [1, 4]], ['b', [2, 4], [2]]]}
    graph = make_graph('C[O-].[NH4+]')
    e = Example('id', graph, 'CO.N', ('CO',), ('x',), 'acyclic')
    assert not attach_labels(e, record)
    assert decoder.materialize(graph, *reference(e), counts=Counter()) == 'CO.N'


def test_kekule_assignment_respects_both_aromatic_pi_forms():
    for start in (0, 1):
        rw = Chem.RWMol(Chem.MolFromSmiles('c1ccccc1'))
        assert decoder._assign_aromatic_bonds(rw, [(start, start+1, -1), (start+1, start+2, 1)])
        assert rw.GetBondBetweenAtoms(start, start+1).GetBondTypeAsDouble() == 2
        assert rw.GetBondBetweenAtoms(start+1, start+2).GetBondTypeAsDouble() == 1
    rw = Chem.RWMol(Chem.MolFromSmiles('c1ccccc1'))
    assert not decoder._assign_aromatic_bonds(rw, [(0, 1, -1), (1, 2, -1)])


def test_decoder_never_bypasses_audit(monkeypatch):
    ex = _example()
    counts = Counter()
    monkeypatch.setattr(decoder, 'audit_predicted_pathway', lambda c, **kwargs: SimpleNamespace(passed_strict_gate=False))
    assert not decoder.decode(ex.graph, _scores(ex), counts=counts)
    assert counts['gate_rejected'] > 0


def test_audit_errors_are_visible_in_graph_mode(monkeypatch):
    from orgchem_mech.chem import macro_conservation_audit
    def fails(*args, **kwargs):
        raise RuntimeError('audit unavailable')
    monkeypatch.setattr(macro_conservation_audit, 'audit_macro_conservation', fails)
    ex = _example()
    with pytest.raises(RuntimeError, match='audit unavailable'):
        decoder.decode(ex.graph, _scores(ex))


def test_multi_label_families_stay_together_and_duplicates_fail():
    rows = [SimpleNamespace(families=f, graph=SimpleNamespace(smiles=str(i)), scaffold=str(i))
            for i, f in enumerate([('a', 'b'), ('a',), ('b', 'c'), ('c',), ('d',), ('e',)])]
    for train, val in group_folds(rows, 'family', 3):
        assert {0, 1, 2, 3}.issubset(train) or {0, 1, 2, 3}.issubset(val)
    rows[-1].graph.smiles = rows[0].graph.smiles
    with pytest.raises(ValueError, match='Duplicate reactants'):
        list(group_folds(rows, 'family', 3))


def test_oof_metrics_count_abstentions_and_excluded_rows():
    rows = [{'id': 'a', 'n': 0, 'ms': 1, 'full': 0}, {'id': 'b', 'n': 1, 'ms': 2, 'full': 1, 'confidence': 1}]
    result = summarize(rows)
    assert result['covered'] == result['full_top1'] == 1 and result['total'] == 2
    assert result['top1_ece'] == result['supported'] == 0
    with pytest.raises(ValueError, match='Unpaired'):
        compare(rows, rows[::-1], np.array([0, 1]))


def test_beam_optional_macro_path_is_auditable(monkeypatch):
    ex = _example()
    def propose(smiles, path):
        assert canonical(Chem.MolFromSmiles(smiles)) == ex.graph.smiles
        assert path == 'fixture'
        return decoder.decode(ex.graph, _scores(ex), limit=1)
    monkeypatch.setattr(decoder, 'propose_polar_edits', propose)
    options = dict(max_depth=0, use_l4a_reranker=False, use_l4b_gnn=False, use_l4c_pathway_reranker=False,
                   use_l4c_dual_reranker=False, use_l6_chem_jev=False, use_l5_macro=False, adaptive_beam=False)
    inputs = ex.graph.smiles.split('.')
    assert not beam.run_elementary_beam_search(inputs, **options)
    result, = beam.run_elementary_beam_search(inputs, polar_edit_model='fixture', **options)
    assert result.is_macro_only and not result.is_astar_unfolded and result.all_product_smiles == ex.products
    from orgchem_mech.chem.forward_predictor import _beam_pathway_to_candidate, parse_condition_profile
    candidate = _beam_pathway_to_candidate(result, parse_condition_profile(''))
    assert candidate.is_macro_only and audit_predicted_pathway(candidate).passed_strict_gate
    assert candidate.byproduct_smiles == ['[Br-]'] and candidate.overall_rxn_smiles.endswith('>>CCl.[Br-]')


def test_checkpoint_preserves_rng_and_rejects_nonfinite_weights(tmp_path):
    from orgchem_mech.chem.polar_edit_model import load_policy, SCHEMA
    model = PolarEditNet()
    data = {'schema': SCHEMA, 'config': model.config, 'weights': model.state_dict()}
    torch.save(data, tmp_path / 'model.pt')
    rng = torch.random.get_rng_state().clone()
    policy = load_policy(tmp_path / 'model.pt')
    assert not policy.training and torch.equal(rng, torch.random.get_rng_state())
    data['weights']['charge.bias'][0] = float('nan')
    torch.save(data, tmp_path / 'broken.pt')
    with pytest.raises(ValueError, match='Non-finite'):
        load_policy(tmp_path / 'broken.pt')


def test_group_bootstrap_keeps_large_correlated_groups_intact():
    from scripts.analyze_polar_groups import grouped_results
    result = grouped_results(['a', 'a', 'b'], np.array([1, 1, -1]), 42, 1000)
    assert result['micro_delta'] == pytest.approx(1/3)
    assert result['macro_delta'] == 0 and result['group_bootstrap_95'] == [-1, 1]
