"""Additional state continuity requirements for independently unfolded graph targets."""
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
from orgchem_mech.chem import polar_edit_unfold as unfold
from orgchem_mech.chem.polar_edit_decoder import Proposal


def _step(lhs, rhs):
    return SimpleNamespace(reactant_smiles=lhs, all_product_smiles=rhs, major_product_smiles='CCl',
                           name_en='Step', name_zh='基元步', rationale_zh='测试')


def _proposal():
    return Proposal('CCl.[Br-]', 'CCl', (), (), 0., ())


def test_full_state_required_before_chain_promotion(monkeypatch):
    chain = [_step('[Cl-].CBr', '[Br-].CCl')]
    monkeypatch.setattr(unfold, 'unfold_macro_pathway_to_elementary_chain', lambda *a, **kw: chain)
    result = unfold.unfold_polar_proposal('CBr.[Cl-]', _proposal())
    assert not result.is_macro_only and result.is_astar_unfolded
    assert result.byproduct_smiles == ['[Br-]'] and result.overall_rxn_smiles.endswith('>>CCl.[Br-]')
    assert not result.verified_spec


@pytest.mark.parametrize(('chain', 'reason'), [
    (None, 'no_chain'),
    ([_step('CBr', 'CCl')], 'incomplete_state'),
    ([_step('CBr.[Cl-]', 'CCl')], 'inventory_mismatch'),
    ([_step('CBr.[Cl-]', 'CBr.[Cl-]')], 'different_products'),
    ([_step('CBr.[Cl-]', 'CCl.[Br-]'), _step('CCl', 'CCl')], 'incomplete_state'),
    ([_step('CBr.[Cl-]', 'CBr.[Cl-]'), _step('CBr.[Cl-]', 'CCl.[Br-]')], 'audit_rejected'),
])
def test_never_promote_partial_or_spurious_routes(monkeypatch, chain, reason):
    monkeypatch.setattr(unfold, 'unfold_macro_pathway_to_elementary_chain', lambda *a, **kw: chain)
    counts = Counter()
    assert unfold.unfold_polar_proposal('CBr.[Cl-]', _proposal(), counts=counts) is None
    assert counts == {reason: 1}
