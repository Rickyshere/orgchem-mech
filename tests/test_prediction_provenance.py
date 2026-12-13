"""Product proposals must survive conversion and rendering without becoming verified mechanisms."""

from types import SimpleNamespace

import pytest

from orgchem_mech.api.app import _render_predicted_pathway_payload
from orgchem_mech.chem.elementary_beam_search import BeamSearchPathway
from orgchem_mech.chem.forward_predictor import (
    _beam_pathway_to_candidate, parse_condition_profile, predict_substrate_reaction_pathways,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway, audit_reaction_step


@pytest.mark.parametrize(('substrate', 'conditions'), [
    ('CC1=CCCCC1', 'BH3/THF H2O2 NaOH'), ('CC=CC', 'bromine water'),
    ('CCC=O', 'NaOH, heat'), ('ON=C1CCCC1', '浓硫酸'),
    ('CCC(=O)O', 'EtOH / H2SO4'), ('CC(=O)O', 'MeOH / H2SO4'), ('CC1CCCCC1=O', 'mCPBA'),
])
def test_verified_paths_reach_the_declared_product(substrate, conditions):
    _, _, candidates = predict_substrate_reaction_pathways(substrate, conditions, enable_beam_search=False)
    primary = candidates[0]
    audit = audit_predicted_pathway(primary)
    assert primary.verified_spec and len(primary.verified_spec.steps) == audit.step_count
    assert audit.passed_strict_gate and audit.final_product_linked_ok, audit.issues
    assert all(step.charge_conserved and step.electron_parity_ok for step in audit.step_audits)


def test_map_renumbering_cannot_hide_no_op_or_unlinked_products():
    assert not audit_reaction_step('[CH3:1][OH:2]>>[CH3:8][OH:9]').non_trivial_ok
    assert audit_reaction_step('CCO.[H+]>>CC[OH2+]').electron_parity_ok
    assert not audit_reaction_step('CCO>>CC[O]').electron_parity_ok
    candidate = _candidate(macro=False)
    candidate.steps_raw = [('test', '', 'CC=O>>[CH3:2][CH2:1][OH:3]', '')]
    assert audit_predicted_pathway(candidate).final_product_linked_ok
    candidate.major_product_smiles = 'COC'
    assert not audit_predicted_pathway(candidate).passed_strict_gate


def _candidate(*, macro=True, unfolded=False, with_step=True, product="CCO"):
    step = SimpleNamespace(name_zh="还原", name_en="Reduction", reactant_smiles="CC=O",
                           all_product_smiles=product, rationale_zh="羰基还原")
    path = BeamSearchPathway(
        pathway_id="test_proposal", reactant_smiles="CC=O", major_product_smiles=product,
        all_product_smiles=product, total_score=1.0, depth=int(with_step),
        steps=[step] if with_step else [], is_macro_only=macro, is_astar_unfolded=unfolded,
    )
    return _beam_pathway_to_candidate(path, parse_condition_profile("NaBH4"))


@pytest.mark.parametrize("with_step", [True, False])
def test_product_only_proposal_is_audited_but_not_marked_publishable(with_step):
    candidate = _candidate(with_step=with_step)
    assert candidate.is_macro_only and not candidate.is_astar_unfolded
    assert "L2" not in candidate.reaction_name_en
    payload = _render_predicted_pathway_payload(candidate)
    mechanism = payload["mechanism"]
    assert payload["is_macro_only"] and mechanism["is_macro_only"]
    assert mechanism["pathway_audit"]["passed_strict_gate"]
    assert not mechanism["verified"] and not mechanism["validation"]["valid"]
    assert mechanism["validation"]["blocked_for_publication"]


def test_conversion_keeps_unfolding_evidence_and_audit_failures_visible():
    unfolded = _candidate(macro=False, unfolded=True)
    assert unfolded.is_astar_unfolded and not unfolded.is_macro_only
    empty = _candidate(macro=False, unfolded=True, with_step=False)
    assert empty.is_macro_only and not empty.is_astar_unfolded
    rejected = _render_predicted_pathway_payload(_candidate(product="CC*"))["mechanism"]
    assert not rejected["pathway_audit"]["passed_strict_gate"]
    assert rejected["pathway_audit"]["issues"]
    assert not rejected["verified"]
