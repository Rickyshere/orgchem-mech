"""Optional learned completion must preserve explicit signals and fail closed on uncertain text."""

import numpy as np
import pytest

from orgchem_mech.chem.condition_recovery import ReagentRecovery
from orgchem_mech.chem.llm_condition_parser import ConditionParseResult


def _example(fragments, threshold=0.8):
    return ReagentRecovery({'ab': 0}, fragments, np.ones((len(fragments), 1)) * 2,
                           np.zeros(len(fragments)), threshold)


def test_export_round_trip_keeps_roles_and_does_not_mutate_input(tmp_path):
    model = _example(['[Na+]', '[OH-]', 'ClCCl'])
    path = tmp_path / 'test.json'
    model.save(path)
    loaded = ReagentRecovery.load(path)
    original = ConditionParseResult(raw_conditions='abc in DCM', solvent_smiles=['ClCCl'])
    result = loaded.complete(original)
    assert result.source == 'deterministic_with_recovery'
    assert result.active_reagent_smiles == ['[Na+]', '[OH-]']
    assert result.solvent_smiles == ['ClCCl']
    assert set(result.l5_reagent_smiles.split('.')) == {'[Na+]', '[OH-]'}
    assert original.active_reagent_smiles == [] and original.l5_reagent_smiles == ''
    assert loaded.complete(result) is result


def test_model_artifact_is_stable_and_rejects_damaged_weights(tmp_path):
    model = _example(['CCN'])
    original = tmp_path / 'original.json'
    duplicate = tmp_path / 'duplicate.json'
    model.vocabulary = {'ab': 0, 'bc': 1}
    model.weights = np.array([[1.0, 2.0]])
    model.save(original)
    model.vocabulary = {'bc': 1, 'ab': 0}
    model.save(duplicate)
    assert original.read_bytes() == duplicate.read_bytes()
    model.weights = np.array([[1.0]])
    model.save(duplicate)
    with pytest.raises(ValueError, match='dimensions'):
        ReagentRecovery.load(duplicate)


def test_completion_abstains_on_unsupported_or_conflicting_inputs():
    model = _example(['CCN'])
    for text in ('ABC', 'without abc', '未加入 abc', 'unseen text', ''):
        original = ConditionParseResult(raw_conditions=text)
        assert model.complete(original) is original
    smiles = ConditionParseResult(raw_conditions='abc in DCM', source='fast_path_smiles')
    assert model.complete(smiles) is smiles
    original = ConditionParseResult(raw_conditions='abc in DCM')
    assert _example(['[OH-]']).complete(original) is original
    assert _example(['CO'], 0.95).complete(original) is original
