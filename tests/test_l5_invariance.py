"""Representation invariance, including stereo, role boundaries, and RNG isolation."""

from rdkit import Chem

from orgchem_mech.chem.l5_macro_transformer import _build_tta_input_views, _canonical_input_group


def _views(left, right):
    return _build_tta_input_views(left, right, tta_views=6, include_merged_reagent_view=True)


def test_equivalent_inputs_generate_the_same_ordered_views():
    first = _views('CC(=O)Cl.CCN', 'CCN(CC)CC')
    for _ in range(10):
        Chem.MolToSmiles(Chem.MolFromSmiles('CCCC(=O)O'), doRandom=True)
    assert first == _views('NCC.ClC(C)=O', 'N(CC)(CC)CC')
    assert first == _views('[CH3:1][C:2](=[O:3])[Cl:4].CCN', 'CCN(CC)CC')
    assert first != _views('CC(=O)Cl', 'CCN.CCN(CC)CC')
    assert len(set(first)) == 6


def test_views_keep_stereochemistry_isotopes_and_stoichiometry():
    source = '[13CH3][C@H](O)CC.CC.CC'
    canonical = _canonical_input_group(source)
    assert canonical != _canonical_input_group(source.replace('@', '@@'))
    assert canonical != _canonical_input_group(source.replace('[13CH3]', 'C'))
    assert canonical != _canonical_input_group(source[:-3])
    assert all(_canonical_input_group(view) == canonical for view in _views(source, ''))
    assert _canonical_input_group('CO in anhydrous THF') == 'CO in anhydrous THF'
    assert _canonical_input_group('NaOH') == 'NaOH'


def test_transfer_split_rejects_overlap_in_either_input():
    from scripts.eval_condition_transfer import disjoint_examples

    ref = [{'substrate_smiles': ['CCO', 'C'], 'conditions': 'hydrogen bromide'}]
    val = [{'substrate_smiles': 'OCC.C', 'raw_conditions': 'cold'},
           {'substrate_smiles': 'O=C', 'raw_conditions': 'HBr'},
           {'substrate_smiles': 'C=C', 'raw_conditions': 'heat'}]
    assert disjoint_examples(ref, val) == val[-1:]
