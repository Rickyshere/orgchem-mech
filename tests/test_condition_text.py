"""Regression tests for the text profile, deterministic JSON, and product ranking."""

import pytest

from orgchem_mech.chem.condition_text import condition_switches, normalize_condition_text
from orgchem_mech.chem.forward_predictor import parse_condition_profile, predict_substrate_reaction_pathways
from orgchem_mech.chem.llm_condition_parser import SWITCH_NAMES, deterministic_condition_parse


@pytest.mark.parametrize("text", [
    "无水溴化氢，不加过氧化物",
    "HBr in peroxide-free ether",
    "HBr without benzoyl peroxide",
    "hydrogen bromide in the absence of peroxides",
    "氢溴酸，无光照，无 H₂O₂",
])
def test_negated_initiator_does_not_reappear_as_a_reagent(text):
    parsed = deterministic_condition_parse(text)
    profile = parse_condition_profile(text)
    assert parsed.raw_conditions == profile.raw_conditions == text
    assert parsed.active_reagent_smiles == ["Br"]
    assert parsed.l5_reagent_smiles == "Br"
    assert parsed.detected_reagent_tags == profile.detected_reagent_tags == ["hbr"]
    assert parsed.switches["is_strong_acid"] and profile.is_strong_acid
    for key in ("is_radical_or_photo", "has_peroxide", "has_oxidant", "is_polar_protic"):
        assert not parsed.switches[key] and not getattr(profile, key)


def test_negation_does_not_cancel_a_later_reagent_or_solvent():
    parsed = deterministic_condition_parse("1) 无水 HBr，不加过氧化物；2) 加入过氧化苯甲酰和水")
    assert parsed.switches["is_anhydrous"] and parsed.switches["is_polar_protic"]
    assert parsed.switches["is_radical_or_photo"] and parsed.switches["has_peroxide"]
    assert "O" in parsed.solvent_smiles and len(parsed.active_reagent_smiles) == 2
    assert len(parsed.step_sequence) == 2


@pytest.mark.parametrize(("text", "expected", "forbidden"), [
    ("硼氢化钠", "[BH4-]", "[H-]"),
    ("无水三溴化磷", "BrP(Br)Br", "BrBr"),
    ("hydrogen chloride gas", "Cl", "[H][H]"),
    ("hydrogen peroxide", "OO", "[H][H]"),
    ("碘甲烷", "CI", "II"),
    ("三氟乙酸", "O=C(O)C(F)(F)F", "CC(=O)O"),
])
def test_compound_names_do_not_emit_nested_reagents(text, expected, forbidden):
    parsed = deterministic_condition_parse(text)
    assert expected in parsed.active_reagent_smiles
    assert forbidden not in parsed.active_reagent_smiles
    assert "br2" not in parsed.detected_reagent_tags
    assert "hydroboration" not in parsed.detected_reagent_tags
    assert not parsed.switches["is_strong_base"]


def test_reagent_and_solvent_boundaries():
    dry = deterministic_condition_parse("无水 DMF 中加入氢氧化钠")
    assert dry.switches["is_strong_base"] and not dry.switches["has_oxidant"]
    assert not dry.switches["is_polar_protic"] and dry.alpb_solvent == "dmf"
    assert "O" not in dry.solvent_smiles
    assert "BrBr" not in deterministic_condition_parse("溴化钠").active_reagent_smiles
    assert deterministic_condition_parse("三溴化铁与液溴").detected_reagent_tags == ["sear_bromination"]
    assert deterministic_condition_parse("bromine in buffer").detected_reagent_tags == ["br2"]
    assert "hydrogenation" not in deterministic_condition_parse("Pd/C, H2O").detected_reagent_tags
    workup = deterministic_condition_parse("BH₃·THF, H₂O₂/NaOH")
    assert workup.switches["has_peroxide"] and not workup.switches["is_radical_or_photo"]


@pytest.mark.parametrize(("text", "hot", "cold"), [
    ("100 °C", True, False), ("80°C", True, False), ("50–60 ℃", True, False),
    ("−78 °C", False, True), ("0 °C to 85 °C", True, True), ("0-80 °C", True, True),
    ("20℃", False, False), ("100 mmHg", False, False), ("refluxing", True, False),
])
def test_temperature_is_parsed_as_a_number(text, hot, cold):
    switches = deterministic_condition_parse(text).switches
    profile = parse_condition_profile(text)
    assert (switches["is_heated"], switches["is_cold"]) == (profile.is_heated, profile.is_cold) == (hot, cold)


def test_shared_switch_schema_and_aliases():
    assert set(condition_switches("")) == set(SWITCH_NAMES)
    for name, formula in [("甲醇钠", "naome"), ("乙醇钠", "naoet"), ("氯化氢", "hcl"), ("hydrogen bromide", "hbr")]:
        assert normalize_condition_text(name) == formula
    assert normalize_condition_text("DMSO and THF") == "dmso and thf"


@pytest.mark.parametrize(("conditions", "product"), [
    ("氢溴酸，无过氧化物", "CCC(C)Br"),
    ("hydrogen bromide with benzoyl peroxide", "CCCCBr"),
    ("hydrogen chloride / ROOR", "CCC(C)Cl"),
    ("溴水", "CCC(O)CBr"),
])
def test_alkene_ranking_respects_halogen_and_initiator(conditions, product):
    _, _, candidates = predict_substrate_reaction_pathways(
        "C=CCC", conditions, run_visual_gate=False, enable_beam_search=False
    )
    assert candidates[0].major_product_smiles == product
    assert candidates[0].verified_spec is not None
