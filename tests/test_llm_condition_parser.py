"""Tests for Pre-Phase-1 LLM Condition-to-JSON Parser & Phase 1 integration."""

from __future__ import annotations

import numpy as np

from orgchem_mech.chem.elementary_beam_search import _extract_initial_reagent_frags
from orgchem_mech.chem.forward_predictor import (
    apply_condition_json_to_profile,
    parse_condition_profile,
    predict_substrate_reaction_pathways,
)
from orgchem_mech.chem.llm_condition_parser import (
    COND_JSON_SCHEMA,
    condition_parse_to_vector,
    deterministic_condition_parse,
    is_already_pure_smiles_condition,
    parse_condition_to_json,
    validate_and_canonicalize_condition_json,
)


def test_pure_smiles_fast_path_detection() -> None:
    assert is_already_pure_smiles_condition("") is True
    assert is_already_pure_smiles_condition("O") is True
    assert is_already_pure_smiles_condition("[BH4-].[Na+]") is True
    assert is_already_pure_smiles_condition("CCN(CC)CC.O=C(O)C(F)(F)F") is True

    # Natural language / single-letter words / bilingual prose must NOT hit pure-SMILES fast path
    assert is_already_pure_smiles_condition("Base") is False
    assert is_already_pure_smiles_condition("Heat") is False
    assert is_already_pure_smiles_condition("I") is False
    assert is_already_pure_smiles_condition("1) NaBH4 in MeOH, 0 °C; 2) H2O") is False
    assert is_already_pure_smiles_condition("室温下溶于乙醇，加入硼氢化钠还原") is False


def test_extract_initial_reagent_frags_prose_bug_fix() -> None:
    # Previously, "I" or "CO" inside prose short-circuited _TEXT_REAGENT_TO_SMILES!
    frags = _extract_initial_reagent_frags("Step I: NaBH4 in MeOH, cold")
    assert "[BH4-]" in frags
    assert "CO" in frags

    frags_zh = _extract_initial_reagent_frags("先用 m-CPBA 环氧化")
    assert "O=C(OO)c1cccc(Cl)c1" in frags_zh


def test_condition_profile_respects_smiles_token_boundaries() -> None:
    chloroform = parse_condition_profile("CHCl3")
    dichloromethane = parse_condition_profile("CH2Cl2")
    hydrochloric_acid = parse_condition_profile("HCl")

    assert chloroform.is_strong_acid is False
    assert chloroform.detected_reagent_tags == ["chloroform"]
    assert dichloromethane.is_strong_acid is False
    assert "cl2" not in dichloromethane.detected_reagent_tags
    assert hydrochloric_acid.is_strong_acid is True
    assert "hcl" in hydrochloric_acid.detected_reagent_tags


def test_canonical_smiles_conditions_recover_reagent_aliases() -> None:
    dcc = deterministic_condition_parse("CC(C)N=C=NC(C)C, benzene, reflux")
    smi2 = deterministic_condition_parse("[I][Sm][I], THF")
    assert "amide_coupling" in dcc.detected_reagent_tags
    assert dcc.switches["is_heated"] is True
    assert "smi2" in smi2.detected_reagent_tags
    assert smi2.switches["has_reductant"] is True
    assert smi2.switches["is_radical_or_photo"] is True


def test_condition_json_merge_preserves_existing_redox_flags() -> None:
    profile = parse_condition_profile("")
    profile.has_oxidant = True
    profile.has_reductant = True
    apply_condition_json_to_profile(
        profile,
        {"switches": {"has_oxidant": False, "has_reductant": False}},
    )
    assert profile.has_oxidant is True
    assert profile.has_reductant is True


def test_validate_and_canonicalize_condition_json() -> None:
    raw_obj = {
        "active_reagent_smiles": ["[Na+].[BH4-]", "NOT_A_SMILES!!!", "NaBH4"],
        "catalyst_smiles": ["[Pd]", "[Pd]"],
        "solvent_smiles": ["CO", "bad_smiles"],
        "workup_smiles": ["O"],
        "alpb_solvent": "MeOH",
        "switches": {
            "is_cold": True,
            "has_reductant": True,
            "is_polar_protic": True,
            "is_bulky_base": True,  # must imply is_strong_base
        },
        "hsab_softness": 1.4,  # clamped to 1.0
        "detected_reagent_tags": ["nabh4", "NONEXISTENT_TAG"],
        "mechanism_family_priors": ["nucleophilic_addition", "invalid_family", "redox_hydrogenation_oxidation"],
        "step_sequence": ["1) reduction", "2) quench"],
    }
    res = validate_and_canonicalize_condition_json(
        raw_obj, "1) NaBH4, MeOH, 0 C; 2) H2O", source="qwen3_4b_lora", merge_deterministic=False
    )
    assert res.schema == COND_JSON_SCHEMA
    assert "[BH4-]" in res.active_reagent_smiles
    assert "[Na+]" in res.active_reagent_smiles
    assert "NOT_A_SMILES!!!" not in res.active_reagent_smiles
    assert res.catalyst_smiles == ["[Pd]"]
    assert res.solvent_smiles == ["CO"]
    assert res.workup_smiles == ["O"]
    assert res.alpb_solvent == "methanol"
    assert res.switches["is_strong_base"] is True
    assert res.hsab_softness == 1.0
    assert res.detected_reagent_tags == ["nabh4"]
    assert res.mechanism_family_priors == ["nucleophilic_addition", "redox_hydrogenation_oxidation"]
    assert "[BH4-]" in res.l5_reagent_smiles and "[Pd]" in res.l5_reagent_smiles

    vec = condition_parse_to_vector(res)
    assert vec.shape == (28,)
    assert vec.dtype == np.float32
    assert np.isfinite(vec).all()
    assert vec[12] == 1.0  # has_reductant
    assert vec[15] == 1.0  # hsab_softness
    assert vec[16 + 1] == 1.0  # nucleophilic_addition rank-0
    assert vec[16 + 9] == 0.7  # redox_hydrogenation_oxidation rank-1


def test_apply_condition_json_to_forward_predictor() -> None:
    # A subtle natural-language description without exact hardcoded keywords:
    # "bulky potassium alkoxide base under heating" -> t-BuOK equivalent via injected JSON
    cond_json = {
        "active_reagent_smiles": ["CC(C)(C)[O-].[K+]"],
        "solvent_smiles": ["CC(C)(C)O"],
        "alpb_solvent": "ethanol",
        "switches": {
            "is_strong_base": True,
            "is_bulky_base": True,
            "is_heated": True,
        },
        "hsab_softness": 0.35,
        "detected_reagent_tags": [],
        "mechanism_family_priors": ["elimination_dehydration"],
    }
    _, prof, cands = predict_substrate_reaction_pathways(
        "CCC(C)Br",
        "bulky potassium alkoxide base under reflux",
        condition_json=cond_json,
        run_visual_gate=False,
    )
    assert prof.is_bulky_base is True
    assert prof.is_strong_base is True
    assert prof.is_heated is True
    assert cands and cands[0].major_product_smiles == "C=CCC"

    # Also verify fast-path parse_condition_to_json in off mode
    det = parse_condition_to_json("NaBH4 in MeOH, ice bath", "O=Cc1ccccc1", mode="off")
    assert "[BH4-]" in det.active_reagent_smiles
    assert det.alpb_solvent == "methanol"
    assert det.switches["is_cold"] is True
    assert det.switches["has_reductant"] is True


def test_extract_step_sequence_handles_numbered_and_chinese_delimiters() -> None:
    p1 = deterministic_condition_parse("1) HCl, NaNO2; 2) PhNMe2")
    p2 = deterministic_condition_parse("1、NaOH；2、HCl")
    p3 = deterministic_condition_parse("Step 1: Me3SiI; Step 2: MeOH")

    assert len(p1.step_sequence) == 2
    assert "HCl" in p1.step_sequence[0] and "PhNMe2" in p1.step_sequence[1]
    assert len(p2.step_sequence) == 2
    assert "NaOH" in p2.step_sequence[0] and "HCl" in p2.step_sequence[1]
    assert len(p3.step_sequence) == 2
    assert "Me3SiI" in p3.step_sequence[0] and "MeOH" in p3.step_sequence[1]


def test_forward_predictor_defaults_to_deterministic_without_llm_loading(monkeypatch) -> None:
    monkeypatch.delenv("ORGCHEM_LLM_COND_PARSER", raising=False)
    import orgchem_mech.chem.llm_condition_parser as lcp

    def _forbid_llm(*_args, **_kwargs):
        raise AssertionError("get_llm_condition_parser should not be called by default")

    monkeypatch.setattr(lcp, "get_llm_condition_parser", _forbid_llm)
    _, prof, cands = predict_substrate_reaction_pathways(
        "CC(=O)C",
        "NaBH4, MeOH",
        beam_search_only=True,
        run_visual_gate=False,
    )
    assert "[BH4-]" in prof.active_reagent_smiles
    assert cands

