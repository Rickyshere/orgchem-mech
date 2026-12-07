"""Unit tests for Phase 1 pipeline upgrades (#5, #6, #7, #10)."""

from __future__ import annotations

from rdkit import Chem

from orgchem_mech.chem.elementary_beam_search import (
    _compute_adaptive_beam_budget,
    _extract_role_aware_reagent_frags,
    _select_beam_with_rc_quota,
)
from orgchem_mech.chem.llm_condition_parser import (
    REAGENT_NAME_TO_SMILES,
    deterministic_condition_parse,
    reconcile_llm_and_deterministic_parse,
    validate_and_canonicalize_condition_json,
)
from orgchem_mech.chem.polar_elementary_engine import ElementaryPolarCandidate


def test_all_reagent_lexicon_smiles_valid_rdkit() -> None:
    invalid: list[tuple[str, str]] = []
    for key, smi in REAGENT_NAME_TO_SMILES.items():
        if Chem.MolFromSmiles(smi) is None:
            invalid.append((key, smi))
    assert invalid == []


def test_reconcile_catches_hallucinated_smiles_and_element_mismatch() -> None:
    cases = [
        (
            "POCl3, toluene, reflux",
            {"active_reagent_smiles": ["O=C(Cl)Cl"], "solvent_smiles": ["Cc1ccccc1"], "confidence": 0.9},
            "O=P(Cl)(Cl)Cl",
            ["O=C(Cl)Cl"],
            "hallucinated_phosgene",
        ),
        (
            "HgCl2, H2O-acetone, reflux",
            {"active_reagent_smiles": ["O=C(Cl)Cl"], "solvent_smiles": ["O", "CC(C)=O"], "confidence": 0.9},
            "[Cl][Hg][Cl]",
            ["O=C(Cl)Cl"],
            "missing_det_heteroatom:Hg",
        ),
        (
            "1) Me3SiI, CH2Cl2, reflux; 2) MeOH, rt",
            {"active_reagent_smiles": ["CC(C)(C)I"], "solvent_smiles": ["ClCCl", "CO"], "confidence": 0.9},
            "C[Si](C)(C)I",
            ["CC(C)(C)I"],
            "missing_det_heteroatom:Si",
        ),
        (
            "1) PCl5, Et2O, 5°C; 2) H2O",
            {"active_reagent_smiles": [], "solvent_smiles": ["CCOCC", "O"], "confidence": 0.9},
            "ClP(Cl)(Cl)(Cl)Cl",
            [],
            "dropped_all_det_reagents",
        ),
        (
            "NaNH2, liq NH3, -78 °C",
            {"active_reagent_smiles": ["[N-].[NH4+]"], "solvent_smiles": [], "confidence": 0.9},
            "[NH2-]",
            ["[N-]", "[NH4+]"],
            "invalid_bare_anion",
        ),
    ]
    for raw_cond, llm_obj, expected_smi, forbidden_smis, expected_conflict in cases:
        llm_res = validate_and_canonicalize_condition_json(
            llm_obj, raw_cond, source="qwen3_4b_lora", merge_deterministic=False
        )
        det_res = deterministic_condition_parse(raw_cond)
        rec = reconcile_llm_and_deterministic_parse(llm_res, det_res, raw_cond)
        assert expected_smi in rec.active_reagent_smiles, f"Failed for {raw_cond}: {rec.active_reagent_smiles}"
        for bad in forbidden_smis:
            assert bad not in rec.active_reagent_smiles, f"Forbidden {bad} remained for {raw_cond}"
        assert rec.confidence < 0.75
        assert any(expected_conflict in c for c in rec.conflicts), f"Missing conflict {expected_conflict} in {rec.conflicts}"


def test_five_reagent_roles_and_spectator_isolation() -> None:
    res = deterministic_condition_parse("NaBH4, Pd/C, MeOH, NH4Cl")
    assert "[BH4-]" in res.active_reagent_smiles
    assert "[Pd]" in res.catalyst_smiles
    assert "CO" in res.solvent_smiles
    assert "[NH4+]" in res.workup_smiles
    assert "[Cl-]" in res.workup_smiles
    assert "[Na+]" in res.spectator_ions
    # L5 keeps alkali counterions ([Na+], [K+], [Li+]) for USPTO-2M salt compatibility,
    # while bulky/non-nucleophilic spectators (Bu4N+, BF4-) are excluded from L5 and L2/L6.
    assert "[BH4-]" in res.l5_reagent_smiles
    assert "[Pd]" in res.l5_reagent_smiles
    assert "[Cl-]" not in res.spectator_ions
    assert "[BH4-]" not in res.spectator_ions

    tbaf_res = deterministic_condition_parse("TBAF, THF")
    assert "CCCC[N+](CCCC)(CCCC)CCCC" in tbaf_res.spectator_ions
    assert "CCCC[N+](CCCC)(CCCC)CCCC" not in tbaf_res.l5_reagent_smiles
    assert "[F-]" in tbaf_res.l5_reagent_smiles


def test_role_aware_l2_frags_exclude_aprotic_solvents_and_spectators() -> None:
    parsed = {
        "active_reagent_smiles": ["[Na+]", "[BH4-]"],
        "catalyst_smiles": [],
        "solvent_smiles": ["ClCCl", "Cc1ccccc1", "CO", "O"],
        "workup_smiles": ["[NH4+]", "[Cl-]"],
        "spectator_ions": ["[Na+]"],
        "switches": {"is_anhydrous": False},
    }
    roles = _extract_role_aware_reagent_frags("", parsed)
    assert "[BH4-]" in roles["l2_frags"]
    assert "CO" in roles["l2_frags"]
    assert "O" in roles["l2_frags"]
    assert "ClCCl" not in roles["l2_frags"]
    assert "Cc1ccccc1" not in roles["l2_frags"]
    assert "[Na+]" not in roles["l2_frags"]


def test_rc_quota_beam_selection_preserves_distinct_reaction_centers() -> None:
    def _cand(st_type: str, smi: str) -> ElementaryPolarCandidate:
        return ElementaryPolarCandidate(
            step_type=st_type,
            name_zh=st_type,
            name_en=st_type,
            score=8.0,
            reactant_smiles="CC(=O)C",
            major_product_smiles=smi,
            all_product_smiles=smi,
            rationale_zh="test",
        )

    frontier = []
    for i in range(10):
        # 10 same-center variants (plus one duplicate key)
        key = f"A_state_{i if i < 9 else 0}"
        frontier.append((10.0 - 0.1 * i, key, ["CC(O)C"], [_cand("nucleophilic_addition", "CC(O)C")], 0, 0))
    frontier.append((7.5, "B_state", ["C=CC"], [_cand("elimination_e2", "C=CC")], 0, 0))
    frontier.append((7.4, "C_state", ["CC(=O)[CH2-]"], [_cand("proton_transfer", "CC(=O)[CH2-]")], 1, 0))

    selected = _select_beam_with_rc_quota(frontier, beam_width=6, init_sub_frags=["CC(=O)C"])
    assert len(selected) == 6
    keys = [item[1] for item in selected]
    assert len(keys) == len(set(keys))
    assert "B_state" in keys
    assert "C_state" in keys


def test_adaptive_beam_budget_scales_by_complexity() -> None:
    simple = _compute_adaptive_beam_budget(
        ["CCO"],
        {"confidence": 0.95, "step_sequence": ["1) oxidize"], "catalyst_smiles": []},
        base_beam_width=8,
        base_max_depth=6,
        base_expand=6,
        base_elapsed_ms=550.0,
    )
    assert simple["tier"] == "simple"
    assert simple["beam_width"] <= 6
    assert simple["max_depth"] <= 5

    complex_b = _compute_adaptive_beam_budget(
        ["CC(C)(C)OC(=O)N1CCCC1C(=O)Nc1ccc(Br)cc1C(=O)OCC"],
        {"confidence": 0.55, "step_sequence": ["1) deprotect", "2) couple"], "catalyst_smiles": ["[Pd]"]},
        base_beam_width=8,
        base_max_depth=6,
        base_expand=6,
        base_elapsed_ms=550.0,
    )
    assert complex_b["tier"] == "complex"
    assert complex_b["beam_width"] >= 10
    assert complex_b["max_depth"] >= 7
    assert complex_b["l5_admit_k"] >= 6
