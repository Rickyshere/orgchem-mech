"""Unit tests for Phase 3 (#13 mechanism plausibility, #8 hard-negative calibrator, #9 hierarchical family calibration)."""

from __future__ import annotations

import os
from pathlib import Path

from orgchem_mech.chem.elementary_beam_search import BeamSearchPathway, ElementaryPolarCandidate
from orgchem_mech.chem.forward_predictor import PredictedPathwayCandidate
from orgchem_mech.chem.l6_family_calibrator import (
    CALIB_FEATURE_NAMES,
    L6FamilyCalibrator,
    extract_l6_calibrator_features,
    get_l6_family_calibrator,
    reload_l6_family_calibrator,
)
from orgchem_mech.chem.mechanism_chain_validator import (
    audit_predicted_pathway,
    score_pathway_mechanism_plausibility,
)
import numpy as np


def _dummy_step(lhs: str, rhs: str) -> ElementaryPolarCandidate:
    return ElementaryPolarCandidate(
        step_type="polar_step",
        name_zh="亲核加成",
        name_en="Nucleophilic Addition",
        reactant_smiles=lhs,
        major_product_smiles=rhs,
        all_product_smiles=rhs,
        score=8.5,
        rationale_zh="test step",
    )


def test_mechanism_plausibility_discriminates_beyond_hard_gate() -> None:
    """#13: Two pathways both pass `passed_strict_gate`, yet plausibility cleanly separates aligned vs weak/trivial."""
    sub = ["CC(=O)c1ccccc1"]
    good_bp = BeamSearchPathway(
        pathway_id="l5_consensus_1",
        reactant_smiles="CC(=O)c1ccccc1",
        major_product_smiles="CC(O)c1ccccc1",
        all_product_smiles="CC(O)c1ccccc1",
        total_score=11.2,
        depth=1,
        steps=[_dummy_step("CC(=O)c1ccccc1.[BH4-]", "CC(O)c1ccccc1")],
        bu_raw_score=10.5,
        l5_prob=0.88,
        l5_vote_frac=1.0,
        is_consensus=True,
    )
    bad_bp = BeamSearchPathway(
        pathway_id="l5_macro_9",
        reactant_smiles="CC(=O)c1ccccc1",
        major_product_smiles="CC(=O)c1ccccc1",
        all_product_smiles="CC(=O)c1ccccc1",
        total_score=4.5,
        depth=1,
        steps=[_dummy_step("CC(=O)c1ccccc1", "CC(=O)c1ccccc1")],
        bu_raw_score=0.0,
        l5_prob=0.03,
        l5_vote_frac=0.2,
        is_macro_only=True,
    )

    rep_good = score_pathway_mechanism_plausibility(
        good_bp, sub, effective_reag_str="NaBH4, MeOH", red_flags=[], hard_gate_passed=True
    )
    rep_bad = score_pathway_mechanism_plausibility(
        bad_bp, sub, effective_reag_str="NaBH4, MeOH", red_flags=["missing_heavy_atoms"], hard_gate_passed=True
    )
    assert rep_good.hard_gate_passed is True
    assert rep_bad.hard_gate_passed is True
    assert 0.0 < rep_bad.composite_plausibility < rep_good.composite_plausibility < 1.0
    assert rep_good.reaction_probability_score > rep_bad.reaction_probability_score
    assert rep_good.rc_consistency_score > rep_bad.rc_consistency_score
    assert rep_good.data_prior_score > rep_bad.data_prior_score


def test_audit_predicted_pathway_populates_plausibility_and_preserves_gate() -> None:
    """#13: `audit_predicted_pathway` keeps `passed_strict_gate` semantics and attaches plausibility breakdown."""
    cand = PredictedPathwayCandidate(
        pathway_id="ketone_reduction",
        reaction_name_zh="酮的还原",
        reaction_name_en="Ketone Reduction",
        chapter="第10章",
        family="亲核加成",
        reagents_display="NaBH4",
        is_primary=True,
        klopman_salem_score=10.2,
        selectivity_type="chemoselective",
        selectivity_rationale_zh="还原羰基",
        reactant_smiles="CC(=O)c1ccccc1",
        major_product_smiles="CC(O)c1ccccc1",
        byproduct_smiles=[],
        overall_rxn_smiles="CC(=O)c1ccccc1>>CC(O)c1ccccc1",
        steps_raw=[("还原", "NaBH4", "CC(=O)c1ccccc1>>CC(O)c1ccccc1", "hydride transfer")],
    )
    rep = audit_predicted_pathway(cand)
    assert rep.passed_strict_gate is True
    assert 0.1 < rep.mech_plausibility_score < 1.0
    assert "reaction_probability_score" in rep.mech_plausibility_breakdown
    assert "rc_consistency_score" in rep.mech_plausibility_breakdown
    assert "data_prior_score" in rep.mech_plausibility_breakdown


def test_hard_negative_calibrator_promotes_clean_pool_hit_and_preserves_elec_guardrail() -> None:
    """#8: Hard-negative calibrator promotes clean high-plausibility pool hit and enforces `elec_ok`."""
    d = len(CALIB_FEATURE_NAMES)
    w = [0.0] * d
    w[CALIB_FEATURE_NAMES.index("mech_composite")] = 2.0
    w[CALIB_FEATURE_NAMES.index("det_flag_pen")] = -2.0
    cal = L6FamilyCalibrator(
        global_delta_w=w,
        global_temp=1.0,
        global_bias=0.0,
        alpha_scale=0.6,
        max_delta=2.0,
    )

    bps = [
        BeamSearchPathway(
            pathway_id="cand_0_flagged_raw_leader",
            reactant_smiles="CCBr",
            major_product_smiles="CCO",
            all_product_smiles="CCO",
            total_score=10.0,
            depth=1,
            l5_prob=0.15,
            l5_vote_frac=0.25,
            is_macro_only=True,
        ),
        BeamSearchPathway(
            pathway_id="cand_1_hard_neg_hit",
            reactant_smiles="CCBr",
            major_product_smiles="CCN",
            all_product_smiles="CCN",
            total_score=9.4,
            depth=2,
            l5_prob=0.82,
            l5_vote_frac=0.9,
            is_consensus=True,
        ),
        BeamSearchPathway(
            pathway_id="cand_2_invalid_elec",
            reactant_smiles="CCBr",
            major_product_smiles="CC[C]",
            all_product_smiles="CC[C]",
            total_score=11.0,
            depth=1,
        ),
    ]
    base_comb = np.array([10.0, 9.4, 9.2], dtype=np.float32)
    plaus_probs = np.array([0.4, 0.85, 0.3], dtype=np.float32)
    bps[0].mech_plausibility_score = 0.25
    bps[0].mech_plausibility_breakdown = {"reaction_probability_score": 0.25, "rc_consistency_score": 0.3, "data_prior_score": 0.2}
    bps[1].mech_plausibility_score = 0.88
    bps[1].mech_plausibility_breakdown = {"reaction_probability_score": 0.9, "rc_consistency_score": 0.85, "data_prior_score": 0.88}
    bps[2].mech_plausibility_score = 0.2
    det_counts = np.array([2.0, 0.0, 1.0], dtype=np.float32)

    feats = extract_l6_calibrator_features(bps, base_comb, plaus_probs, None, det_counts)
    new_comb, cal_probs = cal.calibrate_group(base_comb, feats, elec_ok=[True, True, False])

    assert new_comb[1] > new_comb[0], "Hard-negative candidate should outscore flagged raw leader"
    assert new_comb[2] < min(new_comb[0], new_comb[1]) - 5.0, "Electronic guardrail violated"
    assert 0.0 < float(cal_probs[1]) < 1.0
    assert float(cal_probs[1]) > float(cal_probs[0])


def test_hierarchical_family_calibration_soft_blending_and_env_toggle(tmp_path: Path, monkeypatch) -> None:
    """#9: Soft family blending interpolates global & family params; env var toggles loading cleanly."""
    d = len(CALIB_FEATURE_NAMES)
    cal = L6FamilyCalibrator(
        global_delta_w=[0.0] * d,
        global_temp=1.2,
        global_bias=-0.1,
        family_params={
            "reductive_amination": {"n": 36, "shrink_w": 0.75, "delta_w": [1.0] + [0.0] * (d - 1), "temp": 0.8, "bias": 0.3},
            "thiol_thio_reaction": {"n": 24, "shrink_w": 0.67, "delta_w": [0.2] + [0.0] * (d - 1), "temp": 1.6, "bias": -0.5},
        },
    )
    w_unk, t_unk, b_unk = cal.effective_params_for_families([("unseen_family", 1.0)])
    assert abs(float(w_unk[0])) < 1e-6 and abs(t_unk - 1.2) < 1e-4

    w_mix, t_mix, b_mix = cal.effective_params_for_families([("reductive_amination", 0.5), ("unseen_family", 0.5)])
    assert abs(float(w_mix[0]) - 0.5) < 1e-4
    assert abs(t_mix - 1.0) < 1e-4
    assert abs(b_mix - 0.1) < 1e-4

    save_p = tmp_path / "cal.json"
    cal.save(save_p)
    monkeypatch.setenv("ORGCHEM_L6_FAMILY_CALIB", str(save_p))
    loaded = get_l6_family_calibrator()
    assert loaded is not None and loaded.family_params.get("reductive_amination", {}).get("n") == 36

    monkeypatch.setenv("ORGCHEM_L6_FAMILY_CALIB", "off")
    assert get_l6_family_calibrator() is None

    monkeypatch.delenv("ORGCHEM_L6_FAMILY_CALIB", raising=False)
    reload_l6_family_calibrator()
    default_model = Path(__file__).resolve().parents[1] / "models" / "l6_family_calibration.json"
    if default_model.exists():
        assert get_l6_family_calibrator() is not None
