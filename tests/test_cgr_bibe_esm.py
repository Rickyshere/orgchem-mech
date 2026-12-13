"""Unit & integration tests for CGR-BiBE-ESM (Bidirectional ΔBE Unfolding & Quantum-Kinetic Arbiter)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from orgchem_mech.chem.cgr_bidirectional_be import (
    _neutralize_zwitterion_tautomer,
    generate_retro_elementary_precursors,
    reconstruct_unmapped_cgr,
    unfold_bidirectional_be_chain,
)
from orgchem_mech.chem.elementary_beam_search import (
    BeamSearchPathway,
    unfold_macro_pathway_to_elementary_chain,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.polar_elementary_engine import ElementaryPolarCandidate
from orgchem_mech.chem.quantum_energetic_span_arbiter import (
    ARB_FEATURE_NAMES,
    CGRBiBEESMArbiter,
    compute_fast_cdft_site_profile,
    get_cgr_bibe_esm_arbiter,
    reload_cgr_bibe_esm_arbiter,
)


@dataclass
class _AuditProxy:
    pathway_id: str
    reactant_smiles: str
    major_product_smiles: str
    steps_raw: list[tuple[str, str, str]]
    family: str = "polar_elementary"
    reagents_display: str = "极性基元多步推导"


@dataclass
class _DummyPathway:
    major_product_smiles: str
    is_macro_only: bool = True
    is_consensus: bool = False
    steps: list[ElementaryPolarCandidate] = field(default_factory=list)


def test_unmapped_cgr_detects_stetter_skeleton_teleport_and_cosub_drop() -> None:
    subs = ["O=CC1CCCCC1", "CCC=C(C)C(=O)c1ccccc1"]
    wrong_p = "CCC(C(=O)c1ccccc1)C(C)C(=O)C1CCCCC1"
    gold_p = "CCC(C(=O)C1CCCCC1)C(C)C(=O)c1ccccc1"

    cgr_wrong = reconstruct_unmapped_cgr(subs, "[C-]#N", wrong_p)
    cgr_gold = reconstruct_unmapped_cgr(subs, "[C-]#N", gold_p)

    assert cgr_gold.unactivated_cc_sigma_broken == 0
    assert cgr_gold.be_edit_l1 <= 3.0
    assert cgr_wrong.unactivated_cc_sigma_broken >= 1
    assert cgr_wrong.be_edit_l1 > cgr_gold.be_edit_l1

    # Multi-substrate coupling: dropped co-substrate gives ratio < 1.0 vs 1.0
    subs2 = ["Br", "BrCc1ccncc1", "CCOC(=O)Cn1ccc(-c2cc(Cl)ccc2C(F)(F)F)cc1=O"]
    drop_p = "O=C(O)Cn1ccc(-c2cc(Cl)ccc2C(F)(F)F)cc1=O"
    keep_p = "CCOC(=O)C(Cc1ccncc1)n1ccc(-c2cc(Cl)ccc2C(F)(F)F)cc1=O"
    assert reconstruct_unmapped_cgr(subs2, "", drop_p).co_sub_incorporated_ratio < 0.99
    assert reconstruct_unmapped_cgr(subs2, "", keep_p).co_sub_incorporated_ratio == 1.0


def test_bidirectional_be_unfolding_aldol_and_desalted_corey_chaykovsky() -> None:
    # 1. Aldol condensation
    ald_chain = unfold_bidirectional_be_chain(
        ["CC=O", "CC=O"],
        "[OH-]",
        "CC=CC=O",
        max_elapsed_ms=450.0,
    )
    assert ald_chain is not None and len(ald_chain) >= 2
    assert any(st.step_type == "retro_elimination_forward" for st in ald_chain)
    rep_ald = audit_predicted_pathway(
        _AuditProxy(
            pathway_id="l2_beam_test_aldol",
            reactant_smiles="CC=O.CC=O",
            major_product_smiles="CC=CC=O",
            steps_raw=[
                (st.name_zh, st.name_en, f"{st.reactant_smiles}>>{st.all_product_smiles}")
                for st in ald_chain
            ],
        )
    )
    assert rep_ald.passed_strict_gate is True
    assert rep_ald.charge_conserved_ratio == 1.0

    # 2. Corey-Chaykovsky WITH [Na+] spectator in substrate list (de-salting test)
    cc_subs = ["C=C(C(C)=O)c1ccc(CCCC)cc1", "C[S+](C)C", "[H-]", "[I-]", "[Na+]"]
    cc_reag = "CN(C)C=O"
    cc_tgt = "CCCCc1ccc(C2(C(C)=O)CC2)cc1"
    cc_chain = unfold_bidirectional_be_chain(
        cc_subs,
        cc_reag,
        cc_tgt,
        max_elapsed_ms=650.0,
    )
    assert cc_chain is not None and len(cc_chain) >= 2
    assert cc_chain[-1].step_type == "retro_ring_closure_forward"
    rep_cc = audit_predicted_pathway(
        _AuditProxy(
            pathway_id="l2_beam_test_cc",
            reactant_smiles="C=C(C(C)=O)c1ccc(CCCC)cc1",
            major_product_smiles=cc_tgt,
            steps_raw=[
                (st.name_zh, st.name_en, f"{st.reactant_smiles}>>{st.all_product_smiles}")
                for st in cc_chain
            ],
        )
    )
    assert rep_cc.passed_strict_gate is True

    # 3. Zwitterion intramolecular tautomer neutralization
    assert _neutralize_zwitterion_tautomer("CC([O-])(Cl)[NH2+]C") == "CNC(C)(O)Cl"


def test_un_unfolded_macro_pathway_preserves_target_proposer_invariant(monkeypatch) -> None:
    chain = unfold_macro_pathway_to_elementary_chain(
        ["CCO"],
        "",
        "c1ccccc1",
        max_elapsed_ms=90.0,
    )
    assert chain is None
    macro_bp = BeamSearchPathway(
        pathway_id="l5_macro_1",
        reactant_smiles="CCO",
        major_product_smiles="c1ccccc1",
        all_product_smiles="c1ccccc1",
        total_score=8.0,
        depth=1,
        is_macro_only=True,
    )
    assert macro_bp.is_macro_only is True

    retro = generate_retro_elementary_precursors("CC=CC=O", ["O"], max_precursors=6)
    assert any(c.step_type == "retro_elimination_forward" for _p, c in retro)

    monkeypatch.setenv("ORGCHEM_BIBE_UNFOLD", "0")
    fallback_none = unfold_macro_pathway_to_elementary_chain(
        ["CCO"], "", "c1ccccc1", max_elapsed_ms=60.0
    )
    assert fallback_none is None


def test_fast_cdft_and_isomer_conditioned_least_motion_law(monkeypatch) -> None:
    p1 = compute_fast_cdft_site_profile("C=CC=O")
    p2 = compute_fast_cdft_site_profile("C=CC=O")
    assert p1 == p2
    assert p1.num_atoms == 4
    assert p1.fukui_plus[2] > p1.fukui_plus[1]
    assert p1.fukui_plus[0] > p1.fukui_plus[1]

    arb = CGRBiBEESMArbiter(
        enabled=True,
        weights=[0.0] * len(ARB_FEATURE_NAMES),
        hard_cc_penalty=1.15,
    )
    # 1. Constitutional isomers: Stetter wrong isomer penalized vs clean gold isomer
    subs = ["O=CC1CCCCC1", "CCC=C(C)C(=O)c1ccccc1"]
    wrong_bp = _DummyPathway("CCC(C(=O)c1ccccc1)C(C)C(=O)C1CCCCC1", is_macro_only=True)
    gold_bp = _DummyPathway("CCC(C(=O)C1CCCCC1)C(C)C(=O)c1ccccc1", is_macro_only=True)
    new_comb, fdict = arb.score_pool(
        [wrong_bp, gold_bp],
        np.array([9.2403, 9.1957], dtype=np.float32),
        subs,
        "[C-]#N",
    )
    assert fdict[0]["isomer_least_motion_violation"] >= 1.0
    assert fdict[1]["isomer_least_motion_violation"] == 0.0
    assert new_comb[1] > new_comb[0]

    # 2. Non-isomer sigmatropic rearrangement (Ireland-Claisen-like): must NOT trigger isomer violation
    rearr_subs = ["CC=CCOC(=O)C"]
    rearr_bp = _DummyPathway("CC(C=C)C(=O)O", is_macro_only=True)
    other_bp = _DummyPathway("CC=CCO", is_macro_only=True)
    _c2, fdict2 = arb.score_pool(
        [rearr_bp, other_bp],
        np.array([9.0, 8.5], dtype=np.float32),
        rearr_subs,
        "",
    )
    assert fdict2[0]["isomer_least_motion_violation"] == 0.0

    monkeypatch.setenv("ORGCHEM_CGR_BIBE_ARBITER", "off")
    assert get_cgr_bibe_esm_arbiter() is None
    monkeypatch.delenv("ORGCHEM_CGR_BIBE_ARBITER", raising=False)
    reload_cgr_bibe_esm_arbiter()
