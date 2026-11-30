"""Unit tests for Hard Prerequisite Macro Conservation Audit & Phase 1 Chem-Jev-Lite."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from orgchem_mech.chem.l6_chem_jev_lite import (
    ChemJevLiteModel,
    JevRouterConfig,
    MECHANISM_FAMILIES,
    PROVENANCE_FEAT_SLICE,
    RED_FLAG_CLASSES,
    get_l6_chem_jev_lite,
    infer_mechanism_family_labels,
    reload_l6_chem_jev_lite,
    route_jev_group,
)
from orgchem_mech.chem.macro_conservation_audit import audit_pathway_group_conservation


def _stub(
    prod: str,
    *,
    all_prod: str | None = None,
    depth: int = 1,
    is_macro_only: bool = True,
    pathway_id: str = "l5_macro_1",
) -> SimpleNamespace:
    return SimpleNamespace(
        pathway_id=pathway_id,
        major_product_smiles=prod,
        all_product_smiles=all_prod or prod,
        depth=depth,
        is_macro_only=is_macro_only,
    )


def test_macro_conservation_catches_phase0_failures_without_gt_false_positives() -> None:
    cases = [
        # (name, subs, reags, wrong_stub, gt_stub, expected_flag)
        (
            "RSI_SYN_77_charge_drop",
            ["C[S-]", "C=CS(C)(=O)=O"],
            "",
            _stub("CSCCS(C)(=O)=O", is_macro_only=True),
            _stub("C=CSC", all_prod="C=CSC.C[S-](=O)=O", depth=4, is_macro_only=False, pathway_id="l2_beam_4"),
            "charged_input_neutral_macro_mismatch",
        ),
        (
            "RSI_SYN_15_h_loss",
            ["N", "C[OH2+]"],
            "",
            _stub("[NH3+]CO", is_macro_only=True),
            _stub("CO", all_prod="[NH4+].CO", is_macro_only=False, pathway_id="l2_beam_1"),
            "h_parity_mismatch",
        ),
        (
            "RSI_SYN_206_dearomatization_and_charge",
            ["[Br-]", "[NH2-]", "C[n+]1ccccc1"],
            "",
            _stub("CN1C=CC=CC1N", is_macro_only=True),
            _stub("[CH2-][n+]1ccccc1", all_prod="N.[CH2-][n+]1ccccc1.[Br-]", is_macro_only=False, pathway_id="l2_beam_1"),
            "unjustified_dearomatization",
        ),
        (
            "RSI_OME_NR-337_spectator_ring_shuffle",
            ["COC(=O)c1c(I)c(-c2ccccc2)c(N(C)C)c(C#N)c1-c1cccs1", "N#[C][Cu]"],
            "",
            _stub("COC(=O)c1c(C#N)c(-c2ccccc2)c(N(C)C)c(-c2cccs2)c1C#N"),
            _stub("COC(=O)c1c(C#N)c(-c2ccccc2)c(N(C)C)c(C#N)c1-c1cccs1"),
            "spectator_ring_pattern_broken",
        ),
        (
            "RSI_OME_NR-238_urea_byproduct",
            ["O=C(O)c1ccccc1", "Cc1cccc(N=C=Nc2ccc(Cl)cc2)c1", "Cc1ccccc1O", "CN(C)c1ccncc1"],
            "",
            _stub("Cc1cccc(NC(=O)Nc2ccc(Cl)cc2)c1"),
            _stub("Cc1ccccc1OC(=O)c1ccccc1"),
            "reagent_byproduct_trap",
        ),
        (
            "RSI_SYN_160_excess_atoms",
            ["O=Cc1ccccc1", "C=CC(C)=O"],
            "",
            _stub("O=C(C=Cc1ccccc1)C=Cc1ccccc1"),
            _stub("CC(=O)CCC(=O)c1ccccc1"),
            "excess_heavy_atoms",
        ),
        (
            "RSI_OME_NR-339_unjustified_epoxide",
            ["C#CC(O)(c1ccc(F)cc1)C(Br)CC"],
            "",
            _stub("C#CC1(c2ccc(F)cc2)OC1CC"),
            _stub("CCC(Br)=C(C(C)=O)c1ccc(F)cc1"),
            "unjustified_strained_ring",
        ),
        (
            "RSI_SYN_96_spurious_salt_dissoc",
            ["[Na][CH]1C=Cc2ccccc21", "COC(=O)[C-]([N+]#N)C(=O)OC"],
            "",
            _stub(
                "COC(=O)[C-](N=NC1C=Cc2ccccc21)C(=O)OC",
                all_prod="COC(=O)[C-](N=NC1C=Cc2ccccc21)C(=O)OC.[Na+]",
                depth=2,
                is_macro_only=False,
                pathway_id="l5_unfolded_1",
            ),
            _stub("COC(=O)[C]([Na])(N=NC1C=Cc2ccccc21)C(=O)OC", depth=1, is_macro_only=False, pathway_id="l2_beam_1"),
            "spurious_salt_dissociation",
        ),
    ]

    for name, subs, reags, w_stub, g_stub, expected_flag in cases:
        reps = audit_pathway_group_conservation(subs, reags, [w_stub, g_stub])
        assert expected_flag in reps[0].red_flags, f"{name}: expected {expected_flag} in {reps[0].red_flags}"
        assert reps[1].red_flags == [], f"{name}: unexpected GT red flags {reps[1].red_flags}"
        assert len(reps[0].feature_vector) == 14
        assert len(reps[1].feature_vector) == 14

    # Aqueous [OH-] catalyst in init_frags (e.g. Hofmann rearrangement) must NOT falsely flag charge drop
    reps_hof = audit_pathway_group_conservation(
        ["NC(=O)c1ccc(F)cc1", "[OH-]", "BrBr"],
        "",
        [_stub("Nc1ccc(F)cc1"), _stub("O=C([O-])c1ccc(F)cc1", all_prod="O=C([O-])c1ccc(F)cc1", is_macro_only=False)],
    )
    assert reps_hof[0].red_flags == [], f"Unexpected flag on Hofmann product: {reps_hof[0].red_flags}"


def test_chem_jev_lite_shapes_product_blindness_and_routing() -> None:
    torch.manual_seed(42)
    model = ChemJevLiteModel(emb_dim=1536, feat_dim=64, hidden_dim=256)
    model.eval()

    bsz, k_len = 2, 5
    ctx = torch.randn(bsz, 1536)
    cand1 = torch.randn(bsz, k_len, 1536)
    cand2 = torch.randn(bsz, k_len, 1536)
    feats1 = torch.randn(bsz, k_len, 64)
    feats2 = torch.randn(bsz, k_len, 64)
    pad = torch.tensor([[False, False, False, True, True], [False, False, False, False, True]])

    with torch.no_grad():
        out1 = model(ctx, cand1, feats1, pad)
        out2 = model(ctx, cand2, feats2, pad)

    assert out1["mech_logits"].shape == (bsz, len(MECHANISM_FAMILIES))
    assert out1["plaus_logits"].shape == (bsz, k_len)
    assert out1["plaus_probs"].shape == (bsz, k_len)
    assert out1["list_logits"].shape == (bsz, k_len)
    assert out1["flag_logits"].shape == (bsz, k_len, len(RED_FLAG_CLASSES))

    # Head A must be strictly product-blind
    max_diff = float((out1["mech_logits"] - out2["mech_logits"]).abs().max().item())
    assert max_diff == 0.0, f"Head A leaked candidate information: max_diff={max_diff}"

    # Verify provenance slice covers 36..48
    assert PROVENANCE_FEAT_SLICE == slice(36, 49)

    # Verify 3-way router logic (ACCEPT / DEMOTE / ESCALATE and non-empty guarantee)
    rcfg = JevRouterConfig(tau_accept=0.65, tau_veto=0.25, tau_margin=0.40)
    order, decisions, active_flags = route_jev_group(
        combined_scores=np.array([2.1, 1.0, -1.5], dtype=np.float32),
        plaus_probs=np.array([0.85, 0.45, 0.10], dtype=np.float32),
        flag_probs=np.array([[0.05] * 6, [0.10] * 6, [0.80, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        det_flags_list=[[], [], ["excess_heavy_atoms"]],
        cfg=rcfg,
    )
    assert order == [0, 1, 2]
    assert decisions[0] == "ACCEPT"
    assert decisions[1] == "ESCALATE"
    assert decisions[2] == "DEMOTE"
    assert "excess_heavy_atoms" in active_flags[2]

    # Even when all candidates are flagged/uncertain, top-1 is ESCALATE (never DEMOTE)
    order_all_bad, dec_all_bad, _ = route_jev_group(
        combined_scores=np.array([0.2, 0.1], dtype=np.float32),
        plaus_probs=np.array([0.15, 0.10], dtype=np.float32),
        flag_probs=np.array([[0.85] * 6, [0.90] * 6], dtype=np.float32),
        det_flags_list=[["h_parity_mismatch"], ["excess_heavy_atoms"]],
        cfg=rcfg,
    )
    assert dec_all_bad[order_all_bad[0]] == "ESCALATE"


def test_mechanism_labeler_and_env_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    vec_noop = infer_mechanism_family_labels(["CC(=O)NN", "CC=NNC(C)=O"], [], "CC(=O)NN")
    assert vec_noop[MECHANISM_FAMILIES.index("no_reaction_or_inert")] == 1.0

    vec_sn2 = infer_mechanism_family_labels(["CCBr", "[C-]#N"], [], "CCC#N")
    assert vec_sn2[MECHANISM_FAMILIES.index("nucleophilic_substitution")] == 1.0

    monkeypatch.setenv("ORGCHEM_L6_JEV_MODEL", "off")
    assert reload_l6_chem_jev_lite() is None
    assert get_l6_chem_jev_lite() is None
    monkeypatch.delenv("ORGCHEM_L6_JEV_MODEL", raising=False)
    reload_l6_chem_jev_lite()
