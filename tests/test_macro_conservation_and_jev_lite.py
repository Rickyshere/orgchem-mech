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


def test_chem_jev_lite_v2_and_reaction_diff_features() -> None:
    from orgchem_mech.chem.l6_chem_jev_lite import (
        ChemJevEnsembleWrapper,
        ChemJevLiteV2Model,
        extract_reaction_diff_and_fg_features,
    )

    diff = extract_reaction_diff_and_fg_features(["O=Cc1ccccc1"], ["OCc1ccccc1", "O=Cc1ccccc1"])
    assert diff.shape == (2, 268)
    assert diff.dtype == np.float32
    # Second candidate equals reactant -> zero diff
    assert float(np.abs(diff[1]).max()) == 0.0
    # First candidate converted C=O -> OH -> nonzero diff & negative C=O delta, positive OH delta
    assert diff[0, 256 + 0] < 0.0
    assert diff[0, 256 + 3] > 0.0

    torch.manual_seed(7)
    m1 = ChemJevLiteV2Model()
    m2 = ChemJevLiteV2Model()
    ens = ChemJevEnsembleWrapper([m1, m2], plaus_temperature=1.2)
    ens.eval()

    bsz, k_len = 2, 4
    ctx = torch.randn(bsz, 1536)
    c1 = torch.randn(bsz, k_len, 1536)
    c2 = torch.randn(bsz, k_len, 1536)
    f1 = torch.randn(bsz, k_len, 64)
    f2 = torch.randn(bsz, k_len, 64)
    cond = torch.randn(bsz, 28)
    d1 = torch.randn(bsz, k_len, 268)
    d2 = torch.randn(bsz, k_len, 268)
    pad = torch.tensor([[False, False, False, True], [False, False, True, True]])

    with torch.no_grad():
        o1 = ens(ctx, c1, f1, pad, cond_vec=cond, diff_vec=d1)
        o2 = ens(ctx, c2, f2, pad, cond_vec=cond, diff_vec=d2)
    assert o1["mech_logits"].shape == (bsz, len(MECHANISM_FAMILIES))
    assert o1["plaus_probs"].shape == (bsz, k_len)
    assert o1["list_logits"].shape == (bsz, k_len)
    assert o1["flag_logits"].shape == (bsz, k_len, len(RED_FLAG_CLASSES))
    # Head A remains strictly product-blind even in v2 ensemble
    assert float((o1["mech_logits"] - o2["mech_logits"]).abs().max().item()) == 0.0


def test_jev_v21_electronic_guardrail_and_l4c_anchor() -> None:
    from types import SimpleNamespace
    from orgchem_mech.chem.l6_chem_jev_lite import (
        ChemJevLiteV2Model,
        JevRouterConfig,
        _check_pathway_electronic_integrity,
        combine_jev_scores,
    )

    bad_bp = SimpleNamespace(
        pathway_id="polar_elem_1",
        major_product_smiles="[CH2]C",
        rationale_zh="极性消除路径",
        steps=[],
    )
    good_bp = SimpleNamespace(
        pathway_id="polar_elem_2",
        major_product_smiles="CCO",
        rationale_zh="极性亲核取代",
        steps=[],
    )
    assert _check_pathway_electronic_integrity(bad_bp, ["CCBr"], ["CCBr", "[OH-]"]) is False
    assert _check_pathway_electronic_integrity(good_bp, ["CCBr"], ["CCBr", "[OH-]"]) is True
    assert (
        _check_pathway_electronic_integrity(
            bad_bp,
            ["CCBr"],
            ["CCBr", "AIBN"],
            reagent_smiles_str="AIBN",
            parsed_cond_json={"switches": {"is_radical": True}},
        )
        is True
    )

    cfg = JevRouterConfig.from_dict({"w_raw": 0.25, "w_list": 1.0, "w_plaus": 0.45, "w_flag": 0.8, "w_l4c": 0.3})
    assert cfg.to_dict()["w_l4c"] == pytest.approx(0.3)
    comb_no = combine_jev_scores(
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
        1.0,
        np.zeros((2, 6), dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        JevRouterConfig.from_dict({**cfg.to_dict(), "w_l4c": 0.0}),
        l4c_scores=np.array([-2.0, 2.0], dtype=np.float32),
    )
    comb_yes = combine_jev_scores(
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
        1.0,
        np.zeros((2, 6), dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        cfg,
        l4c_scores=np.array([-2.0, 2.0], dtype=np.float32),
    )
    assert float(comb_yes[1] - comb_yes[0]) > float(comb_no[1] - comb_no[0])

    m_reg = ChemJevLiteV2Model(n_set_layers=2, diff_hidden=64, dropout=0.25)
    m_reg.eval()
    with torch.no_grad():
        out = m_reg(
            torch.randn(2, 1536),
            torch.randn(2, 3, 1536),
            torch.randn(2, 3, 64),
            cond_vec=torch.randn(2, 28),
            diff_vec=torch.randn(2, 3, 268),
        )
    assert out["list_logits"].shape == (2, 3)


def test_l6b_top4_inversion_arbiter_and_penalties(monkeypatch: pytest.MonkeyPatch) -> None:
    from orgchem_mech.chem.l6_chem_jev_lite import (
        Top4ArbiterEnsembleWrapper,
        Top4InversionArbiterModel,
        apply_l6b_top4_arbitration,
        build_top4_s1_rel_features,
        compute_precision_flag_penalty,
        get_l6b_top4_arbiter,
        reload_l6b_top4_arbiter,
    )

    feats = np.zeros((3, 64), dtype=np.float32)
    feats[:, 53] = 1.0  # h_parity_consistent=1 by default
    feats[0, 53] = 0.0  # candidate 0 triggers h_parity_mismatch -> +3.0
    feats[0, 56] = 1.0  # candidate 0 triggers spectator_ring_pattern_broken -> +3.5
    feats[1, 54] = 1.0  # col 54 excluded from hard penalty -> 0.0
    feats[2, 59] = 1.0  # candidate 2 triggers unjustified_strained_ring -> +2.5
    pens = compute_precision_flag_penalty(feats)
    assert pens.tolist() == pytest.approx([6.5, 0.0, 2.5])

    s1_rel = build_top4_s1_rel_features(
        np.array([10.0, 8.0, 6.0, 4.0], dtype=np.float32),
        np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float32),
        np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.7, 0.1, 0.1, 0.2], dtype=np.float32),
    )
    assert s1_rel.shape == (4, 8)
    assert s1_rel[0, 0] == pytest.approx(0.0)
    assert s1_rel[0, 4] == pytest.approx(0.0)
    assert s1_rel[3, 4] == pytest.approx(1.0)

    torch.manual_seed(11)
    a1 = Top4InversionArbiterModel()
    a2 = Top4InversionArbiterModel()
    ens = Top4ArbiterEnsembleWrapper([a1, a2]).eval()
    pad = torch.tensor([[False, False, False, False], [False, False, True, True]])
    with torch.no_grad():
        delta = ens(
            torch.randn(2, 1536),
            torch.randn(2, 4, 1536),
            torch.randn(2, 4, 64),
            torch.randn(2, 28),
            torch.randn(2, 4, 268),
            torch.randn(2, 4, 8),
            pad_mask=pad,
        )
    assert delta.shape == (2, 4)
    assert float(delta[0].sum().abs().item()) < 1e-4
    assert float(delta[1, :2].sum().abs().item()) < 1e-4
    assert float(delta[1, 2:].abs().max().item()) == 0.0

    # Top-4 membership lock check: Rank 5 stays strictly below Top-4 after penalty shift
    comb = np.array([10.0, 9.0, 8.0, 7.0, 6.5, 1.0], dtype=np.float32)
    det_pen = np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    top4_idx = np.array([0, 1, 2, 3], dtype=np.int64)
    new_comb = apply_l6b_top4_arbitration(
        comb,
        det_pen,
        np.array([-1.0, 1.5, -0.2, -0.3], dtype=np.float32),
        top4_idx,
        flag_scale=1.0,
        alpha_neural=1.0,
        margin_gate=0.0,
    )
    new_order = np.argsort(-new_comb).tolist()
    assert new_order[0] == 1
    assert set(new_order[:4]) == {0, 1, 2, 3}
    assert float(new_comb[new_order[3]]) > float(new_comb[4])

    monkeypatch.setenv("ORGCHEM_L6B_ARBITER_MODEL", "off")
    assert reload_l6b_top4_arbiter() is None
    assert get_l6b_top4_arbiter() is None
    monkeypatch.delenv("ORGCHEM_L6B_ARBITER_MODEL", raising=False)
    reload_l6b_top4_arbiter()

    # Verify v3 scaled model capacity (hidden_dim=384, diff_hidden=128, nhead=6, ff_dim=768)
    from orgchem_mech.chem.l6_chem_jev_lite import ChemJevLiteV2Model

    m_v3 = ChemJevLiteV2Model(
        hidden_dim=384,
        diff_hidden=128,
        n_set_layers=3,
        nhead=6,
        ff_dim=768,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        o_v3 = m_v3(
            torch.randn(2, 1536),
            torch.randn(2, 3, 1536),
            torch.randn(2, 3, 64),
            cond_vec=torch.randn(2, 28),
            diff_vec=torch.randn(2, 3, 268),
        )
    assert o_v3["list_logits"].shape == (2, 3)
    assert o_v3["plaus_probs"].shape == (2, 3)
