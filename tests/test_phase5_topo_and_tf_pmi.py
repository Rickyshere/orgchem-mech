"""Unit tests for Phase 5 condition parser hygiene, topological proposers, and TF-PMI arbiter."""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from orgchem_mech.chem.elementary_beam_search import BeamSearchPathway, select_l5_admission_indices
from orgchem_mech.chem.fukuyama_rc_generator import generate_fukuyama_rc_candidates
from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse
from orgchem_mech.chem.tf_pmi_arbiter import TF_PMI_FEATURE_NAMES, TFPMIArbiter


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    assert m is not None
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def test_condition_parser_no_fake_methane_and_parses_temp_and_cosubstrates() -> None:
    res_temp = deterministic_condition_parse("230 °C, 102 mmHg")
    assert "C" not in (res_temp.l5_reagent_smiles or "").split(".")
    assert res_temp.switches["is_heated"] is True

    res_nhk = deterministic_condition_parse("PhCHO, CrCl2 (2 eq), THF, 0 °C to rt")
    frags = set((res_nhk.l5_reagent_smiles or "").split("."))
    assert "C" not in frags
    assert "O=Cc1ccccc1" in frags
    assert "[Cl][Cr][Cl]" in frags
    assert res_nhk.switches["is_cold"] is True


def test_topological_pericyclic_and_organometallic_proposers_are_macro_only_and_gated() -> None:
    # 1. Enyne RCM (Grubbs Ru)
    cond_rcm = "Grubbs, CH2Cl2, reflux"
    parsed_rcm = deterministic_condition_parse(cond_rcm).to_dict()
    cands_rcm = generate_fukuyama_rc_candidates(
        ["C=CCCCC1C(=O)CCC1C#CC(=O)OC"],
        cond_rcm,
        parsed_cond_json=parsed_rcm,
    )
    prods_rcm = {_canon(c.major_product_smiles) for c in cands_rcm}
    assert _canon("C=C(C(=O)OC)C1=CCCCC2C(=O)CCC12") in prods_rcm
    assert all(c.is_macro_only for c in cands_rcm)

    # Gate check: Enyne RCM must NOT fire under unrelated NaOH/H2O conditions
    parsed_naoh = deterministic_condition_parse("NaOH, H2O").to_dict()
    cands_naoh = generate_fukuyama_rc_candidates(
        ["C=CCCCC1C(=O)CCC1C#CC(=O)OC"],
        "NaOH, H2O",
        parsed_cond_json=parsed_naoh,
    )
    assert not any("enyne_rcm_graph" in (c.rationale_zh or "") for c in cands_naoh)

    # 2. Mukaiyama [3+2]
    cond_muk = "2 eq PhN=C=O, Et3N, benzene, rt to 80 °C"
    parsed_muk = deterministic_condition_parse(cond_muk).to_dict()
    cands_muk = generate_fukuyama_rc_candidates(
        ["CC[N+](=O)[O-]", "C=COC(C)=O"],
        cond_muk,
        parsed_cond_json=parsed_muk,
    )
    assert _canon("CC(=O)OC1CC(C)=NO1") in {_canon(c.major_product_smiles) for c in cands_muk}
    assert all(c.is_macro_only for c in cands_muk)

    # 3. NHK (CrCl2 + PhCHO)
    cond_nhk = "PhCHO, CrCl2 (2 eq), THF, 0 °C to rt"
    parsed_nhk = deterministic_condition_parse(cond_nhk).to_dict()
    cands_nhk = generate_fukuyama_rc_candidates(
        ["CC=CCBr"],
        cond_nhk,
        parsed_cond_json=parsed_nhk,
    )
    assert _canon("C=CC(C)C(O)c1ccccc1") in {_canon(c.major_product_smiles) for c in cands_nhk}
    assert all(c.is_macro_only for c in cands_nhk)

    # 4. Tsuji-Trost vinyl epoxide + dimethyl malonate
    cond_pd = "Pd(PPh3)4, THF"
    parsed_pd = deterministic_condition_parse(cond_pd).to_dict()
    cands_pd = generate_fukuyama_rc_candidates(
        ["C1=CC2OC2C1", "COC(=O)CC(=O)OC"],
        cond_pd,
        parsed_cond_json=parsed_pd,
    )
    assert _canon("COC(=O)C(C(=O)OC)C1C=CC(O)C1") in {_canon(c.major_product_smiles) for c in cands_pd}
    assert all(c.is_macro_only for c in cands_pd)


def test_tf_pmi_arbiter_margin_gate_and_elec_ok_invariant(monkeypatch) -> None:
    called = {"count": 0}

    def _fail_if_called(*args, **kwargs):
        called["count"] += 1
        return None

    monkeypatch.setattr("orgchem_mech.chem.tf_pmi_arbiter.extract_tf_pmi_features", _fail_if_called)

    arb = TFPMIArbiter(
        enabled=True,
        weights=[0.2] * len(TF_PMI_FEATURE_NAMES),
        alpha_scale=0.6,
        margin_gate=1.5,
    )
    bps = [
        BeamSearchPathway(pathway_id="p1", reactant_smiles="CCBr", major_product_smiles="CCO", all_product_smiles="CCO", total_score=10.0, depth=1),
        BeamSearchPathway(pathway_id="p2", reactant_smiles="CCBr", major_product_smiles="C=C", all_product_smiles="C=C", total_score=5.0, depth=1),
    ]
    out = arb.score_pool(bps, np.array([10.0, 5.0], dtype=np.float32), ["CCBr"], ["CCBr", "[OH-]"], "[OH-]", elec_ok=[True, True])
    assert called["count"] == 0
    assert np.allclose(out, np.array([10.0, 5.0], dtype=np.float32))

    # Even when margin is tight, elec_ok=False candidate must never trigger or get boosted
    bps3 = bps + [
        BeamSearchPathway(pathway_id="p3", reactant_smiles="CCBr", major_product_smiles="CC[O-]", all_product_smiles="CC[O-]", total_score=9.5, depth=1),
    ]
    out3 = arb.score_pool(
        bps3,
        np.array([10.0, 5.0, 9.5], dtype=np.float32),
        ["CCBr"],
        ["CCBr", "[OH-]"],
        "[OH-]",
        elec_ok=[True, True, False],
    )
    assert called["count"] == 0
    assert out3[2] == 9.5


def test_l5_rc_mmr_collapses_duplicate_products_and_keeps_distinct_edits() -> None:
    preds = [
        {"smiles": "CC(=O)Cc1ccccc1", "prob": 0.92, "vote_frac": 1.0},
        # Keto/enol competitor: canonical tautomer folding keeps it from consuming
        # the first distinct-reaction-center slot by itself.
        {"smiles": "C=C(O)Cc1ccccc1", "prob": 0.80, "vote_frac": 1.0},
        {"smiles": "O=C(Cc1ccccc1)C", "prob": 0.78, "vote_frac": 0.9},
        {"smiles": "CC(O)c1ccccc1", "prob": 0.74, "vote_frac": 1.0},
        {"smiles": "CC(=O)c1ccccc1", "prob": 0.70, "vote_frac": 1.0},
        {"smiles": "CC(=O)O", "prob": 0.69, "vote_frac": 1.0},
    ]
    selected = select_l5_admission_indices(preds, ["CC(=O)Cc1ccccc1"], 4)
    assert len(selected) == 4
    assert selected[0] == 0
    # Exact/canonical duplicate rows must not both be admitted.
    assert not ({0, 2} <= set(selected))
    # A lower-ranked distinct edit remains represented.
    assert 3 in selected or 4 in selected or 5 in selected
