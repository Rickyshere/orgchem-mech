"""Unit tests for Phase 2 upgrades (#1, #2, #3, #4, #10, #12)."""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from orgchem_mech.chem.elementary_beam_search import _unfold_staged_macro_pathway_to_elementary_chain
from orgchem_mech.chem.fukuyama_rc_generator import generate_fukuyama_rc_candidates
from orgchem_mech.chem.llm_condition_parser import (
    deterministic_condition_parse,
    select_best_condition_parse,
    validate_and_canonicalize_condition_json,
)
from orgchem_mech.chem.rc_multistep_predictor import (
    get_rc_multistep_predictor,
    predict_atom_rc_probs,
    predict_bond_change_prior,
    predict_intermediate_progress,
)
from orgchem_mech.chem.reaction_center_constraints import (
    compute_reaction_center_priors,
    modulate_l4b_matrices_with_rc_prior,
    score_candidate_rc_alignment,
)
from orgchem_mech.chem.reaction_family_router import classify_reaction_families
from orgchem_mech.chem.template_retrieval_supplement import (
    filter_template_product,
    get_tier1_rc_templates,
    propose_template_supplement_pathways,
)


def test_reaction_family_soft_routing() -> None:
    f_ra = classify_reaction_families(
        ["CC(=O)C", "NCC"],
        "NaBH3CN, MeOH, AcOH",
        deterministic_condition_parse("NaBH3CN, MeOH, AcOH").to_dict(),
    )
    assert f_ra[0][0] == "reductive_amination"
    assert abs(sum(w for _, w in f_ra) - 1.0) < 0.02

    f_thio = classify_reaction_families(
        ["CC(=O)c1ccccc1"],
        "Lawesson's reagent, toluene, reflux",
        deterministic_condition_parse("Lawesson's reagent, toluene, reflux").to_dict(),
    )
    assert f_thio[0][0] == "thiol_thio_reaction"

    f_dep = classify_reaction_families(
        ["CC(C)(C)[Si](C)(C)OCCC1=CC=CC=C1"],
        "TBAF, THF, rt",
        deterministic_condition_parse("TBAF, THF, rt").to_dict(),
    )
    assert f_dep[0][0] == "deprotection_hydrolysis"

    f_coup = classify_reaction_families(
        ["Brc1ccccc1", "OB(O)c1ccc(C)cc1"],
        "Pd(PPh3)4, K2CO3, dioxane",
        deterministic_condition_parse("Pd(PPh3)4, K2CO3, dioxane").to_dict(),
    )
    assert f_coup[0][0] == "cross_coupling_organometallic"

    f_tandem = classify_reaction_families(
        ["COC(=O)c1cc2ccccc2[nH]1"],
        "1) Me3SiI, CH2Cl2, reflux; 2) MeOH, rt",
        deterministic_condition_parse("1) Me3SiI, CH2Cl2, reflux; 2) MeOH, rt").to_dict(),
    )
    assert any(f == "multistep_tandem" for f, _ in f_tandem)


def test_rc_priors_and_l4b_soft_modulation() -> None:
    mol = Chem.MolFromSmiles("CCCCCC(=O)CC")
    assert mol is not None
    fams = classify_reaction_families(["CCCCCC(=O)CC"], "NaBH4, MeOH")
    priors = compute_reaction_center_priors(mol, "NaBH4, MeOH", family_weights=fams)
    atom_sc = priors["atom_scores"]
    assert atom_sc.shape == (mol.GetNumAtoms(),)
    # Carbonyl C/O (idx 5, 6) must outscore remote terminal alkyl C (idx 0)
    assert float(atom_sc[5]) > float(atom_sc[0])
    assert float(atom_sc[6]) > float(atom_sc[0])

    n = mol.GetNumAtoms()
    brk = np.full((n, n), 0.2, dtype=np.float32)
    frm = np.full((n, n), 0.2, dtype=np.float32)
    brk_m, frm_m = modulate_l4b_matrices_with_rc_prior(mol, brk, frm, priors, strength=0.28)
    assert brk_m.shape == (n, n) and frm_m.shape == (n, n)
    # Reactive carbonyl bond boosted while non-target entries remain > 0 (soft constraint)
    assert float(brk_m[5, 6]) > float(brk_m[0, 1]) > 0.0

    # Candidate changing carbonyl aligns better than candidate modifying inert alkane
    assert score_candidate_rc_alignment(["CCCCCC(=O)CC"], "CCCCCC(O)CC", priors) > 0.50


def test_rc_multistep_predictor_loads_and_scores() -> None:
    model = get_rc_multistep_predictor()
    assert model is not None
    assert model["meta"].get("zero_tier2_tier3_leakage") is True
    mol = Chem.MolFromSmiles("O=C(C)c1ccccc1")
    probs = predict_atom_rc_probs(mol, deterministic_condition_parse("NaBH4, MeOH").to_dict())
    assert probs is not None and probs.shape == (mol.GetNumAtoms(),)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))

    bp = predict_bond_change_prior(["O=C(C)c1ccccc1"], "CC(O)c1ccccc1", "redox_oxidation_reduction")
    assert 0.0 <= bp <= 1.0
    ip = predict_intermediate_progress(0, 1, 0, 0, 0.0, 2, True)
    assert 0.0 <= ip <= 1.0


def test_fukuyama_rc_generator_core_families() -> None:
    def _canon(s: str) -> str:
        return Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True)

    # 1. TBS deprotection with TBAF
    c1 = generate_fukuyama_rc_candidates(
        ["CC(C)(C)[Si](C)(C)OCCc1ccccc1"],
        "TBAF, THF",
        deterministic_condition_parse("TBAF, THF").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("OCCc1ccccc1") for c in c1)

    # 2. Lawesson thionation
    c2 = generate_fukuyama_rc_candidates(
        ["CC(=O)c1ccccc1"],
        "Lawesson's reagent, toluene, reflux",
        deterministic_condition_parse("Lawesson's reagent, toluene, reflux").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("CC(=S)c1ccccc1") for c in c2)

    # 3. Bischler-Napieralski cyclization with POCl3
    c3 = generate_fukuyama_rc_candidates(
        ["CC(=O)NCCc1ccccc1"],
        "POCl3, toluene, reflux",
        deterministic_condition_parse("POCl3, toluene, reflux").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("CC1=NCCc2ccccc21") for c in c3)

    # 4. Staudinger aziridination with Ph3P
    c4 = generate_fukuyama_rc_candidates(
        ["OCC(N=[N+]=[N-])c1ccccc1"],
        "Ph3P, toluene, reflux",
        deterministic_condition_parse("Ph3P, toluene, reflux").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("c1ccc(C2CN2)cc1") for c in c4)

    # 5. Corey-Winter alkene synthesis with (MeO)3P
    c5 = generate_fukuyama_rc_candidates(
        ["S=C1OC(c2ccccc2)C(c2ccccc2)O1"],
        "(MeO)3P, reflux",
        deterministic_condition_parse("(MeO)3P, reflux").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("C(=Cc1ccccc1)c1ccccc1") for c in c5)

    # 6. Named total-synthesis routes that require condition-aware admission
    c6 = generate_fukuyama_rc_candidates(
        ["CC(CC(=O)O)c1ccccc1"],
        "[CH2-][N+]#N, Et2O, rt",
        deterministic_condition_parse("[CH2-][N+]#N, Et2O, rt").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("COC(=O)CC(C)c1ccccc1") for c in c6)

    c7 = generate_fukuyama_rc_candidates(
        ["O=C(O)C1(c2ccccc2)CCCC1"],
        "ClCO2Et, Et3N, acetone, 0 °C; NaN3, H2O, reflux",
        deterministic_condition_parse("ClCO2Et, Et3N, acetone, 0 °C; NaN3, H2O, reflux").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("O=C=NC1(c2ccccc2)CCCC1") for c in c7)

    c8 = generate_fukuyama_rc_candidates(
        ["Nc1ccccc1C(=O)O"],
        "1) HCl, NaNO2, H2O, 0 °C; 2) PhNMe2, 0 °C",
        deterministic_condition_parse("1) HCl, NaNO2, H2O, 0 °C; 2) PhNMe2, 0 °C").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == _canon("CN(C)c1ccc(N=Nc2ccccc2C(=O)O)cc1") for c in c8)


def test_template_supplement_filtering_and_retrieval() -> None:
    bank = get_tier1_rc_templates()
    assert bank is not None and bank["meta"]["zero_tier2_tier3_leakage"] is True
    # Filter must reject phantom elements (e.g. inventing Br when absent) & self-identity
    ok_bad, _ = filter_template_product(["CC(=O)C"], "CC(=O)CBr", "nucleophilic_addition", None, {})
    assert ok_bad is False
    ok_same, _ = filter_template_product(["CC(=O)C"], "CC(=O)C", "nucleophilic_addition", None, {})
    assert ok_same is False

    # Propose returns only valid closed-shell pathways
    cands = propose_template_supplement_pathways(
        ["COC(=O)c1ccccc1"],
        "NaOH, H2O",
        deterministic_condition_parse("NaOH, H2O").to_dict(),
    )
    for c in cands:
        assert c.pathway_id.startswith("tpl_supp_")
        assert Chem.MolFromSmiles(c.major_product_smiles) is not None


def test_select_best_condition_parse_arbitrates_conflicts() -> None:
    raw = "POCl3, toluene, reflux"
    llm_bad = validate_and_canonicalize_condition_json(
        {"active_reagent_smiles": ["O=C(Cl)Cl"], "solvent_smiles": ["Cc1ccccc1"], "confidence": 0.9},
        raw,
        merge_deterministic=False,
    )
    det = deterministic_condition_parse(raw)
    chosen = select_best_condition_parse(
        llm_bad,
        det,
        raw,
        "CC(=O)NCCc1ccccc1",
        family_hint="cyclization_pericyclic",
        candidate_consistency_scores={"llm": 0.1, "det": 0.9},
    )
    assert "O=P(Cl)(Cl)Cl" in chosen.active_reagent_smiles
    assert "O=C(Cl)Cl" not in chosen.active_reagent_smiles


def test_selenoxide_rule_requires_selenium_reagent_not_generic_oxidant() -> None:
    def _canon(s: str) -> str:
        return Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True)

    alkene_tgt = _canon("CC1=CCCCC1")
    c_h2o2 = generate_fukuyama_rc_candidates(
        ["CC1CCCCC1"],
        "H2O2, H2O",
        deterministic_condition_parse("H2O2, H2O").to_dict(),
    )
    assert not any(_canon(c.major_product_smiles) == alkene_tgt for c in c_h2o2)

    c_mcpba = generate_fukuyama_rc_candidates(
        ["CC1CCCCC1"],
        "mCPBA, CH2Cl2",
        deterministic_condition_parse("mCPBA, CH2Cl2").to_dict(),
    )
    assert not any(_canon(c.major_product_smiles) == alkene_tgt for c in c_mcpba)

    c_phsecl = generate_fukuyama_rc_candidates(
        ["CC1CCCCC1"],
        "PhSeCl, H2O2",
        deterministic_condition_parse("PhSeCl, H2O2").to_dict(),
    )
    assert any(_canon(c.major_product_smiles) == alkene_tgt for c in c_phsecl)


def test_staged_macro_unfolding_into_conserved_dbe_chain() -> None:
    tgt = Chem.MolToSmiles(Chem.MolFromSmiles("CC(O)C"), isomericSmiles=False, canonical=True)
    chain = _unfold_staged_macro_pathway_to_elementary_chain(
        ["CC(=O)C"],
        "[BH4-].O",
        tgt,
        max_elapsed_ms=600.0,
    )
    assert chain is not None and len(chain) >= 1
    assert any(tgt in step.all_product_smiles.split(".") for step in chain)

    impossible = _unfold_staged_macro_pathway_to_elementary_chain(
        ["c1ccccc1"],
        "[Pd]",
        "c1ccc(-c2ccccc2)cc1",
        max_elapsed_ms=150.0,
    )
    assert impossible is None

