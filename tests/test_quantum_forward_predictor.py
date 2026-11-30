"""Tests for 3D Quantum Extended Hückel (rdEHTTools), CDFT Fukui functions, Klopman-Salem scoring,
and substrate-specific forward reaction & mechanism prediction (QEM-Flow).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from orgchem_mech.api.app import create_app
from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.quantum_eht import (
    compute_molecule_quantum_profile,
    format_quantum_priors_xml_for_llm,
    score_klopman_salem_interaction,
)

client = TestClient(create_app())


def test_3d_quantum_eht_and_cdft_fukui_descriptors() -> None:
    # Acrolein: C=CC=O -> carbonyl carbon has highest positive charge; alkene/carbonyl carbons carry LUMO f^+
    prof = compute_molecule_quantum_profile("C=CC=O")
    # Primary backend is the bundled GFN2-xTB ALPB solver; rdEHT is the fallback
    # when xTB is unavailable or the molecule is too large.
    assert prof.method.startswith("GFN2-xTB") or prof.method == "rdEHT_3D_YAeHMOP"
    assert prof.num_heavy_atoms == 4
    assert prof.homo_energy_ev < prof.lumo_energy_ev
    assert prof.homo_lumo_gap_ev > 1.0
    assert prof.chemical_hardness_ev > 0.5
    assert len(prof.atoms) == 4
    assert len(prof.top_nucleophilic_sites) >= 2
    assert len(prof.top_electrophilic_sites) >= 2

    # Carbonyl carbon C2 (index 2) must be the most positive heavy atom and
    # carbonyl oxygen O3 (index 3) must carry a clearly negative charge.  The
    # absolute magnitudes differ between GFN2-xTB and the EHT fallback, so the
    # test anchors the ranking plus backend-tolerant bounds.
    c_carbonyl = prof.atoms[2]
    o_carbonyl = prof.atoms[3]
    assert c_carbonyl.effective_charge == max(a.effective_charge for a in prof.atoms)
    assert c_carbonyl.effective_charge > 0.15
    assert o_carbonyl.effective_charge < -0.30

    xml = format_quantum_priors_xml_for_llm([prof])
    assert "<quantum_electronic_priors" in xml
    assert "E_HOMO=" in xml
    assert "f-=" in xml and "f+=" in xml


def test_forward_prediction_substrate_specific_alkenes() -> None:
    # 1. 1-Methylcyclohexene + HBr / ROOR -> anti-Markovnikov 1-bromo-2-methylcyclohexane (2 steps, radical fishhooks)
    _, _, cands_rad = predict_substrate_reaction_pathways("CC1=CCCCC1", "HBr / ROOR，hν")
    assert len(cands_rad) >= 2
    primary_rad = cands_rad[0]
    assert primary_rad.pathway_id == "alkene_hbr_radical"
    assert primary_rad.major_product_smiles == "CC1CCCCC1Br"
    assert primary_rad.verified_spec is not None
    assert primary_rad.verified_spec.steps[0].reaction_class == "radical"

    # 2. 1-Methylcyclohexene + dry HBr -> Markovnikov 1-bromo-1-methylcyclohexane (2 steps, polar curved arrows)
    _, _, cands_mk = predict_substrate_reaction_pathways("CC1=CCCCC1", "干燥 HBr")
    assert cands_mk[0].pathway_id == "alkene_hx_markovnikov"
    assert cands_mk[0].major_product_smiles == "CC1(Br)CCCCC1"

    # 3. 3-Methyl-1-butene + HBr -> triggers automatic 1,2-hydride shift to tertiary carbocation -> 2-bromo-2-methylbutane!
    _, _, cands_shift = predict_substrate_reaction_pathways("CC(C)C=C", "干燥 HBr")
    assert cands_shift[0].pathway_id == "alkene_hx_markovnikov"
    assert cands_shift[0].major_product_smiles == "CCC(C)(C)Br"
    assert cands_shift[0].verified_spec is not None
    assert len(cands_shift[0].verified_spec.steps) == 3

    # 4. 1-Methylcyclohexene + BH3·THF, H2O2/NaOH -> anti-Markovnikov 2-methylcyclohexanol
    _, _, cands_hb = predict_substrate_reaction_pathways("CC1=CCCCC1", "① BH₃·THF ② H₂O₂ / NaOH")
    assert cands_hb[0].pathway_id == "alkene_hydroboration"
    assert cands_hb[0].major_product_smiles == "CC1CCCCC1O"


def test_forward_prediction_epoxide_acid_vs_base_regioselectivity() -> None:
    # Propylene oxide (CC1CO1):
    # Basic CH3ONa / CH3OH -> SN2 at less hindered C -> 1-methoxy-2-propanol (COCC(C)O)
    _, _, cands_base = predict_substrate_reaction_pathways("CC1CO1", "CH₃ONa / CH₃OH")
    assert cands_base[0].pathway_id == "epoxide_base_sn2"
    assert cands_base[0].major_product_smiles == "COCC(C)O"

    # Acidic CH3OH / H+ -> SN1-like charge-controlled attack at more substituted C -> 2-methoxy-1-propanol (COC(C)CO)
    _, _, cands_acid = predict_substrate_reaction_pathways("CC1CO1", "CH₃OH / H⁺")
    assert cands_acid[0].pathway_id == "epoxide_acid_sn1like"
    assert cands_acid[0].major_product_smiles == "COC(C)CO"


def test_forward_prediction_halide_e2_saytzeff_hofmann_sn2_competition() -> None:
    # 2-Bromobutane + KOH / EtOH, heat -> E2 Saytzeff 2-butene primary, Hofmann 1-butene & SN2 2-butanol competing
    _, _, cands_e2 = predict_substrate_reaction_pathways("CCC(C)Br", "KOH / 乙醇，加热")
    assert cands_e2[0].pathway_id == "halide_e2_1"
    assert cands_e2[0].major_product_smiles == "CC=CC"
    competing_prds = {c.major_product_smiles for c in cands_e2}
    assert "C=CCC" in competing_prds
    assert "CCC(C)O" in competing_prds

    # 2-Bromobutane + bulky base t-BuOK -> E2 Hofmann 1-butene becomes primary!
    _, _, cands_hof = predict_substrate_reaction_pathways("CCC(C)Br", "t-BuOK / t-BuOH，加热")
    assert cands_hof[0].major_product_smiles == "C=CCC"


def test_forward_prediction_ketone_baeyer_villiger_and_aldol_and_beckmann() -> None:
    # 2-Methylcyclohexanone + m-CPBA -> secondary C migrates over primary CH2 -> 6-methyl-epsilon-caprolactone
    _, _, cands_bv = predict_substrate_reaction_pathways("CC1CCCCC1=O", "m-CPBA")
    assert cands_bv[0].pathway_id == "ketone_baeyer_villiger_1"
    assert cands_bv[0].major_product_smiles == "CC1CCCCC(=O)O1"

    # Propanal + dilute NaOH, heat -> 2-methyl-2-pentenal (substrate-specific self-aldol condensation)
    _, _, cands_ald = predict_substrate_reaction_pathways("CCC=O", "稀 NaOH，加热")
    assert cands_ald[0].pathway_id == "carbonyl_aldol_condensation"
    assert cands_ald[0].major_product_smiles == "CCC=C(C)C=O"

    # Cyclopentanone oxime + H2SO4 -> delta-valerolactam (O=C1CCCCN1)
    _, _, cands_bk = predict_substrate_reaction_pathways("ON=C1CCCC1", "浓 H₂SO₄，加热")
    assert cands_bk[0].pathway_id == "oxime_beckmann_1"
    assert cands_bk[0].major_product_smiles == "O=C1CCCCN1"

    # Propanoic acid + EtOH / H2SO4 -> ethyl propanoate (Fischer esterification)
    _, _, cands_fs = predict_substrate_reaction_pathways("CCC(=O)O", "CH₃CH₂OH / 浓 H₂SO₄")
    assert cands_fs[0].pathway_id == "carboxylic_fischer_esterification"
    assert cands_fs[0].major_product_smiles == "CCOC(=O)CC"

    # Methyl benzoate + NaOH / H2O -> benzoic acid (ester saponification)
    _, _, cands_sp = predict_substrate_reaction_pathways("COC(=O)c1ccccc1", "NaOH / H₂O")
    assert cands_sp[0].pathway_id == "ester_saponification"
    assert cands_sp[0].major_product_smiles == "O=C(O)c1ccccc1"

    # Isobutane + Br2 / hv -> tert-butyl bromide (3° C-H radical bromination over 1°)
    _, _, cands_rch = predict_substrate_reaction_pathways("CC(C)C", "Br₂ / hν")
    assert cands_rch[0].pathway_id == "radical_ch_halogenation_1"
    assert cands_rch[0].major_product_smiles == "CC(C)(C)Br"


def test_api_forward_prediction_and_dev_trace_quantum_recording() -> None:
    client.delete("/api/dev/traces")

    res = client.post(
        "/api/mechanism/query",
        json={
            "reactant": "1-甲基环己烯",
            "conditions": "HBr / ROOR，hν",
            "query": "1-甲基环己烯 + HBr / ROOR，hν",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["matched"] is True
    assert body["mechanism"]["source"] == "qem_forward_predicted"
    assert body["mechanism"]["verified"] is True
    assert body["prediction"] is not None
    assert body["prediction"]["major_product"]["smiles"] == "CC1CCCCC1Br"
    assert len(body["prediction"]["pathways"]) >= 2
    assert "<svg" in body["prediction"]["reactant"]["svg"]
    assert "<svg" in body["prediction"]["major_product"]["svg"]
    assert "<svg" in body["mechanism"]["steps"][0]["svg"]

    # Verify Ctrl+1 Developer Mode trace recorded the 3D Quantum EHT & Klopman-Salem entry
    traces = client.get("/api/dev/traces").json()["traces"]
    quantum_traces = [t for t in traces if t["kind"] == "quantum_eht"]
    assert len(quantum_traces) >= 1
    qt = quantum_traces[0]
    trace_method = qt["raw_output"]["quantum_profiles"][0]["method"]
    assert trace_method.startswith("GFN2-xTB") or trace_method == "rdEHT_3D_YAeHMOP"
    assert len(qt["parsed_output"]["candidate_pathways"]) >= 2


def test_unseen_multicomponent_and_cascade_forward_predictions() -> None:
    from rdkit import Chem

    def _c(s: str) -> str:
        return Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True)

    # 1. Robinson annulation (2-component unseen cascade)
    _, _, c_rob = predict_substrate_reaction_pathways("CC(=O)c1ccccc1.C=CC(C)=O", "NaOMe")
    assert c_rob and _c(c_rob[0].major_product_smiles) == _c("O=C1C=C(c2ccccc2)CCC1")

    # 2. Passerini 3-component reaction
    _, _, c_pas = predict_substrate_reaction_pathways("C=O.[C-]#[N+]c1ccccc1.CCC(=O)O", "acid")
    assert c_pas and _c(c_pas[0].major_product_smiles) == _c("CCC(=O)OCC(=O)Nc1ccccc1")

    # 3. Claisen-Schmidt crossed aldol condensation
    _, _, c_cs = predict_substrate_reaction_pathways("CC(C)=O.O=Cc1ccccc1", "[OH-], H2O")
    assert c_cs and _c(c_cs[0].major_product_smiles) == _c("CC(=O)C=Cc1ccccc1")

    # 4. Fries rearrangement under AlCl3 (must not be hijacked by ester saponification)
    _, _, c_fr = predict_substrate_reaction_pathways("CC(=O)Oc1ccc(C)cc1", "AlCl3")
    assert c_fr and _c(c_fr[0].major_product_smiles) == _c("CC(=O)c1cc(C)ccc1O")

    # 5. Swern mild oxidation with co-reagents in reactant SMILES
    _, _, c_sw = predict_substrate_reaction_pathways(
        "OCc1ccccc1.CS(C)=O.O=C(Cl)C(=O)Cl", "Low temperature (-78 C) CCN(CC)CC"
    )
    assert c_sw and _c(c_sw[0].major_product_smiles) == _c("O=Cc1ccccc1")


def test_api_multicomponent_cascade_prediction_rendering() -> None:
    res = client.post(
        "/api/reaction/predict",
        json={
            "reactant": "CC(=O)c1ccccc1.C=CC(C)=O",
            "conditions": "NaOMe",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["matched"] is True
    assert body["prediction"] is not None
    assert "<svg" in body["prediction"]["major_product"]["svg"]
    assert "<svg" in body["mechanism"]["overall_svg"]
    assert len(body["mechanism"]["steps"]) >= 1


def test_medchem_operators_general_chemistry() -> None:
    from rdkit import Chem

    def _c(smi: str) -> str:
        return Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False, canonical=True)

    # 1. Chemoselective ortho-halo phenol Williamson alkylation (must preserve halogen atom)
    _, _, c_ohp = predict_substrate_reaction_pathways(
        "Oc1ccc(O)c(Br)c1.BrCc1ccccc1", "[H-] [Na+]", run_visual_gate=False
    )
    assert c_ohp and _c(c_ohp[0].major_product_smiles) == _c("Oc1ccc(OCc2ccccc2)c(Br)c1")

    # 2. DCC amide coupling prefers less-hindered primary aliphatic amine over secondary amine
    _, _, c_dcc = predict_substrate_reaction_pathways(
        "CC(=O)O.NCCNC(C)C.C(=NC1CCCCC1)=NC1CCCCC1", "", run_visual_gate=False
    )
    assert c_dcc and _c(c_dcc[0].major_product_smiles) == _c("CC(=O)NCCNC(C)C")

    # 3. Explicit [BH4-] aldehyde reduction (must not emit radical [CH])
    _, _, c_bh4 = predict_substrate_reaction_pathways(
        "O=Cc1ccccc1", "[BH4-] [Na+] CO", run_visual_gate=False
    )
    assert c_bh4 and _c(c_bh4[0].major_product_smiles) == _c("OCc1ccccc1")


def test_polar_elementary_engine_single_step() -> None:
    from rdkit import Chem

    def _c(smi: str) -> str:
        return Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False, canonical=True)

    # 1. Lone-pair-assisted expulsion of H2O from hemiaminal -> iminium ion
    _, _, c_im = predict_substrate_reaction_pathways(
        "CNC([OH2+])N(C)C", "[Cl-]", run_visual_gate=False, elementary_step_only=True
    )
    assert c_im and _c(c_im[0].major_product_smiles) == _c("CNC=[N+](C)C")

    # 2. Tetrahedral collapse of anionic tetrahedral intermediate
    _, _, c_tc = predict_substrate_reaction_pathways(
        "CC([O-])(Cl)OC", "", run_visual_gate=False, elementary_step_only=True
    )
    assert c_tc and _c(c_tc[0].major_product_smiles) == _c("COC(C)=O")

    # 3. Acid-base proton transfer deprotonating protonated amide by water
    _, _, c_pt = predict_substrate_reaction_pathways(
        "CCC(N)=[OH+]", "O", run_visual_gate=False, elementary_step_only=True
    )
    assert c_pt and _c(c_pt[0].major_product_smiles) == _c("CCC(N)=O")


def test_l1_l2_l3_l4_and_strict_mech_gate_stack() -> None:
    from rdkit import Chem
    from orgchem_mech.chem.elementary_beam_search import (
        _workup_neutralize_single_ion,
        unfold_macro_pathway_to_elementary_chain,
    )
    from orgchem_mech.chem.l4_bond_flow_gnn import predict_bond_flow_matrices
    from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
    from orgchem_mech.chem.quantum_xtb import find_xtb_executable, run_xtb_gfn2
    from orgchem_mech.chem.stereochem_engine import compare_2d_and_3d_smiles

    def _c(smi: str) -> str:
        return Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False, canonical=True)

    # 1. L3: Bundled GFN2-xTB v6.8.0 + ALPB solvation works self-contained
    assert find_xtb_executable() is not None
    xtb_res = run_xtb_gfn2("CCO", solvent="water", compute_fukui=True)
    assert xtb_res is not None
    assert xtb_res.total_energy_eh < -10.0
    assert len(xtb_res.charges) == 3

    # 2. L2: Pure zero-macro-SMARTS Beam Search derives multi-step amide synthesis & passes strict MechGate
    _, _, c_beam = predict_substrate_reaction_pathways(
        "CC(=O)Cl.CCN", "", run_visual_gate=False, beam_search_only=True
    )
    amide_hits = [c for c in c_beam[:4] if c.major_product_smiles == "CCNC(C)=O"]
    assert amide_hits and audit_predicted_pathway(amide_hits[0]).passed_strict_gate is True

    # 3. Macro-to-Elementary A* Unfolding expands the 1-step macro acyl chloride
    #    -> amide prediction into validated elementary step(s).  The GNN may fuse
    #    bond formation and proton transfer into one step, so require >= 1 step
    #    and verify that the terminal product reaches the neutral amide.
    chain = unfold_macro_pathway_to_elementary_chain(["CC(=O)Cl", "CCN"], "", "CCNC(C)=O")
    assert chain is not None and len(chain) >= 1
    final_products = {
        _c(tok) for tok in chain[-1].all_product_smiles.split(".") if tok.strip()
    }
    target = _c("CCNC(C)=O")
    assert target in final_products or any(
        _workup_neutralize_single_ion(smi) == target for smi in final_products
    )

    # 4. L4b: Pure-CPU ONNX Bond-Electron Flow GNN produces valid [N, N] probability matrices
    mol = Chem.MolFromSmiles("CC(=O)Cl.CCN")
    preds = predict_bond_flow_matrices(mol)
    assert preds is not None
    brk_p, frm_p = preds
    assert brk_p.shape == (mol.GetNumAtoms(), mol.GetNumAtoms())
    assert frm_p.shape == (mol.GetNumAtoms(), mol.GetNumAtoms())

    # 5. Stereochemistry comparator distinguishes 2D match vs 3D enantiomer mismatch
    m2d, m3d = compare_2d_and_3d_smiles("C[C@H](O)CC", "C[C@@H](O)CC")
    assert m2d is True and m3d is False
