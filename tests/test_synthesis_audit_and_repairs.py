"""Regression tests for synthesis chemical plausibility auditing, stereochemistry, SEAr directing,
bounded local BFS, and LLM SMILES symbolic repairs."""

from __future__ import annotations

import time
from rdkit import Chem

from orgchem_mech.api.synthesis_engine import plan_synthesis_route
from orgchem_mech.chem.symbolic_repair import repair_and_validate_step, sanitize_rxn_smiles
from orgchem_mech.chem.synthesis_audit import (
    audit_sole_organic_source_constraint,
    audit_synthesis_step,
    check_aromatic_removal_position_preservation,
    check_sear_regioselectivity,
    check_target_stereochemistry,
)


def test_sear_regioselectivity_blocks_textbook_violations() -> None:
    # 1. Toluene direct meta-bromination must be rejected
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("Cc1ccccc1"), Chem.MolFromSmiles("Cc1cccc(Br)c1")
    ) is not None
    # 2. Toluene para-bromination is valid
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("Cc1ccccc1"), Chem.MolFromSmiles("Cc1ccc(Br)cc1")
    ) is None
    # 3. Nitrobenzene para-bromination must be rejected; meta is valid
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1"),
        Chem.MolFromSmiles("O=[N+]([O-])c1ccc(Br)cc1"),
    ) is not None
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1"),
        Chem.MolFromSmiles("O=[N+]([O-])c1cccc(Br)c1"),
    ) is None
    # 4. Unprotected aniline direct nitration must be rejected; acetanilide para-nitration is valid
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("Nc1ccccc1"),
        Chem.MolFromSmiles("Nc1ccc([N+](=O)[O-])cc1"),
    ) is not None
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("CC(=O)Nc1ccccc1"),
        Chem.MolFromSmiles("CC(=O)Nc1ccc([N+](=O)[O-])cc1"),
    ) is None
    # 5. Friedel-Crafts acylation on nitrobenzene must be rejected
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1"),
        Chem.MolFromSmiles("CC(=O)c1cccc([N+](=O)[O-])c1"),
    ) is not None


def test_stereochemistry_verifier_distinguishes_meso_chiral_and_ez() -> None:
    # Meso (2R,3S) vs chiral (2S,3S) diastereomer for 2,3-dibromobutane
    meso = "C[C@H](Br)[C@H](Br)C"
    chiral_ss = "C[C@H](Br)[C@@H](Br)C"
    flat = "CC(Br)C(C)Br"
    assert check_target_stereochemistry(meso, meso) is None
    assert check_target_stereochemistry(chiral_ss, meso) is not None
    assert check_target_stereochemistry(flat, meso) is not None

    # E vs Z double bond
    e_alkene = "C/C=C/c1ccccc1"
    z_alkene = "C/C=C\\c1ccccc1"
    assert check_target_stereochemistry(e_alkene, e_alkene) is None
    assert check_target_stereochemistry(z_alkene, e_alkene) is not None
    assert check_target_stereochemistry("CC=Cc1ccccc1", e_alkene) is not None

    # Cis-1,2-cyclohexanediol (1R,2S, meso) vs trans (1S,2S)
    cis_diol = "O[C@H]1CCCC[C@H]1O"
    trans_diol = "O[C@H]1CCCC[C@@H]1O"
    assert check_target_stereochemistry(cis_diol, cis_diol) is None
    assert check_target_stereochemistry(trans_diol, cis_diol) is not None


def test_step_auditor_catches_hydroboration_grignard_and_errata() -> None:
    # Alkene hydroboration-oxidation falsely claiming aldehyde
    errs = audit_synthesis_step(
        4,
        title_zh="硼氢化-氧化",
        reagents="① BH3·THF ② H2O2/NaOH",
        conditions="",
        r_smi="CCC=C",
        p_smi="CCCC=O",
        r_mol=Chem.MolFromSmiles("CCC=C"),
        p_mol=Chem.MolFromSmiles("CCCC=O"),
    )
    assert any("硼氢化" in e for e in errs)

    # Broken Grignard [Mg]c1ccccc1
    errs_mg = audit_synthesis_step(
        2,
        title_zh="格氏试剂制备",
        reagents="Mg / 无水乙醚",
        conditions="",
        r_smi="Brc1ccccc1",
        p_smi="[Mg]c1ccccc1",
        r_mol=Chem.MolFromSmiles("Brc1ccccc1"),
        p_mol=Chem.MolFromSmiles("[Mg]c1ccccc1"),
    )
    assert any("格氏试剂" in e for e in errs_mg)

    # Baeyer-Villiger errata (12-12): acetophenone -> methyl benzoate must be blocked
    errs_bv = audit_synthesis_step(
        2,
        title_zh="Baeyer-Villiger 氧化",
        reagents="m-CPBA",
        conditions="",
        r_smi="CC(=O)c1ccccc1",
        p_smi="COC(=O)c1ccccc1",
        r_mol=Chem.MolFromSmiles("CC(=O)c1ccccc1"),
        p_mol=Chem.MolFromSmiles("COC(=O)c1ccccc1"),
    )
    assert any("Baeyer" in e for e in errs_bv)

    # Sole organic source constraint (Problem #6 cheating with MeCN)
    errs_sole = audit_sole_organic_source_constraint(
        [
            {
                "reactant_smiles": "CCC[Mg]Br",
                "product_smiles": "CCCC(C)=O",
                "product_name_zh": "2-戊酮",
                "reagents": "CH3CN（乙腈），H3O+",
                "conditions": "",
            }
        ],
        "CC=C",
        "以丙烯为唯一有机原料合成 2-甲基-2-戊醇。",
    )
    assert any("唯一有机原料" in e for e in errs_sole)


def test_local_bfs_is_bounded_and_blocks_invalid_sear_shortcuts() -> None:
    # Must NOT hang on complex polyfunctional sugars/lipids even at max_steps=6
    t0 = time.perf_counter()
    res_sucrose = plan_synthesis_route("蔗糖", "D-葡萄糖酸-δ-内酯", max_steps=6)
    assert time.perf_counter() - t0 < 1.5
    assert res_sucrose["found"] is False

    # Must NOT return direct meta-bromination of toluene or direct nitration of aniline
    assert plan_synthesis_route("甲苯", "间溴甲苯", max_steps=3)["found"] is False
    assert plan_synthesis_route("苯胺", "对硝基苯胺", max_steps=3)["found"] is False
    # Must NOT shortcut when user explicitly forbids nitration
    assert plan_synthesis_route("苯", "苯胺", max_steps=4, free_text_constraints="以苯为原料，不经硝化合成苯胺")["found"] is False


def test_symbolic_repair_fixes_trivalent_protonated_oxygen_and_wheland() -> None:
    fischer_bad = "[CH3:1][C:2](=[O:3])[O:4][H:5].[OH3+:7]>>[CH3:1][C:2](=[O:3][H:6])[O:4][H:5].[OH2:7]"
    san = sanitize_rxn_smiles(fischer_bad)
    assert "[O+:3]" in san
    rep = repair_and_validate_step(fischer_bad, step_index=1, title="Fischer protonation", run_visual_gate=True)
    assert rep.ok and rep.step_spec is not None


def test_aromatic_teleportation_and_14_reinforcing_sear_detection() -> None:
    # Problem #24 Step 2 wrong bromination position (meta to Me instead of ortho to Me)
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("Cc1ccc(S(=O)(=O)O)cc1"),
        Chem.MolFromSmiles("Cc1ccc(S(=O)(=O)O)c(Br)c1"),
    ) is not None
    # Correct bromination position (ortho to Me, meta to SO3H)
    assert check_sear_regioselectivity(
        Chem.MolFromSmiles("Cc1ccc(S(=O)(=O)O)cc1"),
        Chem.MolFromSmiles("Cc1ccc(S(=O)(=O)O)cc1Br"),
    ) is None

    # Problem #23 Step 3 desulfonation teleporting ortho-NO2 to meta-NO2
    assert check_aromatic_removal_position_preservation(
        Chem.MolFromSmiles("Cc1c([N+](=O)[O-])cc(S(O)(=O)=O)cc1"),
        Chem.MolFromSmiles("Cc1cccc([N+](=O)[O-])c1"),
    ) is not None
    # True desulfonation of 3-bromo-4-methylbenzenesulfonic acid -> o-bromotoluene
    assert check_aromatic_removal_position_preservation(
        Chem.MolFromSmiles("Cc1ccc(S(=O)(=O)O)cc1Br"),
        Chem.MolFromSmiles("Cc1ccccc1Br"),
    ) is None


def test_carbon_conservation_and_boron_typo_detection() -> None:
    # Typo 'CCCB' (propylborane) instead of 'CCCBr' during HBr radical addition
    errs_b = audit_synthesis_step(
        3,
        title_zh="丙烯反马氏溴化",
        reagents="HBr, ROOR",
        conditions="",
        r_smi="C=CC",
        p_smi="CCCB",
        r_mol=Chem.MolFromSmiles("C=CC"),
        p_mol=Chem.MolFromSmiles("CCCB"),
    )
    assert any("硼" in e for e in errs_b)

    # Ring-size hallucination in Baeyer-Villiger (6-ring -> 8-ring, C6 -> C7)
    errs_bv = audit_synthesis_step(
        3,
        title_zh="Baeyer–Villiger 氧化",
        reagents="m-CPBA",
        conditions="",
        r_smi="O=C1CCCCC1",
        p_smi="O=C1OCCCCCC1",
        r_mol=Chem.MolFromSmiles("O=C1CCCCC1"),
        p_mol=Chem.MolFromSmiles("O=C1OCCCCCC1"),
    )
    assert any("碳原子数不守恒" in e for e in errs_bv)

    # Chain-length hallucination in Lindlar hydrogenation (C3 -> C4)
    errs_lin = audit_synthesis_step(
        2,
        title_zh="Lindlar 催化部分氢化",
        reagents="H2, Lindlar",
        conditions="",
        r_smi="CC#C",
        p_smi="C/C=C\\C",
        r_mol=Chem.MolFromSmiles("CC#C"),
        p_mol=Chem.MolFromSmiles("C/C=C\\C"),
    )
    assert any("碳原子数不守恒" in e for e in errs_lin)

    # Carbon loss in alcohol dehydration (cyclohexylmethanol C7 -> cyclohexene C6)
    errs_deh = audit_synthesis_step(
        2,
        title_zh="醇的分子内脱水",
        reagents="浓 H2SO4",
        conditions="",
        r_smi="OCC1CCCCC1",
        p_smi="C1=CCCCC1",
        r_mol=Chem.MolFromSmiles("OCC1CCCCC1"),
        p_mol=Chem.MolFromSmiles("C1=CCCCC1"),
    )
    assert any("碳原子数不守恒" in e for e in errs_deh)


def test_accidental_radical_guard_blocks_polar_and_pericyclic_diradicals() -> None:
    from orgchem_mech.api.llm_engine import _allows_radical_step

    assert _allows_radical_step("环己二烯 + 顺丁烯二酸酐 Diels-Alder 环加成", "协同 [4+2] 环加成", "△", "", "周环反应") is False
    assert _allows_radical_step("戊二酸脱水成戊二酸酐", "分子内脱水成酐", "△", "", "羧酸衍生物") is False
    assert _allows_radical_step("1-丁炔硼氢化氧化制丁醛", "硼氢化", "BH3", "", "亲电加成") is False
    assert _allows_radical_step("异丁烷自由基溴代", "自由基链增长", "Br2, hν", "", "自由基取代") is True
    assert _allows_radical_step("丙烯与 HBr 过氧化物效应反马氏加成", "自由基加成", "HBr, ROOR", "", "自由基加成") is True


def test_step_granularity_blocks_collapsed_one_pot_and_multistage_steps() -> None:
    from orgchem_mech.chem.synthesis_audit import audit_step_granularity

    # 1. Collapsed 1-step Skraup (glycerol + aniline -> quinoline) MUST be rejected both with and without "一锅"
    errs_skraup_onepot = audit_step_granularity(
        1,
        title_zh="Skraup 合成喹啉",
        reagents="浓硫酸、硝基苯、硫酸亚铁",
        conditions="120–150 °C 一锅反应",
        r_mol=Chem.MolFromSmiles("OCC(O)CO.Nc1ccccc1"),
        p_mol=Chem.MolFromSmiles("c1ccc2ncccc2c1"),
        total_steps=1,
        max_steps=5,
    )
    assert errs_skraup_onepot, "One-pot collapsed Skraup must be rejected"

    errs_skraup_jump = audit_step_granularity(
        1,
        title_zh="Skraup 合成喹啉",
        reagents="浓 H2SO4, PhNO2, FeSO4",
        conditions="加热",
        r_mol=Chem.MolFromSmiles("OCC(O)CO.Nc1ccccc1"),
        p_mol=Chem.MolFromSmiles("c1ccc2ncccc2c1"),
        total_steps=1,
        max_steps=5,
    )
    assert errs_skraup_jump, "Structural-jump collapsed Skraup must be rejected even without '一锅'"

    # 2. Properly split 4-step Skraup (a -> a1 -> a2 -> a3 -> b) MUST all pass cleanly
    clean_skraup_steps = [
        ("甘油脱水制丙烯醛", "浓 H2SO4", "加热", "OCC(O)CO", "C=CC=O"),
        ("苯胺对丙烯醛 Michael 1,4-加成", "H+", "温热", "C=CC=O.Nc1ccccc1", "O=CCCNc1ccccc1"),
        ("酸催化分子内关环并脱水", "浓 H2SO4", "加热", "O=CCCNc1ccccc1", "c1ccc2c(c1)NCC=C2"),
        ("硝基苯氧化脱氢芳构化制喹啉", "PhNO2", "加热", "c1ccc2c(c1)NCC=C2", "c1ccc2ncccc2c1"),
    ]
    for i, (t, reag, cond, rs, ps) in enumerate(clean_skraup_steps, start=1):
        errs = audit_step_granularity(
            i,
            title_zh=t,
            reagents=reag,
            conditions=cond,
            r_mol=Chem.MolFromSmiles(rs),
            p_mol=Chem.MolFromSmiles(ps),
            total_steps=4,
            max_steps=5,
        )
        assert not errs, f"Clean Skraup step {i} ({t}) should pass, got: {errs}"

    # 3. Collapsed 2-stage nitration + reduction or cyanation + hydrolysis MUST be rejected
    errs_nit_red = audit_step_granularity(
        1,
        title_zh="硝化后还原制苯胺",
        reagents="① 浓 HNO3/H2SO4 ② Fe/HCl",
        conditions="加热",
        r_mol=Chem.MolFromSmiles("c1ccccc1"),
        p_mol=Chem.MolFromSmiles("Nc1ccccc1"),
        total_steps=1,
        max_steps=3,
    )
    assert errs_nit_red

    # 4. Legitimate single-step two-phase workups & concerted Diels-Alder MUST pass
    assert not audit_step_granularity(
        1,
        title_zh="烯烃硼氢化—氧化",
        reagents="① BH3·THF ② H2O2 / NaOH",
        conditions="室温",
        r_mol=Chem.MolFromSmiles("C=CC"),
        p_mol=Chem.MolFromSmiles("CCCO"),
        total_steps=1,
        max_steps=3,
    )
    assert not audit_step_granularity(
        1,
        title_zh="格氏试剂与丙酮加成",
        reagents="① 无水乙醚 ② H3O+ 酸化",
        conditions="0 °C",
        r_mol=Chem.MolFromSmiles("CCC[Mg]Br.CC(=O)C"),
        p_mol=Chem.MolFromSmiles("CCCC(C)(C)O"),
        total_steps=5,
        max_steps=6,
    )
    assert not audit_step_granularity(
        1,
        title_zh="Diels-Alder [4+2] 环加成",
        reagents="乙烯",
        conditions="加热",
        r_mol=Chem.MolFromSmiles("C=CC=C.C=C"),
        p_mol=Chem.MolFromSmiles("C1=CCCCC1"),
        total_steps=1,
        max_steps=3,
    )


def test_elementary_arrow_simplicity_rejects_overcrowded_skraup_step() -> None:
    # Exact 8-arrow monster step reported by user (deprotonation + dehydration + PhNO2 oxidation crammed into 1 step)
    monster_rxn = (
        "[CH:1]1=[CH:2][CH:3]=[C:4]2[CH:5]([CH:10]([OH:11])[CH2:9][CH2:8][NH:7]2)[CH+:6]1."
        "[OH-:12].O=[N+]([O-])c1ccccc1"
        ">>c1ccc2ncccc2c1.O=Nc1ccccc1.[OH2:12].O.O"
    )
    rep_strict = repair_and_validate_step(
        monster_rxn,
        step_index=3,
        title="脱质子、脱水并氧化芳构化",
        run_visual_gate=False,
        enforce_elementary_simplicity=True,
        max_arrows=4,
    )
    assert rep_strict.ok is False
    assert any(
        ("[too_many_arrows]" in d or "[multi_event_step]" in d)
        for d in (rep_strict.diagnostics or [])
    ), f"Expected simplicity rejection, got: {rep_strict.diagnostics}"

    # Clean single elementary step (just rearomatization deprotonation of σ-complex -> 4-hydroxytetrahydroquinoline, 2 arrows)
    clean_rearom = (
        "[CH:1]1=[CH:2][CH:3]=[C:4]2[C:5]([H:13])([CH:10]([OH:11])[CH2:9][CH2:8][NH:7]2)[CH+:6]1.[OH2:12]"
        ">>[cH:1]1[cH:2][cH:3][c:4]2[c:5]([cH:6]1)[CH:10]([OH:11])[CH2:9][CH2:8][NH:7]2.[OH2+:12][H:13]"
    )
    rep_clean = repair_and_validate_step(
        clean_rearom,
        step_index=3,
        title="脱质子恢复苯环芳香性",
        run_visual_gate=True,
        enforce_elementary_simplicity=True,
        max_arrows=4,
    )
    assert rep_clean.ok and rep_clean.step_spec is not None
    assert len(rep_clean.step_spec.arrows) <= 3


def test_synthesis_plan_returns_all_mechanisms_in_one_shot() -> None:
    from fastapi.testclient import TestClient
    from orgchem_mech.api.app import create_app

    tc = TestClient(create_app())
    res = tc.post(
        "/api/synthesis/plan",
        json={
            "starting_material": "苯",
            "target_product": "苯胺",
            "max_steps": 3,
            "constraints": ["textbook_only"],
            "free_text_constraints": "",
            "include_mechanisms": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True
    assert data["mechanisms_ready"] is True
    assert len(data["steps"]) == 2
    for st in data["steps"]:
        mech = st.get("mechanism")
        assert mech is not None, f"Step {st['step_index']} missing pre-generated mechanism"
        assert mech["verified"] is True
        assert len(mech["steps"]) >= 1
        assert "<svg" in mech["steps"][0]["svg"]
    # Verify Step 2 (nitro reduction) now attaches the TRUE nitro reduction mechanism (not nitration!)
    assert "还原" in data["steps"][1]["mechanism"]["name_zh"]
