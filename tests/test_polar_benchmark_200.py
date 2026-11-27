"""200+ diverse valid polar/pericyclic elementary steps benchmark across 10 reaction families."""

from __future__ import annotations

import pytest

from orgchem_mech.schema import ArrowSpec, EndpointRef, StepSpec
from orgchem_mech.validator import validate_step


def _lp(a: int) -> EndpointRef:
    return EndpointRef(kind="lone_pair", atom=a)


def _atom(a: int) -> EndpointRef:
    return EndpointRef(kind="atom", atom=a)


def _bond(u: int, v: int) -> EndpointRef:
    return EndpointRef(kind="bond", bond=(u, v))


def _a2(aid: str, s: EndpointRef, t: EndpointRef, pivot: int | None = None) -> ArrowSpec:
    return ArrowSpec(id=aid, kind="curved_2e", source=s, target=t, forming_bond_pivot=pivot)


def build_polar_benchmark_cases() -> list[tuple[str, StepSpec]]:
    cases: list[tuple[str, StepSpec]] = []

    # ------------------------------------------------------------------
    # Family 1: SN2 displacements (5 nucleophiles x 3 chains x 3 LGs = 45)
    # ------------------------------------------------------------------
    nucleophiles_sn2 = [
        ("OH", "[OH-:10]", "[OH:10]"),
        ("OMe", "[CH3:11][O-:10]", "[O:10][CH3:11]"),
        ("CN", "[C-:10]#[N:11]", "[C:10]#[N:11]"),
        ("SMe", "[CH3:11][S-:10]", "[S:10][CH3:11]"),
        ("NH3", "[NH3:10]", "[NH3+:10]"),
    ]
    substrates_sn2 = [
        ("Me", "[CH3:1]", "[CH3:1]"),
        ("Et", "[CH3:3][CH2:1]", "[CH3:3][CH2:1]"),
        ("iPr", "[CH3:3][CH:1]([CH3:4])", "[CH3:3][CH:1]([CH3:4])"),
    ]
    lgs_sn2 = [
        ("Cl", "[Cl:2]", "[Cl-:2]"),
        ("Br", "[Br:2]", "[Br-:2]"),
        ("I", "[I:2]", "[I-:2]"),
    ]
    for n_name, n_r, n_p in nucleophiles_sn2:
        for s_name, s_r, s_p in substrates_sn2:
            for l_name, l_r, l_p in lgs_sn2:
                cid = f"sn2_{n_name}_{s_name}_{l_name}"
                step = StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{n_r}.{s_r}{l_r}",
                    products_smiles=f"{n_p}{s_p[1:] if False else ''}"
                    if False
                    else f"{s_p}({n_p}).{l_p}",
                    arrows=[
                        _a2("a1", _lp(10), _atom(1)),
                        _a2("a2", _bond(1, 2), _atom(2)),
                    ],
                )
                cases.append((cid, step))

    # ------------------------------------------------------------------
    # Family 2: SN1 ionization (6) + carbocation capture (18) = 24
    # ------------------------------------------------------------------
    sn1_substrates = [
        ("tBu", "[CH3:1][C:2]([CH3:3])([CH3:4])", "[CH3:1][C+:2]([CH3:3])[CH3:4]", "[CH3:1][C:2]([CH3:3])([CH3:4])"),
        ("tPent", "[CH3:1][CH2:5][C:2]([CH3:3])([CH3:4])", "[CH3:1][CH2:5][C+:2]([CH3:3])[CH3:4]", "[CH3:1][CH2:5][C:2]([CH3:3])([CH3:4])"),
        ("Et2MeC", "[CH3:1][CH2:5][C:2]([CH2:6][CH3:7])([CH3:3])", "[CH3:1][CH2:5][C+:2]([CH2:6][CH3:7])[CH3:3]", "[CH3:1][CH2:5][C:2]([CH2:6][CH3:7])([CH3:3])"),
        ("allylMe", "[CH2:1]=[CH:3][CH:2]([CH3:4])", "[CH2:1]=[CH:3][CH+:2][CH3:4]", "[CH2:1]=[CH:3][CH:2]([CH3:4])"),
        ("benzMe", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:1]1[CH:2]([CH3:3])", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:1]1[CH+:2][CH3:3]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:1]1[CH:2]([CH3:3])"),
        ("benz", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:1]1[CH2:2]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:1]1[CH2+:2]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:1]1[CH2:2]"),
    ]
    for s_name, r_pref, cat_smi, p_pref in sn1_substrates:
        cid = f"sn1_ion_{s_name}"
        cases.append((
            cid,
            StepSpec(
                step_index=1,
                title=cid,
                reactants_smiles=f"{r_pref}[Br:9]",
                products_smiles=f"{cat_smi}.[Br-:9]",
                arrows=[_a2("a1", _bond(2, 9), _atom(9))],
            ),
        ))
        for nu_name, nu_r, nu_p in [
            ("H2O", "[OH2:20]", "[OH2+:20]"),
            ("MeOH", "[CH3:21][OH:20]", "[OH+:20][CH3:21]"),
            ("Cl", "[Cl-:20]", "[Cl:20]"),
        ]:
            cid2 = f"sn1_cap_{s_name}_{nu_name}"
            cases.append((
                cid2,
                StepSpec(
                    step_index=1,
                    title=cid2,
                    reactants_smiles=f"{cat_smi}.{nu_r}",
                    products_smiles=f"{p_pref}({nu_p})" if "(" in p_pref or p_pref.endswith("]") else f"{p_pref}{nu_p}",
                    arrows=[_a2("a1", _lp(20), _atom(2))],
                ),
            ))

    # ------------------------------------------------------------------
    # Family 3: E2 beta-eliminations (4 bases x 3 substrates x 2 LGs = 24)
    # ------------------------------------------------------------------
    e2_bases = [
        ("OH", "[OH-:10]", "[OH:10][H:5]"),
        ("OMe", "[CH3:11][O-:10]", "[CH3:11][O:10][H:5]"),
        ("OEt", "[CH3:11][CH2:12][O-:10]", "[CH3:11][CH2:12][O:10][H:5]"),
        ("OtBu", "[CH3:11][C:12]([CH3:13])([CH3:14])[O-:10]", "[CH3:11][C:12]([CH3:13])([CH3:14])[O:10][H:5]"),
    ]
    e2_substrates = [
        ("ethyl", "[H:5][CH2:1][CH2:2]", "[CH2:1]=[CH2:2]"),
        ("propyl", "[H:5][CH:1]([CH3:4])[CH2:2]", "[CH:1]([CH3:4])=[CH2:2]"),
        ("2propyl", "[H:5][CH2:1][CH:2]([CH3:4])", "[CH2:1]=[CH:2][CH3:4]"),
    ]
    for b_name, b_r, b_p in e2_bases:
        for s_name, s_r, s_p in e2_substrates:
            for l_name, l_r, l_p in [("Br", "[Br:3]", "[Br-:3]"), ("Cl", "[Cl:3]", "[Cl-:3]")]:
                cid = f"e2_{b_name}_{s_name}_{l_name}"
                cases.append((
                    cid,
                    StepSpec(
                        step_index=1,
                        title=cid,
                        reactants_smiles=f"{b_r}.{s_r}{l_r}",
                        products_smiles=f"{b_p}.{s_p}.{l_p}",
                        arrows=[
                            _a2("a1", _lp(10), _atom(5)),
                            _a2("a2", _bond(5, 1), _bond(1, 2)),
                            _a2("a3", _bond(2, 3), _atom(3)),
                        ],
                    ),
                ))

    # ------------------------------------------------------------------
    # Family 4: Alkene HX protonation (12) + halide capture (12) = 24
    # ------------------------------------------------------------------
    alkenes = [
        ("ethene", "[CH2:1]=[CH2:2]", "[CH2:1]([H:4])[CH2+:2]", "[CH2:1]([H:4])[CH2:2]"),
        ("propene", "[CH3:3][CH:2]=[CH2:1]", "[CH3:3][CH+:2][CH2:1][H:4]", "[CH3:3][CH:2]([{X}])[CH2:1][H:4]"),
        ("isobutene", "[CH3:3][C:2]([CH3:6])=[CH2:1]", "[CH3:3][C+:2]([CH3:6])[CH2:1][H:4]", "[CH3:3][C:2]([CH3:6])([{X}])[CH2:1][H:4]"),
        ("styrene", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[CH:2]=[CH2:1]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[CH+:2][CH2:1][H:4]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[CH:2]([{X}])[CH2:1][H:4]"),
    ]
    for a_name, a_r, a_cat, a_prod_tmpl in alkenes:
        for hx_name, x_sym in [("HCl", "Cl"), ("HBr", "Br"), ("HI", "I")]:
            cid1 = f"alkene_prot_{a_name}_{hx_name}"
            cases.append((
                cid1,
                StepSpec(
                    step_index=1,
                    title=cid1,
                    reactants_smiles=f"{a_r}.[H:4][{x_sym}:5]",
                    products_smiles=f"{a_cat}.[{x_sym}-:5]",
                    arrows=[
                        _a2("a1", _bond(2, 1), _atom(4), pivot=1),
                        _a2("a2", _bond(4, 5), _atom(5)),
                    ],
                ),
            ))
            cid2 = f"alkene_cap_{a_name}_{hx_name}"
            p_smi = (
                f"{a_prod_tmpl}[{x_sym}:5]"
                if "{X}" not in a_prod_tmpl
                else a_prod_tmpl.format(X=f"{x_sym}:5")
            )
            cases.append((
                cid2,
                StepSpec(
                    step_index=1,
                    title=cid2,
                    reactants_smiles=f"{a_cat}.[{x_sym}-:5]",
                    products_smiles=p_smi,
                    arrows=[_a2("a1", _lp(5), _atom(2))],
                ),
            ))

    # ------------------------------------------------------------------
    # Family 5: Carbonyl nucleophilic additions (4 carbonyls x 6 nucleophiles = 24)
    # ------------------------------------------------------------------
    carbonyls = [
        ("HCHO", "[CH2:1]=[O:2]", "[CH2:1]([O-:2])", "[CH2:1]([O-:2])"),
        ("MeCHO", "[CH3:3][CH:1]=[O:2]", "[CH3:3][CH:1]([O-:2])", "[CH3:3][CH:1]([O-:2])"),
        ("Me2CO", "[CH3:3][C:1]([CH3:4])=[O:2]", "[CH3:3][C:1]([CH3:4])([O-:2])", "[CH3:3][C:1]([CH3:4])([O-:2])"),
        ("PhCHO", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[CH:1]=[O:2]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[CH:1]([O-:2])", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[CH:1]([O-:2])"),
    ]
    carb_nucleophiles = [
        ("OH", "[OH-:20]", "([OH:20])", False),
        ("OMe", "[CH3:21][O-:20]", "([O:20][CH3:21])", False),
        ("OEt", "[CH3:21][CH2:22][O-:20]", "([O:20][CH2:22][CH3:21])", False),
        ("CN", "[C-:20]#[N:21]", "([C:20]#[N:21])", False),
        ("SMe", "[CH3:21][S-:20]", "([S:20][CH3:21])", False),
        ("BH4", "[B-:20]([H:21])([H:22])([H:23])[H:24]", "([H:21]).[B:20]([H:22])([H:23])[H:24]", True),
    ]
    for c_name, c_r, c_p, _ in carbonyls:
        for nu_name, nu_r, nu_p, is_bh4 in carb_nucleophiles:
            cid = f"carb_add_{c_name}_{nu_name}"
            if is_bh4:
                arrows = [
                    _a2("a1", _bond(20, 21), _atom(1), pivot=21),
                    _a2("a2", _bond(1, 2), _atom(2)),
                ]
            else:
                arrows = [
                    _a2("a1", _lp(20), _atom(1)),
                    _a2("a2", _bond(1, 2), _atom(2)),
                ]
            cases.append((
                cid,
                StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{c_r}.{nu_r}",
                    products_smiles=f"{c_p}{nu_p}",
                    arrows=arrows,
                ),
            ))

    # ------------------------------------------------------------------
    # Family 6: Carbonyl protonation (10) & alkoxide protonation (10) = 20
    # ------------------------------------------------------------------
    oxy_bases = [
        ("HCHO", "[CH2:1]=[O:2]", "[CH2:1]=[O+:2][H:20]"),
        ("MeCHO", "[CH3:3][CH:1]=[O:2]", "[CH3:3][CH:1]=[O+:2][H:20]"),
        ("Me2CO", "[CH3:3][C:1]([CH3:4])=[O:2]", "[CH3:3][C:1]([CH3:4])=[O+:2][H:20]"),
        ("MeOAc", "[CH3:3][C:1](=[O:2])[O:4][CH3:5]", "[CH3:3][C:1](=[O+:2][H:20])[O:4][CH3:5]"),
        ("HCOOH", "[CH:1](=[O:2])[OH:4]", "[CH:1](=[O+:2][H:20])[OH:4]"),
    ]
    for o_name, o_r, o_p in oxy_bases:
        for acid_name, acid_r, acid_p in [
            ("H3O+", "[H:20][OH2+:21]", "[OH2:21]"),
            ("HCl", "[H:20][Cl:21]", "[Cl-:21]"),
        ]:
            cid = f"prot_{o_name}_{acid_name}"
            cases.append((
                cid,
                StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{o_r}.{acid_r}",
                    products_smiles=f"{o_p}.{acid_p}",
                    arrows=[
                        _a2("a1", _lp(2), _atom(20)),
                        _a2("a2", _bond(20, 21), _atom(21)),
                    ],
                ),
            ))
    alkoxides = [
        ("MeO", "[CH3:1][O-:2]", "[CH3:1][O:2][H:20]"),
        ("EtO", "[CH3:1][CH2:3][O-:2]", "[CH3:1][CH2:3][O:2][H:20]"),
        ("iPrO", "[CH3:1][CH:3]([CH3:4])[O-:2]", "[CH3:1][CH:3]([CH3:4])[O:2][H:20]"),
        ("tBuO", "[CH3:1][C:3]([CH3:4])([CH3:5])[O-:2]", "[CH3:1][C:3]([CH3:4])([CH3:5])[O:2][H:20]"),
        ("PhO", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[O-:2]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[O:2][H:20]"),
    ]
    for a_name, a_r, a_p in alkoxides:
        for don_name, don_r, don_p in [
            ("H2O", "[H:20][OH:21]", "[OH-:21]"),
            ("MeOH", "[H:20][O:21][CH3:22]", "[O-:21][CH3:22]"),
        ]:
            cid = f"alkox_prot_{a_name}_{don_name}"
            cases.append((
                cid,
                StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{a_r}.{don_r}",
                    products_smiles=f"{a_p}.{don_p}",
                    arrows=[
                        _a2("a1", _lp(2), _atom(20)),
                        _a2("a2", _bond(20, 21), _atom(21)),
                    ],
                ),
            ))

    # ------------------------------------------------------------------
    # Family 7: Tetrahedral intermediate collapse (4 acyls x 4 LGs = 16)
    # ------------------------------------------------------------------
    acyls = [
        ("formyl", "[CH:1]", "[CH:1]"),
        ("acetyl", "[CH3:3][C:1]", "[CH3:3][C:1]"),
        ("propionyl", "[CH3:3][CH2:4][C:1]", "[CH3:3][CH2:4][C:1]"),
        ("benzoyl", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[C:1]", "[cH:11]1[cH:12][cH:13][cH:14][cH:15][c:16]1[C:1]"),
    ]
    tet_lgs = [
        ("Cl", "[Cl:5]", "[Cl-:5]"),
        ("Br", "[Br:5]", "[Br-:5]"),
        ("OMe", "[O:5][CH3:6]", "[O-:5][CH3:6]"),
        ("OEt", "[O:5][CH2:6][CH3:7]", "[O-:5][CH2:6][CH3:7]"),
    ]
    for ac_name, ac_r, ac_p in acyls:
        for lg_name, lg_r, lg_p in tet_lgs:
            cid = f"tet_col_{ac_name}_{lg_name}"
            cases.append((
                cid,
                StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{ac_r}([O-:2])([OH:8]){lg_r}",
                    products_smiles=f"{ac_p}(=[O:2])[OH:8].{lg_p}",
                    arrows=[
                        _a2("a1", _lp(2), _bond(2, 1)),
                        _a2("a2", _bond(1, 5), _atom(5)),
                    ],
                ),
            ))

    # ------------------------------------------------------------------
    # Family 8: Epoxide ring opening (3 epoxides x 4 nucleophiles = 12)
    # ------------------------------------------------------------------
    epoxides = [
        ("oxirane", "[CH2:1]1[CH2:2][O:3]1", "[O-:3][CH2:1][CH2:2]"),
        ("prop_ox", "[CH3:4][CH:1]1[CH2:2][O:3]1", "[CH3:4][CH:1]([O-:3])[CH2:2]"),
        ("isobut_ox", "[CH3:4][C:1]([CH3:5])1[CH2:2][O:3]1", "[CH3:4][C:1]([CH3:5])([O-:3])[CH2:2]"),
    ]
    ep_nus = [
        ("OH", "[OH-:10]", "[OH:10]"),
        ("OMe", "[CH3:11][O-:10]", "[O:10][CH3:11]"),
        ("CN", "[C-:10]#[N:11]", "[C:10]#[N:11]"),
        ("SMe", "[CH3:11][S-:10]", "[S:10][CH3:11]"),
    ]
    for ep_name, ep_r, ep_p in epoxides:
        for nu_name, nu_r, nu_p in ep_nus:
            cid = f"epox_{ep_name}_{nu_name}"
            cases.append((
                cid,
                StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{ep_r}.{nu_r}",
                    products_smiles=f"{ep_p}{nu_p}",
                    arrows=[
                        _a2("a1", _lp(10), _atom(2)),
                        _a2("a2", _bond(2, 3), _atom(3)),
                    ],
                ),
            ))

    # ------------------------------------------------------------------
    # Family 9: SEAr Wheland formation (10) & rearomatization (10) = 20
    # ------------------------------------------------------------------
    arenes = [
        (
            "benzene",
            "[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1([H:7])",
            "[CH:1]1=[CH:2][CH:3]=[CH:4][CH+:5][C:6]1([H:7])",
            "[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1",
            (5, 6),
        ),
        (
            "toluene",
            "[CH3:20][c:3]1[cH:2][cH:1][c:6]([H:7])[cH:5][cH:4]1",
            "[CH3:20][C:3]1=[CH:4][CH+:5][C:6]([H:7])([{E}])[CH:1]=[CH:2]1",
            "[CH3:20][c:3]1[cH:2][cH:1][c:6]([{E}])[cH:5][cH:4]1",
            (5, 6),
        ),
        (
            "anisole",
            "[CH3:20][O:21][c:3]1[cH:2][cH:1][c:6]([H:7])[cH:5][cH:4]1",
            "[CH3:20][O:21][C:3]1=[CH:4][CH+:5][C:6]([H:7])([{E}])[CH:1]=[CH:2]1",
            "[CH3:20][O:21][c:3]1[cH:2][cH:1][c:6]([{E}])[cH:5][cH:4]1",
            (5, 6),
        ),
        (
            "pyrrole",
            "[cH:1]1[cH:2][cH:3][nH:4][c:5]1([H:7])",
            "[CH+:1]1[CH:2]=[CH:3][NH:4][C:5]1([H:7])",
            "[cH:1]1[cH:2][cH:3][nH:4][c:5]1",
            (5, 1),
        ),
        (
            "furan",
            "[cH:1]1[cH:2][cH:3][o:4][c:5]1([H:7])",
            "[CH+:1]1[CH:2]=[CH:3][O:4][C:5]1([H:7])",
            "[cH:1]1[cH:2][cH:3][o:4][c:5]1",
            (5, 1),
        ),
    ]
    for ar_name, ar_r, wh_tmpl, ar_p_tmpl, pi_edge in arenes:
        pivot_c = pi_edge[1] if pi_edge[1] in (5, 6) and ar_name not in ("pyrrole", "furan") else pi_edge[0]
        other_c = pi_edge[0] if pivot_c == pi_edge[1] else pi_edge[1]
        for el_name, el_sym in [("Br", "Br"), ("Cl", "Cl")]:
            cid1 = f"sear_wh_{ar_name}_{el_name}"
            if "{E}" in wh_tmpl:
                wh_smi = wh_tmpl.format(E=f"{el_sym}:8")
                ar_p_smi = ar_p_tmpl.format(E=f"{el_sym}:8")
            else:
                wh_smi = f"{wh_tmpl}[{el_sym}:8]"
                ar_p_smi = f"{ar_p_tmpl}[{el_sym}:8]"
            cases.append((
                cid1,
                StepSpec(
                    step_index=1,
                    title=cid1,
                    reactants_smiles=f"{ar_r}.[{el_sym}+:8]",
                    products_smiles=wh_smi,
                    arrows=[_a2("a1", _bond(*pi_edge), _atom(8), pivot=pivot_c)],
                ),
            ))
            cid2 = f"sear_rearom_{ar_name}_{el_name}"
            cases.append((
                cid2,
                StepSpec(
                    step_index=1,
                    title=cid2,
                    reactants_smiles=f"{wh_smi}.[OH2:9]",
                    products_smiles=f"{ar_p_smi}.[H:7][OH2+:9]",
                    arrows=[
                        _a2("a1", _lp(9), _atom(7)),
                        _a2("a2", _bond(7, pivot_c), _bond(pivot_c, other_c)),
                    ],
                ),
            ))

    # ------------------------------------------------------------------
    # Family 10: Enolate generation (8) + Diels-Alder (4) + Michael (4) = 16
    # ------------------------------------------------------------------
    enol_subs = [
        ("MeCHO", "[H:9][CH2:1][CH:2]=[O:3]", "[CH2:1]=[CH:2][O-:3]"),
        ("Me2CO", "[H:9][CH2:1][C:2]([CH3:4])=[O:3]", "[CH2:1]=[C:2]([CH3:4])[O-:3]"),
        ("EtCHO", "[H:9][CH:1]([CH3:4])[CH:2]=[O:3]", "[CH:1]([CH3:4])=[CH:2][O-:3]"),
        ("MeOAc", "[H:9][CH2:1][C:2](=[O:3])[O:4][CH3:5]", "[CH2:1]=[C:2]([O-:3])[O:4][CH3:5]"),
    ]
    for e_name, e_r, e_p in enol_subs:
        for b_name, b_r, b_p in [
            ("OH", "[OH-:10]", "[H:9][OH:10]"),
            ("OMe", "[CH3:11][O-:10]", "[H:9][O:10][CH3:11]"),
        ]:
            cid = f"enolate_{e_name}_{b_name}"
            cases.append((
                cid,
                StepSpec(
                    step_index=1,
                    title=cid,
                    reactants_smiles=f"{e_r}.{b_r}",
                    products_smiles=f"{e_p}.{b_p}",
                    arrows=[
                        _a2("a1", _lp(10), _atom(9)),
                        _a2("a2", _bond(9, 1), _bond(1, 2)),
                        _a2("a3", _bond(2, 3), _atom(3)),
                    ],
                ),
            ))

    diels_alder_cases = [
        (
            "da_butadiene_ethene",
            "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]",
            "[CH2:1]1[CH:2]=[CH:3][CH2:4][CH2:5][CH2:6]1",
        ),
        (
            "da_isoprene_ethene",
            "[CH2:1]=[C:2]([CH3:7])[CH:3]=[CH2:4].[CH2:5]=[CH2:6]",
            "[CH2:1]1[C:2]([CH3:7])=[CH:3][CH2:4][CH2:5][CH2:6]1",
        ),
        (
            "da_butadiene_acrolein",
            "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH:6][CH:7]=[O:8]",
            "[CH2:1]1[CH:2]=[CH:3][CH2:4][CH2:5][CH:6]1[CH:7]=[O:8]",
        ),
        (
            "da_cyclopentadiene_ethene",
            "[CH:1]1=[CH:2][CH:3]=[CH:4][CH2:7]1.[CH2:5]=[CH2:6]",
            "[CH:1]12[CH:2]=[CH:3][CH:4]([CH2:7]1)[CH2:5][CH2:6]2",
        ),
    ]
    for da_name, da_r, da_p in diels_alder_cases:
        cases.append((
            da_name,
            StepSpec(
                step_index=1,
                title=da_name,
                reaction_class="pericyclic",
                reactants_smiles=da_r,
                products_smiles=da_p,
                arrows=[
                    _a2("a1", _bond(1, 2), _bond(2, 3)),
                    _a2("a2", _bond(3, 4), _atom(5), pivot=4),
                    _a2("a3", _bond(5, 6), _atom(1), pivot=6),
                ],
            ),
        ))

    michael_acceptors = [
        ("acrolein", "[CH2:1]=[CH:2][CH:3]=[O:4]", "[CH2:1][CH:2]=[CH:3][O-:4]"),
        ("mvk", "[CH2:1]=[CH:2][C:3]([CH3:9])=[O:4]", "[CH2:1][CH:2]=[C:3]([CH3:9])[O-:4]"),
        ("methyl_acrylate", "[CH2:1]=[CH:2][C:3](=[O:4])[O:9][CH3:10]", "[CH2:1][CH:2]=[C:3]([O-:4])[O:9][CH3:10]"),
        ("acrylonitrile", "[CH2:1]=[CH:2][C:3]#[N:4]", "[CH2:1][CH:2]=[C:3]=[N-:4]"),
    ]
    for m_name, m_r, m_p in michael_acceptors:
        cid = f"michael_{m_name}"
        cases.append((
            cid,
            StepSpec(
                step_index=1,
                title=cid,
                reactants_smiles=f"{m_r}.[CH2-:5][C:6](=[O:7])[CH3:8]",
                products_smiles=f"[CH3:8][C:6](=[O:7])[CH2:5]{m_p}",
                arrows=[
                    _a2("a1", _lp(5), _atom(1)),
                    _a2("a2", _bond(1, 2), _bond(2, 3)),
                    _a2("a3", _bond(3, 4), _atom(4)),
                ],
            ),
        ))

    return cases


BENCHMARK_CASES = build_polar_benchmark_cases()


def test_benchmark_has_at_least_200_distinct_cases() -> None:
    assert len(BENCHMARK_CASES) >= 200
    ids = [cid for cid, _ in BENCHMARK_CASES]
    assert len(set(ids)) == len(ids)


def test_polar_benchmark_200_plus_pass_rate() -> None:
    passed = 0
    failures: list[str] = []
    for cid, step in BENCHMARK_CASES:
        tr = validate_step(step, balance_mode="strict", run_visual_gate=False)
        if tr.valid and tr.delta_be_sum == 0:
            passed += 1
        else:
            errs = "; ".join(f"{d.code}:{d.message}" for d in tr.diagnostics)
            failures.append(f"{cid}: {errs}")

    pass_rate = passed / len(BENCHMARK_CASES)
    assert pass_rate >= 0.99, (
        f"Pass rate {pass_rate:.3%} ({passed}/{len(BENCHMARK_CASES)}) below 99%:\n"
        + "\n".join(failures[:15])
    )


def test_polar_benchmark_stratified_visual_rendering_0_collisions() -> None:
    # Stratified sample across all 10 families (every 4th case => >50 diverse mechanisms)
    sample = BENCHMARK_CASES[::4]
    assert len(sample) >= 50
    for cid, step in sample:
        tr = validate_step(step, balance_mode="strict", run_visual_gate=True)
        assert tr.valid is True, f"{cid} failed visual gate: {tr.diagnostics}"
        assert tr.collision_free is True, f"{cid} collision: {tr.diagnostics}"
        assert tr.blocked_for_publication is False, f"{cid} blocked: {tr.diagnostics}"
        for aid, span in tr.arrow_spans_in_bond_lengths.items():
            assert span <= 3.5, f"{cid} arrow {aid} span={span}"
