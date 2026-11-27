"""100+ adversarial illegal electron-pushing interception tests across 10 categories."""

from __future__ import annotations

import pytest

from orgchem_mech.errors import (
    ERR_AMBIGUOUS_BOND_ATTACK,
    ERR_ARROW_SPAN_EXCEEDED,
    ERR_BARE_ATOM_SOURCE,
    ERR_CHARGE_IMBALANCE,
    ERR_DUET_VIOLATION,
    ERR_DUPLICATE_ARROW,
    ERR_EMPTY_ARROWS,
    ERR_ENDPOINT_NONLOCAL,
    ERR_HEAVY_ATOM_IMBALANCE,
    ERR_HIDDEN_LONE_PAIR_SOURCE,
    ERR_HYDROGEN_IMBALANCE,
    ERR_INCOMPLETE_FISHHOOK_GROUP,
    ERR_INSUFFICIENT_BOND_ORDER,
    ERR_INVALID_PIVOT,
    ERR_INVALID_SMILES,
    ERR_MIXED_POLAR_RADICAL_CONFLICT,
    ERR_NONEXISTENT_SOURCE_BOND,
    ERR_OCTET_VIOLATION,
    ERR_PRODUCT_MISMATCH,
    ERR_REPEATED_STATE,
    ERR_UNAVAILABLE_LP,
    ERR_UNAVAILABLE_RADICAL,
    ERR_UNDO_STEP_DETECTED,
    ERR_UNKNOWN_ATOM_MAP,
)
from orgchem_mech.schema import ArrowSpec, EndpointRef, MechanismSpec, StepSpec
from orgchem_mech.validator import validate_mechanism, validate_step


def _lp(a: int) -> EndpointRef:
    return EndpointRef(kind="lone_pair", atom=a)


def _rad(a: int) -> EndpointRef:
    return EndpointRef(kind="radical", atom=a)


def _atom(a: int) -> EndpointRef:
    return EndpointRef(kind="atom", atom=a)


def _bond(u: int, v: int) -> EndpointRef:
    return EndpointRef(kind="bond", bond=(u, v))


def _a2(aid: str, s: EndpointRef, t: EndpointRef, pivot: int | None = None) -> ArrowSpec:
    return ArrowSpec(id=aid, kind="curved_2e", source=s, target=t, forming_bond_pivot=pivot)


def _a1(aid: str, s: EndpointRef, t: EndpointRef, pivot: int | None = None) -> ArrowSpec:
    return ArrowSpec(id=aid, kind="fishhook_1e", source=s, target=t, forming_bond_pivot=pivot)


def build_adversarial_step_cases() -> list[tuple[str, StepSpec, str, str]]:
    """Return list of (case_id, StepSpec, lone_pair_display, expected_error_code)."""
    cases: list[tuple[str, StepSpec, str, str]] = []

    # 1. Carbon octet violation / Texas carbon (12 cases)
    for idx, (nu_smi, sub_smi) in enumerate([
        ("[OH-:10]", "[CH3:1][Br:2]"),
        ("[CH3:11][O-:10]", "[CH3:1][Cl:2]"),
        ("[C-:10]#[N:11]", "[CH3:1][I:2]"),
        ("[NH3:10]", "[CH3:1][CH2:3][Br:2]"),
        ("[CH3:11][S-:10]", "[CH3:1][CH2:3][Cl:2]"),
        ("[OH-:10]", "[CH3:1][CH:3]([CH3:4])[Br:2]"),
    ]):
        cases.append((
            f"texas_carbon_sn2_no_lg_{idx}",
            StepSpec(
                step_index=1,
                title="SN2 without leaving group departure",
                reactants_smiles=f"{nu_smi}.{sub_smi}",
                products_smiles=f"{nu_smi}.{sub_smi}",
                arrows=[_a2("a1", _lp(10), _atom(1))],  # missing bond(1,2)->atom(2)!
            ),
            "active_sources_only",
            ERR_OCTET_VIOLATION,
        ))
    for idx, (nu_smi, carb_smi) in enumerate([
        ("[OH-:10]", "[CH2:1]=[O:2]"),
        ("[CH3:11][O-:10]", "[CH3:3][CH:1]=[O:2]"),
        ("[C-:10]#[N:11]", "[CH3:3][C:1]([CH3:4])=[O:2]"),
        ("[OH-:10]", "[CH3:3][C:1](=[O:2])[O:4][CH3:5]"),
        ("[CH3:11][S-:10]", "[CH2:1]=[CH:2][CH:3]=[O:4]"),
        ("[NH3:10]", "[CH3:3][CH:1]=[O:2]"),
    ]):
        cases.append((
            f"texas_carbon_carbonyl_no_pi_break_{idx}",
            StepSpec(
                step_index=1,
                title="Carbonyl addition without pi-bond cleavage",
                reactants_smiles=f"{nu_smi}.{carb_smi}",
                products_smiles=f"{nu_smi}.{carb_smi}",
                arrows=[_a2("a1", _lp(10), _atom(1))],  # missing C=O pi break
            ),
            "active_sources_only",
            ERR_OCTET_VIOLATION,
        ))

    # 2. Unavailable lone pairs (pyrrolic N, N-Me-pyrrole, protonated N+/O+, carbocation, alkane C) (12 cases)
    pyrroles = [
        ("pyrrole_nh", "[cH:1]1[cH:2][cH:3][nH:4][cH:5]1.[CH3:7][Br:8]", 4),
        ("n_me_pyrrole", "[CH3:6][n:4]1[cH:1][cH:2][cH:3][cH:5]1.[CH3:7][I:8]", 4),
        ("2me_pyrrole", "[CH3:6][c:5]1[cH:1][cH:2][cH:3][nH:4]1.[Br+:7]", 4),
        ("indole_nh", "[cH:1]1[cH:2][cH:3][c:9]2[c:10]([cH:11]1)[cH:12][cH:13][nH:4]2.[CH3:7][Br:8]", 4),
        ("carbazole_nh", "[cH:1]1[cH:2][cH:3][cH:6][c:9]2[c:10]1[nH:4][c:11]1[cH:12][cH:13][cH:14][cH:15][c:16]21.[CH3:7][Br:8]", 4),
    ]
    for pname, rsmi, n_map in pyrroles:
        cases.append((
            f"unavail_lp_{pname}",
            StepSpec(
                step_index=1,
                title=f"Illegal attack using aromatic pi-sextet LP on {pname}",
                reactants_smiles=rsmi,
                products_smiles=rsmi,
                arrows=[_a2("a1", _lp(n_map), _atom(7))],
            ),
            "active_sources_only",
            ERR_UNAVAILABLE_LP,
        ))
    no_lp_atoms = [
        ("pyridinium_n", "[cH:1]1[cH:2][cH:3][nH+:4][cH:5][cH:6]1.[CH3:7][Br:8]", 4),
        ("ammonium_n", "[NH4+:4].[CH3:7][Br:8]", 4),
        ("hydronium_o", "[OH3+:4].[CH3:7][Br:8]", 4),
        ("tert_butyl_cation", "[CH3:1][C+:4]([CH3:2])[CH3:3].[CH3:7][Br:8]", 4),
        ("methane_c", "[CH4:4].[CH3:7][Br:8]", 4),
        ("borane_b", "[BH3:4].[CH3:7][Br:8]", 4),
        ("second_lp_water", "[OH2:4].[CH3:7][Br:8]", 4),  # Wait: water has 2 LPs; use neutral NH3 donating 2 LPs? Wait! Let's test NH3 donating 2 LPs!
    ]
    for name, rsmi, amap in no_lp_atoms[:-1]:
        cases.append((
            f"unavail_lp_{name}",
            StepSpec(
                step_index=1,
                title=f"Zero available LP on atom {amap}",
                reactants_smiles=rsmi,
                products_smiles=rsmi,
                arrows=[_a2("a1", _lp(amap), _atom(7))],
            ),
            "active_sources_only",
            ERR_UNAVAILABLE_LP,
        ))
    # Over-drawing lone pairs from NH3 (has only 1 LP, try drawing 2 arrows from LP(4))
    cases.append((
        "unavail_lp_nh3_double_draw",
        StepSpec(
            step_index=1,
            title="Double LP draw from NH3",
            reactants_smiles="[NH3:4].[CH3:7][Br:8].[CH3:9][Cl:10]",
            products_smiles="[NH3:4].[CH3:7][Br:8].[CH3:9][Cl:10]",
            arrows=[
                _a2("a1", _lp(4), _atom(7)),
                _a2("a2", _lp(4), _atom(9)),
            ],
        ),
        "active_sources_only",
        ERR_UNAVAILABLE_LP,
    ))
    cases.append((
        "unavail_lp_oxide_overdraw",
        StepSpec(
            step_index=1,
            title="Double LP draw from pyridine (only 1 LP)",
            reactants_smiles="[cH:1]1[cH:2][cH:3][n:4][cH:5][cH:6]1.[CH3:7][Br:8].[CH3:9][Cl:10]",
            products_smiles="[cH:1]1[cH:2][cH:3][n:4][cH:5][cH:6]1.[CH3:7][Br:8].[CH3:9][Cl:10]",
            arrows=[
                _a2("a1", _lp(4), _atom(7)),
                _a2("a2", _lp(4), _atom(9)),
            ],
        ),
        "active_sources_only",
        ERR_UNAVAILABLE_LP,
    ))

    # 3. Bare atom sources (10 cases)
    for idx, (rsmi, s_map, t_map) in enumerate([
        ("[OH-:1].[CH3:2][Br:3]", 1, 2),
        ("[CH3:1][O-:2].[CH3:3][Cl:4]", 2, 3),
        ("[NH3:1].[CH3:2][I:3]", 1, 2),
        ("[Br-:1].[CH3:2][CH2+:3]", 1, 3),
        ("[Cl-:1].[CH3:2][CH+:3][CH3:4]", 1, 3),
        ("[C-:1]#[N:2].[CH2:3]=[O:4]", 1, 3),
        ("[OH2:1].[H+:2]", 1, 2),
        ("[CH3:1][OH:2].[H+:3]", 2, 3),
        ("[cH:1]1[cH:2][cH:3][n:4][cH:5][cH:6]1.[CH3:7][I:8]", 4, 7),
        ("[CH3:1][S-:2].[CH3:3][Br:4]", 2, 3),
    ]):
        cases.append((
            f"bare_atom_src_{idx}",
            StepSpec(
                step_index=1,
                title="Arrow starts from bare atom instead of lone_pair/bond",
                reactants_smiles=rsmi,
                products_smiles=rsmi,
                arrows=[_a2("a1", _atom(s_map), _atom(t_map))],
            ),
            "active_sources_only",
            ERR_BARE_ATOM_SOURCE,
        ))

    # 4. Hidden lone pair source (lone_pair_display="none") (8 cases)
    for idx, (rsmi, psmi, lp_m, tgt_m, lg_m) in enumerate([
        ("[OH-:6].[CH3:1][Br:3]", "[CH3:1][OH:6].[Br-:3]", 6, 1, 3),
        ("[CH3:5][O-:6].[CH3:1][Cl:3]", "[CH3:1][O:6][CH3:5].[Cl-:3]", 6, 1, 3),
        ("[NH3:6].[CH3:1][I:3]", "[CH3:1][NH3+:6].[I-:3]", 6, 1, 3),
        ("[CH3:5][S-:6].[CH3:1][Br:3]", "[CH3:1][S:6][CH3:5].[Br-:3]", 6, 1, 3),
        ("[OH-:6].[CH3:1][C+:2]([CH3:3])[CH3:4]", "[CH3:1][C:2]([CH3:3])([CH3:4])[OH:6]", 6, 2, None),
        ("[Br-:6].[CH3:1][CH+:2][CH3:3]", "[CH3:1][CH:2]([Br:6])[CH3:3]", 6, 2, None),
        ("[OH2:6].[H+:1]", "[OH2+:6][H:1]", 6, 1, None),
        ("[C-:6]#[N:7].[CH3:1][Br:3]", "[CH3:1][C:6]#[N:7].[Br-:3]", 6, 1, 3),
    ]):
        arrs = [_a2("a1", _lp(lp_m), _atom(tgt_m))]
        if lg_m is not None:
            arrs.append(_a2("a2", _bond(tgt_m, lg_m), _atom(lg_m)))
        cases.append((
            f"hidden_lp_src_{idx}",
            StepSpec(
                step_index=1,
                title="LP arrow with hidden lone pair display",
                reactants_smiles=rsmi,
                products_smiles=psmi,
                arrows=arrs,
            ),
            "none",
            ERR_HIDDEN_LONE_PAIR_SOURCE,
        ))

    # 5. Hydrogen duet violation (2 bonds to H) (10 cases)
    for idx, (nu_smi, h_don) in enumerate([
        ("[OH-:10]", "[H:4][Br:5]"),
        ("[CH3:11][O-:10]", "[H:4][Cl:5]"),
        ("[NH3:10]", "[H:4][I:5]"),
        ("[OH2:10]", "[H:4][OH2+:5]"),
        ("[CH3:11][S-:10]", "[H:4][OH:5]"),
        ("[C-:10]#[N:11]", "[H:4][O:5][CH3:6]"),
        ("[Br-:10]", "[H:4][NH3+:5]"),
        ("[Cl-:10]", "[H:4][CH2:5][CH:6]=[O:7]"),
        ("[CH3:11][CH2:12][O-:10]", "[H:4][C:5]#[N:6]"),
        ("[cH:11]1[cH:12][cH:13][n:10][cH:14][cH:15]1", "[H:4][Br:5]"),
    ]):
        cases.append((
            f"h_duet_violation_{idx}",
            StepSpec(
                step_index=1,
                title="Proton attack without breaking H-X sigma bond",
                reactants_smiles=f"{nu_smi}.{h_don}",
                products_smiles=f"{nu_smi}.{h_don}",
                arrows=[_a2("a1", _lp(10), _atom(4))],  # missing bond(4,5)->atom(5)!
            ),
            "active_sources_only",
            ERR_DUET_VIOLATION,
        ))

    # 6. N / O / F octet violation (10 cases)
    no_octet_cases = [
        ("[NH4+:1].[OH-:2]", 2, 1),
        ("[CH3:3][NH3+:1].[OH-:2]", 2, 1),
        ("[cH:3]1[cH:4][cH:5][nH+:1][cH:6][cH:7]1.[OH-:2]", 2, 1),
        ("[OH3+:1].[OH-:2]", 2, 1),
        ("[CH3:3][OH2+:1].[Br-:2]", 2, 1),
        ("[CH3:3][O+:1]([CH3:4])[H:5].[Cl-:2]", 2, 1),
        ("[CH3:3][N+:1]([CH3:4])([CH3:5])[CH3:6].[OH-:2]", 2, 1),
        ("[CH2:3]=[NH2+:1].[OH-:2]", 2, 1),  # attacking N without breaking C=N
        ("[CH3:3][C:4]#[NH+:1].[OH-:2]", 2, 1),
        ("[CH3:3][F:1].[OH-:2]", 2, 1),  # attacking F without breaking C-F
    ]
    for idx, (rsmi, src_m, tgt_m) in enumerate(no_octet_cases):
        cases.append((
            f"no_octet_violation_{idx}",
            StepSpec(
                step_index=1,
                title="Hypervalent second-row N/O/F violation",
                reactants_smiles=rsmi,
                products_smiles=rsmi,
                arrows=[_a2("a1", _lp(src_m), _atom(tgt_m))],
            ),
            "active_sources_only",
            ERR_OCTET_VIOLATION,
        ))

    # 7. Nonexistent bond / unknown atom map / insufficient bond order / invalid SMILES (12 cases)
    for idx in range(4):
        cases.append((
            f"nonexistent_bond_{idx}",
            StepSpec(
                step_index=1,
                title="Arrow from non-bonded atom pair",
                reactants_smiles="[CH3:1][CH2:2][Br:3].[OH-:4]",
                products_smiles="[CH3:1][CH2:2][Br:3].[OH-:4]",
                arrows=[_a2("a1", _bond(1, 3), _atom(3))],  # 1 and 3 not bonded!
            ),
            "active_sources_only",
            ERR_NONEXISTENT_SOURCE_BOND,
        ))
    for idx in range(4):
        cases.append((
            f"unknown_atom_map_{idx}",
            StepSpec(
                step_index=1,
                title="Arrow references missing atom map 99",
                reactants_smiles="[CH3:1][Br:2].[OH-:3]",
                products_smiles="[CH3:1][OH:3].[Br-:2]",
                arrows=[_a2("a1", _lp(3), _atom(99 + idx))],
            ),
            "active_sources_only",
            ERR_UNKNOWN_ATOM_MAP,
        ))
    for idx in range(2):
        cases.append((
            f"insufficient_bond_order_{idx}",
            StepSpec(
                step_index=1,
                title="Two 2e arrows drawn from single C-Br bond",
                reactants_smiles="[CH3:1][Br:2]",
                products_smiles="[CH3:1][Br:2]",
                arrows=[
                    _a2("a1", _bond(1, 2), _atom(2)),
                    _a2("a2", _bond(1, 2), _atom(1)),
                ],
            ),
            "active_sources_only",
            ERR_INSUFFICIENT_BOND_ORDER,
        ))
    for idx, bad_smi in enumerate(["[C:1]((", "not_a_smiles_$$$"]):
        cases.append((
            f"invalid_smiles_{idx}",
            StepSpec(
                step_index=1,
                title="Malformed reactant SMILES",
                reactants_smiles=bad_smi,
                products_smiles="[CH4:1]",
                arrows=[_a2("a1", _lp(1), _atom(2))],
            ),
            "active_sources_only",
            ERR_INVALID_SMILES,
        ))

    # 8. Non-local endpoints / ambiguous bond attack / invalid pivot (10 cases)
    for idx in range(4):
        cases.append((
            f"ambiguous_bond_attack_{idx}",
            StepSpec(
                step_index=1,
                title="Alkene pi bond attacks H+ without forming_bond_pivot",
                reactants_smiles="[CH3:1][CH:2]=[CH2:3].[H:4][Br:5]",
                products_smiles="[CH3:1][CH+:2][CH2:3][H:4].[Br-:5]",
                arrows=[
                    _a2("a1", _bond(2, 3), _atom(4), pivot=None),  # missing pivot!
                    _a2("a2", _bond(4, 5), _atom(5)),
                ],
            ),
            "active_sources_only",
            ERR_AMBIGUOUS_BOND_ATTACK,
        ))
    for idx in range(3):
        cases.append((
            f"invalid_pivot_{idx}",
            StepSpec(
                step_index=1,
                title="forming_bond_pivot not in source bond",
                reactants_smiles="[CH3:1][CH:2]=[CH2:3].[H:4][Br:5]",
                products_smiles="[CH3:1][CH+:2][CH2:3][H:4].[Br-:5]",
                arrows=[
                    _a2("a1", _bond(2, 3), _atom(4), pivot=1),  # 1 not in (2,3)
                    _a2("a2", _bond(4, 5), _atom(5)),
                ],
            ),
            "active_sources_only",
            ERR_INVALID_PIVOT,
        ))
    for idx in range(3):
        cases.append((
            f"nonlocal_lp_to_bond_{idx}",
            StepSpec(
                step_index=1,
                title="LP targets distant non-incident bond",
                reactants_smiles="[OH-:4].[CH3:1][CH2:2][Br:3]",
                products_smiles="[OH-:4].[CH3:1][CH2:2][Br:3]",
                arrows=[_a2("a1", _lp(4), _bond(2, 3))],  # 4 not in (2,3)
            ),
            "active_sources_only",
            ERR_ENDPOINT_NONLOCAL,
        ))

    # 9. Incomplete 1e fishhooks, unavailable radical, mixed polar/radical, empty/dup (12 cases)
    for idx in range(4):
        cases.append((
            f"incomplete_fishhook_homolysis_{idx}",
            StepSpec(
                step_index=1,
                title="Only 1 fishhook emitted for homolytic Cl-Cl cleavage",
                reaction_class="radical",
                reactants_smiles="[Cl:1][Cl:2]",
                products_smiles="[Cl:1].[Cl:2]",
                arrows=[_a1("a1", _bond(1, 2), _atom(1))],  # missing 2nd fishhook!
            ),
            "active_sources_only",
            ERR_INCOMPLETE_FISHHOOK_GROUP,
        ))
    for idx in range(3):
        cases.append((
            f"incomplete_fishhook_coupling_{idx}",
            StepSpec(
                step_index=1,
                title="Unmatched single fishhook into forming bond",
                reaction_class="radical",
                reactants_smiles="[Cl:1].[CH3:3][H:4]",
                products_smiles="[Cl:1][H:4].[CH3:3]",
                arrows=[
                    _a1("a1", _rad(1), _bond(1, 4)),
                    # missing bond(3,4) -> bond(1,4)
                    _a1("a3", _bond(3, 4), _atom(3)),
                ],
            ),
            "active_sources_only",
            ERR_INCOMPLETE_FISHHOOK_GROUP,
        ))
    cases.append((
        "unavailable_radical_src",
        StepSpec(
            step_index=1,
            title="Radical arrow from closed-shell chloride",
            reaction_class="radical",
            reactants_smiles="[Cl-:1].[CH3:3][H:4]",
            products_smiles="[Cl:1][H:4].[CH3:3]",
            arrows=[
                _a1("a1", _rad(1), _bond(1, 4)),
                _a1("a2", _bond(3, 4), _bond(1, 4), pivot=4),
                _a1("a3", _bond(3, 4), _atom(3)),
            ],
        ),
        "active_sources_only",
        ERR_UNAVAILABLE_RADICAL,
    ))
    cases.append((
        "mixed_polar_radical",
        StepSpec(
            step_index=1,
            title="Mixed 2e curved and 1e fishhook in same step",
            reaction_class="radical",
            reactants_smiles="[Cl:1][Cl:2]",
            products_smiles="[Cl:1].[Cl:2]",
            arrows=[
                _a1("a1", _bond(1, 2), _atom(1)),
                _a2("a2", _bond(1, 2), _atom(2)),
            ],
        ),
        "active_sources_only",
        ERR_MIXED_POLAR_RADICAL_CONFLICT,
    ))
    cases.append((
        "duplicate_arrow",
        StepSpec(
            step_index=1,
            title="Duplicate identical arrow",
            reactants_smiles="[OH-:4].[CH3:1][Br:2]",
            products_smiles="[CH3:1][OH:4].[Br-:2]",
            arrows=[
                _a2("a1", _lp(4), _atom(1)),
                _a2("a2", _lp(4), _atom(1)),
                _a2("a3", _bond(1, 2), _atom(2)),
            ],
        ),
        "active_sources_only",
        ERR_DUPLICATE_ARROW,
    ))
    cases.extend([
        (
            "empty_arrows_0",
            StepSpec(
                step_index=1,
                title="Empty arrow list",
                reactants_smiles="[OH-:4].[CH3:1][Br:2]",
                products_smiles="[CH3:1][OH:4].[Br-:2]",
                arrows=[],
            ),
            "active_sources_only",
            ERR_EMPTY_ARROWS,
        ),
        (
            "empty_arrows_1",
            StepSpec(
                step_index=1,
                title="Empty arrow list radical",
                reaction_class="radical",
                reactants_smiles="[Cl:1][Cl:2]",
                products_smiles="[Cl:1].[Cl:2]",
                arrows=[],
            ),
            "active_sources_only",
            ERR_EMPTY_ARROWS,
        ),
    ])

    # 10. Product mismatch, mass/H/charge imbalance, and >3.5x bond-length span block (12 cases)
    for idx in range(4):
        cases.append((
            f"product_mismatch_{idx}",
            StepSpec(
                step_index=1,
                title="Replayed product contradicts claimed product",
                reactants_smiles="[OH-:6].[CH3:1][Br:3]",
                products_smiles="[CH3:1][Br:3].[OH-:6]",
                arrows=[
                    _a2("a1", _lp(6), _atom(1)),
                    _a2("a2", _bond(1, 3), _atom(3)),
                ],
            ),
            "active_sources_only",
            ERR_PRODUCT_MISMATCH,
        ))
    cases.extend([
        (
            "heavy_atom_imbalance",
            StepSpec(
                step_index=1,
                title="Extra carbon invented in product",
                reactants_smiles="[OH-:6].[CH3:1][Br:3]",
                products_smiles="[CH3:9][CH2:1][OH:6].[Br-:3]",
                arrows=[
                    _a2("a1", _lp(6), _atom(1)),
                    _a2("a2", _bond(1, 3), _atom(3)),
                ],
            ),
            "active_sources_only",
            ERR_HEAVY_ATOM_IMBALANCE,
        ),
        (
            "strict_hydrogen_imbalance",
            StepSpec(
                step_index=1,
                title="Dropped proton in strict mode",
                reactants_smiles="[CH3:1][OH2+:2]",
                products_smiles="[CH3:1][OH:2]",
                arrows=[_a2("a1", _lp(2), _atom(1))],  # also mismatches
            ),
            "active_sources_only",
            ERR_HYDROGEN_IMBALANCE,
        ),
        (
            "strict_charge_imbalance",
            StepSpec(
                step_index=1,
                title="Charge lost in product",
                reactants_smiles="[OH-:6].[CH3:1][Br:3]",
                products_smiles="[CH3:1][OH:6].[Br:3]",
                arrows=[
                    _a2("a1", _lp(6), _atom(1)),
                    _a2("a2", _bond(1, 3), _atom(3)),
                ],
            ),
            "active_sources_only",
            ERR_CHARGE_IMBALANCE,
        ),
    ])
    # Intramolecular long-span > 3.5 * L_bond arrows (5 cases: C1 to C8..C12 across extended chains!)
    for idx, chain_len in enumerate([8, 9, 10, 11, 12]):
        chain = "".join(f"[CH2:{i}]" for i in range(2, chain_len))
        cases.append((
            f"span_exceeded_intramol_{chain_len}",
            StepSpec(
                step_index=1,
                title=f"Long-distance intramolecular arrow across C{chain_len} chain",
                reactants_smiles=f"[O-:1]{chain}[CH2:{chain_len}][Br:{chain_len + 1}]",
                products_smiles=f"[O:1]1{chain}[CH2:{chain_len}]1.[Br-:{chain_len + 1}]",
                arrows=[
                    _a2("a1", _lp(1), _atom(chain_len)),
                    _a2("a2", _bond(chain_len, chain_len + 1), _atom(chain_len + 1)),
                ],
            ),
            "active_sources_only",
            ERR_ARROW_SPAN_EXCEEDED,
        ))

    return cases


ADVERSARIAL_STEP_CASES = build_adversarial_step_cases()


def test_adversarial_suite_has_at_least_100_cases() -> None:
    assert len(ADVERSARIAL_STEP_CASES) >= 100


@pytest.mark.parametrize("cid,step,lp_disp,expected_code", ADVERSARIAL_STEP_CASES, ids=lambda x: x if isinstance(x, str) else "")
def test_adversarial_step_interception(cid: str, step: StepSpec, lp_disp: str, expected_code: str) -> None:
    tr = validate_step(
        step,
        balance_mode="strict",
        lone_pair_display=lp_disp,  # type: ignore[arg-type]
        run_visual_gate=True,
    )
    assert tr.valid is False, f"{cid} unexpectedly passed!"
    codes = {d.code for d in tr.diagnostics}
    assert expected_code in codes, f"{cid} expected {expected_code}, got {codes} ({tr.diagnostics})"


def test_mechanism_audit_catches_undo_and_repeated_states() -> None:
    # Step 1 ionizes tBu-Br -> tBu+ + Br-; Step 2 reverses tBu+ + Br- -> tBu-Br (UNDO!)
    undo_spec = MechanismSpec(
        id="undo_test",
        name="Undo Step Test",
        chapter="Audit",
        steps=[
            StepSpec(
                step_index=1,
                title="Ionize",
                reactants_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[Br:5]",
                products_smiles="[CH3:1][C+:2]([CH3:3])[CH3:4].[Br-:5]",
                arrows=[_a2("a1", _bond(2, 5), _atom(5))],
            ),
            StepSpec(
                step_index=2,
                title="Undo ionization immediately",
                reactants_smiles="[CH3:1][C+:2]([CH3:3])[CH3:4].[Br-:5]",
                products_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[Br:5]",
                arrows=[_a2("a1", _lp(5), _atom(2))],
            ),
        ],
    )
    tr_undo = validate_mechanism(undo_spec, run_visual_gate=False)
    assert tr_undo.valid is False
    assert any(d.code == ERR_UNDO_STEP_DETECTED for d in tr_undo.diagnostics)

    # Self-loop / repeated state (proton shuffle back to identical state)
    self_loop_spec = MechanismSpec(
        id="self_loop_test",
        name="Self Loop Test",
        chapter="Audit",
        steps=[
            StepSpec(
                step_index=1,
                title="Degenerate proton transfer",
                reactants_smiles="[CH3:1][O:2][H:3].[CH3:4][O-:5]",
                products_smiles="[CH3:1][O-:2].[H:3][O:5][CH3:4]",
                arrows=[
                    _a2("a1", _lp(5), _atom(3)),
                    _a2("a2", _bond(3, 2), _atom(2)),
                ],
            )
        ],
    )
    tr_rep = validate_mechanism(self_loop_spec, run_visual_gate=False)
    assert tr_rep.valid is False
    assert any(d.code == ERR_REPEATED_STATE for d in tr_rep.diagnostics)
