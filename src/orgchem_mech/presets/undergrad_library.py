"""24 curated classic undergraduate organic chemistry mechanisms (22 polar/pericyclic + 2 radical)."""

from __future__ import annotations

from ..schema import ArrowSpec, EndpointRef, MechanismSpec, StepSpec


def _lp(atom: int) -> EndpointRef:
    return EndpointRef(kind="lone_pair", atom=atom)


def _rad(atom: int) -> EndpointRef:
    return EndpointRef(kind="radical", atom=atom)


def _atom(atom: int) -> EndpointRef:
    return EndpointRef(kind="atom", atom=atom)


def _bond(u: int, v: int) -> EndpointRef:
    return EndpointRef(kind="bond", bond=(u, v))


def _a2(
    aid: str,
    src: EndpointRef,
    tgt: EndpointRef,
    pivot: int | None = None,
    label: str | None = None,
) -> ArrowSpec:
    return ArrowSpec(
        id=aid,
        kind="curved_2e",
        source=src,
        target=tgt,
        forming_bond_pivot=pivot,
        label=label,
    )


def _a1(
    aid: str,
    src: EndpointRef,
    tgt: EndpointRef,
    pivot: int | None = None,
    label: str | None = None,
) -> ArrowSpec:
    return ArrowSpec(
        id=aid,
        kind="fishhook_1e",
        source=src,
        target=tgt,
        forming_bond_pivot=pivot,
        label=label,
    )


def _build_presets() -> dict[str, MechanismSpec]:
    specs: list[MechanismSpec] = [
        # 1. SN2 Stereochemical Inversion
        MechanismSpec(
            id="sn2_inversion",
            name="SN2 Bimolecular Nucleophilic Substitution (Walden Inversion)",
            chapter="Ch.6 · Haloalkanes: SN2/SN1",
            summary="Concerted backside attack of hydroxide on (R)-2-bromobutane yielding (S)-2-butanol.",
            balance_mode="strict",
            overall_reactants="[OH-:6].[CH3:1][C@@H:2]([Br:3])[CH2:4][CH3:5]",
            overall_products="[CH3:1][C@H:2]([OH:6])[CH2:4][CH3:5].[Br-:3]",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Concerted Backside Attack & Bromide Departure",
                    conditions="SN2, polar aprotic / H2O",
                    reactants_smiles="[OH-:6].[CH3:1][C@@H:2]([Br:3])[CH2:4][CH3:5]",
                    products_smiles="[CH3:1][C@H:2]([OH:6])[CH2:4][CH3:5].[Br-:3]",
                    expected_stereo_changes=["C2: R -> S (inversion)"],
                    arrows=[
                        _a2("a1", _lp(6), _atom(2)),
                        _a2("a2", _bond(2, 3), _atom(3)),
                    ],
                )
            ],
        ),
        # 2. SN1 Solvolysis
        MechanismSpec(
            id="sn1_hydrolysis",
            name="SN1 Unimolecular Solvolysis of tert-Butyl Bromide",
            chapter="Ch.6 · Haloalkanes: SN2/SN1",
            summary="Stepwise C-Br ionization to tertiary carbocation, water capture, and deprotonation.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Rate-Determining C–Br Ionization",
                    conditions="H2O, slow",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[Br:5]",
                    products_smiles="[CH3:1][C+:2]([CH3:3])[CH3:4].[Br-:5]",
                    arrows=[_a2("a1", _bond(2, 5), _atom(5))],
                ),
                StepSpec(
                    step_index=2,
                    title="Nucleophilic Capture by Water",
                    conditions="fast",
                    reactants_smiles="[CH3:1][C+:2]([CH3:3])[CH3:4].[O:6]([H:7])[H:8]",
                    products_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[O+:6]([H:7])[H:8]",
                    arrows=[_a2("a1", _lp(6), _atom(2))],
                ),
                StepSpec(
                    step_index=3,
                    title="Deprotonation of Oxonium Intermediate",
                    conditions="H2O",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[O+:6]([H:7])[H:8].[OH2:9]",
                    products_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[O:6][H:8].[H:7][OH2+:9]",
                    arrows=[
                        _a2("a1", _lp(9), _atom(7)),
                        _a2("a2", _bond(6, 7), _atom(6)),
                    ],
                ),
            ],
        ),
        # 3. E2 Elimination
        MechanismSpec(
            id="e2_elimination",
            name="E2 Concerted Beta-Elimination",
            chapter="Ch.7 · Alkenes & Elimination",
            summary="Ethoxide abstracts a beta-proton synchronously with C=C pi formation and bromide departure.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Concerted Anti-Periplanar Beta-Elimination",
                    conditions="EtO- / EtOH, heat",
                    reactants_smiles="[CH3:1][CH2:2][O-:3].[H:7][CH2:4][CH2:5][Br:6]",
                    products_smiles="[CH3:1][CH2:2][O:3][H:7].[CH2:4]=[CH2:5].[Br-:6]",
                    arrows=[
                        _a2("a1", _lp(3), _atom(7)),
                        _a2("a2", _bond(7, 4), _bond(4, 5)),
                        _a2("a3", _bond(5, 6), _atom(6)),
                    ],
                )
            ],
        ),
        # 4. E1 Elimination
        MechanismSpec(
            id="e1_elimination",
            name="E1 Stepwise Carbocation Elimination",
            chapter="Ch.7 · Alkenes & Elimination",
            summary="Ionization of tert-butyl bromide followed by water-assisted beta-deprotonation to isobutylene.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="C–Br Ionization to tert-Butyl Carbocation",
                    conditions="EtOH/H2O, heat",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[Br:5]",
                    products_smiles="[CH3:1][C+:2]([CH3:3])[CH3:4].[Br-:5]",
                    arrows=[_a2("a1", _bond(2, 5), _atom(5))],
                ),
                StepSpec(
                    step_index=2,
                    title="Beta-Deprotonation to Alkene",
                    conditions="H2O",
                    reactants_smiles="[H:6][CH2:1][C+:2]([CH3:3])[CH3:4].[OH2:7]",
                    products_smiles="[CH2:1]=[C:2]([CH3:3])[CH3:4].[H:6][OH2+:7]",
                    arrows=[
                        _a2("a1", _lp(7), _atom(6)),
                        _a2("a2", _bond(6, 1), _bond(1, 2)),
                    ],
                ),
            ],
        ),
        # 5. Markovnikov HBr Addition
        MechanismSpec(
            id="alkene_hbr_markovnikov",
            name="Electrophilic Addition of HBr to Propene (Markovnikov)",
            chapter="Ch.7 · Alkene Additions",
            summary="Regioselective protonation giving the secondary carbocation followed by bromide addition.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Regioselective Alkene Protonation",
                    conditions="HBr",
                    reactants_smiles="[CH3:1][CH:2]=[CH2:3].[H:4][Br:5]",
                    products_smiles="[CH3:1][CH+:2][CH2:3][H:4].[Br-:5]",
                    arrows=[
                        _a2("a1", _bond(2, 3), _atom(4), pivot=3),
                        _a2("a2", _bond(4, 5), _atom(5)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Bromide Attack on Secondary Carbocation",
                    conditions="fast",
                    reactants_smiles="[CH3:1][CH+:2][CH2:3][H:4].[Br-:5]",
                    products_smiles="[CH3:1][CH:2]([Br:5])[CH2:3][H:4]",
                    arrows=[_a2("a1", _lp(5), _atom(2))],
                ),
            ],
        ),
        # 6. Cyclic Bromonium Ion Formation & Opening
        MechanismSpec(
            id="alkene_bromonium",
            name="Alkene Bromination via Cyclic Bromonium Ion",
            chapter="Ch.7 · Alkene Additions",
            summary="Concerted 3-membered bromonium formation followed by backside anti-opening by bromide.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Cyclic Bromonium Ion Formation",
                    conditions="Br2 / CH2Cl2",
                    reactants_smiles="[CH2:1]=[CH2:2].[Br:3][Br:4]",
                    products_smiles="[CH2:1]1[CH2:2][Br+:3]1.[Br-:4]",
                    arrows=[
                        _a2("a1", _bond(1, 2), _atom(3), pivot=2),
                        _a2("a2", _lp(3), _atom(1)),
                        _a2("a3", _bond(3, 4), _atom(4)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Backside Ring Opening by Bromide",
                    conditions="anti-addition",
                    reactants_smiles="[CH2:1]1[CH2:2][Br+:3]1.[Br-:4]",
                    products_smiles="[Br:4][CH2:1][CH2:2][Br:3]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(1)),
                        _a2("a2", _bond(1, 3), _atom(3)),
                    ],
                ),
            ],
        ),
        # 7. Carbocation 1,2-Hydride Shift
        MechanismSpec(
            id="carbocation_12_hydride_shift",
            name="Carbocation Rearrangement via 1,2-Hydride Shift",
            chapter="Ch.7 · Carbocation Rearrangements",
            summary="Protonation of 3-methyl-1-butene, 1,2-hydride shift to tertiary carbocation, and chloride capture.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Markovnikov Protonation to Secondary Carbocation",
                    conditions="HCl",
                    reactants_smiles="[CH3:1][C:2]([H:8])([CH3:3])[CH:4]=[CH2:5].[H:6][Cl:7]",
                    products_smiles="[CH3:1][C:2]([H:8])([CH3:3])[CH+:4][CH2:5][H:6].[Cl-:7]",
                    arrows=[
                        _a2("a1", _bond(4, 5), _atom(6), pivot=5),
                        _a2("a2", _bond(6, 7), _atom(7)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="1,2-Hydride Shift to Tertiary Carbocation",
                    conditions="rearrangement",
                    reactants_smiles="[CH3:1][C:2]([H:8])([CH3:3])[CH+:4][CH2:5][H:6].[Cl-:7]",
                    products_smiles="[CH3:1][C+:2]([CH3:3])[CH:4]([H:8])[CH2:5][H:6].[Cl-:7]",
                    arrows=[_a2("a1", _bond(2, 8), _atom(4), pivot=8)],
                ),
                StepSpec(
                    step_index=3,
                    title="Chloride Capture at Rearranged Tertiary Center",
                    conditions="fast",
                    reactants_smiles="[CH3:1][C+:2]([CH3:3])[CH:4]([H:8])[CH2:5][H:6].[Cl-:7]",
                    products_smiles="[CH3:1][C:2]([Cl:7])([CH3:3])[CH:4]([H:8])[CH2:5][H:6]",
                    arrows=[_a2("a1", _lp(7), _atom(2))],
                ),
            ],
        ),
        # 8. Acid-Catalyzed Dehydration (demonstrates proton_deferred ledger)
        MechanismSpec(
            id="alcohol_acid_dehydration",
            name="Acid-Catalyzed Alcohol Dehydration (Proton-Deferred Mode)",
            chapter="Ch.8 · Alcohols & Ethers",
            summary="Protonation of tert-butanol, water departure, and E1 deprotonation with balanced proton ledger.",
            balance_mode="proton_deferred",
            overall_reactants="[CH3:1][C:2]([CH3:3])([CH3:4])[OH:5]",
            overall_products="[CH2:1]=[C:2]([CH3:3])[CH3:4].[OH2:5]",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Protonation of Hydroxyl Oxygen (Catalytic H+)",
                    conditions="H+ (cat.)",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[OH:5].[H+:9]",
                    products_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[OH+:5][H:9]",
                    arrows=[_a2("a1", _lp(5), _atom(9))],
                ),
                StepSpec(
                    step_index=2,
                    title="Loss of Neutral Water Leaving Group",
                    conditions="heat",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])([CH3:4])[OH+:5][H:9]",
                    products_smiles="[CH3:1][C+:2]([CH3:3])[CH3:4].[OH:5][H:9]",
                    arrows=[_a2("a1", _bond(2, 5), _atom(5))],
                ),
                StepSpec(
                    step_index=3,
                    title="Beta-Deprotonation Regenerating H+ (Deferred)",
                    conditions="-H+ (cat. regenerated)",
                    reactants_smiles="[H:10][CH2:1][C+:2]([CH3:3])[CH3:4]",
                    products_smiles="[CH2:1]=[C:2]([CH3:3])[CH3:4]",
                    arrows=[_a2("a1", _bond(10, 1), _bond(1, 2))],
                ),
            ],
        ),
        # 9. Epoxide Base-Catalyzed Regioselective Ring Opening
        MechanismSpec(
            id="epoxide_base_opening",
            name="Base-Catalyzed Epoxide Ring Opening (Less-Hindered SN2)",
            chapter="Ch.8 · Epoxides",
            summary="Methoxide opens propylene oxide at the less sterically hindered methylene carbon.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="SN2 Attack at Less-Hindered Epoxide Carbon",
                    conditions="MeO- / MeOH",
                    reactants_smiles="[CH3:1][CH:2]1[CH2:3][O:4]1.[CH3:5][O-:6]",
                    products_smiles="[CH3:1][CH:2]([O-:4])[CH2:3][O:6][CH3:5]",
                    arrows=[
                        _a2("a1", _lp(6), _atom(3)),
                        _a2("a2", _bond(3, 4), _atom(4)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Protonation of Alkoxide by Methanol",
                    conditions="MeOH",
                    reactants_smiles="[CH3:1][CH:2]([O-:4])[CH2:3][O:6][CH3:5].[CH3:7][O:8][H:9]",
                    products_smiles="[CH3:1][CH:2]([O:4][H:9])[CH2:3][O:6][CH3:5].[CH3:7][O-:8]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(9)),
                        _a2("a2", _bond(9, 8), _atom(8)),
                    ],
                ),
            ],
        ),
        # 10. SEAr Benzene Bromination (Wheland Dearomatization -> Rearomatization)
        MechanismSpec(
            id="sear_benzene_bromination",
            name="Electrophilic Aromatic Substitution: Benzene Bromination",
            chapter="Ch.12 · Electrophilic Aromatic Substitution",
            summary="Pi-attack on Br+ forming the Wheland sigma-complex, followed by rearomatization.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Dearomatizing Attack Forming Wheland Sigma-Complex",
                    conditions="Br2 / FeBr3 (active Br+)",
                    reactants_smiles="[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1([H:7]).[Br+:8]",
                    products_smiles="[CH:1]1=[CH:2][CH:3]=[CH:4][CH+:5][C:6]1([H:7])[Br:8]",
                    arrows=[_a2("a1", _bond(5, 6), _atom(8), pivot=6)],
                ),
                StepSpec(
                    step_index=2,
                    title="Deprotonation & Rearomatization",
                    conditions="base (:B)",
                    reactants_smiles="[CH:1]1=[CH:2][CH:3]=[CH:4][CH+:5][C:6]1([H:7])[Br:8].[OH2:9]",
                    products_smiles="[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[Br:8].[H:7][OH2+:9]",
                    arrows=[
                        _a2("a1", _lp(9), _atom(7)),
                        _a2("a2", _bond(7, 6), _bond(6, 5)),
                    ],
                ),
            ],
        ),
        # 11. SEAr Benzene Nitration
        MechanismSpec(
            id="sear_benzene_nitration",
            name="Electrophilic Aromatic Substitution: Benzene Nitration",
            chapter="Ch.12 · Electrophilic Aromatic Substitution",
            summary="Benzene pi-bond attacks nitronium ion (NO2+) to give Wheland intermediate, then rearomatizes.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Nitronium Addition to Wheland Intermediate",
                    conditions="HNO3 / H2SO4",
                    reactants_smiles="[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1([H:7]).[O:8]=[N+:9]=[O:10]",
                    products_smiles="[CH:1]1=[CH:2][CH:3]=[CH:4][CH+:5][C:6]1([H:7])[N+:9]([O-:10])=[O:8]",
                    arrows=[
                        _a2("a1", _bond(5, 6), _atom(9), pivot=6),
                        _a2("a2", _bond(9, 10), _atom(10)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Deprotonation Restoring Aromaticity",
                    conditions="H2O / HSO4-",
                    reactants_smiles="[CH:1]1=[CH:2][CH:3]=[CH:4][CH+:5][C:6]1([H:7])[N+:9]([O-:10])=[O:8].[OH2:11]",
                    products_smiles="[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[N+:9]([O-:10])=[O:8].[H:7][OH2+:11]",
                    arrows=[
                        _a2("a1", _lp(11), _atom(7)),
                        _a2("a2", _bond(7, 6), _bond(6, 5)),
                    ],
                ),
            ],
        ),
        # 12. Pyridine N-Alkylation (Orthogonal sp2 LP IS available)
        MechanismSpec(
            id="pyridine_n_alkylation",
            name="Pyridine N-Alkylation via Orthogonal sp2 Lone Pair",
            chapter="Ch.13 · Heterocyclic Chemistry",
            summary="Pyridine nitrogen's sp2 lone pair is orthogonal to the pi-sextet and cleanly performs SN2 on MeI.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Nucleophilic SN2 Attack by Pyridine Nitrogen",
                    conditions="MeI",
                    reactants_smiles="[cH:1]1[cH:2][cH:3][n:4][cH:5][cH:6]1.[CH3:7][I:8]",
                    products_smiles="[cH:1]1[cH:2][cH:3][n+:4]([CH3:7])[cH:5][cH:6]1.[I-:8]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(7)),
                        _a2("a2", _bond(7, 8), _atom(8)),
                    ],
                )
            ],
        ),
        # 13. Pyrrole C2 Electrophilic Substitution (N LP unavailable, uses C2=C3 pi bond!)
        MechanismSpec(
            id="pyrrole_c2_electrophilic_sub",
            name="Pyrrole C2 Electrophilic Substitution (Pi-Bond Attack)",
            chapter="Ch.13 · Heterocyclic Chemistry",
            summary="Pyrrolic N lone pair participates in the 6pi sextet (available_lp=0); C2=C3 pi-bond attacks Br+.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="C2-Regioselective Pi Attack on Br+",
                    conditions="Br+",
                    reactants_smiles="[cH:1]1[cH:2][cH:3][nH:4][c:5]1([H:6]).[Br+:7]",
                    products_smiles="[CH+:1]1[CH:2]=[CH:3][NH:4][C:5]1([H:6])[Br:7]",
                    arrows=[_a2("a1", _bond(5, 1), _atom(7), pivot=5)],
                ),
                StepSpec(
                    step_index=2,
                    title="Deprotonation Restoring Pyrrole Aromaticity",
                    conditions="H2O",
                    reactants_smiles="[CH+:1]1[CH:2]=[CH:3][NH:4][C:5]1([H:6])[Br:7].[OH2:8]",
                    products_smiles="[cH:1]1[cH:2][cH:3][nH:4][c:5]1[Br:7].[H:6][OH2+:8]",
                    arrows=[
                        _a2("a1", _lp(8), _atom(6)),
                        _a2("a2", _bond(6, 5), _bond(5, 1)),
                    ],
                ),
            ],
        ),
        # 14. Acid-Catalyzed Hemiacetal Formation
        MechanismSpec(
            id="hemiacetal_acid_catalyzed",
            name="Acid-Catalyzed Hemiacetal Formation",
            chapter="Ch.15 · Aldehydes & Ketones",
            summary="Carbonyl activation by H3O+, methanol nucleophilic addition, and deprotonation to hemiacetal.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Carbonyl Oxygen Protonation",
                    conditions="H3O+",
                    reactants_smiles="[CH3:1][CH:2]=[O:3].[H:7][OH2+:8]",
                    products_smiles="[CH3:1][CH:2]=[O+:3][H:7].[OH2:8]",
                    arrows=[
                        _a2("a1", _lp(3), _atom(7)),
                        _a2("a2", _bond(7, 8), _atom(8)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Methanol Attack on Activated Carbonyl",
                    conditions="MeOH",
                    reactants_smiles="[CH3:1][CH:2]=[O+:3][H:7].[CH3:4][O:5][H:6]",
                    products_smiles="[CH3:1][CH:2]([O:3][H:7])[O+:5]([H:6])[CH3:4]",
                    arrows=[
                        _a2("a1", _lp(5), _atom(2)),
                        _a2("a2", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=3,
                    title="Deprotonation to Neutral Hemiacetal",
                    conditions="H2O",
                    reactants_smiles="[CH3:1][CH:2]([O:3][H:7])[O+:5]([H:6])[CH3:4].[OH2:8]",
                    products_smiles="[CH3:1][CH:2]([O:3][H:7])[O:5][CH3:4].[H:6][OH2+:8]",
                    arrows=[
                        _a2("a1", _lp(8), _atom(6)),
                        _a2("a2", _bond(6, 5), _atom(5)),
                    ],
                ),
            ],
        ),
        # 15. Carbonyl Hydride Reduction (NaBH4 / MeOH)
        MechanismSpec(
            id="carbonyl_hydride_reduction",
            name="Ketone Reduction by Borohydride (NaBH4)",
            chapter="Ch.15 · Carbonyl Reductions",
            summary="B–H sigma-bond delivers nucleophilic hydride to acetone followed by alkoxide protonation.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Hydride Transfer from BH4- to Carbonyl",
                    conditions="NaBH4",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])=[O:4].[B-:5]([H:6])([H:7])([H:8])[H:9]",
                    products_smiles="[CH3:1][C:2]([CH3:3])([H:6])[O-:4].[B:5]([H:7])([H:8])[H:9]",
                    arrows=[
                        _a2("a1", _bond(5, 6), _atom(2), pivot=6),
                        _a2("a2", _bond(2, 4), _atom(4)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Alkoxide Protonation by Methanol",
                    conditions="MeOH",
                    reactants_smiles="[CH3:1][C:2]([CH3:3])([H:6])[O-:4].[CH3:10][O:11][H:12]",
                    products_smiles="[CH3:1][C:2]([CH3:3])([H:6])[O:4][H:12].[CH3:10][O-:11]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(12)),
                        _a2("a2", _bond(12, 11), _atom(11)),
                    ],
                ),
            ],
        ),
        # 16. Imine Formation (Proton-Deferred Mode)
        MechanismSpec(
            id="imine_formation",
            name="Imine Formation from Aldehyde & Methylamine",
            chapter="Ch.15 · Aldehydes & Ketones",
            summary="Nucleophilic addition, deferred proton shuttle to hydroxyl, water expulsion, and iminium deprotonation.",
            balance_mode="proton_deferred",
            overall_reactants="[CH3:1][CH:2]=[O:3].[CH3:4][N:5]([H:6])[H:7]",
            overall_products="[CH3:1][CH:2]=[N:5][CH3:4].[O:3]([H:8])[H:9]",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Methylamine Addition to Protonated Aldehyde",
                    conditions="H+ (cat.)",
                    reactants_smiles="[CH3:1][CH:2]=[O:3].[H+:8].[CH3:4][N:5]([H:6])[H:7]",
                    products_smiles="[CH3:1][CH:2]([O:3][H:8])[N+:5]([H:6])([H:7])[CH3:4]",
                    arrows=[
                        _a2("a1", _lp(5), _atom(2)),
                        _a2("a2", _bond(2, 3), _atom(8), pivot=3),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Ammonium Deprotonation Giving Neutral Carbinolamine",
                    conditions="-H+ (deferred)",
                    reactants_smiles="[CH3:1][CH:2]([O:3][H:8])[N+:5]([H:6])([H:7])[CH3:4]",
                    products_smiles="[CH3:1][CH:2]([O:3][H:8])[N:5]([H:7])[CH3:4]",
                    arrows=[_a2("a1", _bond(5, 6), _atom(5))],
                ),
                StepSpec(
                    step_index=3,
                    title="Hydroxyl Protonation to Good Leaving Group",
                    conditions="+H+ (deferred)",
                    reactants_smiles="[CH3:1][CH:2]([O:3][H:8])[N:5]([H:7])[CH3:4].[H+:9]",
                    products_smiles="[CH3:1][CH:2]([O+:3]([H:8])[H:9])[N:5]([H:7])[CH3:4]",
                    arrows=[_a2("a1", _lp(3), _atom(9))],
                ),
                StepSpec(
                    step_index=4,
                    title="Elimination of Water Forming Iminium Ion",
                    conditions="-H2O",
                    reactants_smiles="[CH3:1][CH:2]([O+:3]([H:8])[H:9])[N:5]([H:7])[CH3:4]",
                    products_smiles="[CH3:1][CH:2]=[N+:5]([H:7])[CH3:4].[O:3]([H:8])[H:9]",
                    arrows=[
                        _a2("a1", _lp(5), _bond(5, 2)),
                        _a2("a2", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=5,
                    title="Iminium Deprotonation Yielding Imine",
                    conditions="-H+ (cat. regenerated)",
                    reactants_smiles="[CH3:1][CH:2]=[N+:5]([H:7])[CH3:4]",
                    products_smiles="[CH3:1][CH:2]=[N:5][CH3:4]",
                    arrows=[_a2("a1", _bond(5, 7), _atom(5))],
                ),
            ],
        ),
        # 17. Aldol Addition & E1cb Condensation
        MechanismSpec(
            id="aldol_condensation",
            name="Base-Catalyzed Aldol Addition & E1cb Dehydration",
            chapter="Ch.18 · Enolates & Aldol Reactions",
            summary="Enolate generation, C–C aldol addition, alkoxide protonation, and E1cb elimination to crotonaldehyde.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Alpha-Deprotonation to Enolate",
                    conditions="HO- / H2O",
                    reactants_smiles="[H:9][CH2:1][CH:2]=[O:3].[OH-:4]",
                    products_smiles="[CH2:1]=[CH:2][O-:3].[H:9][OH:4]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(9)),
                        _a2("a2", _bond(9, 1), _bond(1, 2)),
                        _a2("a3", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Enolate Nucleophilic Attack on Second Aldehyde",
                    conditions="aldol addition",
                    reactants_smiles="[CH2:1]=[CH:2][O-:3].[CH3:5][CH:6]=[O:7]",
                    products_smiles="[O:3]=[CH:2][CH2:1][CH:6]([O-:7])[CH3:5]",
                    arrows=[
                        _a2("a1", _lp(3), _bond(3, 2)),
                        _a2("a2", _bond(2, 1), _atom(6), pivot=1),
                        _a2("a3", _bond(6, 7), _atom(7)),
                    ],
                ),
                StepSpec(
                    step_index=3,
                    title="Alkoxide Protonation Giving Aldol Adduct",
                    conditions="H2O",
                    reactants_smiles="[O:3]=[CH:2][CH2:1][CH:6]([O-:7])[CH3:5].[H:10][OH:11]",
                    products_smiles="[O:3]=[CH:2][CH2:1][CH:6]([O:7][H:10])[CH3:5].[OH-:11]",
                    arrows=[
                        _a2("a1", _lp(7), _atom(10)),
                        _a2("a2", _bond(10, 11), _atom(11)),
                    ],
                ),
                StepSpec(
                    step_index=4,
                    title="E1cb Alpha-Deprotonation of Beta-Hydroxy Aldehyde",
                    conditions="HO-, heat",
                    reactants_smiles="[O:3]=[CH:2][CH:1]([H:12])[CH:6]([O:7][H:10])[CH3:5].[OH-:11]",
                    products_smiles="[O-:3][CH:2]=[CH:1][CH:6]([O:7][H:10])[CH3:5].[H:12][OH:11]",
                    arrows=[
                        _a2("a1", _lp(11), _atom(12)),
                        _a2("a2", _bond(12, 1), _bond(1, 2)),
                        _a2("a3", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=5,
                    title="Hydroxide Expulsion Forming Conjugated Enal",
                    conditions="E1cb collapse",
                    reactants_smiles="[O-:3][CH:2]=[CH:1][CH:6]([O:7][H:10])[CH3:5]",
                    products_smiles="[O:3]=[CH:2][CH:1]=[CH:6][CH3:5].[O-:7][H:10]",
                    arrows=[
                        _a2("a1", _lp(3), _bond(3, 2)),
                        _a2("a2", _bond(2, 1), _bond(1, 6)),
                        _a2("a3", _bond(6, 7), _atom(7)),
                    ],
                ),
            ],
        ),
        # 18. Ester Saponification (Base Hydrolysis)
        MechanismSpec(
            id="ester_saponification",
            name="Alkaline Ester Hydrolysis (Saponification)",
            chapter="Ch.16 · Carboxylic Acid Derivatives",
            summary="Hydroxide addition, methoxide expulsion from tetrahedral intermediate, and irreversible deprotonation.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Hydroxide Attack Forming Tetrahedral Intermediate",
                    conditions="NaOH / H2O",
                    reactants_smiles="[CH3:1][C:2](=[O:3])[O:4][CH3:5].[O-:6][H:7]",
                    products_smiles="[CH3:1][C:2]([O-:3])([O:4][CH3:5])[O:6][H:7]",
                    arrows=[
                        _a2("a1", _lp(6), _atom(2)),
                        _a2("a2", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Tetrahedral Collapse Expelling Methoxide",
                    conditions="collapse",
                    reactants_smiles="[CH3:1][C:2]([O-:3])([O:4][CH3:5])[O:6][H:7]",
                    products_smiles="[CH3:1][C:2](=[O:3])[O:6][H:7].[CH3:5][O-:4]",
                    arrows=[
                        _a2("a1", _lp(3), _bond(3, 2)),
                        _a2("a2", _bond(2, 4), _atom(4)),
                    ],
                ),
                StepSpec(
                    step_index=3,
                    title="Irreversible Acid-Base Drive to Carboxylate",
                    conditions="fast, thermodynamic sink",
                    reactants_smiles="[CH3:1][C:2](=[O:3])[O:6][H:7].[CH3:5][O-:4]",
                    products_smiles="[CH3:1][C:2](=[O:3])[O-:6].[CH3:5][O:4][H:7]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(7)),
                        _a2("a2", _bond(7, 6), _atom(6)),
                    ],
                ),
            ],
        ),
        # 19. Fischer Esterification
        MechanismSpec(
            id="fischer_esterification",
            name="Fischer Acid-Catalyzed Esterification",
            chapter="Ch.16 · Carboxylic Acids & Esters",
            summary="Carbonyl protonation, methanol addition, proton shuttle to OH, water expulsion, and deprotonation.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Protonation of Acetic Acid Carbonyl",
                    conditions="H3O+ (cat.)",
                    reactants_smiles="[CH3:1][C:2](=[O:3])[O:4][H:5].[H:9][OH2+:10]",
                    products_smiles="[CH3:1][C:2](=[O+:3][H:9])[O:4][H:5].[OH2:10]",
                    arrows=[
                        _a2("a1", _lp(3), _atom(9)),
                        _a2("a2", _bond(9, 10), _atom(10)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Nucleophilic Addition of Methanol",
                    conditions="MeOH",
                    reactants_smiles="[CH3:1][C:2](=[O+:3][H:9])[O:4][H:5].[CH3:6][O:7][H:8]",
                    products_smiles="[CH3:1][C:2]([O:3][H:9])([O:4][H:5])[O+:7]([H:8])[CH3:6]",
                    arrows=[
                        _a2("a1", _lp(7), _atom(2)),
                        _a2("a2", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=3,
                    title="Deprotonation of Methoxy Oxonium",
                    conditions="MeOH / H2O",
                    reactants_smiles="[CH3:1][C:2]([O:3][H:9])([O:4][H:5])[O+:7]([H:8])[CH3:6].[OH2:10]",
                    products_smiles="[CH3:1][C:2]([O:3][H:9])([O:4][H:5])[O:7][CH3:6].[H:8][OH2+:10]",
                    arrows=[
                        _a2("a1", _lp(10), _atom(8)),
                        _a2("a2", _bond(8, 7), _atom(7)),
                    ],
                ),
                StepSpec(
                    step_index=4,
                    title="Protonation of Departing Hydroxyl Group",
                    conditions="H3O+",
                    reactants_smiles="[CH3:1][C:2]([O:3][H:9])([O:4][H:5])[O:7][CH3:6].[H:8][OH2+:10]",
                    products_smiles="[CH3:1][C:2]([O:3][H:9])([O+:4]([H:5])[H:8])[O:7][CH3:6].[OH2:10]",
                    arrows=[
                        _a2("a1", _lp(4), _atom(8)),
                        _a2("a2", _bond(8, 10), _atom(10)),
                    ],
                ),
                StepSpec(
                    step_index=5,
                    title="Collapse Expelling Water",
                    conditions="-H2O",
                    reactants_smiles="[CH3:1][C:2]([O:3][H:9])([O+:4]([H:5])[H:8])[O:7][CH3:6]",
                    products_smiles="[CH3:1][C:2](=[O+:3][H:9])[O:7][CH3:6].[O:4]([H:5])[H:8]",
                    arrows=[
                        _a2("a1", _lp(3), _bond(3, 2)),
                        _a2("a2", _bond(2, 4), _atom(4)),
                    ],
                ),
                StepSpec(
                    step_index=6,
                    title="Deprotonation Yielding Methyl Acetate",
                    conditions="H2O",
                    reactants_smiles="[CH3:1][C:2](=[O+:3][H:9])[O:7][CH3:6].[OH2:10]",
                    products_smiles="[CH3:1][C:2](=[O:3])[O:7][CH3:6].[H:9][OH2+:10]",
                    arrows=[
                        _a2("a1", _lp(10), _atom(9)),
                        _a2("a2", _bond(9, 3), _atom(3)),
                    ],
                ),
            ],
        ),
        # 20. Claisen Ester Condensation
        MechanismSpec(
            id="claisen_condensation",
            name="Claisen Ester Condensation",
            chapter="Ch.18 · Enolates & Ester Condensations",
            summary="Ethoxide generates ester enolate, which attacks a second ethyl acetate and expels ethoxide.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Alpha-Deprotonation of Ethyl Acetate",
                    conditions="EtO- / EtOH",
                    reactants_smiles="[H:11][CH2:1][C:2](=[O:3])[O:4][CH2:5][CH3:6].[CH3:7][CH2:8][O-:9]",
                    products_smiles="[CH2:1]=[C:2]([O-:3])[O:4][CH2:5][CH3:6].[CH3:7][CH2:8][O:9][H:11]",
                    arrows=[
                        _a2("a1", _lp(9), _atom(11)),
                        _a2("a2", _bond(11, 1), _bond(1, 2)),
                        _a2("a3", _bond(2, 3), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Ester Enolate Attack on Second Ethyl Acetate",
                    conditions="Claisen addition",
                    reactants_smiles="[CH2:1]=[C:2]([O-:3])[O:4][CH2:5][CH3:6].[CH3:12][C:13](=[O:14])[O:15][CH2:16][CH3:17]",
                    products_smiles="[O:3]=[C:2]([O:4][CH2:5][CH3:6])[CH2:1][C:13]([O-:14])([O:15][CH2:16][CH3:17])[CH3:12]",
                    arrows=[
                        _a2("a1", _lp(3), _bond(3, 2)),
                        _a2("a2", _bond(2, 1), _atom(13), pivot=1),
                        _a2("a3", _bond(13, 14), _atom(14)),
                    ],
                ),
                StepSpec(
                    step_index=3,
                    title="Tetrahedral Collapse Expelling Ethoxide",
                    conditions="collapse to beta-keto ester",
                    reactants_smiles="[O:3]=[C:2]([O:4][CH2:5][CH3:6])[CH2:1][C:13]([O-:14])([O:15][CH2:16][CH3:17])[CH3:12]",
                    products_smiles="[O:3]=[C:2]([O:4][CH2:5][CH3:6])[CH2:1][C:13](=[O:14])[CH3:12].[CH3:17][CH2:16][O-:15]",
                    arrows=[
                        _a2("a1", _lp(14), _bond(14, 13)),
                        _a2("a2", _bond(13, 15), _atom(15)),
                    ],
                ),
            ],
        ),
        # 21. Michael 1,4-Conjugate Addition
        MechanismSpec(
            id="michael_14_addition",
            name="Michael 1,4-Conjugate Addition",
            chapter="Ch.18 · Conjugate Additions",
            summary="Soft stabilized carbanion attacks the beta-carbon of acrolein followed by enolate protonation.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="1,4-Conjugate Attack at Beta-Carbon",
                    conditions="conjugate addition",
                    reactants_smiles="[CH2:1]=[CH:2][CH:3]=[O:4].[CH2-:5][C:6](=[O:7])[CH3:8]",
                    products_smiles="[CH3:8][C:6](=[O:7])[CH2:5][CH2:1][CH:2]=[CH:3][O-:4]",
                    arrows=[
                        _a2("a1", _lp(5), _atom(1)),
                        _a2("a2", _bond(1, 2), _bond(2, 3)),
                        _a2("a3", _bond(3, 4), _atom(4)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Alpha-Carbon Protonation of Enolate",
                    conditions="H2O workup",
                    reactants_smiles="[CH3:8][C:6](=[O:7])[CH2:5][CH2:1][CH:2]=[CH:3][O-:4].[H:9][OH:10]",
                    products_smiles="[CH3:8][C:6](=[O:7])[CH2:5][CH2:1][CH:2]([H:9])[CH:3]=[O:4].[OH-:10]",
                    arrows=[
                        _a2("a1", _lp(4), _bond(4, 3)),
                        _a2("a2", _bond(3, 2), _atom(9), pivot=2),
                        _a2("a3", _bond(9, 10), _atom(10)),
                    ],
                ),
            ],
        ),
        # 22. Diels-Alder [4+2] Cycloaddition
        MechanismSpec(
            id="diels_alder_4plus2",
            name="Diels–Alder [4+2] Pericyclic Cycloaddition",
            chapter="Ch.14 · Conjugated Dienes & Pericyclic Reactions",
            summary="Concerted 6-electron cyclic rearrangement of 1,3-butadiene and ethylene forming cyclohexene.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Concerted [4+2] Six-Electron Cycloaddition",
                    conditions="heat (pericyclic)",
                    reaction_class="pericyclic",
                    reactants_smiles="[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]",
                    products_smiles="[CH2:1]1[CH:2]=[CH:3][CH2:4][CH2:5][CH2:6]1",
                    arrows=[
                        _a2("a1", _bond(1, 2), _bond(2, 3)),
                        _a2("a2", _bond(3, 4), _atom(5), pivot=4),
                        _a2("a3", _bond(5, 6), _atom(1), pivot=6),
                    ],
                )
            ],
        ),
        # 23. Radical Alkane Chlorination (1e Fishhook)
        MechanismSpec(
            id="alkane_radical_chlorination",
            name="Free-Radical Chlorination of Methane (1e Fishhooks)",
            chapter="Ch.10 · Radical Reactions",
            summary="Homolytic Cl2 initiation and chain-propagating H-abstraction / Cl-abstraction steps.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Initiation: Homolytic Cl–Cl Bond Cleavage",
                    conditions="hν or Δ",
                    reaction_class="radical",
                    reactants_smiles="[Cl:1][Cl:2]",
                    products_smiles="[Cl:1].[Cl:2]",
                    arrows=[
                        _a1("a1", _bond(1, 2), _atom(1)),
                        _a1("a2", _bond(1, 2), _atom(2)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Propagation 1: Hydrogen Atom Abstraction",
                    conditions="chain propagation",
                    reaction_class="radical",
                    reactants_smiles="[Cl:1].[CH3:3][H:4]",
                    products_smiles="[Cl:1][H:4].[CH3:3]",
                    arrows=[
                        _a1("a1", _rad(1), _bond(1, 4)),
                        _a1("a2", _bond(3, 4), _bond(1, 4), pivot=4),
                        _a1("a3", _bond(3, 4), _atom(3)),
                    ],
                ),
                StepSpec(
                    step_index=3,
                    title="Propagation 2: Chlorine Atom Abstraction",
                    conditions="chain propagation",
                    reaction_class="radical",
                    reactants_smiles="[CH3:3].[Cl:5][Cl:6]",
                    products_smiles="[CH3:3][Cl:5].[Cl:6]",
                    arrows=[
                        _a1("a1", _rad(3), _bond(3, 5)),
                        _a1("a2", _bond(5, 6), _bond(3, 5), pivot=5),
                        _a1("a3", _bond(5, 6), _atom(6)),
                    ],
                ),
            ],
        ),
        # 24. Radical Anti-Markovnikov HBr Addition (1e Fishhook)
        MechanismSpec(
            id="alkene_radical_hbr",
            name="Radical Anti-Markovnikov HBr Addition to Propene",
            chapter="Ch.10 · Radical Reactions",
            summary="Bromine radical adds to C1 to generate the more stable secondary radical, then abstracts H from HBr.",
            balance_mode="strict",
            steps=[
                StepSpec(
                    step_index=1,
                    title="Regioselective Br· Addition Giving Secondary Radical",
                    conditions="ROOR / hν",
                    reaction_class="radical",
                    reactants_smiles="[CH3:1][CH:2]=[CH2:3].[Br:4]",
                    products_smiles="[CH3:1][CH:2][CH2:3][Br:4]",
                    arrows=[
                        _a1("a1", _rad(4), _bond(4, 3)),
                        _a1("a2", _bond(2, 3), _bond(4, 3), pivot=3),
                        _a1("a3", _bond(2, 3), _atom(2)),
                    ],
                ),
                StepSpec(
                    step_index=2,
                    title="Hydrogen Abstraction from HBr",
                    conditions="chain propagation",
                    reaction_class="radical",
                    reactants_smiles="[CH3:1][CH:2][CH2:3][Br:4].[H:5][Br:6]",
                    products_smiles="[CH3:1][CH:2]([H:5])[CH2:3][Br:4].[Br:6]",
                    arrows=[
                        _a1("a1", _rad(2), _bond(2, 5)),
                        _a1("a2", _bond(5, 6), _bond(2, 5), pivot=5),
                        _a1("a3", _bond(5, 6), _atom(6)),
                    ],
                ),
            ],
        ),
    ]
    return {s.id: s for s in specs}


UNDERGRAD_PRESETS: dict[str, MechanismSpec] = _build_presets()


def list_presets() -> list[MechanismSpec]:
    """Return all curated undergraduate mechanism presets in syllabus order."""
    return list(UNDERGRAD_PRESETS.values())


def get_preset(preset_id: str) -> MechanismSpec:
    """Lookup one curated mechanism preset by ID."""
    if preset_id not in UNDERGRAD_PRESETS:
        raise KeyError(
            f"Unknown preset {preset_id!r}. Available: {sorted(UNDERGRAD_PRESETS.keys())}"
        )
    return UNDERGRAD_PRESETS[preset_id]
