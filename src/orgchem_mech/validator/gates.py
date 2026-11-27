"""Sequential 6-gate deterministic validator for elementary organic steps."""

from __future__ import annotations

from collections import Counter
from rdkit import Chem

from ..chem.lewis_graph import LewisGraph, canonical_edge
from ..chem.synkit_adapter import is_singlet_sextet_diradical
from ..chem.rdkit_utils import (
    SmilesParseError,
    canonical_state_hash,
    extract_stereo_snapshot,
)
from ..chem.replay import replay_arrows
from ..errors import (
    ERR_AMBIGUOUS_BOND_ATTACK,
    ERR_ATOM_IDENTITY_CHANGED,
    ERR_BARE_ATOM_SOURCE,
    ERR_CHARGE_IMBALANCE,
    ERR_DUPLICATE_ARROW,
    ERR_EMPTY_ARROWS,
    ERR_ENDPOINT_NONLOCAL,
    ERR_HEAVY_ATOM_IMBALANCE,
    ERR_HYDROGEN_IMBALANCE,
    ERR_INITIAL_VALENCE_INVALID,
    ERR_INSUFFICIENT_BOND_ORDER,
    ERR_INVALID_PIVOT,
    ERR_INVALID_SMILES,
    ERR_MIXED_POLAR_RADICAL_CONFLICT,
    ERR_NONEXISTENT_SOURCE_BOND,
    ERR_NON_INTEGER_ELECTRONS,
    ERR_PRODUCT_MISMATCH,
    ERR_UNAVAILABLE_LP,
    ERR_UNAVAILABLE_RADICAL,
    ERR_UNKNOWN_ATOM_MAP,
)
from ..renderer.arrows import solve_panel_arrows_with_backtracking
from ..renderer.layout import build_panel_layouts
from ..schema import (
    ArrowSpec,
    BalanceMode,
    Diagnostic,
    LonePairDisplay,
    MechanismSpec,
    MechanismTrace,
    StepSpec,
    StepTrace,
)


def _disconnected_proton_maps(mol: Chem.Mol) -> set[int]:
    """Return atom-map numbers of standalone [H+] ions in ``mol``."""
    out: set[int] = set()
    for atom in mol.GetAtoms():
        if (
            atom.GetAtomicNum() == 1
            and atom.GetDegree() == 0
            and atom.GetFormalCharge() == 1
            and atom.GetNumRadicalElectrons() == 0
        ):
            amap = atom.GetAtomMapNum()
            if amap > 0:
                out.add(amap)
    return out


def _atom_records_by_map(
    mol: Chem.Mol,
    *,
    ignore_maps: set[int] | None = None,
) -> dict[int, tuple[int, int, int, int, int]]:
    """Return ``map_num -> (atomic_num, isotope, formal_charge, radical, total_hs)``."""
    ignore = ignore_maps or set()
    recs: dict[int, tuple[int, int, int, int, int]] = {}
    for atom in mol.GetAtoms():
        amap = int(atom.GetAtomMapNum())
        if amap <= 0 or amap in ignore:
            continue
        recs[amap] = (
            int(atom.GetAtomicNum()),
            int(atom.GetIsotope()),
            int(atom.GetFormalCharge()),
            0 if is_singlet_sextet_diradical(atom) else int(atom.GetNumRadicalElectrons()),
            int(atom.GetTotalNumHs(includeNeighbors=True)),
        )
    return recs


def _bond_signatures_by_map(
    mol: Chem.Mol,
    *,
    ignore_maps: set[int] | None = None,
) -> dict[tuple[int, int], str]:
    """Return canonical mapped edge -> normalized bond type (AROMATIC or SINGLE/DOUBLE/TRIPLE)."""
    ignore = ignore_maps or set()
    sigs: dict[tuple[int, int], str] = {}
    for bond in mol.GetBonds():
        u = int(bond.GetBeginAtom().GetAtomMapNum())
        v = int(bond.GetEndAtom().GetAtomMapNum())
        if u <= 0 or v <= 0 or u in ignore or v in ignore:
            continue
        edge = canonical_edge(u, v)
        if bond.GetIsAromatic():
            sigs[edge] = "AROMATIC"
        else:
            sigs[edge] = str(bond.GetBondType())
    return sigs


def _compare_replayed_to_expected(
    replayed_mol: Chem.Mol,
    expected_mol: Chem.Mol,
    replayed_graph: LewisGraph,
    expected_graph: LewisGraph,
    balance_mode: BalanceMode,
    step_index: int,
) -> tuple[bool, int, list[Diagnostic]]:
    """Verify exact structural, electronic, and H-count match between replay and product."""
    diags: list[Diagnostic] = []
    r_protons = _disconnected_proton_maps(replayed_mol)
    e_protons = _disconnected_proton_maps(expected_mol)

    dropped_protons = r_protons - e_protons
    added_protons = e_protons - r_protons
    proton_residual = 0

    if balance_mode == "proton_deferred":
        ignore_r = dropped_protons
        ignore_e = added_protons
        proton_residual = len(added_protons) - len(dropped_protons)
    else:
        ignore_r = set()
        ignore_e = set()

    # Reject unmapped atoms on product side
    unmapped_e = [
        a.GetIdx()
        for a in expected_mol.GetAtoms()
        if a.GetAtomMapNum() <= 0
    ]
    if unmapped_e:
        diags.append(
            Diagnostic(
                gate=4,
                severity="error",
                code=ERR_PRODUCT_MISMATCH,
                message="Product SMILES contains unmapped atom(s), preventing 1:1 transition verification.",
                step_index=step_index,
            )
        )
        return False, proton_residual, diags

    r_atoms = _atom_records_by_map(replayed_mol, ignore_maps=ignore_r)
    e_atoms = _atom_records_by_map(expected_mol, ignore_maps=ignore_e)

    if set(r_atoms.keys()) != set(e_atoms.keys()):
        missing_in_prod = sorted(set(r_atoms.keys()) - set(e_atoms.keys()))
        extra_in_prod = sorted(set(e_atoms.keys()) - set(r_atoms.keys()))
        diags.append(
            Diagnostic(
                gate=4,
                severity="error",
                code=ERR_PRODUCT_MISMATCH,
                message=(
                    f"Replayed product atom maps mismatch expected product: "
                    f"missing={missing_in_prod}, extra={extra_in_prod}."
                ),
                step_index=step_index,
                atom_maps=missing_in_prod + extra_in_prod,
            )
        )
        return False, proton_residual, diags

    for amap in sorted(r_atoms.keys()):
        if r_atoms[amap] != e_atoms[amap]:
            r_z, r_iso, r_q, r_rad, r_h = r_atoms[amap]
            e_z, e_iso, e_q, e_rad, e_h = e_atoms[amap]
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_PRODUCT_MISMATCH,
                    message=(
                        f"Atom :{amap} mismatch after arrow replay: "
                        f"replayed(Z={r_z},iso={r_iso},q={r_q},rad={r_rad},H={r_h}) vs "
                        f"expected(Z={e_z},iso={e_iso},q={e_q},rad={e_rad},H={e_h})."
                    ),
                    step_index=step_index,
                    atom_maps=[amap],
                )
            )
            return False, proton_residual, diags

    if replayed_graph.kekulize_skipped or expected_graph.kekulize_skipped:
        # Compare explicit Kekule integer bonds when aromatic sanitization fell back
        r_bonds_int = {
            e: bo
            for e, bo in replayed_graph.bonds.items()
            if e[0] not in ignore_r and e[1] not in ignore_r
        }
        e_bonds_int = {
            e: bo
            for e, bo in expected_graph.bonds.items()
            if e[0] not in ignore_e and e[1] not in ignore_e
        }
        if r_bonds_int != e_bonds_int:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_PRODUCT_MISMATCH,
                    message="Replayed bond connectivity differs from expected product.",
                    step_index=step_index,
                )
            )
            return False, proton_residual, diags
    else:
        r_bonds = _bond_signatures_by_map(replayed_mol, ignore_maps=ignore_r)
        e_bonds = _bond_signatures_by_map(expected_mol, ignore_maps=ignore_e)
        if r_bonds != e_bonds:
            diff_edges = sorted(
                e
                for e in (set(r_bonds.keys()) | set(e_bonds.keys()))
                if r_bonds.get(e) != e_bonds.get(e)
            )
            flat_maps = sorted({m for edge in diff_edges for m in edge})
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_PRODUCT_MISMATCH,
                    message=(
                        f"Replayed connectivity/bond orders differ from expected product on edges {diff_edges}: "
                        f"replayed={{e: r_bonds.get(e) for e in diff_edges}}, "
                        f"expected={{e: e_bonds.get(e) for e in diff_edges}}."
                    ),
                    step_index=step_index,
                    atom_maps=flat_maps,
                )
            )
            return False, proton_residual, diags

    return True, proton_residual, diags


def _gate1_resources(
    step: StepSpec,
    r_graph: LewisGraph,
    p_graph: LewisGraph,
) -> list[Diagnostic]:
    """Gate 1: electron-count integrality, initial valence, and source resource checks."""
    diags: list[Diagnostic] = []
    idx = step.step_index

    for label, g in (("reactants", r_graph), ("products", p_graph)):
        if g.non_integer_bond_edges:
            diags.append(
                Diagnostic(
                    gate=1,
                    severity="error",
                    code=ERR_NON_INTEGER_ELECTRONS,
                    message=f"{label} contain non-integer bond orders on {g.non_integer_bond_edges}.",
                    step_index=idx,
                )
            )
        if g.non_integer_electron_atoms:
            diags.append(
                Diagnostic(
                    gate=1,
                    severity="error",
                    code=ERR_NON_INTEGER_ELECTRONS,
                    message=f"{label} contain non-integer valence electron parity on atoms {g.non_integer_electron_atoms}.",
                    step_index=idx,
                    atom_maps=[m for m in g.non_integer_electron_atoms if m > 0],
                )
            )
        if g.invalid_initial_valence_atoms:
            diags.append(
                Diagnostic(
                    gate=1,
                    severity="error",
                    code=ERR_INITIAL_VALENCE_INVALID,
                    message=f"{label} contain invalid/hypervalent initial atom valences on {g.invalid_initial_valence_atoms}.",
                    step_index=idx,
                    atom_maps=[m for m in g.invalid_initial_valence_atoms if m > 0],
                )
            )

    # Resource checks on arrows whose source atoms exist in r_graph
    lp_used: Counter[int] = Counter()
    rad_used: Counter[int] = Counter()
    bond_pairs_used: Counter[tuple[int, int]] = Counter()
    bond_1e_used: Counter[tuple[int, int]] = Counter()

    for arrow in step.arrows:
        src = arrow.source
        if src.kind == "lone_pair" and src.atom in r_graph.atoms:
            atom = r_graph.atoms[src.atom]
            lp_used[src.atom] += 1
            if atom.available_lp < lp_used[src.atom]:
                hint = (
                    "Pyrrolic/aromatic sextet lone pairs are unavailable (available_lp=0); use a ring pi-bond."
                    if atom.is_aromatic and atom.total_lp > atom.available_lp
                    else "Select an atom with an available lone pair."
                )
                diags.append(
                    Diagnostic(
                        gate=1,
                        severity="error",
                        code=ERR_UNAVAILABLE_LP,
                        message=(
                            f"Atom [{atom.symbol}:{src.atom}] has available_lp={atom.available_lp}, "
                            f"cannot supply lone pair #{lp_used[src.atom]} for arrow {arrow.id!r}."
                        ),
                        step_index=idx,
                        arrow_id=arrow.id,
                        atom_maps=[src.atom],
                        hint=hint,
                    )
                )
        elif src.kind == "radical" and src.atom in r_graph.atoms:
            atom = r_graph.atoms[src.atom]
            rad_used[src.atom] += 1
            if atom.radical_electrons < rad_used[src.atom]:
                diags.append(
                    Diagnostic(
                        gate=1,
                        severity="error",
                        code=ERR_UNAVAILABLE_RADICAL,
                        message=(
                            f"Atom [{atom.symbol}:{src.atom}] has {atom.radical_electrons} "
                            f"radical electron(s), cannot emit arrow {arrow.id!r}."
                        ),
                        step_index=idx,
                        arrow_id=arrow.id,
                        atom_maps=[src.atom],
                    )
                )
        elif src.kind == "bond" and src.bond is not None:
            u, v = src.bond
            if u in r_graph.atoms and v in r_graph.atoms:
                edge = canonical_edge(u, v)
                bo = r_graph.bond_order(u, v)
                if bo > 0:
                    if arrow.kind == "curved_2e":
                        bond_pairs_used[edge] += 1
                    else:
                        bond_1e_used[edge] += 1
                    total_pairs_needed = bond_pairs_used[edge] + (bond_1e_used[edge] + 1) // 2
                    if total_pairs_needed > bo:
                        diags.append(
                            Diagnostic(
                                gate=1,
                                severity="error",
                                code=ERR_INSUFFICIENT_BOND_ORDER,
                                message=(
                                    f"Bond {edge} has order {bo}, insufficient for requested "
                                    f"electron withdrawals ({total_pairs_needed})."
                                ),
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[u, v],
                            )
                        )
    return diags


def _gate2_endpoints(step: StepSpec, r_graph: LewisGraph) -> list[Diagnostic]:
    """Gate 2: endpoint existence, non-bare sources, and local topology validity."""
    diags: list[Diagnostic] = []
    idx = step.step_index

    for arrow in step.arrows:
        missing = [m for m in arrow.referenced_maps() if m not in r_graph.atoms]
        if missing:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_UNKNOWN_ATOM_MAP,
                    message=f"Arrow {arrow.id!r} references atom map(s) absent from reactants: {missing}.",
                    step_index=idx,
                    arrow_id=arrow.id,
                    atom_maps=missing,
                )
            )
            continue

        src, tgt = arrow.source, arrow.target
        if src.kind == "atom":
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_BARE_ATOM_SOURCE,
                    message=f"Arrow {arrow.id!r} originates from a bare atom ({src.atom}); specify lone_pair, radical, or bond.",
                    step_index=idx,
                    arrow_id=arrow.id,
                    atom_maps=[src.atom] if src.atom else [],
                )
            )
            continue

        if src.kind == "bond" and src.bond is not None:
            su, sv = src.bond
            if r_graph.bond_order(su, sv) <= 0:
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_NONEXISTENT_SOURCE_BOND,
                        message=f"Arrow {arrow.id!r} source bond ({su}, {sv}) does not exist in reactants.",
                        step_index=idx,
                        arrow_id=arrow.id,
                        atom_maps=[su, sv],
                    )
                )
                continue

        if arrow.kind == "curved_2e":
            if src.kind == "radical":
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_ENDPOINT_NONLOCAL,
                        message=f"2e arrow {arrow.id!r} cannot use radical source.",
                        step_index=idx,
                        arrow_id=arrow.id,
                        atom_maps=src.referenced_maps(),
                    )
                )
            elif src.kind == "lone_pair":
                assert src.atom is not None
                if tgt.kind == "atom" and tgt.atom == src.atom:
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_ENDPOINT_NONLOCAL,
                            message=f"Arrow {arrow.id!r} lone pair on atom {src.atom} targets itself.",
                            step_index=idx,
                            arrow_id=arrow.id,
                            atom_maps=[src.atom],
                        )
                    )
                elif tgt.kind == "bond" and tgt.bond is not None and src.atom not in tgt.bond:
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_ENDPOINT_NONLOCAL,
                            message=f"Arrow {arrow.id!r} lone pair on {src.atom} targets non-incident bond {tgt.bond}.",
                            step_index=idx,
                            arrow_id=arrow.id,
                            atom_maps=[src.atom, *tgt.bond],
                        )
                    )
                elif tgt.kind not in ("atom", "bond"):
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_ENDPOINT_NONLOCAL,
                            message=f"Arrow {arrow.id!r} cannot target endpoint kind {tgt.kind!r}.",
                            step_index=idx,
                            arrow_id=arrow.id,
                            atom_maps=tgt.referenced_maps(),
                        )
                    )
            elif src.kind == "bond" and src.bond is not None:
                su, sv = src.bond
                if tgt.kind == "atom" and tgt.atom not in (su, sv):
                    if arrow.forming_bond_pivot is None:
                        diags.append(
                            Diagnostic(
                                gate=2,
                                severity="error",
                                code=ERR_AMBIGUOUS_BOND_ATTACK,
                                message=f"Arrow {arrow.id!r} bond ({su},{sv}) attacking external atom {tgt.atom} requires forming_bond_pivot.",
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[su, sv, tgt.atom] if tgt.atom else [su, sv],
                            )
                        )
                    elif arrow.forming_bond_pivot not in (su, sv):
                        diags.append(
                            Diagnostic(
                                gate=2,
                                severity="error",
                                code=ERR_INVALID_PIVOT,
                                message=f"Arrow {arrow.id!r} forming_bond_pivot={arrow.forming_bond_pivot} not in ({su},{sv}).",
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[su, sv, arrow.forming_bond_pivot],
                            )
                        )
                elif tgt.kind == "bond" and tgt.bond is not None:
                    tu, tv = tgt.bond
                    if canonical_edge(su, sv) == canonical_edge(tu, tv):
                        diags.append(
                            Diagnostic(
                                gate=2,
                                severity="error",
                                code=ERR_ENDPOINT_NONLOCAL,
                                message=f"Arrow {arrow.id!r} source and target bonds are identical.",
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[su, sv],
                            )
                        )
                    else:
                        shared = {su, sv} & {tu, tv}
                        if len(shared) != 1:
                            diags.append(
                                Diagnostic(
                                    gate=2,
                                    severity="error",
                                    code=ERR_ENDPOINT_NONLOCAL,
                                    message=f"Arrow {arrow.id!r} bond-to-bond move must share 1 pivot atom.",
                                    step_index=idx,
                                    arrow_id=arrow.id,
                                    atom_maps=[su, sv, tu, tv],
                                )
                            )
                        elif arrow.forming_bond_pivot is not None and arrow.forming_bond_pivot not in shared:
                            diags.append(
                                Diagnostic(
                                    gate=2,
                                    severity="error",
                                    code=ERR_INVALID_PIVOT,
                                    message=f"Arrow {arrow.id!r} forming_bond_pivot disagrees with shared pivot.",
                                    step_index=idx,
                                    arrow_id=arrow.id,
                                    atom_maps=[su, sv, tu, tv],
                                )
                            )
                elif tgt.kind not in ("atom", "bond"):
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_ENDPOINT_NONLOCAL,
                            message=f"Arrow {arrow.id!r} cannot target endpoint kind {tgt.kind!r}.",
                            step_index=idx,
                            arrow_id=arrow.id,
                            atom_maps=tgt.referenced_maps(),
                        )
                    )
        else:  # fishhook_1e
            if src.kind == "radical":
                assert src.atom is not None
                if tgt.kind != "bond" or tgt.bond is None or src.atom not in tgt.bond:
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_ENDPOINT_NONLOCAL,
                            message=f"Radical fishhook {arrow.id!r} from {src.atom} must target an incident bond.",
                            step_index=idx,
                            arrow_id=arrow.id,
                            atom_maps=[src.atom, *tgt.referenced_maps()],
                        )
                    )
            elif src.kind == "bond" and src.bond is not None:
                su, sv = src.bond
                if tgt.kind == "atom":
                    if tgt.atom not in (su, sv):
                        diags.append(
                            Diagnostic(
                                gate=2,
                                severity="error",
                                code=ERR_ENDPOINT_NONLOCAL,
                                message=f"Bond homolysis fishhook {arrow.id!r} must terminate on {su} or {sv}.",
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[su, sv, *( [tgt.atom] if tgt.atom else [] )],
                            )
                        )
                elif tgt.kind == "bond" and tgt.bond is not None:
                    shared = {su, sv} & set(tgt.bond)
                    if not shared or (arrow.forming_bond_pivot is None and len(shared) != 1):
                        diags.append(
                            Diagnostic(
                                gate=2,
                                severity="error",
                                code=ERR_ENDPOINT_NONLOCAL,
                                message=f"Fishhook {arrow.id!r} from {src.bond} to {tgt.bond} lacks unique pivot.",
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[su, sv, *tgt.bond],
                            )
                        )
                    elif arrow.forming_bond_pivot is not None and arrow.forming_bond_pivot not in shared:
                        diags.append(
                            Diagnostic(
                                gate=2,
                                severity="error",
                                code=ERR_INVALID_PIVOT,
                                message=f"Fishhook {arrow.id!r} invalid forming_bond_pivot={arrow.forming_bond_pivot}.",
                                step_index=idx,
                                arrow_id=arrow.id,
                                atom_maps=[su, sv, *tgt.bond, arrow.forming_bond_pivot],
                            )
                        )
                else:
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_ENDPOINT_NONLOCAL,
                            message=f"Unsupported fishhook target kind {tgt.kind!r}.",
                            step_index=idx,
                            arrow_id=arrow.id,
                            atom_maps=tgt.referenced_maps(),
                        )
                    )
            else:
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_ENDPOINT_NONLOCAL,
                        message=f"1e fishhook {arrow.id!r} cannot originate from {src.kind!r}.",
                        step_index=idx,
                        arrow_id=arrow.id,
                        atom_maps=src.referenced_maps(),
                    )
                )
    return diags


def _arrow_signature(arrow: ArrowSpec) -> tuple:
    s_key = (
        arrow.source.kind,
        arrow.source.atom
        if arrow.source.kind != "bond"
        else canonical_edge(*arrow.source.bond),  # type: ignore[arg-type]
    )
    t_key = (
        arrow.target.kind,
        arrow.target.atom
        if arrow.target.kind != "bond"
        else canonical_edge(*arrow.target.bond),  # type: ignore[arg-type]
    )
    return (arrow.kind, s_key, t_key, arrow.forming_bond_pivot)


def _gate3_ordering_and_grouping(step: StepSpec) -> list[Diagnostic]:
    """Gate 3: non-empty arrows, duplicate detection, polar/radical separation."""
    diags: list[Diagnostic] = []
    idx = step.step_index

    if not step.arrows:
        diags.append(
            Diagnostic(
                gate=3,
                severity="error",
                code=ERR_EMPTY_ARROWS,
                message="Elementary step must declare at least one electron-pushing arrow.",
                step_index=idx,
            )
        )
        return diags

    seen_sigs: set[tuple] = set()
    kinds: set[str] = set()
    for arrow in step.arrows:
        kinds.add(arrow.kind)
        sig = _arrow_signature(arrow)
        if sig in seen_sigs:
            diags.append(
                Diagnostic(
                    gate=3,
                    severity="error",
                    code=ERR_DUPLICATE_ARROW,
                    message=f"Duplicate arrow specification detected on arrow {arrow.id!r}.",
                    step_index=idx,
                    arrow_id=arrow.id,
                    atom_maps=list(arrow.referenced_maps()),
                )
            )
        seen_sigs.add(sig)

    if len(kinds) > 1:
        diags.append(
            Diagnostic(
                gate=3,
                severity="error",
                code=ERR_MIXED_POLAR_RADICAL_CONFLICT,
                message="Cannot mix curved_2e and fishhook_1e arrows in the same elementary step.",
                step_index=idx,
            )
        )
    elif step.reaction_class in ("polar", "pericyclic") and "fishhook_1e" in kinds:
        diags.append(
            Diagnostic(
                gate=3,
                severity="error",
                code=ERR_MIXED_POLAR_RADICAL_CONFLICT,
                message=f"Reaction class {step.reaction_class!r} cannot use fishhook_1e arrows.",
                step_index=idx,
            )
        )
    elif step.reaction_class == "radical" and "curved_2e" in kinds:
        diags.append(
            Diagnostic(
                gate=3,
                severity="error",
                code=ERR_MIXED_POLAR_RADICAL_CONFLICT,
                message="Reaction class 'radical' cannot use curved_2e arrows.",
                step_index=idx,
            )
        )

    return diags


def _gate5_mass_and_charge_balance(
    r_graph: LewisGraph,
    p_graph: LewisGraph,
    balance_mode: BalanceMode,
    step_index: int,
) -> tuple[list[Diagnostic], int]:
    """Gate 5: heavy-atom, isotope, hydrogen, and charge balance (or proton_deferred)."""
    diags: list[Diagnostic] = []

    if r_graph.heavy_atom_counts() != p_graph.heavy_atom_counts():
        diags.append(
            Diagnostic(
                gate=5,
                severity="error",
                code=ERR_HEAVY_ATOM_IMBALANCE,
                message=(
                    f"Heavy atom count mismatch: reactants={r_graph.heavy_atom_counts()} "
                    f"vs products={p_graph.heavy_atom_counts()}."
                ),
                step_index=step_index,
            )
        )

    for m in sorted(set(r_graph.atoms.keys()) & set(p_graph.atoms.keys())):
        if m <= 0:
            continue
        ra = r_graph.atoms[m]
        pa = p_graph.atoms[m]
        if ra.atomic_num != pa.atomic_num or ra.isotope != pa.isotope:
            diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_ATOM_IDENTITY_CHANGED,
                    message=(
                        f"Mapped atom :{m} changed element or isotope from "
                        f"({ra.symbol}, iso={ra.isotope}) to ({pa.symbol}, iso={pa.isotope})."
                    ),
                    step_index=step_index,
                    atom_maps=[m],
                )
            )

    delta_h = p_graph.total_hydrogen_count() - r_graph.total_hydrogen_count()
    delta_q = p_graph.total_charge() - r_graph.total_charge()

    if balance_mode == "strict":
        if delta_h != 0:
            diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_HYDROGEN_IMBALANCE,
                    message=f"Hydrogen balance violated in strict mode (delta_H={delta_h:+d}).",
                    step_index=step_index,
                )
            )
        if delta_q != 0:
            diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_CHARGE_IMBALANCE,
                    message=f"Total charge balance violated in strict mode (delta_Q={delta_q:+d}).",
                    step_index=step_index,
                )
            )
        return diags, 0

    # proton_deferred: allow integer proton residuals (delta_H == delta_Q)
    if delta_h != delta_q:
        if delta_h != 0:
            diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_HYDROGEN_IMBALANCE,
                    message=(
                        f"proton_deferred requires delta_H == delta_Q; got "
                        f"delta_H={delta_h:+d}, delta_Q={delta_q:+d}."
                    ),
                    step_index=step_index,
                )
            )
        if delta_q != 0:
            diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_CHARGE_IMBALANCE,
                    message=(
                        f"proton_deferred requires delta_H == delta_Q; got "
                        f"delta_H={delta_h:+d}, delta_Q={delta_q:+d}."
                    ),
                    step_index=step_index,
                )
            )
    return diags, delta_h if delta_h == delta_q else 0


def validate_step(
    step: StepSpec,
    *,
    balance_mode: BalanceMode = "strict",
    lone_pair_display: LonePairDisplay = "active_sources_only",
    run_visual_gate: bool = True,
) -> StepTrace:
    """Validate one elementary step sequentially through Gates 1 -> 6."""
    all_diags: list[Diagnostic] = []

    # Parse reactants and products
    try:
        r_graph, r_mol, _ = LewisGraph.from_smiles(step.reactants_smiles)
    except SmilesParseError as exc:
        all_diags.append(
            Diagnostic(
                gate=1,
                severity="error",
                code=ERR_INVALID_SMILES,
                message=f"Invalid reactants SMILES: {exc}",
                step_index=step.step_index,
            )
        )
        return StepTrace(
            step_index=step.step_index,
            title=step.title,
            valid=False,
            diagnostics=all_diags,
        )

    try:
        p_graph, p_mol, _ = LewisGraph.from_smiles(step.products_smiles)
    except SmilesParseError as exc:
        all_diags.append(
            Diagnostic(
                gate=1,
                severity="error",
                code=ERR_INVALID_SMILES,
                message=f"Invalid products SMILES: {exc}",
                step_index=step.step_index,
            )
        )
        return StepTrace(
            step_index=step.step_index,
            title=step.title,
            valid=False,
            diagnostics=all_diags,
        )

    r_hash = canonical_state_hash(step.reactants_smiles)
    p_hash = canonical_state_hash(step.products_smiles)
    stereo_snap = {
        "reactants": extract_stereo_snapshot(r_mol),
        "products": extract_stereo_snapshot(p_mol),
    }

    # Gate 1 + Gate 2 + Gate 3
    g1 = _gate1_resources(step, r_graph, p_graph)
    g2 = _gate2_endpoints(step, r_graph)
    g3 = _gate3_ordering_and_grouping(step)
    all_diags.extend(g1)
    all_diags.extend(g2)
    all_diags.extend(g3)

    # Run Gate 5 static balance independently too so structural imbalance is reported clearly
    g5, proton_residual_bal = _gate5_mass_and_charge_balance(
        r_graph, p_graph, balance_mode, step.step_index
    )

    replayed_smiles = ""
    delta_be_sum: int | None = None
    proton_residual = proton_residual_bal

    if not g1 and not g2 and not g3:
        replay_res = replay_arrows(r_graph, step.arrows, step.step_index)
        delta_be_sum = replay_res.delta_be_sum
        replayed_smiles = replay_res.replayed_smiles
        all_diags.extend(replay_res.diagnostics)

        if (
            replay_res.success
            and replay_res.replayed_mol is not None
            and replay_res.replayed_graph is not None
        ):
            _, replay_proton_res, g4_cmp = _compare_replayed_to_expected(
                replay_res.replayed_mol,
                p_mol,
                replay_res.replayed_graph,
                p_graph,
                balance_mode,
                step.step_index,
            )
            all_diags.extend(g4_cmp)
            if balance_mode == "proton_deferred" and g5 == []:
                proton_residual = replay_proton_res

    all_diags.extend(g5)

    # Gate 6: Publication visual check (run whenever arrow endpoints map to reactants)
    spans: dict[str, float] = {}
    collision_free = True
    blocked = False
    unknown_map_errs = [d for d in g2 if d.code == ERR_UNKNOWN_ATOM_MAP]
    if run_visual_gate and step.arrows and not unknown_map_errs:
        try:
            cand_layouts, _ = build_panel_layouts(
                step.reactants_smiles,
                step.arrows,
                show_atom_maps=False,
                dock_reagents=True,
            )
            solved = solve_panel_arrows_with_backtracking(
                cand_layouts,
                step.arrows,
                step.step_index,
                lone_pair_display,
            )
            spans = solved.arrow_spans_in_bond_lengths
            collision_free = solved.collision_free
            blocked = solved.blocked_for_publication
            all_diags.extend(solved.diagnostics)
        except Exception as exc:
            blocked = True
            collision_free = False
            all_diags.append(
                Diagnostic(
                    gate=6,
                    severity="error",
                    code="ERR_ARROW_COLLISION_BLOCKED",
                    message=f"Layout/SVG visual gate failed: {exc}",
                    step_index=step.step_index,
                )
            )

    has_error = any(d.severity == "error" for d in all_diags)
    return StepTrace(
        step_index=step.step_index,
        title=step.title,
        valid=not has_error,
        replayed_smiles=replayed_smiles,
        delta_be_sum=delta_be_sum,
        proton_residual=proton_residual,
        reactant_state_hash=r_hash,
        product_state_hash=p_hash,
        arrow_spans_in_bond_lengths=spans,
        collision_free=collision_free,
        blocked_for_publication=blocked,
        stereo_snapshot=stereo_snap,
        diagnostics=all_diags,
    )


def validate_mechanism(
    spec: MechanismSpec,
    *,
    run_visual_gate: bool = True,
) -> MechanismTrace:
    """Validate every step sequentially through Gates 1-6, then run Post-loop audit."""
    from .audit import audit_mechanism

    ordered_steps = sorted(spec.steps, key=lambda s: s.step_index)
    step_traces = [
        validate_step(
            step,
            balance_mode=spec.balance_mode,
            lone_pair_display=spec.lone_pair_display,
            run_visual_gate=run_visual_gate,
        )
        for step in ordered_steps
    ]
    return audit_mechanism(spec, step_traces)
