"""Executable 2e curved-arrow and 1e fishhook electron-pushing replay engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import numpy as np
from rdkit import Chem

from ..errors import (
    ERR_AMBIGUOUS_BOND_ATTACK,
    ERR_BARE_ATOM_SOURCE,
    ERR_BE_CONSERVATION_FAILED,
    ERR_BOND_ORDER_OVERFLOW,
    ERR_DUET_VIOLATION,
    ERR_ENDPOINT_NONLOCAL,
    ERR_INCOMPLETE_FISHHOOK_GROUP,
    ERR_INSUFFICIENT_BOND_ORDER,
    ERR_INVALID_PIVOT,
    ERR_NEGATIVE_BOND_ORDER,
    ERR_NONEXISTENT_SOURCE_BOND,
    ERR_OCTET_VIOLATION,
    ERR_UNAVAILABLE_LP,
    ERR_UNAVAILABLE_RADICAL,
    ERR_UNKNOWN_ATOM_MAP,
    ERR_VALENCE_VIOLATION,
)
from ..schema import ArrowSpec, Diagnostic
from .lewis_graph import LewisGraph, canonical_edge
from .synkit_adapter import estimate_available_lone_pairs

FIRST_ROW_OCTET = frozenset({5, 6, 7, 8, 9})
EXPANDED_OCTET_12E = frozenset({14, 15, 16, 17, 35, 53})


@dataclass
class ReplayOutcome:
    """Result of executing a step's electron-pushing arrows on a LewisGraph."""

    success: bool
    replayed_graph: LewisGraph | None = None
    replayed_mol: Chem.Mol | None = None
    replayed_smiles: str = ""
    delta_be_sum: int | None = None
    diagnostics: list[Diagnostic] = field(default_factory=list)


def _bond_involves_target(edge: tuple[int, int], target_maps: set[int]) -> bool:
    return edge[0] in target_maps or edge[1] in target_maps


def _resolve_2e_arrow(
    graph: LewisGraph,
    arrow: ArrowSpec,
    step_index: int,
    delta_bonds: dict[tuple[int, int], int],
    delta_lp: dict[int, int],
    delta_charge: dict[int, int],
    bond_out_2e: dict[tuple[int, int], int],
    lp_out: dict[int, int],
) -> list[Diagnostic]:
    """Validate local topology of a 2e curved arrow and accumulate state edits."""
    diags: list[Diagnostic] = []
    src = arrow.source
    tgt = arrow.target

    if src.kind == "atom":
        diags.append(
            Diagnostic(
                gate=2,
                severity="error",
                code=ERR_BARE_ATOM_SOURCE,
                message=(
                    f"Arrow {arrow.id!r} starts from bare atom {src.atom}; "
                    "2e arrows must originate from a lone_pair or bond."
                ),
                step_index=step_index,
                arrow_id=arrow.id,
                atom_maps=[src.atom] if src.atom else [],
                hint="Use source.kind='lone_pair' or source.kind='bond'.",
            )
        )
        return diags

    if src.kind == "radical":
        diags.append(
            Diagnostic(
                gate=2,
                severity="error",
                code=ERR_ENDPOINT_NONLOCAL,
                message=f"2e arrow {arrow.id!r} cannot originate from a single-electron radical.",
                step_index=step_index,
                arrow_id=arrow.id,
                atom_maps=[src.atom] if src.atom else [],
                hint="Use kind='fishhook_1e' for radical transfers.",
            )
        )
        return diags

    if src.kind == "lone_pair":
        u = src.atom
        assert u is not None
        atom_u = graph.atoms[u]
        if atom_u.available_lp - lp_out[u] <= 0:
            code = ERR_UNAVAILABLE_LP
            msg = (
                f"Atom [{atom_u.symbol}:{u}] has no available lone pair "
                f"(total_lp={atom_u.total_lp}, available_lp={atom_u.available_lp})."
            )
            hint = (
                "Aromatic pi-sextet lone pairs (e.g. pyrrole N) are unavailable; use a ring pi-bond instead."
                if atom_u.is_aromatic and atom_u.total_lp > atom_u.available_lp
                else "Choose an atom with an available lone pair or a bonding pi/sigma electron pair."
            )
            diags.append(
                Diagnostic(
                    gate=1,
                    severity="error",
                    code=code,
                    message=msg,
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[u],
                    hint=hint,
                )
            )
            return diags

        if tgt.kind == "atom":
            w = tgt.atom
            assert w is not None
            if w == u:
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_ENDPOINT_NONLOCAL,
                        message=f"Lone pair on atom {u} cannot attack itself.",
                        step_index=step_index,
                        arrow_id=arrow.id,
                        atom_maps=[u],
                    )
                )
                return diags
            lp_out[u] += 1
            delta_lp[u] -= 1
            delta_bonds[canonical_edge(u, w)] += 1
            delta_charge[u] += 1
            delta_charge[w] -= 1
            return diags

        if tgt.kind == "bond":
            assert tgt.bond is not None
            a, b = tgt.bond
            if u not in (a, b):
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_ENDPOINT_NONLOCAL,
                        message=(
                            f"Lone pair on atom {u} targets bond ({a}, {b}) which does not contain {u}."
                        ),
                        step_index=step_index,
                        arrow_id=arrow.id,
                        atom_maps=[u, a, b],
                        hint="Target the electrophilic atom directly, or target an adjacent bond containing the donor atom.",
                    )
                )
                return diags
            v = b if a == u else a
            lp_out[u] += 1
            delta_lp[u] -= 1
            delta_bonds[canonical_edge(u, v)] += 1
            delta_charge[u] += 1
            delta_charge[v] -= 1
            return diags

        diags.append(
            Diagnostic(
                gate=2,
                severity="error",
                code=ERR_ENDPOINT_NONLOCAL,
                message=f"Unsupported target kind {tgt.kind!r} for 2e arrow.",
                step_index=step_index,
                arrow_id=arrow.id,
                atom_maps=tgt.referenced_maps(),
            )
        )
        return diags

    # src.kind == "bond"
    assert src.bond is not None
    su, sv = src.bond
    s_edge = canonical_edge(su, sv)
    avail_bo = graph.bond_order(su, sv) - bond_out_2e[s_edge]
    if graph.bond_order(su, sv) <= 0:
        diags.append(
            Diagnostic(
                gate=2,
                severity="error",
                code=ERR_NONEXISTENT_SOURCE_BOND,
                message=f"Source bond ({su}, {sv}) does not exist in reactants.",
                step_index=step_index,
                arrow_id=arrow.id,
                atom_maps=[su, sv],
            )
        )
        return diags
    if avail_bo <= 0:
        diags.append(
            Diagnostic(
                gate=1,
                severity="error",
                code=ERR_INSUFFICIENT_BOND_ORDER,
                message=f"Source bond ({su}, {sv}) has insufficient remaining bond order.",
                step_index=step_index,
                arrow_id=arrow.id,
                atom_maps=[su, sv],
            )
        )
        return diags

    if tgt.kind == "atom":
        w = tgt.atom
        assert w is not None
        if w in (su, sv):
            other = sv if w == su else su
            bond_out_2e[s_edge] += 1
            delta_bonds[s_edge] -= 1
            delta_lp[w] += 1
            delta_charge[other] += 1
            delta_charge[w] -= 1
            return diags

        # Bond-to-external-atom nucleophilic attack requires unambiguous pivot
        pivot = arrow.forming_bond_pivot
        if pivot is None:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_AMBIGUOUS_BOND_ATTACK,
                    message=(
                        f"Bond ({su}, {sv}) attacking external atom {w} requires "
                        "forming_bond_pivot to specify which end bonds to target."
                    ),
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[su, sv, w],
                    hint=f"Set forming_bond_pivot={su} or {sv}.",
                )
            )
            return diags
        if pivot not in (su, sv):
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_INVALID_PIVOT,
                    message=f"forming_bond_pivot={pivot} is not an endpoint of source bond ({su}, {sv}).",
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[su, sv, pivot],
                )
            )
            return diags

        other = sv if pivot == su else su
        bond_out_2e[s_edge] += 1
        delta_bonds[s_edge] -= 1
        delta_bonds[canonical_edge(pivot, w)] += 1
        delta_charge[other] += 1
        delta_charge[w] -= 1
        return diags

    if tgt.kind == "bond":
        assert tgt.bond is not None
        tu, tv = tgt.bond
        t_edge = canonical_edge(tu, tv)
        if s_edge == t_edge:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_ENDPOINT_NONLOCAL,
                    message=f"Bond ({su}, {sv}) cannot push electrons onto itself.",
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[su, sv],
                )
            )
            return diags
        shared = {su, sv} & {tu, tv}
        if len(shared) != 1:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_ENDPOINT_NONLOCAL,
                    message=(
                        f"Bond-to-bond arrow from ({su}, {sv}) to ({tu}, {tv}) must share "
                        "exactly one pivot atom."
                    ),
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[su, sv, tu, tv],
                )
            )
            return diags
        pivot = next(iter(shared))
        if arrow.forming_bond_pivot is not None and arrow.forming_bond_pivot != pivot:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_INVALID_PIVOT,
                    message=(
                        f"forming_bond_pivot={arrow.forming_bond_pivot} disagrees with "
                        f"shared atom {pivot}."
                    ),
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[su, sv, tu, tv, arrow.forming_bond_pivot],
                )
            )
            return diags
        s_other = sv if pivot == su else su
        t_other = tv if pivot == tu else tu
        bond_out_2e[s_edge] += 1
        delta_bonds[s_edge] -= 1
        delta_bonds[t_edge] += 1
        delta_charge[s_other] += 1
        delta_charge[t_other] -= 1
        return diags

    diags.append(
        Diagnostic(
            gate=2,
            severity="error",
            code=ERR_ENDPOINT_NONLOCAL,
            message=f"Unsupported target kind {tgt.kind!r} for 2e bond arrow.",
            step_index=step_index,
            arrow_id=arrow.id,
            atom_maps=tgt.referenced_maps(),
        )
    )
    return diags


def _resolve_1e_arrow(
    graph: LewisGraph,
    arrow: ArrowSpec,
    step_index: int,
    delta_rad: dict[int, int],
    rad_out: dict[int, int],
    bond_1e_out: dict[tuple[int, int], int],
    bond_1e_in: dict[tuple[int, int], list[int]],
) -> list[Diagnostic]:
    """Validate local topology of a 1e fishhook arrow and queue half-bond edits."""
    diags: list[Diagnostic] = []
    src = arrow.source
    tgt = arrow.target

    if src.kind == "atom":
        diags.append(
            Diagnostic(
                gate=2,
                severity="error",
                code=ERR_BARE_ATOM_SOURCE,
                message=f"Fishhook arrow {arrow.id!r} cannot originate from bare atom {src.atom}.",
                step_index=step_index,
                arrow_id=arrow.id,
                atom_maps=[src.atom] if src.atom else [],
                hint="Use source.kind='radical' or source.kind='bond'.",
            )
        )
        return diags

    if src.kind == "radical":
        u = src.atom
        assert u is not None
        atom_u = graph.atoms[u]
        if atom_u.radical_electrons - rad_out[u] <= 0:
            diags.append(
                Diagnostic(
                    gate=1,
                    severity="error",
                    code=ERR_UNAVAILABLE_RADICAL,
                    message=f"Atom [{atom_u.symbol}:{u}] has no available unpaired radical electron.",
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[u],
                )
            )
            return diags
        if tgt.kind != "bond" or tgt.bond is None or u not in tgt.bond:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_ENDPOINT_NONLOCAL,
                    message=(
                        f"Radical fishhook from atom {u} must target a bond containing {u}."
                    ),
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[u, *tgt.referenced_maps()],
                )
            )
            return diags
        t_edge = canonical_edge(*tgt.bond)
        rad_out[u] += 1
        delta_rad[u] -= 1
        bond_1e_in[t_edge].append(u)
        return diags

    if src.kind == "bond":
        assert src.bond is not None
        su, sv = src.bond
        s_edge = canonical_edge(su, sv)
        if graph.bond_order(su, sv) <= 0:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_NONEXISTENT_SOURCE_BOND,
                    message=f"Source bond ({su}, {sv}) does not exist in reactants.",
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=[su, sv],
                )
            )
            return diags

        if tgt.kind == "atom":
            w = tgt.atom
            assert w is not None
            if w not in (su, sv):
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_ENDPOINT_NONLOCAL,
                        message=(
                            f"Homolytic bond cleavage fishhook from ({su}, {sv}) "
                            f"must land on {su} or {sv}, got {w}."
                        ),
                        step_index=step_index,
                        arrow_id=arrow.id,
                        atom_maps=[su, sv, w],
                    )
                )
                return diags
            bond_1e_out[s_edge] += 1
            delta_rad[w] += 1
            return diags

        if tgt.kind == "bond":
            assert tgt.bond is not None
            tu, tv = tgt.bond
            t_edge = canonical_edge(tu, tv)
            shared = {su, sv} & {tu, tv}
            pivot = arrow.forming_bond_pivot
            if pivot is None:
                if len(shared) == 1:
                    pivot = next(iter(shared))
                else:
                    diags.append(
                        Diagnostic(
                            gate=2,
                            severity="error",
                            code=ERR_AMBIGUOUS_BOND_ATTACK,
                            message=(
                                f"Fishhook from bond ({su}, {sv}) to ({tu}, {tv}) "
                                "requires a unique shared pivot atom."
                            ),
                            step_index=step_index,
                            arrow_id=arrow.id,
                            atom_maps=[su, sv, tu, tv],
                        )
                    )
                    return diags
            elif pivot not in shared:
                diags.append(
                    Diagnostic(
                        gate=2,
                        severity="error",
                        code=ERR_INVALID_PIVOT,
                        message=(
                            f"forming_bond_pivot={pivot} must belong to both "
                            f"({su}, {sv}) and ({tu}, {tv})."
                        ),
                        step_index=step_index,
                        arrow_id=arrow.id,
                        atom_maps=[su, sv, tu, tv, pivot],
                    )
                )
                return diags

            bond_1e_out[s_edge] += 1
            bond_1e_in[t_edge].append(pivot)
            return diags

    diags.append(
        Diagnostic(
            gate=2,
            severity="error",
            code=ERR_ENDPOINT_NONLOCAL,
            message=f"Unsupported 1e fishhook endpoints on arrow {arrow.id!r}.",
            step_index=step_index,
            arrow_id=arrow.id,
            atom_maps=arrow.source.referenced_maps() + arrow.target.referenced_maps(),
        )
    )
    return diags


def _check_shell_limits(graph: LewisGraph, step_index: int) -> list[Diagnostic]:
    """Enforce valence duet / octet / 12e bounds on every atom in replayed graph."""
    diags: list[Diagnostic] = []
    for edge, bo in graph.bonds.items():
        if bo < 0:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_NEGATIVE_BOND_ORDER,
                    message=f"Bond {edge} became negative (order={bo}).",
                    step_index=step_index,
                    atom_maps=[edge[0], edge[1]],
                )
            )
        elif bo > 3:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_BOND_ORDER_OVERFLOW,
                    message=f"Bond {edge} exceeded triple bond order (order={bo}).",
                    step_index=step_index,
                    atom_maps=[edge[0], edge[1]],
                )
            )

    for m, atom in sorted(graph.atoms.items()):
        if atom.total_lp < 0 or atom.radical_electrons < 0:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_VALENCE_VIOLATION,
                    message=(
                        f"Atom [{atom.symbol}:{m}] ended with negative nonbonding electrons "
                        f"(lp={atom.total_lp}, rad={atom.radical_electrons})."
                    ),
                    step_index=step_index,
                    atom_maps=[m],
                )
            )
            continue
        shell = graph.valence_shell_electrons(m)
        z = atom.atomic_num
        if z == 1 and shell > 2:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_DUET_VIOLATION,
                    message=f"Hydrogen [H:{m}] violated duet rule ({shell} valence e- > 2).",
                    step_index=step_index,
                    atom_maps=[m],
                    hint="Hydrogen can carry at most 1 covalent bond or 1 lone pair.",
                )
            )
        elif z in FIRST_ROW_OCTET and shell > 8:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_OCTET_VIOLATION,
                    message=(
                        f"Second-period atom [{atom.symbol}:{m}] violated octet rule "
                        f"({shell} valence e- > 8)."
                    ),
                    step_index=step_index,
                    atom_maps=[m],
                    hint="Break a pi/sigma bond or leaving group concurrently to avoid hypervalency.",
                )
            )
        elif z in EXPANDED_OCTET_12E and shell > 12:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_VALENCE_VIOLATION,
                    message=f"Atom [{atom.symbol}:{m}] exceeded 12 valence electrons ({shell}).",
                    step_index=step_index,
                    atom_maps=[m],
                )
            )
        elif z not in FIRST_ROW_OCTET and z not in EXPANDED_OCTET_12E and z != 1 and shell > 12:
            diags.append(
                Diagnostic(
                    gate=4,
                    severity="error",
                    code=ERR_VALENCE_VIOLATION,
                    message=f"Atom [{atom.symbol}:{m}] exceeded valence shell limit ({shell}).",
                    step_index=step_index,
                    atom_maps=[m],
                )
            )

    return diags


def replay_arrows(
    reactant_graph: LewisGraph,
    arrows: list[ArrowSpec],
    step_index: int,
) -> ReplayOutcome:
    """Simultaneously execute all arrows on a cloned LewisGraph with BE cross-check."""
    diags: list[Diagnostic] = []

    # Check that every referenced atom map exists in reactant_graph
    for arrow in arrows:
        missing = [m for m in arrow.referenced_maps() if m not in reactant_graph.atoms]
        if missing:
            diags.append(
                Diagnostic(
                    gate=2,
                    severity="error",
                    code=ERR_UNKNOWN_ATOM_MAP,
                    message=f"Arrow {arrow.id!r} references unknown atom map(s): {missing}.",
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=missing,
                )
            )
    if diags:
        return ReplayOutcome(success=False, diagnostics=diags)

    delta_bonds: dict[tuple[int, int], int] = defaultdict(int)
    delta_lp: dict[int, int] = defaultdict(int)
    delta_rad: dict[int, int] = defaultdict(int)
    delta_charge: dict[int, int] = defaultdict(int)

    bond_out_2e: dict[tuple[int, int], int] = defaultdict(int)
    lp_out: dict[int, int] = defaultdict(int)
    rad_out: dict[int, int] = defaultdict(int)
    bond_1e_out: dict[tuple[int, int], int] = defaultdict(int)
    bond_1e_in: dict[tuple[int, int], list[int]] = defaultdict(list)

    for arrow in arrows:
        if arrow.kind == "curved_2e":
            diags.extend(
                _resolve_2e_arrow(
                    reactant_graph,
                    arrow,
                    step_index,
                    delta_bonds,
                    delta_lp,
                    delta_charge,
                    bond_out_2e,
                    lp_out,
                )
            )
        else:
            diags.extend(
                _resolve_1e_arrow(
                    reactant_graph,
                    arrow,
                    step_index,
                    delta_rad,
                    rad_out,
                    bond_1e_out,
                    bond_1e_in,
                )
            )

    if diags:
        return ReplayOutcome(success=False, diagnostics=diags)

    # Check coupled 1e fishhook conservation on every touched bond
    for edge, out_cnt in bond_1e_out.items():
        if out_cnt % 2 != 0:
            diags.append(
                Diagnostic(
                    gate=3,
                    severity="error",
                    code=ERR_INCOMPLETE_FISHHOOK_GROUP,
                    message=(
                        f"Bond {edge} emitted {out_cnt} fishhook(s); homolytic bond "
                        "cleavage requires an even pair of 1e fishhooks."
                    ),
                    step_index=step_index,
                    atom_maps=[edge[0], edge[1]],
                    hint="Provide both fishhook arrows from the cleaving bond.",
                )
            )
        else:
            delta_bonds[edge] -= out_cnt // 2

    for edge, donors in bond_1e_in.items():
        counts = Counter(donors)
        c_u = counts.get(edge[0], 0)
        c_v = counts.get(edge[1], 0)
        if c_u == 0 or c_u != c_v:
            diags.append(
                Diagnostic(
                    gate=3,
                    severity="error",
                    code=ERR_INCOMPLETE_FISHHOOK_GROUP,
                    message=(
                        f"Bond {edge} received unmatched 1e fishhooks "
                        f"({edge[0]}:{c_u}, {edge[1]}:{c_v}); radical coupling requires "
                        "equal 1e donation from both endpoints."
                    ),
                    step_index=step_index,
                    atom_maps=[edge[0], edge[1]],
                    hint="Pair two opposite 1e fishhook arrows meeting at the forming bond.",
                )
            )
        else:
            delta_bonds[edge] += c_u

    if diags:
        return ReplayOutcome(success=False, diagnostics=diags)

    # Apply deltas to cloned graph
    new_graph = reactant_graph.clone()
    for edge, d_bo in delta_bonds.items():
        if d_bo == 0:
            continue
        new_bo = new_graph.bonds.get(edge, 0) + d_bo
        if new_bo == 0:
            new_graph.bonds.pop(edge, None)
        else:
            new_graph.bonds[edge] = new_bo

    for m, d_lp in delta_lp.items():
        new_graph.atoms[m].total_lp += d_lp
    for m, d_rad in delta_rad.items():
        new_graph.atoms[m].radical_electrons += d_rad
    for m, d_q in delta_charge.items():
        new_graph.atoms[m].formal_charge += d_q

    # Check source bonds didn't go below 0 due to combined 2e + 1e withdrawal
    for edge in set(bond_out_2e.keys()) | set(bond_1e_out.keys()):
        total_withdrawn = bond_out_2e[edge] + (bond_1e_out[edge] // 2)
        if total_withdrawn > reactant_graph.bond_order(*edge):
            diags.append(
                Diagnostic(
                    gate=1,
                    severity="error",
                    code=ERR_INSUFFICIENT_BOND_ORDER,
                    message=(
                        f"Bond {edge} (order {reactant_graph.bond_order(*edge)}) cannot "
                        f"supply {total_withdrawn} bond electron pairs."
                    ),
                    step_index=step_index,
                    atom_maps=[edge[0], edge[1]],
                )
            )
    if diags:
        return ReplayOutcome(success=False, diagnostics=diags)

    # Check valence / octet / duet limits and negative/overflow bond orders
    diags.extend(_check_shell_limits(new_graph, step_index))
    if diags:
        return ReplayOutcome(success=False, diagnostics=diags)

    # Dugundji-Ugi BE-matrix zero-sum check
    _, be_before = reactant_graph.be_matrix()
    _, be_after = new_graph.be_matrix()
    delta_be_sum = int(np.sum(be_after - be_before))
    if delta_be_sum != 0:
        diags.append(
            Diagnostic(
                gate=4,
                severity="error",
                code=ERR_BE_CONSERVATION_FAILED,
                message=f"Dugundji-Ugi BE-matrix sum changed by {delta_be_sum} (expected 0).",
                step_index=step_index,
            )
        )
        return ReplayOutcome(
            success=False,
            replayed_graph=new_graph,
            delta_be_sum=delta_be_sum,
            diagnostics=diags,
        )

    # Reconstruct RDKit Mol for downstream product-state and stereo comparison
    try:
        replayed_mol, kek_skipped = new_graph.to_rdkit_mol()
        new_graph.kekulize_skipped = kek_skipped
        for rd_atom in replayed_mol.GetAtoms():
            amap = int(rd_atom.GetAtomMapNum())
            if amap > 0 and amap in new_graph.atoms:
                new_graph.atoms[amap].is_aromatic = bool(rd_atom.GetIsAromatic())
                new_graph.atoms[amap].available_lp = max(
                    0,
                    min(
                        new_graph.atoms[amap].total_lp,
                        estimate_available_lone_pairs(rd_atom),
                    ),
                )
        replayed_smiles = Chem.MolToSmiles(replayed_mol, isomericSmiles=True, canonical=True)
    except Exception as exc:
        diags.append(
            Diagnostic(
                gate=4,
                severity="error",
                code=ERR_VALENCE_VIOLATION,
                message=f"Replayed graph failed RDKit reconstruction: {exc}",
                step_index=step_index,
            )
        )
        return ReplayOutcome(
            success=False,
            replayed_graph=new_graph,
            delta_be_sum=delta_be_sum,
            diagnostics=diags,
        )

    return ReplayOutcome(
        success=True,
        replayed_graph=new_graph,
        replayed_mol=replayed_mol,
        replayed_smiles=replayed_smiles,
        delta_be_sum=delta_be_sum,
        diagnostics=[],
    )
