"""Unit tests for implicit H preservation, SynKit lone pairs, Kekulization, and BE conservation."""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from orgchem_mech.chem.lewis_graph import LewisGraph
from orgchem_mech.chem.rdkit_utils import (
    canonical_state_hash,
    extract_stereo_snapshot,
    parse_mapped_mol,
)
from orgchem_mech.chem.replay import replay_arrows
from orgchem_mech.chem.synkit_adapter import (
    estimate_available_lone_pairs,
    estimate_lone_pairs,
    synkit_available,
)
from orgchem_mech.schema import ArrowSpec, EndpointRef


def test_synkit_is_imported() -> None:
    assert synkit_available() is True


def test_parse_preserves_explicit_mapped_hydrogens() -> None:
    mol, kek_skipped = parse_mapped_mol("[CH3:1][O:2][H:3]")
    assert kek_skipped is False
    maps = sorted(a.GetAtomMapNum() for a in mol.GetAtoms())
    assert maps == [1, 2, 3]
    h_atom = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == 3)
    assert h_atom.GetAtomicNum() == 1


def test_available_lone_pairs_heterocycles() -> None:
    pyrrole, _ = parse_mapped_mol("[cH:1]1[cH:2][cH:3][nH:4][cH:5]1")
    n_pyr = next(a for a in pyrrole.GetAtoms() if a.GetAtomicNum() == 7)
    assert estimate_lone_pairs(n_pyr) == 1
    assert estimate_available_lone_pairs(n_pyr) == 0

    n_me_pyrrole, _ = parse_mapped_mol("[CH3:6][n:4]1[cH:1][cH:2][cH:3][cH:5]1")
    n_mepyr = next(a for a in n_me_pyrrole.GetAtoms() if a.GetAtomicNum() == 7)
    assert estimate_lone_pairs(n_mepyr) == 1
    assert estimate_available_lone_pairs(n_mepyr) == 0

    pyridine, _ = parse_mapped_mol("[cH:1]1[cH:2][cH:3][n:4][cH:5][cH:6]1")
    n_pyd = next(a for a in pyridine.GetAtoms() if a.GetAtomicNum() == 7)
    assert estimate_lone_pairs(n_pyd) == 1
    assert estimate_available_lone_pairs(n_pyd) == 1

    furan, _ = parse_mapped_mol("[cH:1]1[cH:2][cH:3][o:4][cH:5]1")
    o_fur = next(a for a in furan.GetAtoms() if a.GetAtomicNum() == 8)
    assert estimate_lone_pairs(o_fur) == 2
    assert estimate_available_lone_pairs(o_fur) == 1


def test_wheland_dearomatization_and_rearomatization_be_zero_sum() -> None:
    g_start, _, _ = LewisGraph.from_smiles(
        "[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1([H:7]).[Br+:8]"
    )
    arrows1 = [
        ArrowSpec(
            id="a1",
            kind="curved_2e",
            source=EndpointRef(kind="bond", bond=(5, 6)),
            target=EndpointRef(kind="atom", atom=8),
            forming_bond_pivot=6,
        )
    ]
    out1 = replay_arrows(g_start, arrows1, step_index=1)
    assert out1.success is True
    assert out1.delta_be_sum == 0
    assert out1.replayed_graph is not None
    assert out1.replayed_graph.atoms[5].formal_charge == 1
    assert out1.replayed_graph.atoms[8].formal_charge == 0

    # Rearomatize with water
    g_wheland, _, _ = LewisGraph.from_smiles(
        "[CH:1]1=[CH:2][CH:3]=[CH:4][CH+:5][C:6]1([H:7])[Br:8].[OH2:9]"
    )
    arrows2 = [
        ArrowSpec(
            id="a1",
            kind="curved_2e",
            source=EndpointRef(kind="lone_pair", atom=9),
            target=EndpointRef(kind="atom", atom=7),
        ),
        ArrowSpec(
            id="a2",
            kind="curved_2e",
            source=EndpointRef(kind="bond", bond=(7, 6)),
            target=EndpointRef(kind="bond", bond=(6, 5)),
        ),
    ]
    out2 = replay_arrows(g_wheland, arrows2, step_index=2)
    assert out2.success is True
    assert out2.delta_be_sum == 0
    assert out2.replayed_mol is not None
    # Verify aromaticity was restored on the 6-membered ring
    c6 = next(a for a in out2.replayed_mol.GetAtoms() if a.GetAtomMapNum() == 6)
    assert c6.GetIsAromatic() is True


def test_canonical_state_hash_ignores_maps_and_implicit_vs_explicit_h() -> None:
    h1 = canonical_state_hash("[CH3:1][OH:2]")
    h2 = canonical_state_hash("[CH3:9][O:8][H:7]")
    assert h1 == h2


def test_stereochemistry_inversion_snapshot() -> None:
    r_mol, _ = parse_mapped_mol("[CH3:1][C@@H:2]([Br:3])[CH2:4][CH3:5]")
    s_mol, _ = parse_mapped_mol("[CH3:1][C@H:2]([OH:6])[CH2:4][CH3:5]")
    r_snap = extract_stereo_snapshot(r_mol)
    s_snap = extract_stereo_snapshot(s_mol)
    assert r_snap["atoms"]["2"] == "R"
    assert s_snap["atoms"]["2"] == "S"
