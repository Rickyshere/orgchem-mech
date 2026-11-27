"""Stereochemistry Engine: Explicit Walden Inversion (SN2), E/Z Retention, and 2D vs 3D Matching.

Addresses stereochemical fidelity across elementary reactions and benchmarks:
  - Preserves R/S chiral tags and E/Z double-bond geometry when `isomericSmiles=True`.
  - Applies parity-corrected Walden inversion on tetrahedral chiral centers undergoing
    concerted backside SN2 substitution (`CHI_TETRAHEDRAL_CW <-> CHI_TETRAHEDRAL_CCW`).
  - Evaluates both 2D topological connectivity match and 3D exact stereochemical match.
"""

from __future__ import annotations

from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


def apply_sn2_walden_inversion(
    rw_mol: Chem.RWMol,
    reacting_c_idx: int,
    orig_mol: Chem.Mol,
    orig_c_idx: int,
    leaving_group_idx_in_orig: int,
) -> None:
    """Invert tetrahedral chirality (Walden inversion) at `reacting_c_idx` after backside SN2.

    In RDKit, a chiral tag (`CHI_TETRAHEDRAL_CW` / `CCW`) depends on the atom's
    neighbor bond order. After removing the leaving group bond and adding the
    incoming nucleophile bond at the end of the bond list, we compute the
    permutation parity of the remaining 3 substituents and flip the chiral tag
    so the absolute 3D configuration undergoes true backside Walden inversion.
    """
    orig_c = orig_mol.GetAtomWithIdx(orig_c_idx)
    tag = orig_c.GetChiralTag()
    if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
        return

    # Find position of leaving group in original neighbor order (0..3)
    orig_nbs = [nb.GetIdx() for nb in orig_c.GetNeighbors()]
    if leaving_group_idx_in_orig not in orig_nbs:
        return
    lg_pos = orig_nbs.index(leaving_group_idx_in_orig)
    # Moving the replaced substituent from `lg_pos` to the last slot (`len - 1`)
    # requires `(len(orig_nbs) - 1 - lg_pos)` adjacent swaps.
    swaps = (len(orig_nbs) - 1) - lg_pos
    # True Walden inversion flips the parity once on top of the index-order swap parity.
    flip_needed = ((swaps + 1) % 2) == 1
    new_tag = (
        (Chem.ChiralType.CHI_TETRAHEDRAL_CCW if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW else Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        if flip_needed
        else tag
    )
    rw_mol.GetAtomWithIdx(reacting_c_idx).SetChiralTag(new_tag)


def compare_2d_and_3d_smiles(pred_smi: str, target_smi: str) -> tuple[bool, bool]:
    """Return `(match_2d_topology, match_3d_stereochem)` between `pred_smi` and `target_smi`."""
    with suppress_rdkit_warnings():
        mp = Chem.MolFromSmiles(pred_smi)
        mt = Chem.MolFromSmiles(target_smi)
        if mp is None or mt is None:
            return False, False
        for a in mp.GetAtoms():
            a.SetAtomMapNum(0)
        for a in mt.GetAtoms():
            a.SetAtomMapNum(0)
        p2d = Chem.MolToSmiles(mp, isomericSmiles=False, canonical=True)
        t2d = Chem.MolToSmiles(mt, isomericSmiles=False, canonical=True)
        if p2d != t2d:
            return False, False
        p3d = Chem.MolToSmiles(mp, isomericSmiles=True, canonical=True)
        t3d = Chem.MolToSmiles(mt, isomericSmiles=True, canonical=True)
        return True, (p3d == t3d)
