"""2D coordinate alignment, outward-normal reagent docking, and unified CombineMols layout."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdFMCS
from rdkit.Geometry import Point3D

from ..chem.rdkit_utils import parse_mapped_mol, suppress_rdkit_warnings
from ..schema import ArrowSpec, StepSpec


@dataclass
class PreparedPanelLayout:
    """One candidate unified-coordinate RDKit molecule ready for MolDraw2DSVG."""

    combined_mol: Chem.Mol
    map_to_idx: dict[int, int]
    idx_to_map: dict[int, int]
    bond_length_chem: float
    fragment_atom_indices: list[list[int]]
    pose_rank: int


def _active_maps_from_arrows(arrows: list[ArrowSpec]) -> set[int]:
    maps: set[int] = set()
    for arrow in arrows:
        maps.update(arrow.referenced_maps())
    return maps


def prepare_display_mol(
    smiles: str,
    active_maps: set[int],
    *,
    show_atom_maps: bool = False,
) -> tuple[Chem.Mol, dict[int, int], dict[int, int]]:
    """Parse SMILES preserving active explicit Hs and LewisGraph Kekule bond orders while hiding bystander Hs.

    Returns ``(display_mol, map_to_idx, idx_to_map)``. If ``show_atom_maps`` is
    False, atom-map numbers are cleared on ``display_mol`` after building the
    lookup tables so rendered structures stay clean.
    """
    mol, _ = parse_mapped_mol(smiles)
    work = Chem.Mol(mol)
    try:
        # Freeze exact integer single/double Kekule bond alternation matching LewisGraph.from_smiles
        Chem.Kekulize(work, clearAromaticFlags=True)
    except Exception:
        pass

    # Clear map numbers on bystander explicit H atoms so RemoveHs folds them cleanly
    for atom in work.GetAtoms():
        if atom.GetAtomicNum() == 1:
            amap = atom.GetAtomMapNum()
            if atom.GetDegree() == 0:
                continue
            if amap not in active_maps:
                atom.SetAtomMapNum(0)

    ps = Chem.RemoveHsParameters()
    ps.removeMapped = False
    with suppress_rdkit_warnings():
        try:
            display_mol = Chem.RemoveHs(work, ps, sanitize=False)
            display_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(
                display_mol,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY,
            )
        except Exception:
            display_mol = work

    map_to_idx: dict[int, int] = {}
    idx_to_map: dict[int, int] = {}
    for idx, atom in enumerate(display_mol.GetAtoms()):
        amap = int(atom.GetAtomMapNum())
        if amap > 0:
            map_to_idx[amap] = idx
            idx_to_map[idx] = amap
        if not show_atom_maps:
            atom.SetAtomMapNum(0)

    return display_mol, map_to_idx, idx_to_map


def _mol_coords_2d(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    return np.array(
        [
            [float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y)]
            for i in range(mol.GetNumAtoms())
        ],
        dtype=float,
    )


def _set_mol_coords_2d(mol: Chem.Mol, coords: np.ndarray) -> None:
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(coords[i, 0]), float(coords[i, 1]), 0.0))


def _mean_bond_length(mol: Chem.Mol, default: float = 1.0) -> float:
    if mol.GetNumBonds() == 0:
        return default
    coords = _mol_coords_2d(mol)
    lengths = [
        float(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()]))
        for b in mol.GetBonds()
    ]
    valid = [l for l in lengths if l > 1e-4]
    return float(np.mean(valid)) if valid else default


def _normalize_bond_scale(mol: Chem.Mol, target_length: float) -> None:
    if mol.GetNumBonds() == 0:
        return
    cur = _mean_bond_length(mol, target_length)
    if cur <= 1e-6 or abs(cur - target_length) < 1e-4:
        return
    coords = _mol_coords_2d(mol)
    center = np.mean(coords, axis=0)
    scaled = (coords - center) * (target_length / cur) + center
    _set_mol_coords_2d(mol, scaled)


def _kabsch_2d_no_reflection(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute rigid 2D transform R (det=+1), t minimizing ||(src @ R.T + t) - dst||."""
    c_src = np.mean(src, axis=0)
    c_dst = np.mean(dst, axis=0)
    p = src - c_src
    q = dst - c_dst
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = c_dst - c_src @ r.T
    return r, c_src, t


def _kabsch_2d_align(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    allow_reflection: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 2D orthogonal alignment R, t, allowing reflection on achiral planar scaffolds if it halves RMSD."""
    r_pos, c_src, t_pos = _kabsch_2d_no_reflection(src, dst)
    if not allow_reflection or len(src) < 3:
        return r_pos, c_src, t_pos
    c_dst = np.mean(dst, axis=0)
    p = src - c_src
    q = dst - c_dst
    u, _, vt = np.linalg.svd(p.T @ q)
    r_any = vt.T @ u.T
    t_any = c_dst - c_src @ r_any.T
    err_pos = float(np.sqrt(np.mean(np.sum(((src @ r_pos.T + t_pos) - dst) ** 2, axis=1))))
    err_any = float(np.sqrt(np.mean(np.sum(((src @ r_any.T + t_any) - dst) ** 2, axis=1))))
    if err_pos > 0.22 and err_any < 0.55 * err_pos:
        return r_any, c_src, t_any
    return r_pos, c_src, t_pos


def _point_to_seg_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _is_linear_sp_center(atom: Chem.Atom) -> bool:
    """Return True for non-ring 2-coordinate sp centers (isocyanate, allene, alkyne, azide, etc.)."""
    if atom.IsInRing() or atom.GetDegree() != 2:
        return False
    if atom.GetHybridization() == Chem.HybridizationType.SP:
        return True
    bo_sum = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
    return bo_sum >= 3.9


def _depiction_defect_score(mol: Chem.Mol, target_l: float) -> tuple[float, bool]:
    """Return ``(defect_score, is_sane_for_coordmap)`` evaluating 2D depiction quality.

    Penalizes collapsed/stretched bonds, overlapping atoms, atom-to-non-incident-bond
    overlaps, and bent sp-hybridized linear centers (e.g. O=C=N isocyanates).
    """
    coords = _mol_coords_2d(mol)
    if not np.all(np.isfinite(coords)):
        return 1e9, False

    score = 0.0
    sane = True

    bonds = list(mol.GetBonds())
    for b in bonds:
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bl = float(np.linalg.norm(coords[u] - coords[v])) / max(target_l, 1e-6)
        if bl < 0.72:
            score += 1000.0 + 500.0 * (0.72 - bl)
            sane = False
        elif bl < 0.80:
            score += 30.0 * (0.80 - bl)
        if bl > 1.32:
            sane = False
            if bl > 2.00:
                score += 250.0 + 100.0 * (bl - 2.00)
            else:
                score += 40.0 * (bl - 1.32)

    n = mol.GetNumAtoms()
    if n >= 2:
        dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1) / max(target_l, 1e-6)
        np.fill_diagonal(dists, float("inf"))
        min_d = float(np.min(dists))
        if min_d < 0.45:
            sane = False
        # Count close pairs
        close_pairs = np.argwhere(np.triu(dists < 0.50, k=1))
        for i, j in close_pairs:
            d = float(dists[i, j])
            if d < 0.45:
                score += 600.0 + 400.0 * (0.45 - d)
            else:
                score += 40.0 * (0.50 - d)

    # Atom-to-non-incident-bond overlap check (blocks bond-atom overlaps)
    if bonds and n >= 3:
        for i in range(n):
            atom = mol.GetAtomWithIdx(i)
            is_labeled = atom.GetAtomicNum() != 6 or atom.GetFormalCharge() != 0 or atom.GetDegree() == 0
            thresh = (0.44 if is_labeled else 0.35) * target_l
            pi = coords[i]
            for b in bonds:
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if i == u or i == v:
                    continue
                d = _point_to_seg_dist_2d(pi, coords[u], coords[v])
                if d < thresh:
                    sane = False
                    score += 500.0 + 300.0 * ((thresh - d) / max(target_l, 1e-6))

    # Linear sp-center check (e.g., O=C=N, R-C#C-R, N=N+=N-)
    for a in mol.GetAtoms():
        if _is_linear_sp_center(a):
            nbrs = [nbr.GetIdx() for nbr in a.GetNeighbors()]
            v1 = coords[nbrs[0]] - coords[a.GetIdx()]
            v2 = coords[nbrs[1]] - coords[a.GetIdx()]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-4 and n2 > 1e-4:
                cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_t))
                if ang_deg < 160.0:
                    sane = False
                    score += 400.0 + 5.0 * (160.0 - ang_deg)

    return score, sane


def _safe_compute_2d_coords(mol: Chem.Mol) -> None:
    """Compute clean, overlap-free 2D coordinates comparing CoordGen and native RDKit."""
    if mol.GetNumAtoms() <= 1:
        mol.RemoveAllConformers()
        conf = Chem.Conformer(mol.GetNumAtoms())
        if mol.GetNumAtoms() == 1:
            conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
        mol.AddConformer(conf, assignId=True)
        return

    candidates: list[tuple[float, np.ndarray]] = []
    for prefer_cg, tie_bias in ((True, -0.25), (False, 0.0)):
        trial = Chem.Mol(mol)
        try:
            rdDepictor.SetPreferCoordGen(prefer_cg)
            rdDepictor.Compute2DCoords(trial, clearConfs=True)
            coords = _mol_coords_2d(trial)
            if not np.all(np.isfinite(coords)):
                continue
            _normalize_bond_scale(trial, 1.0)
            score, _ = _depiction_defect_score(trial, 1.0)
            candidates.append((score + tie_bias, _mol_coords_2d(trial)))
        except Exception:
            continue
    rdDepictor.SetPreferCoordGen(True)

    if candidates:
        candidates.sort(key=lambda item: item[0])
        best_coords = candidates[0][1]
        mol.RemoveAllConformers()
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, Point3D(float(best_coords[i, 0]), float(best_coords[i, 1]), 0.0))
        mol.AddConformer(conf, assignId=True)
        return

    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(mol, clearConfs=True)
    rdDepictor.SetPreferCoordGen(True)


def _geometry_sane(mol: Chem.Mol, target_l: float) -> bool:
    """Verify computed 2D conformer has clean bond lengths, no atom-bond overlaps, and linear sp centers."""
    _, sane = _depiction_defect_score(mol, target_l)
    return sane


def _collect_acyclic_subtree(
    mol: Chem.Mol,
    pivot_idx: int,
    start_idx: int,
) -> list[int] | None:
    """Collect atom indices reachable from ``start_idx`` without passing through ``pivot_idx``.

    Returns ``None`` if another path reconnects to ``pivot_idx`` (i.e., cyclic).
    """
    visited: set[int] = {start_idx}
    queue = [start_idx]
    while queue:
        cur = queue.pop(0)
        for nbr in mol.GetAtomWithIdx(cur).GetNeighbors():
            ni = nbr.GetIdx()
            if ni == pivot_idx:
                if cur != start_idx:
                    return None
                continue
            if ni not in visited:
                visited.add(ni)
                queue.append(ni)
    return list(visited)


def _untangle_achiral_bond_shift_pivots(
    mol: Chem.Mol,
    idx_to_map: dict[int, int],
    arrows: list[ArrowSpec],
) -> None:
    """Swap non-ring substituents at achiral 4-coordinate pivots when a bond-to-bond
    arrow spans across an intervening bond (e.g., Wheland C(H)(Br) rearomatization).
    """
    if not arrows or mol.GetNumAtoms() < 4:
        return
    map_to_idx = {m: i for i, m in idx_to_map.items()}
    coords = _mol_coords_2d(mol)

    for arrow in arrows:
        if arrow.source.kind != "bond" or arrow.target.kind != "bond":
            continue
        if arrow.source.bond is None or arrow.target.bond is None:
            continue
        s_set = set(arrow.source.bond)
        t_set = set(arrow.target.bond)
        shared = s_set & t_set
        if len(shared) != 1:
            continue
        p_map = next(iter(shared))
        u_map = next(iter(s_set - shared))
        w_map = next(iter(t_set - shared))
        if p_map not in map_to_idx or u_map not in map_to_idx or w_map not in map_to_idx:
            continue
        p_idx = map_to_idx[p_map]
        u_idx = map_to_idx[u_map]
        w_idx = map_to_idx[w_map]

        p_atom = mol.GetAtomWithIdx(p_idx)
        if p_atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        nbrs = [nbr.GetIdx() for nbr in p_atom.GetNeighbors()]
        if len(nbrs) != 4 or u_idx not in nbrs or w_idx not in nbrs:
            continue

        p_xy = coords[p_idx]
        nbrs_sorted = sorted(
            nbrs,
            key=lambda ni: math.atan2(float(coords[ni, 1] - p_xy[1]), float(coords[ni, 0] - p_xy[0])),
        )
        pos_u = nbrs_sorted.index(u_idx)
        pos_w = nbrs_sorted.index(w_idx)
        if abs(pos_u - pos_w) != 2:
            continue  # Already adjacent in cyclic angle order

        # Swap u_idx with one of the two neighbors adjacent to w_idx (prefer non-ring acyclic branch)
        others = [nbrs_sorted[(pos_w + 1) % 4], nbrs_sorted[(pos_w - 1) % 4]]
        sub_u = _collect_acyclic_subtree(mol, p_idx, u_idx)
        if sub_u is None:
            continue
        for x_idx in others:
            sub_x = _collect_acyclic_subtree(mol, p_idx, x_idx)
            if sub_x is None:
                continue
            ang_u = math.atan2(float(coords[u_idx, 1] - p_xy[1]), float(coords[u_idx, 0] - p_xy[0]))
            ang_x = math.atan2(float(coords[x_idx, 1] - p_xy[1]), float(coords[x_idx, 0] - p_xy[0]))
            d_ux = ang_x - ang_u
            d_xu = ang_u - ang_x
            r_ux = np.array([[math.cos(d_ux), -math.sin(d_ux)], [math.sin(d_ux), math.cos(d_ux)]])
            r_xu = np.array([[math.cos(d_xu), -math.sin(d_xu)], [math.sin(d_xu), math.cos(d_xu)]])
            for idx in sub_u:
                coords[idx] = (coords[idx] - p_xy) @ r_ux.T + p_xy
            for idx in sub_x:
                coords[idx] = (coords[idx] - p_xy) @ r_xu.T + p_xy
            _set_mol_coords_2d(mol, coords)
            break


def _preorganize_intramolecular_reactive_conformation(
    mol: Chem.Mol,
    idx_to_map: dict[int, int],
    arrows: list[ArrowSpec],
    target_l: float = 1.0,
) -> None:
    """Rotate/swap non-stereo acyclic branches along long intramolecular reaction paths
    so reactive endpoints face each other in a syn/cis pocket (e.g. C038 Step 7 indole closure).
    """
    if not arrows or mol.GetNumAtoms() < 4:
        return
    map_to_idx = {m: i for i, m in idx_to_map.items()}
    coords = _mol_coords_2d(mol)
    base_score, _ = _depiction_defect_score(mol, target_l)

    for arr in arrows:
        s_maps = [m for m in arr.source.referenced_maps() if m in map_to_idx]
        t_maps = [m for m in arr.target.referenced_maps() if m in map_to_idx]
        if not s_maps or not t_maps:
            continue
        s_idx = map_to_idx[s_maps[0]]
        t_idx = map_to_idx[t_maps[0]]
        if s_idx == t_idx:
            continue
        try:
            path = Chem.rdmolops.GetShortestPath(mol, s_idx, t_idx)
        except Exception:
            continue
        if not path or len(path) < 4 or len(path) > 7:
            continue
        s_pt = 0.5 * (coords[map_to_idx[s_maps[0]]] + coords[map_to_idx[s_maps[1]]]) if len(s_maps) == 2 else coords[s_idx]
        t_pt = 0.5 * (coords[map_to_idx[t_maps[0]]] + coords[map_to_idx[t_maps[1]]]) if len(t_maps) == 2 else coords[t_idx]
        cur_d = float(np.linalg.norm(s_pt - t_pt))
        if cur_d <= 2.85 * target_l:
            continue

        moves: list[tuple] = []
        for k in range(1, len(path) - 1):
            piv = path[k]
            p_atom = mol.GetAtomWithIdx(piv)
            if p_atom.IsInRing() or p_atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                continue
            if any(
                b.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
                for b in p_atom.GetBonds()
            ):
                continue
            for cand_step in (path[k - 1], path[k + 1]):
                b_cand = mol.GetBondBetweenAtoms(piv, cand_step)
                if b_cand is None or b_cand.IsInRing() or b_cand.GetBondType() != Chem.BondType.SINGLE:
                    continue
                sub_react = _collect_acyclic_subtree(mol, piv, cand_step)
                if not sub_react:
                    continue
                for nbr in p_atom.GetNeighbors():
                    ni = nbr.GetIdx()
                    if ni in (path[k - 1], path[k + 1]):
                        continue
                    b_other = mol.GetBondBetweenAtoms(piv, ni)
                    if b_other is None or b_other.IsInRing() or b_other.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    sub_other = _collect_acyclic_subtree(mol, piv, ni)
                    if sub_other:
                        moves.append(("swap", piv, cand_step, ni, sub_react, sub_other))

        for k in range(len(path) - 1):
            u, v = path[k], path[k + 1]
            bond = mol.GetBondBetweenAtoms(u, v)
            if bond is None or bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            sub = _collect_acyclic_subtree(mol, u, v)
            if sub and len(sub) > 1:
                moves.append(("reflect", u, v, sub))

        if not moves:
            continue
        moves = moves[:7]
        best_coords = coords
        best_d = cur_d
        for mask in range(1, 1 << len(moves)):
            trial = coords.copy()
            for bit, mv in enumerate(moves):
                if not (mask & (1 << bit)):
                    continue
                if mv[0] == "swap":
                    _, piv, c1, c2, sub1, sub2 = mv
                    p_xy = trial[piv].copy()
                    ang_1 = math.atan2(float(trial[c1, 1] - p_xy[1]), float(trial[c1, 0] - p_xy[0]))
                    ang_2 = math.atan2(float(trial[c2, 1] - p_xy[1]), float(trial[c2, 0] - p_xy[0]))
                    d12 = ang_2 - ang_1
                    d21 = ang_1 - ang_2
                    r12 = np.array([[math.cos(d12), -math.sin(d12)], [math.sin(d12), math.cos(d12)]])
                    r21 = np.array([[math.cos(d21), -math.sin(d21)], [math.sin(d21), math.cos(d21)]])
                    for idx in sub1:
                        trial[idx] = (trial[idx] - p_xy) @ r12.T + p_xy
                    for idx in sub2:
                        trial[idx] = (trial[idx] - p_xy) @ r21.T + p_xy
                else:
                    _, u, v, sub = mv
                    axis = trial[v] - trial[u]
                    na = float(np.linalg.norm(axis))
                    if na > 1e-6:
                        u_ax = axis / na
                        pu = trial[u].copy()
                        for idx in sub:
                            rel = trial[idx] - pu
                            proj = float(np.dot(rel, u_ax)) * u_ax
                            trial[idx] = pu + 2.0 * proj - rel
            s_pt_try = 0.5 * (trial[map_to_idx[s_maps[0]]] + trial[map_to_idx[s_maps[1]]]) if len(s_maps) == 2 else trial[s_idx]
            t_pt_try = 0.5 * (trial[map_to_idx[t_maps[0]]] + trial[map_to_idx[t_maps[1]]]) if len(t_maps) == 2 else trial[t_idx]
            d_try = float(np.linalg.norm(s_pt_try - t_pt_try))
            # Target an open reactive pocket (~1.0 - 1.45 * L_bond), never jamming non-bonded atoms < 0.82 * L_bond
            if 0.88 * target_l <= d_try and d_try + 0.15 * target_l < best_d:
                _set_mol_coords_2d(mol, trial)
                sc, sane = _depiction_defect_score(mol, target_l)
                # Ensure no non-bonded pair was pushed closer than 0.80 * target_l
                n_at = mol.GetNumAtoms()
                p_dists = np.linalg.norm(trial[:, None, :] - trial[None, :, :], axis=-1) / max(target_l, 1e-6)
                np.fill_diagonal(p_dists, float("inf"))
                for b_chk in mol.GetBonds():
                    iu, iv = b_chk.GetBeginAtomIdx(), b_chk.GetEndAtomIdx()
                    p_dists[iu, iv] = p_dists[iv, iu] = float("inf")
                min_nb = float(np.min(p_dists)) if n_at >= 2 else float("inf")
                if sane and min_nb >= 0.80 and sc <= base_score + 40.0:
                    best_d = d_try
                    best_coords = trial.copy()
        _set_mol_coords_2d(mol, best_coords)
        coords = best_coords


def _largest_connected_lock_subset(
    frag: Chem.Mol,
    locked_items: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return the single largest connected component of locked (idx, amap) atoms in ``frag``."""
    if len(locked_items) <= 1:
        return locked_items
    idx_set = {idx for idx, _ in locked_items}
    item_by_idx = {idx: (idx, amap) for idx, amap in locked_items}
    visited: set[int] = set()
    best_comp: list[tuple[int, int]] = []
    for start_idx in sorted(idx_set):
        if start_idx in visited:
            continue
        comp: list[tuple[int, int]] = []
        queue = [start_idx]
        visited.add(start_idx)
        while queue:
            cur = queue.pop(0)
            comp.append(item_by_idx[cur])
            for nbr in frag.GetAtomWithIdx(cur).GetNeighbors():
                ni = nbr.GetIdx()
                if ni in idx_set and ni not in visited:
                    visited.add(ni)
                    queue.append(ni)
        if len(comp) > len(best_comp):
            best_comp = comp
    return best_comp


def _align_fragment(
    frag: Chem.Mol,
    frag_idx_to_map: dict[int, int],
    prev_coords_by_map: dict[int, np.ndarray] | None,
    target_l: float,
    ref_mol: Chem.Mol | None = None,
    unlocked_maps: set[int] | None = None,
    *,
    kabsch_only: bool = False,
) -> None:
    """Align a single molecular fragment to previous step coordinates if shared."""
    rdDepictor.SetPreferCoordGen(True)
    shared = [
        (idx, amap)
        for idx, amap in frag_idx_to_map.items()
        if prev_coords_by_map is not None and amap in prev_coords_by_map
    ]

    # Prefer heavy atoms for stable scaffold alignment
    heavy_shared = [
        (idx, amap)
        for idx, amap in shared
        if frag.GetAtomWithIdx(idx).GetAtomicNum() != 1
    ]
    use_shared = heavy_shared if len(heavy_shared) >= 2 else shared
    unlocked = unlocked_maps or set()
    # Exclude atoms whose bonding/hybridization/ring membership changed so newly formed
    # groups (like linear O=C=N isocyanates or newly closed rings) adopt ideal geometry.
    locked_shared = [
        (idx, amap)
        for idx, amap in use_shared
        if amap not in unlocked
        and not _is_linear_sp_center(frag.GetAtomWithIdx(idx))
    ]
    if unlocked and len(locked_shared) >= 2:
        # Never lock two disconnected scaffold components on opposite sides of an unlocked reaction center
        locked_shared = _largest_connected_lock_subset(frag, locked_shared)

    coordmap_sets: list[list[tuple[int, int]]] = []
    if not kabsch_only:
        if len(locked_shared) >= 3:
            coordmap_sets.append(locked_shared)
        if len(use_shared) >= 3 and (not unlocked) and len(use_shared) != len(locked_shared):
            coordmap_sets.append(use_shared)

    if prev_coords_by_map is not None and frag.GetNumAtoms() > 1 and coordmap_sets:
        for lock_set in coordmap_sets:
            coord_map = {
                idx: Chem.rdGeometry.Point2D(
                    float(prev_coords_by_map[amap][0]),
                    float(prev_coords_by_map[amap][1]),
                )
                for idx, amap in lock_set
            }
            # Native RDKit depictor strictly locks coordMap positions; CoordGen treats coordMap softly.
            try:
                rdDepictor.SetPreferCoordGen(False)
                rdDepictor.Compute2DCoords(
                    frag, coordMap=coord_map, bondLength=target_l, clearConfs=True
                )
                rdDepictor.SetPreferCoordGen(True)
                if _geometry_sane(frag, target_l):
                    return
            except Exception:
                rdDepictor.SetPreferCoordGen(True)
            try:
                rdDepictor.Compute2DCoords(frag, coordMap=coord_map, clearConfs=True)
                if _geometry_sane(frag, target_l):
                    coords = _mol_coords_2d(frag)
                    max_drift = max(
                        float(np.linalg.norm(coords[idx] - prev_coords_by_map[amap]))
                        for idx, amap in lock_set
                    )
                    if max_drift < 0.20 * target_l:
                        return
            except Exception:
                pass

    # Compute fresh clean 2D coordinates and rigidly align onto shared atoms
    _safe_compute_2d_coords(frag)
    try:
        if frag.GetNumAtoms() > 1:
            rdDepictor.StraightenDepiction(frag)
    except Exception:
        pass
    _normalize_bond_scale(frag, target_l)

    kabsch_set = locked_shared if len(locked_shared) >= 2 else use_shared
    if prev_coords_by_map is not None and len(kabsch_set) >= 2:
        coords = _mol_coords_2d(frag)
        src_pts = np.array([coords[idx] for idx, _ in kabsch_set], dtype=float)
        dst_pts = np.array([prev_coords_by_map[amap] for _, amap in kabsch_set], dtype=float)
        has_chiral = any(
            a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in frag.GetAtoms()
        )
        r_mat, _, t_vec = _kabsch_2d_align(
            src_pts, dst_pts, allow_reflection=not has_chiral
        )
        aligned = coords @ r_mat.T + t_vec
        _set_mol_coords_2d(frag, aligned)
        return

    if prev_coords_by_map is not None and len(kabsch_set) == 1:
        idx0, amap0 = kabsch_set[0]
        coords = _mol_coords_2d(frag)
        shift = prev_coords_by_map[amap0] - coords[idx0]
        _set_mol_coords_2d(frag, coords + shift)
        return

    # Optional MCS fallback if unmapped
    if ref_mol is not None and ref_mol.GetNumAtoms() >= 3 and frag.GetNumAtoms() >= 3:
        try:
            mcs = rdFMCS.FindMCS(
                [ref_mol, frag],
                completeRingsOnly=True,
                ringMatchesRingOnly=True,
                timeout=1,
            )
            if mcs.numAtoms >= 3:
                patt = Chem.MolFromSmarts(mcs.smartsString)
                AllChem.GenerateDepictionMatching2DStructure(frag, ref_mol, refPatt=patt)
                rdDepictor.StraightenDepiction(frag)
                _normalize_bond_scale(frag, target_l)
        except Exception:
            pass


def _outward_open_normal(
    mol: Chem.Mol,
    coords: np.ndarray,
    atom_idx: int,
    preferred_away_from_idx: int | None = None,
) -> np.ndarray:
    """Compute local low-hindrance outward unit vector around ``atom_idx``."""
    p_ref = coords[atom_idx]
    if preferred_away_from_idx is not None and preferred_away_from_idx != atom_idx:
        away = p_ref - coords[preferred_away_from_idx]
        norm = float(np.linalg.norm(away))
        if norm > 1e-4:
            return away / norm

    atom = mol.GetAtomWithIdx(atom_idx)
    nbr_angles: list[float] = []
    v_in = np.zeros(2, dtype=float)
    for nbr in atom.GetNeighbors():
        vec = coords[nbr.GetIdx()] - p_ref
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            v_in += vec / norm
            nbr_angles.append(math.atan2(float(vec[1]), float(vec[0])))
    if float(np.linalg.norm(v_in)) > 0.15:
        return -v_in / float(np.linalg.norm(v_in))

    # For symmetric 3+ coordinate centers (e.g. Et3N), bisect the largest angular gap
    if len(nbr_angles) >= 2:
        nbr_angles.sort()
        best_mid = 0.0
        best_gap = -1.0
        for i in range(len(nbr_angles)):
            a1 = nbr_angles[i]
            a2 = nbr_angles[(i + 1) % len(nbr_angles)]
            gap = (a2 - a1) if i + 1 < len(nbr_angles) else (a2 + 2 * math.pi - a1)
            if gap > best_gap:
                best_gap = gap
                best_mid = a1 + 0.5 * gap
        return np.array([math.cos(best_mid), math.sin(best_mid)], dtype=float)

    centroid = np.mean(coords, axis=0)
    fallback = p_ref - centroid
    norm_f = float(np.linalg.norm(fallback))
    if norm_f > 1e-4:
        return fallback / norm_f
    return np.array([-1.0, 0.0], dtype=float)


def _rotate_2d(vec: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c], dtype=float)


def _extract_fragments_with_maps(
    display_mol: Chem.Mol,
    idx_to_map: dict[int, int],
) -> list[tuple[Chem.Mol, dict[int, int]]]:
    """Split display_mol into fragments while keeping each atom's original map lookup."""
    frags_indices = Chem.GetMolFrags(display_mol, asMols=False, sanitizeFrags=False)
    frags_mols = Chem.GetMolFrags(display_mol, asMols=True, sanitizeFrags=False)
    out: list[tuple[Chem.Mol, dict[int, int]]] = []
    for atom_indices, fmol in zip(frags_indices, frags_mols):
        f_idx_to_map: dict[int, int] = {}
        for local_i, global_i in enumerate(atom_indices):
            if global_i in idx_to_map:
                f_idx_to_map[local_i] = idx_to_map[global_i]
        out.append((fmol, f_idx_to_map))
    return out


def _intermolecular_links(
    anchor_maps: set[int],
    frag_maps: set[int],
    arrows: list[ArrowSpec],
) -> list[tuple[int, int]]:
    """Return list of (anchor_map, frag_map) pairs connected by intermolecular arrows."""
    links: list[tuple[int, int]] = []
    for arrow in arrows:
        s_maps = set(arrow.source.referenced_maps())
        t_maps = set(arrow.target.referenced_maps())
        if arrow.forming_bond_pivot is not None:
            # Bond-to-external-atom: pivot is the forming atom on the source side
            if arrow.source.kind == "bond" and arrow.target.kind == "atom":
                s_maps = {arrow.forming_bond_pivot}
        if (s_maps & frag_maps) and (t_maps & anchor_maps):
            f_m = next(iter(s_maps & frag_maps))
            a_m = next(iter(t_maps & anchor_maps))
            links.append((a_m, f_m))
        elif (s_maps & anchor_maps) and (t_maps & frag_maps):
            a_m = next(iter(s_maps & anchor_maps))
            f_m = next(iter(t_maps & frag_maps))
            links.append((a_m, f_m))
    return links


def _leaving_group_map_on_anchor(
    anchor_maps: set[int],
    anchor_target_map: int,
    arrows: list[ArrowSpec],
) -> int | None:
    """Detect if a bond from anchor_target_map cleaves in this step (for SN2 backside docking)."""
    for arrow in arrows:
        if arrow.source.kind == "bond" and arrow.source.bond is not None:
            u, v = arrow.source.bond
            if anchor_target_map in (u, v) and u in anchor_maps and v in anchor_maps:
                other = v if u == anchor_target_map else u
                if arrow.target.kind == "atom" and arrow.target.atom == other:
                    return other
    return None


def _generate_frag_poses(
    frag: Chem.Mol,
    frag_map_to_idx: dict[int, int],
    anchor: Chem.Mol,
    anchor_coords: np.ndarray,
    anchor_map_to_idx: dict[int, int],
    links: list[tuple[int, int]],
    arrows: list[ArrowSpec],
    placed_coords: np.ndarray,
    l_bond: float,
    max_poses: int = 8,
) -> list[np.ndarray]:
    """Generate collision-free candidate 2D coordinate arrays for an attacking reagent."""
    frag_coords = _mol_coords_2d(frag)

    # Special case: cycloaddition / two simultaneous intermolecular bonds
    # Covers both [4+2]/[2+2] (a1 != a2 and f1 != f2) and [2+1] cheletropic additions
    # such as peroxyacid epoxidation or carbene cyclopropanation (a1 == a2 or f1 == f2).
    if len(links) >= 2:
        (a1, f1), (a2, f2) = links[0], links[1]
        if a1 != a2 and f1 != f2:
            pa1 = anchor_coords[anchor_map_to_idx[a1]]
            pa2 = anchor_coords[anchor_map_to_idx[a2]]
            pf1 = frag_coords[frag_map_to_idx[f1]]
            pf2 = frag_coords[frag_map_to_idx[f2]]
            a_mid = 0.5 * (pa1 + pa2)
            a_cent = np.mean(anchor_coords, axis=0)
            u_out = a_mid - a_cent
            if float(np.linalg.norm(u_out)) < 1e-4:
                perp = pa2 - pa1
                u_out = np.array([-perp[1], perp[0]], dtype=float)
            u_out /= float(np.linalg.norm(u_out))

            # Rigidly orient (pf1, pf2) parallel to (pa1, pa2) — never flip by pi!
            v_a = pa2 - pa1
            v_f = pf2 - pf1
            ang_a = math.atan2(v_a[1], v_a[0])
            ang_f = math.atan2(v_f[1], v_f[0])
            theta = ang_a - ang_f
            r_mat = np.array(
                [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
                dtype=float,
            )
            f_mid = 0.5 * (pf1 + pf2)
            poses: list[np.ndarray] = []
            for min_clr in (1.05, 0.85, 0.72):
                for df in (1.70, 1.95, 2.20, 2.50, 2.80, 3.00):
                    for tilt in (0.0, 0.16, -0.16):
                        t_ang = theta + tilt
                        r_try = np.array(
                            [[math.cos(t_ang), -math.sin(t_ang)], [math.sin(t_ang), math.cos(t_ang)]],
                            dtype=float,
                        )
                        rot_coords = (frag_coords - f_mid) @ r_try.T
                        for side_u in (u_out, -u_out):
                            cand = rot_coords + (a_mid + df * l_bond * side_u)
                            dists = np.linalg.norm(cand[:, None, :] - placed_coords[None, :, :], axis=-1)
                            if float(np.min(dists)) >= min_clr * l_bond:
                                poses.append(cand)
                                if len(poses) >= max_poses:
                                    return poses
                if poses:
                    return poses
        elif a1 != a2 and f1 == f2:
            # Single fragment atom f1 interacting with two anchor atoms (a1, a2)
            pa1 = anchor_coords[anchor_map_to_idx[a1]]
            pa2 = anchor_coords[anchor_map_to_idx[a2]]
            pf = frag_coords[frag_map_to_idx[f1]]
            a_mid = 0.5 * (pa1 + pa2)
            a_cent = np.mean(anchor_coords, axis=0)
            u_out = a_mid - a_cent
            if float(np.linalg.norm(u_out)) < 1e-4:
                perp = pa2 - pa1
                u_out = np.array([-perp[1], perp[0]], dtype=float)
            u_out /= float(np.linalg.norm(u_out))
            base_tail_ang = 0.0
            if frag.GetNumAtoms() > 1:
                u_f_open = _outward_open_normal(frag, frag_coords, frag_map_to_idx[f1])
                base_tail_ang = math.atan2(-u_f_open[1], -u_f_open[0])
            poses = []
            for min_clr in (1.05, 0.82):
                for df in (1.75, 2.05, 2.35, 2.65):
                    for side_u in (u_out, -u_out):
                        for d_theta in (0.0, math.pi / 6, -math.pi / 6):
                            rot_u = _rotate_2d(side_u, d_theta)
                            angle = math.atan2(rot_u[1], rot_u[0]) - base_tail_ang if frag.GetNumAtoms() > 1 else 0.0
                            r_mat = np.array(
                                [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
                                dtype=float,
                            )
                            cand = (frag_coords - pf) @ r_mat.T + (a_mid + df * l_bond * rot_u)
                            dists = np.linalg.norm(cand[:, None, :] - placed_coords[None, :, :], axis=-1)
                            if float(np.min(dists)) >= min_clr * l_bond:
                                poses.append(cand)
                                if len(poses) >= max_poses:
                                    return poses
                if poses:
                    return poses
        elif a1 == a2 and f1 != f2:
            # [2+1] cheletropic docking: single anchor atom a1 (e.g. peroxyacid O:7) forms two bonds
            # to (f1, f2) (e.g. alkene C1=C2). Dock (pf1, pf2) side-on (perpendicular to approach ray).
            pa = anchor_coords[anchor_map_to_idx[a1]]
            pf1 = frag_coords[frag_map_to_idx[f1]]
            pf2 = frag_coords[frag_map_to_idx[f2]]
            f_mid = 0.5 * (pf1 + pf2)
            v_f = pf2 - pf1
            ang_f = math.atan2(v_f[1], v_f[0])
            u_open = _outward_open_normal(anchor, anchor_coords, anchor_map_to_idx[a1])
            poses = []
            for df in (1.85, 2.15, 2.45):
                for d_theta in (0.0, math.pi / 3, -math.pi / 3, math.pi / 2, -math.pi / 2, 2 * math.pi / 3, -2 * math.pi / 3, math.pi):
                    rot_u = _rotate_2d(u_open, d_theta)
                    # Orient (pf1, pf2) perpendicular to rot_u so C1 and C2 are equidistant from pa
                    perp_ang = math.atan2(rot_u[1], rot_u[0]) + math.pi / 2
                    theta = perp_ang - ang_f
                    r_mat = np.array(
                        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
                        dtype=float,
                    )
                    cand = (frag_coords - f_mid) @ r_mat.T + (pa + df * l_bond * rot_u)
                    dists = np.linalg.norm(cand[:, None, :] - placed_coords[None, :, :], axis=-1)
                    if float(np.min(dists)) >= 1.15 * l_bond:
                        poses.append(cand)
                        if len(poses) >= max_poses:
                            return poses
            if poses:
                return poses

    # Single-site docking
    a_map, f_map = links[0]
    a_idx = anchor_map_to_idx[a_map]
    f_idx = frag_map_to_idx[f_map]
    p_sink = anchor_coords[a_idx]
    p_src_orig = frag_coords[f_idx]
    # Orient the fragment's local open reactive face (e.g. Et3N lone-pair gap) directly toward p_sink
    if frag.GetNumAtoms() > 1:
        u_f_open = _outward_open_normal(frag, frag_coords, f_idx)
        # -u_f_open is the "tail" direction opposite the reactive face
        base_tail_ang = math.atan2(-u_f_open[1], -u_f_open[0])
    else:
        base_tail_ang = 0.0

    lg_map = _leaving_group_map_on_anchor(set(anchor_map_to_idx.keys()), a_map, arrows)
    lg_idx = anchor_map_to_idx.get(lg_map) if lg_map is not None else None
    u_open = _outward_open_normal(anchor, anchor_coords, a_idx, preferred_away_from_idx=lg_idx)

    poses = []
    angle_offsets = [
        0.0,
        math.pi / 6,
        -math.pi / 6,
        math.pi / 3,
        -math.pi / 3,
        math.pi / 2,
        -math.pi / 2,
        2 * math.pi / 3,
        -2 * math.pi / 3,
        math.pi,
    ]
    for dist_factor in (1.95, 2.15, 2.45, 2.75, 2.95):
        for d_theta in angle_offsets:
            rot_u = _rotate_2d(u_open, d_theta)
            target_p_src = p_sink + (dist_factor * l_bond) * rot_u
            angle = math.atan2(rot_u[1], rot_u[0]) - base_tail_ang if frag.GetNumAtoms() > 1 else 0.0
            r_mat = np.array(
                [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
                dtype=float,
            )
            cand = (frag_coords - p_src_orig) @ r_mat.T + target_p_src
            dists = np.linalg.norm(cand[:, None, :] - placed_coords[None, :, :], axis=-1)
            if float(np.min(dists)) >= 1.25 * l_bond:
                poses.append(cand)
                if len(poses) >= max_poses:
                    return poses

    # Bulky-on-bulky spin & relaxed clearance fallback (keeps span <= 3.5 * L_bond)
    if not poses:
        for dist_factor in (1.85, 2.10, 2.40, 2.75, 2.98):
            for d_theta in angle_offsets:
                rot_u = _rotate_2d(u_open, d_theta)
                target_p_src = p_sink + (dist_factor * l_bond) * rot_u
                for spin in (0.0, math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2, math.pi):
                    angle = math.atan2(rot_u[1], rot_u[0]) - base_tail_ang + spin
                    r_mat = np.array(
                        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
                        dtype=float,
                    )
                    cand = (frag_coords - p_src_orig) @ r_mat.T + target_p_src
                    dists = np.linalg.norm(cand[:, None, :] - placed_coords[None, :, :], axis=-1)
                    if float(np.min(dists)) >= 0.90 * l_bond:
                        poses.append(cand)
                        if len(poses) >= max_poses:
                            return poses
    return poses


def _place_spectator_to_right(
    frag: Chem.Mol,
    placed_coords: np.ndarray,
    l_bond: float,
) -> np.ndarray:
    """Place a disconnected spectator/byproduct fragment cleanly to the right."""
    coords = _mol_coords_2d(frag)
    f_min_x = float(np.min(coords[:, 0]))
    f_mid_y = 0.5 * (float(np.min(coords[:, 1])) + float(np.max(coords[:, 1])))
    p_max_x = float(np.max(placed_coords[:, 0]))
    p_mid_y = 0.5 * (float(np.min(placed_coords[:, 1])) + float(np.max(placed_coords[:, 1])))
    gap = 2.35 * l_bond
    shift = np.array([p_max_x + gap - f_min_x, p_mid_y - f_mid_y], dtype=float)
    return coords + shift


def build_panel_layouts(
    smiles: str,
    arrows: list[ArrowSpec],
    *,
    prev_coords_by_map: dict[int, np.ndarray] | None = None,
    ref_mol: Chem.Mol | None = None,
    show_atom_maps: bool = False,
    dock_reagents: bool = True,
    max_poses: int = 12,
    unlocked_maps: set[int] | None = None,
    kabsch_only: bool = False,
) -> tuple[list[PreparedPanelLayout], dict[int, np.ndarray]]:
    """Build candidate unified CombineMols layouts for one panel (reactants or products).

    Returns ``(candidate_layouts, anchor_coords_by_map)``.
    """
    active_maps = _active_maps_from_arrows(arrows)
    display_mol, _, idx_to_map = prepare_display_mol(
        smiles, active_maps, show_atom_maps=show_atom_maps
    )
    fragments = _extract_fragments_with_maps(display_mol, idx_to_map)

    if not fragments:
        raise ValueError(f"No molecular fragments found in SMILES: {smiles!r}")

    # Pick anchor fragment: largest overlap with prev_coords_by_map, tie-break by heavy atom count
    def anchor_score(item: tuple[int, tuple[Chem.Mol, dict[int, int]]]) -> tuple[int, int, int]:
        _, (fmol, f_idx_to_map) = item
        shared_cnt = (
            sum(1 for m in f_idx_to_map.values() if prev_coords_by_map and m in prev_coords_by_map)
            if prev_coords_by_map
            else 0
        )
        heavy_cnt = sum(1 for a in fmol.GetAtoms() if a.GetAtomicNum() != 1)
        return (shared_cnt, heavy_cnt, fmol.GetNumAtoms())

    anchor_i = max(enumerate(fragments), key=anchor_score)[0]
    anchor_mol, anchor_idx_to_map = fragments[anchor_i]
    anchor_map_to_idx = {m: i for i, m in anchor_idx_to_map.items()}

    # Determine reference bond length from anchor (or fallback 1.0)
    rdDepictor.SetPreferCoordGen(True)
    target_l = 1.0

    _align_fragment(
        anchor_mol,
        anchor_idx_to_map,
        prev_coords_by_map=prev_coords_by_map,
        target_l=target_l,
        ref_mol=ref_mol,
        unlocked_maps=unlocked_maps,
        kabsch_only=kabsch_only,
    )
    pre_orig_anchor_mol: Chem.Mol | None = None
    if arrows:
        _untangle_achiral_bond_shift_pivots(anchor_mol, anchor_idx_to_map, arrows)
        coords_before_preorg = _mol_coords_2d(anchor_mol).copy()
        _preorganize_intramolecular_reactive_conformation(
            anchor_mol, anchor_idx_to_map, arrows, target_l=target_l
        )
        if float(np.max(np.abs(_mol_coords_2d(anchor_mol) - coords_before_preorg))) > 1e-3:
            pre_orig_anchor_mol = Chem.Mol(anchor_mol)
            _set_mol_coords_2d(pre_orig_anchor_mol, coords_before_preorg)
    l_bond = _mean_bond_length(anchor_mol, default=1.0)
    anchor_coords = _mol_coords_2d(anchor_mol)
    anchor_coords_by_map = {
        m: anchor_coords[i].copy() for i, m in anchor_idx_to_map.items()
    }

    # Lay out remaining fragments
    others = [frag for j, frag in enumerate(fragments) if j != anchor_i]
    for omol, _ in others:
        _safe_compute_2d_coords(omol)
        try:
            if omol.GetNumAtoms() > 1:
                rdDepictor.StraightenDepiction(omol)
        except Exception:
            pass
        _normalize_bond_scale(omol, l_bond)

    # Separate docked interacting reagents from passive spectators/byproducts
    docked_candidates_per_frag: list[list[np.ndarray]] = []
    docked_indices: list[int] = []
    spectator_indices: list[int] = []

    anchor_maps = set(anchor_map_to_idx.keys())
    placed_for_dock = anchor_coords.copy()
    for k, (omol, o_idx_to_map) in enumerate(others):
        o_map_to_idx = {m: i for i, m in o_idx_to_map.items()}
        links = _intermolecular_links(anchor_maps, set(o_map_to_idx.keys()), arrows) if dock_reagents else []
        if links:
            poses = _generate_frag_poses(
                omol,
                o_map_to_idx,
                anchor_mol,
                anchor_coords,
                anchor_map_to_idx,
                links,
                arrows,
                placed_for_dock,
                l_bond,
                max_poses=max_poses,
            )
            docked_indices.append(k)
            chosen_poses = poses if poses else [_place_spectator_to_right(omol, placed_for_dock, l_bond)]
            docked_candidates_per_frag.append(chosen_poses)
            placed_for_dock = np.vstack([placed_for_dock, chosen_poses[0]])
        else:
            spectator_indices.append(k)

    # Also dock any remaining fragment that reacts with an already-docked reagent (3-component step)
    if dock_reagents and spectator_indices and docked_indices:
        still_spectators: list[int] = []
        for k in spectator_indices:
            omol, o_idx_to_map = others[k]
            o_map_to_idx = {m: i for i, m in o_idx_to_map.items()}
            docked_hit = False
            for di, dk in enumerate(docked_indices):
                dmol, d_idx_to_map = others[dk]
                d_map_to_idx = {m: i for i, m in d_idx_to_map.items()}
                d_links = _intermolecular_links(set(d_map_to_idx.keys()), set(o_map_to_idx.keys()), arrows)
                if d_links:
                    d_coords = docked_candidates_per_frag[di][0]
                    poses = _generate_frag_poses(
                        omol,
                        o_map_to_idx,
                        dmol,
                        d_coords,
                        d_map_to_idx,
                        d_links,
                        arrows,
                        placed_for_dock,
                        l_bond,
                        max_poses=max_poses,
                    )
                    if poses:
                        docked_indices.append(k)
                        docked_candidates_per_frag.append(poses)
                        placed_for_dock = np.vstack([placed_for_dock, poses[0]])
                        docked_hit = True
                        break
            if not docked_hit:
                still_spectators.append(k)
        spectator_indices = still_spectators

    # Assemble candidate pose tuples (usually 0 or 1 docked reagent; if >1, vary primary reagent poses)
    if not docked_candidates_per_frag:
        pose_combos = [[]]
    elif len(docked_candidates_per_frag) == 1:
        pose_combos = [[p] for p in docked_candidates_per_frag[0]]
    else:
        primary_poses = docked_candidates_per_frag[0]
        pose_combos = []
        for p0 in primary_poses[:max_poses]:
            combo = [p0]
            for extra_list in docked_candidates_per_frag[1:]:
                combo.append(extra_list[0])
            pose_combos.append(combo)

    layouts: list[PreparedPanelLayout] = []
    for rank, combo in enumerate(pose_combos):
        # Build combined molecule in deterministic order: anchor + others
        combined = Chem.Mol(anchor_mol)
        global_map_to_idx = dict(anchor_map_to_idx)
        frag_atom_lists: list[list[int]] = [list(range(anchor_mol.GetNumAtoms()))]
        placed_coords = anchor_coords.copy()

        docked_pos_lookup = {
            docked_indices[di]: combo[di] for di in range(len(docked_indices))
        }
        # Pre-include all docked fragment coordinates in placed_coords so spectators
        # placed via _place_spectator_to_right never overlap a docked reagent.
        for di_k in sorted(docked_pos_lookup.keys()):
            placed_coords = np.vstack([placed_coords, docked_pos_lookup[di_k]])

        for k, (omol, o_idx_to_map) in enumerate(others):
            omol_copy = Chem.Mol(omol)
            if k in docked_pos_lookup:
                new_coords = docked_pos_lookup[k]
            else:
                new_coords = _place_spectator_to_right(omol_copy, placed_coords, l_bond)
                placed_coords = np.vstack([placed_coords, new_coords])
            _set_mol_coords_2d(omol_copy, new_coords)

            offset = combined.GetNumAtoms()
            combined = Chem.CombineMols(combined, omol_copy)
            f_indices = list(range(offset, combined.GetNumAtoms()))
            frag_atom_lists.append(f_indices)
            for local_i, m in o_idx_to_map.items():
                global_map_to_idx[m] = offset + local_i

        global_idx_to_map = {idx: m for m, idx in global_map_to_idx.items()}
        layouts.append(
            PreparedPanelLayout(
                combined_mol=combined,
                map_to_idx=global_map_to_idx,
                idx_to_map=global_idx_to_map,
                bond_length_chem=l_bond,
                fragment_atom_indices=frag_atom_lists,
                pose_rank=rank,
            )
        )

    # Fallback conformer A: original un-preorganized CoordGen anchor (if preorganization moved atoms and caused a tight collision)
    if pre_orig_anchor_mol is not None:
        try:
            orig_l = _mean_bond_length(pre_orig_anchor_mol, default=1.0)
            orig_anchor_coords = _mol_coords_2d(pre_orig_anchor_mol)
            orig_combined = Chem.Mol(pre_orig_anchor_mol)
            orig_map_to_idx = dict(anchor_map_to_idx)
            orig_frag_lists: list[list[int]] = [list(range(pre_orig_anchor_mol.GetNumAtoms()))]
            orig_placed = orig_anchor_coords.copy()
            for k, (omol, o_idx_to_map) in enumerate(others):
                omol_copy = Chem.Mol(omol)
                o_map_to_idx = {m: i for i, m in o_idx_to_map.items()}
                links = _intermolecular_links(anchor_maps, set(o_map_to_idx.keys()), arrows) if dock_reagents else []
                if links:
                    orig_poses = _generate_frag_poses(
                        omol_copy,
                        o_map_to_idx,
                        pre_orig_anchor_mol,
                        orig_anchor_coords,
                        anchor_map_to_idx,
                        links,
                        arrows,
                        orig_placed,
                        orig_l,
                        max_poses=2,
                    )
                    new_c = orig_poses[0] if orig_poses else _place_spectator_to_right(omol_copy, orig_placed, orig_l)
                else:
                    new_c = _place_spectator_to_right(omol_copy, orig_placed, orig_l)
                orig_placed = np.vstack([orig_placed, new_c])
                _set_mol_coords_2d(omol_copy, new_c)
                offset = orig_combined.GetNumAtoms()
                orig_combined = Chem.CombineMols(orig_combined, omol_copy)
                orig_frag_lists.append(list(range(offset, orig_combined.GetNumAtoms())))
                for local_i, m in o_idx_to_map.items():
                    orig_map_to_idx[m] = offset + local_i
            layouts.append(
                PreparedPanelLayout(
                    combined_mol=orig_combined,
                    map_to_idx=orig_map_to_idx,
                    idx_to_map={idx: m for m, idx in orig_map_to_idx.items()},
                    bond_length_chem=orig_l,
                    fragment_atom_indices=orig_frag_lists,
                    pose_rank=len(layouts),
                )
            )
        except Exception:
            pass

    # Low-priority fallback conformer B: native RDKit 2D layout (SetPreferCoordGen(False))
    # Only evaluated by solve_panel_arrows_with_backtracking when every primary pose is blocked.
    if arrows and anchor_mol.GetNumAtoms() >= 4:
        try:
            alt_anchor = Chem.Mol(anchor_mol)
            rdDepictor.SetPreferCoordGen(False)
            rdDepictor.Compute2DCoords(alt_anchor, clearConfs=True)
            rdDepictor.SetPreferCoordGen(True)
            _normalize_bond_scale(alt_anchor, target_l)
            if _geometry_sane(alt_anchor, target_l):
                _untangle_achiral_bond_shift_pivots(alt_anchor, anchor_idx_to_map, arrows)
                _preorganize_intramolecular_reactive_conformation(
                    alt_anchor, anchor_idx_to_map, arrows, target_l=target_l
                )
                alt_l = _mean_bond_length(alt_anchor, default=1.0)
                alt_anchor_coords = _mol_coords_2d(alt_anchor)
                # Build up to 4 docked poses on the native RDKit fallback conformer to rescue bulky intermolecular collisions
                alt_docked_lists: list[tuple[int, list[np.ndarray]]] = []
                alt_placed_seed = alt_anchor_coords.copy()
                for k, (omol, o_idx_to_map) in enumerate(others):
                    o_map_to_idx = {m: i for i, m in o_idx_to_map.items()}
                    links = _intermolecular_links(anchor_maps, set(o_map_to_idx.keys()), arrows) if dock_reagents else []
                    if links:
                        alt_poses = _generate_frag_poses(
                            Chem.Mol(omol),
                            o_map_to_idx,
                            alt_anchor,
                            alt_anchor_coords,
                            anchor_map_to_idx,
                            links,
                            arrows,
                            alt_placed_seed,
                            alt_l,
                            max_poses=4,
                        )
                        if alt_poses:
                            alt_docked_lists.append((k, alt_poses))
                            alt_placed_seed = np.vstack([alt_placed_seed, alt_poses[0]])
                n_alt_variants = min(4, len(alt_docked_lists[0][1])) if alt_docked_lists else 1
                for alt_v in range(n_alt_variants):
                    alt_combined = Chem.Mol(alt_anchor)
                    alt_map_to_idx = dict(anchor_map_to_idx)
                    alt_frag_lists: list[list[int]] = [list(range(alt_anchor.GetNumAtoms()))]
                    alt_placed = alt_anchor_coords.copy()
                    alt_pick: dict[int, np.ndarray] = {}
                    for di_i, (dk, dposes) in enumerate(alt_docked_lists):
                        chosen_p = dposes[alt_v] if (di_i == 0 and alt_v < len(dposes)) else dposes[0]
                        alt_pick[dk] = chosen_p
                        alt_placed = np.vstack([alt_placed, chosen_p])
                    for k, (omol, o_idx_to_map) in enumerate(others):
                        omol_copy = Chem.Mol(omol)
                        if k in alt_pick:
                            new_c = alt_pick[k]
                        else:
                            new_c = _place_spectator_to_right(omol_copy, alt_placed, alt_l)
                            alt_placed = np.vstack([alt_placed, new_c])
                        _set_mol_coords_2d(omol_copy, new_c)
                        offset = alt_combined.GetNumAtoms()
                        alt_combined = Chem.CombineMols(alt_combined, omol_copy)
                        alt_frag_lists.append(list(range(offset, alt_combined.GetNumAtoms())))
                        for local_i, m in o_idx_to_map.items():
                            alt_map_to_idx[m] = offset + local_i
                    layouts.append(
                        PreparedPanelLayout(
                            combined_mol=alt_combined,
                            map_to_idx=alt_map_to_idx,
                            idx_to_map={idx: m for m, idx in alt_map_to_idx.items()},
                            bond_length_chem=alt_l,
                            fragment_atom_indices=alt_frag_lists,
                            pose_rank=len(layouts),
                        )
                    )
        except Exception:
            rdDepictor.SetPreferCoordGen(True)

    return layouts, anchor_coords_by_map
