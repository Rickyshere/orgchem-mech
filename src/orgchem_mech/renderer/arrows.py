"""SVG-aware lone-pair / radical dot placement and collision-free cubic Bezier arrow solver."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D

from ..chem.synkit_adapter import (
    estimate_available_lone_pairs,
    estimate_lone_pairs,
    is_singlet_sextet_diradical,
)
from ..errors import (
    ERR_ARROW_COLLISION_BLOCKED,
    ERR_ARROW_SPAN_EXCEEDED,
    ERR_HIDDEN_LONE_PAIR_SOURCE,
)
from ..schema import ArrowSpec, Diagnostic, LonePairDisplay
from .layout import PreparedPanelLayout
from .svg_geometry import (
    SvgSceneGeometry,
    point_to_box_dist,
    ray_exit_bbox_distance,
    relocate_colliding_charges,
    segment_to_box_dist,
    segment_to_segment_dist,
    segments_intersect,
)


@dataclass
class SolvedPanelOverlay:
    """Solved SVG overlay elements and geometric diagnostics for one panel."""

    width: int
    height: int
    rdkit_svg: str
    overlay_svg: str
    bond_length_svg: float
    arrow_spans_in_bond_lengths: dict[str, float] = field(default_factory=dict)
    collision_free: bool = True
    blocked_for_publication: bool = False
    diagnostics: list[Diagnostic] = field(default_factory=list)
    used_pose_rank: int = 0
    fragment_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class _ElectronAnchor:
    """One candidate collision-free placement for lone-pair (2 dots) or radical (1 dot)."""

    atom_idx: int
    kind: str  # "lone_pair" | "radical"
    center: np.ndarray
    u_dir: np.ndarray
    dots: list[np.ndarray]
    color: str
    radius: float
    base_cost: float


@dataclass
class _SolvedArrowCandidate:
    """One fully collision-checked candidate cubic Bezier arrow trajectory."""

    arrow: ArrowSpec
    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray
    sign: float
    samples: np.ndarray  # (K, 2), t in [0.0, 1.0]
    head_pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # (p3, w_l, w_mid, w_r)
    head_segs: list[tuple[np.ndarray, np.ndarray]]
    anchor: _ElectronAnchor | None
    cost: float
    tier: int
    arch_h: float = 0.0


def point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Minimum Euclidean distance from point ``p`` to segment ``ab``."""
    px, py = float(p[0]), float(p[1])
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom < 1e-8:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def _prepare_mol_keeping_coords(mol: Chem.Mol) -> Chem.Mol:
    """Prepare RDKit molecule for drawing (Kekule + stereo wedges) without mutating coords."""
    work = Chem.Mol(mol)
    try:
        return rdMolDraw2D.PrepareMolForDrawing(
            work,
            kekulize=True,
            addChiralHs=False,
            wedgeBonds=True,
            forceCoords=False,
        )
    except Exception:
        try:
            return rdMolDraw2D.PrepareMolForDrawing(
                work,
                kekulize=False,
                addChiralHs=False,
                wedgeBonds=True,
                forceCoords=False,
            )
        except Exception:
            return work


def _has_tiny_methyl_fragment(
    prep_mol: Chem.Mol,
    fragment_atom_indices: list[list[int]],
) -> bool:
    """Detect small 1-2 heavy-atom species containing a methyl group (e.g. CH4, CH3Cl)."""
    for idxs in fragment_atom_indices:
        heavy = [i for i in idxs if prep_mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
        if len(heavy) <= 2:
            for hi in heavy:
                atom = prep_mol.GetAtomWithIdx(hi)
                if (
                    atom.GetAtomicNum() == 6
                    and atom.GetTotalNumHs(includeNeighbors=True) == 3
                    and atom.GetDegree() <= 2
                ):
                    return True
    return False


def _render_rdkit_panel(
    layout: PreparedPanelLayout,
    *,
    arrows: list[ArrowSpec] | None = None,
    px_per_bond: float = 38.0,
) -> tuple[
    str,
    rdMolDraw2D.MolDraw2DSVG,
    Chem.Mol,
    list[np.ndarray],
    float,
    int,
    int,
    SvgSceneGeometry,
]:
    """Render ``layout.combined_mol`` onto a unified MolDraw2DSVG canvas and relocate colliding charges."""
    prep_mol = _prepare_mol_keeping_coords(layout.combined_mol)
    arrows_list = arrows or []
    has_fishhook = any(a.kind == "fishhook_1e" for a in arrows_list)
    active_rad_idxs = {
        layout.map_to_idx[a.source.atom]
        for a in arrows_list
        if a.source.kind == "radical" and a.source.atom in layout.map_to_idx
    }
    # Keep a visual flag copy without mutating chemistry elsewhere:
    # 1) Avoid duplicate RDKit radical dot under our single red active radical dot.
    # 2) Clear spurious RDKit triplet dots on closed-shell singlet carbenes, nitrenes, and halonium ions.
    for idx in active_rad_idxs:
        prep_mol.GetAtomWithIdx(idx).SetNumRadicalElectrons(0)
    if not has_fishhook:
        for atom in prep_mol.GetAtoms():
            if is_singlet_sextet_diradical(atom):
                atom.SetNumRadicalElectrons(0)

    conf = prep_mol.GetConformer()
    chem_coords = np.array(
        [
            [float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y)]
            for i in range(prep_mol.GetNumAtoms())
        ],
        dtype=float,
    )
    l_chem = max(layout.bond_length_chem, 1e-4)
    min_x, min_y = np.min(chem_coords, axis=0)
    max_x, max_y = np.max(chem_coords, axis=0)
    mol_w = (float(max_x - min_x) / l_chem) * px_per_bond
    mol_h = (float(max_y - min_y) / l_chem) * px_per_bond
    margin = 100.0
    width = max(250, int(math.ceil(mol_w + 2 * margin)))
    height = max(200, int(math.ceil(mol_h + 2 * margin)))

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.prepareMolsBeforeDrawing = False
    opts.fixedBondLength = px_per_bond
    opts.bondLineWidth = 1.8
    opts.padding = 0.16
    opts.addStereoAnnotation = True
    if _has_tiny_methyl_fragment(prep_mol, layout.fragment_atom_indices):
        opts.explicitMethyl = True
    drawer.DrawMolecule(prep_mol)
    drawer.FinishDrawing()
    svg_text = drawer.GetDrawingText()

    atom_svg: list[np.ndarray] = []
    for i in range(prep_mol.GetNumAtoms()):
        pt = drawer.GetDrawCoords(Point2D(float(chem_coords[i, 0]), float(chem_coords[i, 1])))
        atom_svg.append(np.array([float(pt.x), float(pt.y)], dtype=float))

    bond_lengths = [
        float(np.linalg.norm(atom_svg[b.GetBeginAtomIdx()] - atom_svg[b.GetEndAtomIdx()]))
        for b in prep_mol.GetBonds()
    ]
    valid_bl = [bl for bl in bond_lengths if bl > 1.0]
    l_bond_svg = float(np.mean(valid_bl)) if valid_bl else px_per_bond

    # Relocate any formal charge (+ / -) that overlaps a bond or atom glyph
    svg_text, scene_geom = relocate_colliding_charges(svg_text, prep_mol, atom_svg, l_bond_svg)

    return svg_text, drawer, prep_mol, atom_svg, l_bond_svg, width, height, scene_geom


def _arrow_target_point_svg(
    arrow: ArrowSpec,
    map_to_idx: dict[int, int],
    atom_svg: list[np.ndarray],
    scene_geom: SvgSceneGeometry | None = None,
) -> tuple[np.ndarray, set[int]]:
    if arrow.target.kind == "atom":
        assert arrow.target.atom is not None
        idx = map_to_idx[arrow.target.atom]
        return atom_svg[idx], {idx}
    assert arrow.target.bond is not None
    u, v = arrow.target.bond
    iu, iv = map_to_idx[u], map_to_idx[v]
    if scene_geom is not None:
        return scene_geom.bond_visual_midpoint(iu, iv, atom_svg), {iu, iv}
    return 0.5 * (atom_svg[iu] + atom_svg[iv]), {iu, iv}


def _generate_electron_anchor_candidates(
    atom_idx: int,
    kind: str,  # "lone_pair" | "radical"
    prep_mol: Chem.Mol,
    atom_svg: list[np.ndarray],
    scene_geom: SvgSceneGeometry,
    l_bond_svg: float,
    color: str,
    pref_dir: np.ndarray | None,
    existing_dots: list[tuple[np.ndarray, float]],
    *,
    max_candidates: int = 6,
) -> list[_ElectronAnchor]:
    """Generate ranked collision-free lone-pair or radical dot candidates around ``atom_idx``.

    Strictly rejects any overlap with ALL rendered atom glyphs (including own H/subscript/charge
    and neighboring atoms), ALL bond strokes, and any already-placed dots.
    """
    p_atom = atom_svg[atom_idx]
    prim_box = scene_geom.primary_bbox_by_atom.get(atom_idx)
    if prim_box is not None:
        p_sym = np.array(
            [0.5 * (prim_box[0] + prim_box[2]), 0.5 * (prim_box[1] + prim_box[3])],
            dtype=float,
        )
        rx = max(4.0, 0.5 * (prim_box[2] - prim_box[0]))
        ry = max(4.0, 0.5 * (prim_box[3] - prim_box[1]))
    else:
        p_sym = p_atom.copy()
        rx, ry = 4.2, 4.2

    dot_r = 2.1 if kind == "lone_pair" else 2.6
    sep = 0.068 * l_bond_svg if kind == "lone_pair" else 0.0

    # Gather nearby obstacle boxes and bond strokes
    search_r = 2.0 * l_bond_svg
    own_primary_boxes = [
        g.as_tuple()
        for g in scene_geom.glyphs_by_atom.get(atom_idx, [])
        if g.is_primary
    ]
    other_glyph_boxes = [
        g.as_tuple()
        for g in scene_geom.glyphs
        if not (g.atom_idx == atom_idx and g.is_primary)
        and point_to_box_dist(p_sym, g.as_tuple()) < search_r
    ]
    nearby_strokes = [
        st
        for st in scene_geom.bond_strokes
        if point_to_segment_dist(p_sym, st.p1, st.p2) < search_r
    ]

    # Collect incident bond directions for sector openness scoring
    nbr_dirs: list[np.ndarray] = []
    for nbr in prep_mol.GetAtomWithIdx(atom_idx).GetNeighbors():
        v = atom_svg[nbr.GetIdx()] - p_atom
        nv = float(np.linalg.norm(v))
        if nv > 1e-4:
            nbr_dirs.append(v / nv)

    def _eval_dots(dots: list[np.ndarray]) -> tuple[float, float, float, float]:
        """Return (min_own_prim_clr, min_other_glyph_clr, min_bond_clr, min_dot_clr)."""
        min_op = float("inf")
        min_og = float("inf")
        min_b = float("inf")
        min_d = float("inf")
        for d in dots:
            for ob in own_primary_boxes:
                val = point_to_box_dist(d, ob) - dot_r
                if val < min_op:
                    min_op = val
            for og in other_glyph_boxes:
                val = point_to_box_dist(d, og) - dot_r
                if val < min_og:
                    min_og = val
            for st in nearby_strokes:
                val = point_to_segment_dist(d, st.p1, st.p2) - 0.5 * st.stroke_width - dot_r
                if val < min_b:
                    min_b = val
            for ed, er in existing_dots:
                val = float(np.linalg.norm(d - ed)) - dot_r - er
                if val < min_d:
                    min_d = val
        return min_op, min_og, min_b, min_d

    # Try strict clearances first, then slightly tighter (never overlapping!)
    tiers = [
        (1.6, 2.8, 2.6, 3.0),
        (1.0, 1.8, 1.8, 2.2),
        (0.5, 1.0, 1.0, 1.5),
    ]
    scored: list[_ElectronAnchor] = []
    for min_op_req, min_og_req, min_b_req, min_d_req in tiers:
        for pad_extra in (4.2, 5.8, 7.6, 9.8):
            for deg in range(0, 360, 10):
                ang = math.radians(deg)
                u = np.array([math.cos(ang), math.sin(ang)], dtype=float)
                n = np.array([-u[1], u[0]], dtype=float)
                # Superellipse boundary distance of primary symbol box
                r_box = ((abs(u[0]) / rx) ** 4 + (abs(u[1]) / ry) ** 4) ** (-0.25)
                center = p_sym + (r_box + pad_extra) * u
                dots = [center + sep * n, center - sep * n] if kind == "lone_pair" else [center]
                mop, mog, mb, md = _eval_dots(dots)
                if (
                    mop < min_op_req
                    or mog < min_og_req
                    or mb < min_b_req
                    or md < min_d_req
                ):
                    continue

                # Score: close to primary atom, well away from bonds & other glyphs, mild pref_dir alignment
                eff_clr = min(mog, mb, md)
                dist_pen = 0.28 * pad_extra
                clr_bonus = -0.18 * min(eff_clr, 12.0)
                # Penalize aligning straight along an incident bond and reward open bisector symmetry
                bond_align_pen = 0.0
                for nd in nbr_dirs:
                    dp = float(np.dot(u, nd))
                    if dp > 0.2:
                        bond_align_pen += 2.4 * (dp - 0.2) ** 2
                if len(nbr_dirs) >= 2:
                    v_open = -np.sum(nbr_dirs, axis=0)
                    n_open = float(np.linalg.norm(v_open))
                    if n_open > 0.2:
                        u_open = v_open / n_open
                        bond_align_pen -= 0.45 * float(np.dot(u, u_open))
                pref_pen = 0.0
                if pref_dir is not None:
                    # Prefer placing LP facing toward the target direction
                    dp_pref = float(np.dot(u, pref_dir))
                    pref_pen = 0.9 * max(0.0, -dp_pref) - 0.30 * max(0.0, dp_pref)
                cost = dist_pen + clr_bonus + bond_align_pen + pref_pen
                scored.append(
                    _ElectronAnchor(
                        atom_idx=atom_idx,
                        kind=kind,
                        center=center,
                        u_dir=u,
                        dots=dots,
                        color=color,
                        radius=dot_r,
                        base_cost=cost,
                    )
                )
        if scored:
            break

    if not scored:
        # Absolute fallback: pick the angle maximizing minimum clearance
        best_cand: _ElectronAnchor | None = None
        best_min_clr = -1e9
        for pad_extra in (5.0, 7.5, 10.5):
            for deg in range(0, 360, 15):
                ang = math.radians(deg)
                u = np.array([math.cos(ang), math.sin(ang)], dtype=float)
                n = np.array([-u[1], u[0]], dtype=float)
                r_box = ((abs(u[0]) / rx) ** 4 + (abs(u[1]) / ry) ** 4) ** (-0.25)
                center = p_sym + (r_box + pad_extra) * u
                dots = [center + sep * n, center - sep * n] if kind == "lone_pair" else [center]
                mop, mog, mb, md = _eval_dots(dots)
                mc = min(mop, mog, mb, md)
                if mc > best_min_clr:
                    best_min_clr = mc
                    best_cand = _ElectronAnchor(
                        atom_idx=atom_idx,
                        kind=kind,
                        center=center,
                        u_dir=u,
                        dots=dots,
                        color=color,
                        radius=dot_r,
                        base_cost=10.0,
                    )
        return [best_cand] if best_cand is not None else []

    # Select diverse top-K angularly separated candidates (min ~35 deg apart)
    scored.sort(key=lambda c: c.base_cost)
    selected: list[_ElectronAnchor] = []
    for cand in scored:
        if all(float(np.dot(cand.u_dir, prev.u_dir)) < math.cos(math.radians(35.0)) for prev in selected):
            selected.append(cand)
            if len(selected) >= max_candidates:
                break
    return selected


def _render_electron_anchor_svg(anchor: _ElectronAnchor) -> str:
    return "".join(
        f'<circle cx="{d[0]:.2f}" cy="{d[1]:.2f}" r="{anchor.radius:.1f}" fill="{anchor.color}"/>'
        for d in anchor.dots
    )


def _compute_arrowhead(
    p2: np.ndarray,
    p3: np.ndarray,
    e_para: np.ndarray,
    e_perp: np.ndarray,
    sign: float,
    l_bond_svg: float,
    kind: str,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    t_tip = p3 - p2
    t_norm = float(np.linalg.norm(t_tip))
    t_tip = t_tip / t_norm if t_norm > 1e-6 else e_para
    n_tip = np.array([-t_tip[1], t_tip[0]], dtype=float)

    l_head = 0.22 * l_bond_svg
    w_head = 0.11 * l_bond_svg
    w_l = p3 - l_head * t_tip + w_head * n_tip
    w_r = p3 - l_head * t_tip - w_head * n_tip
    w_mid = p3 - 0.72 * l_head * t_tip

    if kind == "fishhook_1e":
        wing = w_l if float(np.dot(w_l - p3, sign * e_perp)) > 0 else w_r
        segs = [(p3, wing), (wing, w_mid), (w_mid, p3)]
    else:
        segs = [(p3, w_l), (p3, w_r), (w_l, w_r)]
    return (p3, w_l, w_mid, w_r), segs


def _arrows_collide(
    cand: _SolvedArrowCandidate,
    prev: _SolvedArrowCandidate,
    min_arrow_clr: float,
) -> bool:
    """Exact collision & crossing test between two arrows (full shafts + arrowheads)."""
    same_fishhook_target = (
        cand.arrow.kind == "fishhook_1e"
        and prev.arrow.kind == "fishhook_1e"
        and cand.arrow.target.kind == "bond"
        and prev.arrow.target.kind == "bond"
        and cand.arrow.target.bond is not None
        and prev.arrow.target.bond is not None
        and set(cand.arrow.target.bond) == set(prev.arrow.target.bond)
    )

    s1 = cand.samples[:-4] if same_fishhook_target else cand.samples
    s2 = prev.samples[:-4] if same_fishhook_target else prev.samples

    # Fast bounding-box reject covering BOTH shaft and arrowhead
    p1_min_x = min(float(np.min(s1[:, 0])), min(float(p[0]) for p in cand.head_pts))
    p1_max_x = max(float(np.max(s1[:, 0])), max(float(p[0]) for p in cand.head_pts))
    p1_min_y = min(float(np.min(s1[:, 1])), min(float(p[1]) for p in cand.head_pts))
    p1_max_y = max(float(np.max(s1[:, 1])), max(float(p[1]) for p in cand.head_pts))
    p2_min_x = min(float(np.min(s2[:, 0])), min(float(p[0]) for p in prev.head_pts))
    p2_max_x = max(float(np.max(s2[:, 0])), max(float(p[0]) for p in prev.head_pts))
    p2_min_y = min(float(np.min(s2[:, 1])), min(float(p[1]) for p in prev.head_pts))
    p2_max_y = max(float(np.max(s2[:, 1])), max(float(p[1]) for p in prev.head_pts))
    if (
        p1_max_x + min_arrow_clr < p2_min_x
        or p2_max_x + min_arrow_clr < p1_min_x
        or p1_max_y + min_arrow_clr < p2_min_y
        or p2_max_y + min_arrow_clr < p1_min_y
    ):
        return False

    # Vectorized point-to-point distance check first
    d_pp = np.linalg.norm(s1[:, None, :] - s2[None, :, :], axis=-1)
    if float(np.min(d_pp)) < min_arrow_clr:
        return True

    # Exact polyline segment-segment intersection check (eliminates X-crossings between samples!)
    n1 = len(s1) - 1
    n2 = len(s2) - 1
    for i in range(n1):
        a1, a2 = s1[i], s1[i + 1]
        for j in range(n2):
            if segments_intersect(a1, a2, s2[j], s2[j + 1]):
                return True

    if same_fishhook_target:
        return False

    # Arrowhead edges vs other arrow's shaft and arrowhead
    for h1_a, h1_b in cand.head_segs:
        for j in range(n2):
            if segment_to_segment_dist(h1_a, h1_b, s2[j], s2[j + 1]) < min_arrow_clr * 0.78:
                return True
        for h2_a, h2_b in prev.head_segs:
            if segment_to_segment_dist(h1_a, h1_b, h2_a, h2_b) < min_arrow_clr * 0.78:
                return True

    for h2_a, h2_b in prev.head_segs:
        for i in range(n1):
            if segment_to_segment_dist(s1[i], s1[i + 1], h2_a, h2_b) < min_arrow_clr * 0.78:
                return True

    return False


def _build_arrow_candidates(
    arrow: ArrowSpec,
    prep_mol: Chem.Mol,
    map_to_idx: dict[int, int],
    atom_svg: list[np.ndarray],
    scene_geom: SvgSceneGeometry,
    l_bond_svg: float,
    ring_obstacles: list[tuple[np.ndarray, float]],
    anchor_options: list[_ElectronAnchor | None],
    other_dots: list[tuple[int, list[np.ndarray], float]],
    preferred_sign: float | None,
    shared_bond_source_count: int,
) -> tuple[float, list[_SolvedArrowCandidate]]:
    """Build and strictly filter all valid cubic Bezier candidates for one arrow."""
    involved: set[int] = set()
    src_bond_pair: tuple[int, int] | None = None
    tgt_bond_pair: tuple[int, int] | None = None
    src_atom_idx: int | None = None
    tgt_atom_idx: int | None = None

    if arrow.source.kind == "bond":
        su, sv = arrow.source.bond  # type: ignore[misc]
        isu, isv = map_to_idx[su], map_to_idx[sv]
        involved.update([isu, isv])
        src_bond_pair = (isu, isv)
        base_start = scene_geom.bond_visual_midpoint(isu, isv, atom_svg)
    else:
        src_atom_idx = map_to_idx[arrow.source.atom]  # type: ignore[index]
        involved.add(src_atom_idx)
        base_start = atom_svg[src_atom_idx]

    if arrow.target.kind == "bond":
        tu, tv = arrow.target.bond  # type: ignore[misc]
        itu, itv = map_to_idx[tu], map_to_idx[tv]
        involved.update([itu, itv])
        tgt_bond_pair = (itu, itv)
        base_end = scene_geom.bond_visual_midpoint(itu, itv, atom_svg)
    else:
        tgt_atom_idx = map_to_idx[arrow.target.atom]  # type: ignore[index]
        involved.add(tgt_atom_idx)
        base_end = atom_svg[tgt_atom_idx]

    nominal_span = float(np.linalg.norm(base_end - base_start))
    if nominal_span > 3.5 * l_bond_svg:
        return nominal_span, []

    # Precompute 33-point cubic Bernstein basis covering exact t in [0.0, 1.0]
    t_vals = np.linspace(0.0, 1.0, 33)
    om_t = 1.0 - t_vals
    bernstein = np.stack(
        [
            om_t**3,
            3.0 * (om_t**2) * t_vals,
            3.0 * om_t * (t_vals**2),
            t_vals**3,
        ],
        axis=1,
    )  # (33, 4)

    # Bounding box for obstacle culling
    pad_box = max(2.0 * nominal_span, 2.8 * l_bond_svg)
    min_bx = min(float(base_start[0]), float(base_end[0])) - pad_box
    max_bx = max(float(base_start[0]), float(base_end[0])) + pad_box
    min_by = min(float(base_start[1]), float(base_end[1])) - pad_box
    max_by = max(float(base_start[1]), float(base_end[1])) + pad_box

    # Gather ALL glyph boxes (both involved AND non-involved!) — enforces Rule 1 & Rule 2
    noninv_glyphs: list[tuple[float, float, float, float]] = []
    inv_glyphs: list[tuple[float, float, float, float]] = []
    for g in scene_geom.glyphs:
        if g.x2 < min_bx or g.x1 > max_bx or g.y2 < min_by or g.y1 > max_by:
            continue
        if g.atom_idx in involved:
            inv_glyphs.append(g.as_tuple())
        else:
            noninv_glyphs.append(g.as_tuple())

    noninv_g_arr = np.array(noninv_glyphs, dtype=float) if noninv_glyphs else np.zeros((0, 4), dtype=float)
    inv_g_arr = np.array(inv_glyphs, dtype=float) if inv_glyphs else np.zeros((0, 4), dtype=float)

    # Unlabeled non-involved carbon atoms (no glyph) still need point clearance
    unlabeled_noninv = [
        atom_svg[i]
        for i in range(prep_mol.GetNumAtoms())
        if i not in involved
        and i not in scene_geom.glyphs_by_atom
        and min_bx <= atom_svg[i][0] <= max_bx
        and min_by <= atom_svg[i][1] <= max_by
    ]
    unlab_arr = np.array(unlabeled_noninv, dtype=float) if unlabeled_noninv else np.zeros((0, 2), dtype=float)

    # Gather ALL rendered bond strokes (exact RDKit segments, including double/triple lines!)
    noninc_strokes: list[tuple[np.ndarray, np.ndarray, float]] = []
    inc_strokes: list[tuple[np.ndarray, np.ndarray, float]] = []
    for st in scene_geom.bond_strokes:
        if (
            max(st.p1[0], st.p2[0]) < min_bx
            or min(st.p1[0], st.p2[0]) > max_bx
            or max(st.p1[1], st.p2[1]) < min_by
            or min(st.p1[1], st.p2[1]) > max_by
        ):
            continue
        if st.atom_u in involved or st.atom_v in involved:
            inc_strokes.append((st.p1, st.p2, 0.5 * st.stroke_width))
        else:
            noninc_strokes.append((st.p1, st.p2, 0.5 * st.stroke_width))

    rc_arr = (
        np.array([rc for rc, _ in ring_obstacles], dtype=float)
        if ring_obstacles
        else np.zeros((0, 2), dtype=float)
    )
    excl_r_arr = (
        np.array([er for _, er in ring_obstacles], dtype=float)
        if ring_obstacles
        else np.zeros((0,), dtype=float)
    )

    # Other atoms' lone-pair/radical dots
    other_dot_pts = [
        d
        for a_idx, dlist, _ in other_dots
        if a_idx != src_atom_idx
        for d in dlist
    ]
    other_dot_arr = np.array(other_dot_pts, dtype=float) if other_dot_pts else np.zeros((0, 2), dtype=float)

    # Source/target bond unit vectors & half-widths
    if src_bond_pair is not None:
        su_i, sv_i = src_bond_pair
        sb_vec = atom_svg[sv_i] - atom_svg[su_i]
        sb_len = max(float(np.linalg.norm(sb_vec)), 1e-4)
        sb_dir = sb_vec / sb_len
        sb_perp = np.array([-sb_dir[1], sb_dir[0]], dtype=float)
        src_bond_hw = scene_geom.bond_half_width(su_i, sv_i, atom_svg)
    else:
        sb_dir = np.array([1.0, 0.0], dtype=float)
        sb_perp = np.array([0.0, 1.0], dtype=float)
        src_bond_hw = 0.0

    if tgt_bond_pair is not None:
        tu_i, tv_i = tgt_bond_pair
        tb_vec = atom_svg[tv_i] - atom_svg[tu_i]
        tb_len = max(float(np.linalg.norm(tb_vec)), 1e-4)
        tb_dir = tb_vec / tb_len
        tb_perp = np.array([-tb_dir[1], tb_dir[0]], dtype=float)
        tgt_bond_hw = scene_geom.bond_half_width(tu_i, tv_i, atom_svg)
    else:
        tb_dir = np.array([1.0, 0.0], dtype=float)
        tb_perp = np.array([0.0, 1.0], dtype=float)
        tgt_bond_hw = 0.0

    sign_order = [preferred_sign, -preferred_sign] if preferred_sign else [1.0, -1.0]
    slide_opts = [0.0, -0.15, 0.15] if (src_bond_pair is not None and shared_bond_source_count > 1) else [0.0]

    def _vec_box_dists(pts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        # pts: (C, K, 2), boxes: (M, 4) -> (C, K, M)
        sx = pts[:, :, 0:1]
        sy = pts[:, :, 1:2]
        dx = np.maximum(np.maximum(boxes[None, None, :, 0] - sx, 0.0), sx - boxes[None, None, :, 2])
        dy = np.maximum(np.maximum(boxes[None, None, :, 1] - sy, 0.0), sy - boxes[None, None, :, 3])
        return np.hypot(dx, dy)

    def _vec_seg_dists(pts: np.ndarray, strokes: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
        a_arr = np.array([s[0] for s in strokes], dtype=float)
        b_arr = np.array([s[1] for s in strokes], dtype=float)
        hw_arr = np.array([s[2] for s in strokes], dtype=float)
        ab = b_arr - a_arr
        denom = np.maximum(np.sum(ab * ab, axis=1), 1e-8)
        ap = pts[:, :, None, :] - a_arr[None, None, :, :]
        t_proj = np.clip(np.sum(ap * ab[None, None, :, :], axis=-1) / denom[None, None, :], 0.0, 1.0)
        proj = a_arr[None, None, :, :] + t_proj[:, :, :, None] * ab[None, None, :, :]
        return np.linalg.norm(pts[:, :, None, :] - proj, axis=-1) - hw_arr[None, None, :]

    # Tier 1 = ideal crisp clearance; Tier 2 = tight-but-strictly-non-overlapping fallback
    tiers = [
        {
            "tier": 1,
            "noninv_g_pad": 3.4,
            "inv_g_pad": 2.6,
            "noninc_b_pad": 3.4,
            "inc_b_pad": 2.6,
            "bond_standoff": 5.0,
            "atom_tip_pad": 4.5,
            "lp_standoff": 5.0,
            "ring_scale": 1.0,
            "h_vals": np.array([0.22, 0.34, 0.48, 0.64, 0.84, 1.06], dtype=float),
            "g_vals": np.array([0.14, 0.26, 0.38], dtype=float),
        },
        {
            "tier": 2,
            "noninv_g_pad": 2.0,
            "inv_g_pad": 1.5,
            "noninc_b_pad": 2.2,
            "inc_b_pad": 1.7,
            "bond_standoff": 3.8,
            "atom_tip_pad": 3.2,
            "lp_standoff": 4.2,
            "ring_scale": 0.55,
            "h_vals": np.array([0.18, 0.30, 0.44, 0.62, 0.84, 1.08, 1.34], dtype=float),
            "g_vals": np.array([0.06, 0.14, 0.26, 0.40], dtype=float),
        },
        {
            "tier": 3,
            "noninv_g_pad": 1.4,
            "inv_g_pad": 1.1,
            "noninc_b_pad": 1.5,
            "inc_b_pad": 1.2,
            "bond_standoff": 3.2,
            "atom_tip_pad": 2.6,
            "lp_standoff": 3.6,
            "ring_scale": 0.30,
            "h_vals": np.array([0.20, 0.38, 0.60, 0.88, 1.22, 1.60, 2.00], dtype=float),
            "g_vals": np.array([-0.14, 0.0, 0.14, 0.30], dtype=float),
        },
    ]

    all_survivors: list[_SolvedArrowCandidate] = []
    tgt_prim_box = (
        scene_geom.primary_bbox_by_atom.get(tgt_atom_idx)
        if tgt_atom_idx is not None
        else None
    )

    for cfg in tiers:
        tier_id = int(cfg["tier"])
        tier_survivors: list[_SolvedArrowCandidate] = []

        for anchor in anchor_options:
            for slide in slide_opts:
                if anchor is not None:
                    a_start = anchor.center.copy()
                elif src_bond_pair is not None:
                    a_start = base_start + (slide * l_bond_svg) * sb_dir
                else:
                    a_start = base_start.copy()

                a_end = base_end.copy()
                chord = a_end - a_start
                raw_span = float(np.linalg.norm(chord))
                if raw_span < 1e-4:
                    continue
                if raw_span > 3.5 * l_bond_svg:
                    continue

                e_para = chord / raw_span
                e_perp = np.array([-e_para[1], e_para[0]], dtype=float)

                h_vals = cfg["h_vals"]
                g1_vals = cfg["g_vals"]
                g2_vals = cfg["g_vals"]
                # For short arrows (Rule 4), emphasize clean outward semicircular arches.
                # For short bond-to-atom cleavage arrows (e.g. N-H -> N in C002 Step 1 & 3),
                # allow zero/slightly negative g2 so the arrowhead lands cleanly on the lateral
                # side of N rather than squeezing into the narrow gap between H and N.
                if raw_span < 0.80 * l_bond_svg:
                    h_vals = np.unique(np.concatenate([h_vals, np.array([0.75, 0.95, 1.20])]))
                    g1_vals = np.unique(np.concatenate([g1_vals, np.array([0.08, 0.18])]))
                    if src_bond_pair is not None and tgt_atom_idx is not None:
                        g2_vals = np.unique(np.concatenate([g2_vals, np.array([-0.14, -0.04, 0.06, 0.16])]))
                    else:
                        g2_vals = g1_vals
                elif tier_id == 2 and raw_span >= 1.15 * l_bond_svg:
                    g1_vals = np.unique(np.concatenate([g1_vals, np.array([-0.08])]))
                    g2_vals = g1_vals

                ss, hh, gg1, gg2 = np.meshgrid(
                    np.array(sign_order, dtype=float), h_vals, g1_vals, g2_vals, indexing="ij"
                )
                s_flat = ss.ravel()
                h_flat = hh.ravel()
                g1_flat = gg1.ravel()
                g2_flat = gg2.ravel()
                n_cand = len(s_flat)

                vec_start = g1_flat[:, None] * e_para[None, :] + (s_flat * h_flat)[:, None] * e_perp[None, :]
                ns = np.maximum(np.linalg.norm(vec_start, axis=1, keepdims=True), 1e-6)
                dir_start = vec_start / ns

                vec_end = -g2_flat[:, None] * e_para[None, :] + (s_flat * h_flat)[:, None] * e_perp[None, :]
                ne = np.maximum(np.linalg.norm(vec_end, axis=1, keepdims=True), 1e-6)
                dir_end = vec_end / ne

                # Compute p0 strictly outside source obstacle (Rule 2)
                if anchor is not None:
                    # Leave cleanly outside lone-pair/radical dots (never reversing into parent atom)
                    lp_off = float(cfg["lp_standoff"])
                    if anchor.kind == "lone_pair":
                        # Ensure clearance from both tangential dots
                        p0_all = a_start[None, :] + lp_off * dir_start
                        for dot in anchor.dots:
                            d_to_dot = np.linalg.norm(p0_all - dot[None, :], axis=1)
                            need = np.maximum(0.0, (anchor.radius + 2.6) - d_to_dot)
                            p0_all = p0_all + need[:, None] * dir_start
                    else:
                        p0_all = a_start[None, :] + (anchor.radius + 3.0) * dir_start
                elif src_bond_pair is not None:
                    # Offset perpendicular to source bond stroke on the arrow's departure side
                    dot_sp = dir_start @ sb_perp
                    side_sp = np.where(dot_sp >= 0.0, 1.0, -1.0)
                    p0_all = a_start[None, :] + (src_bond_hw + float(cfg["bond_standoff"])) * (
                        side_sp[:, None] * sb_perp[None, :]
                    )
                else:
                    p0_all = a_start[None, :] + 5.0 * dir_start

                # Compute p3 strictly outside target obstacle (Rule 2)
                if tgt_bond_pair is not None:
                    dot_tp = dir_end @ tb_perp
                    side_tp = np.where(dot_tp >= 0.0, 1.0, -1.0)
                    p3_all = a_end[None, :] + (tgt_bond_hw + float(cfg["bond_standoff"])) * (
                        side_tp[:, None] * tb_perp[None, :]
                    )
                elif tgt_prim_box is not None:
                    tip_pad = float(cfg["atom_tip_pad"])
                    d_exits = np.array(
                        [
                            ray_exit_bbox_distance(a_end, dir_end[k], tgt_prim_box, pad=tip_pad)
                            for k in range(n_cand)
                        ],
                        dtype=float,
                    )
                    p3_all = a_end[None, :] + d_exits[:, None] * dir_end
                else:
                    # Unlabeled carbon vertex: start at 0.21 * L_bond, and step outward up to 0.33 * L_bond
                    # only when an offset parallel pi-bond stroke (C=O / C=C) sits within inc_b_pad of p3.
                    p3_all = a_end[None, :] + (0.21 * l_bond_svg) * dir_end
                    if inc_strokes:
                        req_tip = float(cfg["inc_b_pad"]) + 0.6
                        for mult in (0.25, 0.29, 0.33):
                            d_tip = np.min(_vec_seg_dists(p3_all[:, None, :], inc_strokes)[:, 0, :], axis=1)
                            need_bump = d_tip < req_tip
                            if not np.any(need_bump):
                                break
                            p3_all[need_bump] = a_end[None, :] + (mult * l_bond_svg) * dir_end[need_bump]

                # Effective curve length: lengthen short arrows via smooth outward arching (Rule 4!)
                eff_chords = p3_all - p0_all
                eff_chord_lens = np.linalg.norm(eff_chords, axis=1)
                min_eff_len = 0.72 * l_bond_svg
                handle_scale = np.maximum(eff_chord_lens, min_eff_len)

                p1_all = p0_all + handle_scale[:, None] * vec_start
                p2_all = p3_all + handle_scale[:, None] * vec_end

                ctrl = np.stack([p0_all, p1_all, p2_all, p3_all], axis=1)  # (C, 4, 2)
                samples_all = np.einsum("kt,ctd->ckd", bernstein, ctrl)  # (C, 33, 2)

                # Compute polyline arc lengths to enforce readable length on short arrows (Rule 4)
                seg_vecs = samples_all[:, 1:, :] - samples_all[:, :-1, :]
                arc_lens = np.sum(np.linalg.norm(seg_vecs, axis=-1), axis=1)

                valid_mask = np.ones(n_cand, dtype=bool)
                rep_cost = np.zeros(n_cand, dtype=float)

                # Reject degenerate ultra-short stubs (Rule 4)
                min_arc_req = 0.56 * l_bond_svg if tier_id == 1 else 0.44 * l_bond_svg
                valid_mask &= arc_lens >= min_arc_req

                # Reject LP arrows departing straight back into their parent atom
                if anchor is not None:
                    dp_out = dir_start @ anchor.u_dir
                    valid_mask &= dp_out >= -0.35
                elif src_bond_pair is not None:
                    # Require bond-origin arrows to depart perpendicular/obliquely away from the source bond
                    # rather than travelling along the source bond toward its endpoint atom (fixes B052 Step 4).
                    perp_depart = np.abs(dir_start @ sb_perp)
                    valid_mask &= perp_depart >= (0.58 if tier_id == 1 else 0.25)

                # 1. Non-involved atom glyph boxes across ALL t in [0, 1] (Rule 1 & 2)
                if len(noninv_g_arr) > 0 and np.any(valid_mask):
                    d_ng = _vec_box_dists(samples_all, noninv_g_arr)
                    valid_mask &= ~np.any(d_ng < float(cfg["noninv_g_pad"]), axis=(1, 2))
                    rep_cost += np.sum(0.55 / ((d_ng / l_bond_svg) ** 2 + 0.12), axis=(1, 2))

                # 2. Involved atom glyph boxes across ALL t in [0, 1] (Rule 1 & 2!)
                if len(inv_g_arr) > 0 and np.any(valid_mask):
                    d_ig = _vec_box_dists(samples_all, inv_g_arr)
                    valid_mask &= ~np.any(d_ig < float(cfg["inv_g_pad"]), axis=(1, 2))
                    rep_cost += np.sum(0.30 / ((d_ig / l_bond_svg) ** 2 + 0.15), axis=(1, 2))

                # 3. Unlabeled non-involved carbon vertices
                if len(unlab_arr) > 0 and np.any(valid_mask):
                    d_ua = np.linalg.norm(
                        samples_all[:, :, None, :] - unlab_arr[None, None, :, :], axis=-1
                    )
                    valid_mask &= ~np.any(d_ua < 0.19 * l_bond_svg, axis=(1, 2))
                    rep_cost += np.sum(0.40 / ((d_ua / l_bond_svg) ** 2 + 0.12), axis=(1, 2))

                # 4. Rendered bond strokes (non-incident and incident!) across ALL t in [0, 1] (Rule 2!)
                if noninc_strokes and np.any(valid_mask):
                    d_nb = _vec_seg_dists(samples_all, noninc_strokes)
                    valid_mask &= ~np.any(d_nb < float(cfg["noninc_b_pad"]), axis=(1, 2))
                    rep_cost += np.sum(0.45 / ((d_nb / l_bond_svg) ** 2 + 0.12), axis=(1, 2))

                if inc_strokes and np.any(valid_mask):
                    d_ib = _vec_seg_dists(samples_all, inc_strokes)
                    valid_mask &= ~np.any(d_ib < float(cfg["inc_b_pad"]), axis=(1, 2))
                    rep_cost += np.sum(0.22 / ((d_ib / l_bond_svg) ** 2 + 0.14), axis=(1, 2))

                # 5. Ring centroids
                if len(rc_arr) > 0 and np.any(valid_mask):
                    d_rc = np.linalg.norm(
                        samples_all[:, :, None, :] - rc_arr[None, None, :, :], axis=-1
                    )
                    r_lim = excl_r_arr * float(cfg["ring_scale"])
                    valid_mask &= ~np.any(d_rc < r_lim[None, None, :], axis=(1, 2))
                    rep_cost += np.sum(0.90 / ((d_rc / l_bond_svg) ** 2 + 0.14), axis=(1, 2))

                # 6. Other atoms' lone-pair/radical dots
                if len(other_dot_arr) > 0 and np.any(valid_mask):
                    d_od = np.linalg.norm(
                        samples_all[:, :, None, :] - other_dot_arr[None, None, :, :], axis=-1
                    )
                    valid_mask &= ~np.any(d_od < 5.0, axis=(1, 2))

                # 7. Own source dots (shaft t >= 0.12 should not loop back across own dots)
                if anchor is not None and np.any(valid_mask):
                    own_d_arr = np.array(anchor.dots, dtype=float)
                    d_sd = np.linalg.norm(
                        samples_all[:, 4:, None, :] - own_d_arr[None, None, :, :], axis=-1
                    )
                    valid_mask &= ~np.any(d_sd < anchor.radius + 1.8, axis=(1, 2))

                valid_idxs = np.where(valid_mask)[0]
                if len(valid_idxs) == 0:
                    continue

                # Score surviving vectorized candidates
                ideal_h = 0.62 if raw_span < 0.78 * l_bond_svg else 0.36
                curv_pen = 8.0 * (h_flat[valid_idxs] - ideal_h) ** 2 + 4.0 * (
                    (g1_flat[valid_idxs] - 0.24) ** 2 + (g2_flat[valid_idxs] - 0.24) ** 2
                )
                if src_bond_pair is not None:
                    # Favor perpendicular departure from the source bond midpoint
                    curv_pen = curv_pen + 4.5 * ((dir_start[valid_idxs] @ sb_dir) ** 2)
                # Prefer nicely readable arc length when raw chord is short (Rule 4)
                short_bonus = np.where(
                    raw_span < 0.78 * l_bond_svg,
                    3.0 * np.maximum(0.0, 0.78 * l_bond_svg - arc_lens[valid_idxs]) / l_bond_svg,
                    0.0,
                )
                sign_pen = (
                    np.where(s_flat[valid_idxs] == preferred_sign, 0.0, 2.5)
                    if preferred_sign is not None
                    else np.zeros(len(valid_idxs), dtype=float)
                )
                anchor_pen = (anchor.base_cost * 0.45) if anchor is not None else 0.0
                tier_pen = 0.0 if tier_id == 1 else (6.0 if tier_id == 2 else 14.0)
                scores = curv_pen + rep_cost[valid_idxs] + short_bonus + sign_pen + anchor_pen + tier_pen

                # Keep diverse low-arch AND high-arch trajectories per sign for multi-arrow nesting
                order = np.argsort(scores)
                kept_per_bucket: dict[tuple[float, int], int] = {
                    (1.0, 0): 0,
                    (1.0, 1): 0,
                    (-1.0, 0): 0,
                    (-1.0, 1): 0,
                }
                tried_per_sign = {1.0: 0, -1.0: 0}
                all_boxes_exact = noninv_glyphs + inv_glyphs
                all_strokes_exact = noninc_strokes + inc_strokes

                for loc_k in order:
                    ci = int(valid_idxs[loc_k])
                    s_val = float(s_flat[ci])
                    h_val = float(h_flat[ci])
                    h_bucket = 1 if h_val >= 0.72 else 0
                    if kept_per_bucket[(s_val, h_bucket)] >= 2 or tried_per_sign[s_val] >= 28:
                        done_pos = (kept_per_bucket[(1.0, 0)] >= 2 and kept_per_bucket[(1.0, 1)] >= 2) or tried_per_sign[1.0] >= 28
                        done_neg = (kept_per_bucket[(-1.0, 0)] >= 2 and kept_per_bucket[(-1.0, 1)] >= 2) or tried_per_sign[-1.0] >= 28
                        if done_pos and done_neg:
                            break
                        continue
                    tried_per_sign[s_val] += 1

                    p0, p1, p2, p3 = p0_all[ci], p1_all[ci], p2_all[ci], p3_all[ci]
                    samp = samples_all[ci]
                    head_pts, head_segs = _compute_arrowhead(
                        p2, p3, e_para, e_perp, s_val, l_bond_svg, arrow.kind
                    )

                    # Tight bbox of this candidate curve + arrowhead to cull obstacles
                    hx = [float(p[0]) for p in head_pts]
                    hy = [float(p[1]) for p in head_pts]
                    c_x1 = min(float(np.min(samp[:, 0])), min(hx)) - 4.0
                    c_x2 = max(float(np.max(samp[:, 0])), max(hx)) + 4.0
                    c_y1 = min(float(np.min(samp[:, 1])), min(hy)) - 4.0
                    c_y2 = max(float(np.max(samp[:, 1])), max(hy)) + 4.0

                    local_boxes = [
                        b for b in all_boxes_exact
                        if not (b[2] < c_x1 or b[0] > c_x2 or b[3] < c_y1 or b[1] > c_y2)
                    ]
                    local_strokes = [
                        st for st in all_strokes_exact
                        if not (
                            max(st[0][0], st[1][0]) < c_x1
                            or min(st[0][0], st[1][0]) > c_x2
                            or max(st[0][1], st[1][1]) < c_y1
                            or min(st[0][1], st[1][1]) > c_y2
                        )
                    ]

                    # Exact check: arrowhead wings & shaft segments must NOT cross/enter ANY glyph, bond, or other dot!
                    bad_exact = False
                    h_g_pad = 1.6 if tier_id == 1 else 0.9
                    h_b_pad = 1.8 if tier_id == 1 else 1.0
                    for ha, hb in head_segs:
                        for box in local_boxes:
                            if segment_to_box_dist(ha, hb, box) < h_g_pad:
                                bad_exact = True
                                break
                        if bad_exact:
                            break
                        for bp1, bp2, bhw in local_strokes:
                            if segment_to_segment_dist(ha, hb, bp1, bp2) - bhw < h_b_pad:
                                bad_exact = True
                                break
                        if bad_exact:
                            break
                        for od_pt in other_dot_pts:
                            if point_to_segment_dist(od_pt, ha, hb) < 3.6:
                                bad_exact = True
                                break
                        if bad_exact:
                            break
                    if bad_exact:
                        continue

                    # Exact segment-segment non-crossing of shaft against nearby bond strokes
                    # and segment-box non-intersection against thin glyphs like '-' or 'I'
                    if local_strokes or local_boxes:
                        for si in range(len(samp) - 1):
                            sa, sb = samp[si], samp[si + 1]
                            for bp1, bp2, _ in local_strokes:
                                if segments_intersect(sa, sb, bp1, bp2):
                                    bad_exact = True
                                    break
                            if bad_exact:
                                break
                            for box in local_boxes:
                                if segment_to_box_dist(sa, sb, box) < 0.8:
                                    bad_exact = True
                                    break
                            if bad_exact:
                                break
                    if bad_exact:
                        continue

                    kept_per_bucket[(s_val, h_bucket)] += 1
                    tier_survivors.append(
                        _SolvedArrowCandidate(
                            arrow=arrow,
                            p0=p0,
                            p1=p1,
                            p2=p2,
                            p3=p3,
                            sign=s_val,
                            samples=samp,
                            head_pts=head_pts,
                            head_segs=head_segs,
                            anchor=anchor,
                            cost=float(scores[loc_k]),
                            tier=tier_id,
                            arch_h=h_val,
                        )
                    )

        all_survivors.extend(tier_survivors)
        # If Tier 1 already found candidates on both sides with arch diversity, stop early
        signs_found = {c.sign for c in tier_survivors}
        has_high_arch = any(c.arch_h >= 0.72 for c in tier_survivors)
        if len(signs_found) == 2 and len(tier_survivors) >= 4 and (has_high_arch or tier_id >= 2):
            break

    # Sort and deduplicate to a compact, diverse candidate list (both signs, different anchors & arch heights)
    all_survivors.sort(key=lambda c: c.cost)
    diverse: list[_SolvedArrowCandidate] = []
    bucket_counts: dict[tuple[float, int, int], int] = defaultdict(int)
    for cand in all_survivors:
        a_key = id(cand.anchor) if cand.anchor is not None else 0
        bkey = (cand.sign, a_key, 1 if cand.arch_h >= 0.72 else 0)
        if bucket_counts[bkey] >= 2:
            continue
        bucket_counts[bkey] += 1
        diverse.append(cand)
        if len(diverse) >= 18:
            break
    return nominal_span, diverse


def _solve_arrows_on_pose(
    layout: PreparedPanelLayout,
    arrows: list[ArrowSpec],
    step_index: int,
    lone_pair_display: LonePairDisplay,
) -> SolvedPanelOverlay:
    """Solve all arrows for a single candidate layout pose with multi-arrow backtracking."""
    svg_text, _, prep_mol, atom_svg, l_bond_svg, width, height, scene_geom = _render_rdkit_panel(
        layout, arrows=arrows
    )
    map_to_idx = layout.map_to_idx
    diags: list[Diagnostic] = []

    frag_boxes: list[tuple[float, float, float, float]] = []
    for frag_idxs in layout.fragment_atom_indices:
        pts = np.array([atom_svg[i] for i in frag_idxs], dtype=float)
        # Expand by actual glyph boxes for accurate '+' placement between fragments
        xs_min = [float(np.min(pts[:, 0]))]
        ys_min = [float(np.min(pts[:, 1]))]
        xs_max = [float(np.max(pts[:, 0]))]
        ys_max = [float(np.max(pts[:, 1]))]
        for i in frag_idxs:
            fb = scene_geom.full_bbox_by_atom.get(i)
            if fb is not None:
                xs_min.append(fb[0])
                ys_min.append(fb[1])
                xs_max.append(fb[2])
                ys_max.append(fb[3])
        frag_boxes.append((min(xs_min), min(ys_min), max(xs_max), max(ys_max)))

    if not arrows:
        return SolvedPanelOverlay(
            width=width,
            height=height,
            rdkit_svg=svg_text,
            overlay_svg="",
            bond_length_svg=l_bond_svg,
            collision_free=True,
            blocked_for_publication=False,
            diagnostics=[],
            used_pose_rank=layout.pose_rank,
            fragment_boxes=frag_boxes,
        )

    # Gate 6 check: hidden lone pair source
    if lone_pair_display == "none":
        for arrow in arrows:
            if arrow.source.kind == "lone_pair":
                diags.append(
                    Diagnostic(
                        gate=6,
                        severity="error",
                        code=ERR_HIDDEN_LONE_PAIR_SOURCE,
                        message=(
                            f"Arrow {arrow.id!r} starts from a lone pair on atom {arrow.source.atom}, "
                            "but lone_pair_display='none' hides electron source dots."
                        ),
                        step_index=step_index,
                        arrow_id=arrow.id,
                        atom_maps=[arrow.source.atom] if arrow.source.atom else [],
                        hint="Set lone_pair_display='active_sources_only' or 'all'.",
                    )
                )

    # Identify active lone pairs & radicals + preferred target directions
    pref_dir_by_idx: dict[int, np.ndarray] = {}
    active_lp_indices: set[int] = set()
    active_rad_indices: set[int] = set()
    for arrow in arrows:
        if arrow.source.kind == "lone_pair" and arrow.source.atom in map_to_idx:
            s_idx = map_to_idx[arrow.source.atom]
            active_lp_indices.add(s_idx)
            tgt_pt, _ = _arrow_target_point_svg(arrow, map_to_idx, atom_svg, scene_geom)
            vec = tgt_pt - atom_svg[s_idx]
            if float(np.linalg.norm(vec)) > 1e-4:
                pref_dir_by_idx[s_idx] = vec / float(np.linalg.norm(vec))
        elif arrow.source.kind == "radical" and arrow.source.atom in map_to_idx:
            s_idx = map_to_idx[arrow.source.atom]
            active_rad_indices.add(s_idx)
            tgt_pt, _ = _arrow_target_point_svg(arrow, map_to_idx, atom_svg, scene_geom)
            vec = tgt_pt - atom_svg[s_idx]
            if float(np.linalg.norm(vec)) > 1e-4:
                pref_dir_by_idx[s_idx] = vec / float(np.linalg.norm(vec))

    display_lp_indices: set[int] = set()
    if lone_pair_display == "active_sources_only":
        display_lp_indices = set(active_lp_indices)
    elif lone_pair_display == "all":
        for idx, atom in enumerate(prep_mol.GetAtoms()):
            if atom.GetAtomicNum() in {7, 8, 9, 15, 16, 17, 35, 53}:
                if estimate_available_lone_pairs(atom) > 0 or estimate_lone_pairs(atom) > 0:
                    display_lp_indices.add(idx)

    # Generate collision-free candidate placements for passive and active electron dots
    existing_dots_fixed: list[tuple[np.ndarray, float]] = []
    passive_anchors: list[_ElectronAnchor] = []
    lp_candidates_by_idx: dict[int, list[_ElectronAnchor]] = {}
    rad_candidates_by_idx: dict[int, list[_ElectronAnchor]] = {}

    for idx in sorted(display_lp_indices):
        is_active = idx in active_lp_indices
        color = "#1D4ED8" if is_active else "#64748B"
        cands = _generate_electron_anchor_candidates(
            idx,
            "lone_pair",
            prep_mol,
            atom_svg,
            scene_geom,
            l_bond_svg,
            color,
            pref_dir_by_idx.get(idx),
            existing_dots_fixed,
            max_candidates=5 if is_active else 1,
        )
        if is_active:
            lp_candidates_by_idx[idx] = cands
            if cands:
                for d in cands[0].dots:
                    existing_dots_fixed.append((d, cands[0].radius))
        elif cands:
            passive_anchors.append(cands[0])
            for d in cands[0].dots:
                existing_dots_fixed.append((d, cands[0].radius))

    for idx in sorted(active_rad_indices):
        cands = _generate_electron_anchor_candidates(
            idx,
            "radical",
            prep_mol,
            atom_svg,
            scene_geom,
            l_bond_svg,
            "#DC2626",
            pref_dir_by_idx.get(idx),
            existing_dots_fixed,
            max_candidates=4,
        )
        rad_candidates_by_idx[idx] = cands
        if cands:
            for d in cands[0].dots:
                existing_dots_fixed.append((d, cands[0].radius))

    # Build fragment membership lookup for intermolecular priority sorting
    frag_of_idx: dict[int, int] = {}
    for fi, idxs in enumerate(layout.fragment_atom_indices):
        for idx in idxs:
            frag_of_idx[idx] = fi

    shared_fishhook_targets: dict[tuple[int, int], list[str]] = defaultdict(list)
    bond_source_counts: dict[tuple[int, int], int] = defaultdict(int)
    for arrow in arrows:
        if arrow.kind == "fishhook_1e" and arrow.target.kind == "bond" and arrow.target.bond is not None:
            u, v = arrow.target.bond
            shared_fishhook_targets[(min(u, v), max(u, v))].append(arrow.id)
        if arrow.source.kind == "bond" and arrow.source.bond is not None:
            u, v = arrow.source.bond
            bond_source_counts[(min(u, v), max(u, v))] += 1

    assigned_fishhook_sign: dict[str, float] = {}
    for _, ids in shared_fishhook_targets.items():
        if len(ids) == 2:
            assigned_fishhook_sign[ids[0]] = 1.0
            assigned_fishhook_sign[ids[1]] = -1.0

    # Prepare ordered arrows (intermolecular first, longest chord first)
    ordered_items: list[tuple[int, float, ArrowSpec]] = []
    for arrow in arrows:
        s_maps = [m for m in arrow.source.referenced_maps() if m in map_to_idx]
        t_maps = [m for m in arrow.target.referenced_maps() if m in map_to_idx]
        if len(s_maps) < (2 if arrow.source.kind == "bond" else 1) or len(t_maps) < (
            2 if arrow.target.kind == "bond" else 1
        ):
            continue
        if arrow.source.kind == "bond":
            su, sv = arrow.source.bond  # type: ignore[misc]
            isu, isv = map_to_idx[su], map_to_idx[sv]
            p_s = scene_geom.bond_visual_midpoint(isu, isv, atom_svg)
            s_frag = frag_of_idx.get(isu, 0)
        else:
            isrc = map_to_idx[arrow.source.atom]  # type: ignore[index]
            p_s = atom_svg[isrc]
            s_frag = frag_of_idx.get(isrc, 0)
        p_e, tgt_idxs = _arrow_target_point_svg(arrow, map_to_idx, atom_svg, scene_geom)
        t_frag = frag_of_idx.get(next(iter(tgt_idxs)), 0)
        is_inter = 1 if s_frag != t_frag else 0
        ordered_items.append((is_inter, float(np.linalg.norm(p_e - p_s)), arrow))

    ordered_items.sort(key=lambda item: (item[0], item[1]), reverse=True)

    ring_info = prep_mol.GetRingInfo()
    ring_obstacles: list[tuple[np.ndarray, float]] = []
    for ring in ring_info.AtomRings():
        rc = np.mean([atom_svg[idx] for idx in ring], axis=0)
        excl_r = (0.30 if len(ring) <= 3 else 0.46) * l_bond_svg
        ring_obstacles.append((rc, excl_r))

    # Build passive + default active dot list for cross-arrow dot avoidance
    other_dots_ref: list[tuple[int, list[np.ndarray], float]] = [
        (anc.atom_idx, anc.dots, anc.radius) for anc in passive_anchors
    ]
    for idx, cands in lp_candidates_by_idx.items():
        if cands:
            other_dots_ref.append((idx, cands[0].dots, cands[0].radius))
    for idx, cands in rad_candidates_by_idx.items():
        if cands:
            other_dots_ref.append((idx, cands[0].dots, cands[0].radius))

    spans_in_bonds: dict[str, float] = {}
    collision_free = True
    blocked = len(diags) > 0

    candidates_per_arrow: list[tuple[ArrowSpec, list[_SolvedArrowCandidate]]] = []
    for _, _, arrow in ordered_items:
        anchor_opts: list[_ElectronAnchor | None]
        if arrow.source.kind == "lone_pair":
            isrc = map_to_idx[arrow.source.atom]  # type: ignore[index]
            anchor_opts = list(lp_candidates_by_idx.get(isrc, [])) or [None]
        elif arrow.source.kind == "radical":
            isrc = map_to_idx[arrow.source.atom]  # type: ignore[index]
            anchor_opts = list(rad_candidates_by_idx.get(isrc, [])) or [None]
        else:
            anchor_opts = [None]

        sb_cnt = 1
        if arrow.source.kind == "bond" and arrow.source.bond is not None:
            u, v = arrow.source.bond
            sb_cnt = bond_source_counts[(min(u, v), max(u, v))]

        # Exclude 3- or 4-membered small-ring centroid obstacle when the arrow itself operates on >=2 atoms of that small ring
        arrow_inv_idxs = {
            map_to_idx[m] for m in arrow.referenced_maps() if m in map_to_idx
        }
        arrow_ring_obstacles = [
            (rc, er)
            for ring, (rc, er) in zip(ring_info.AtomRings(), ring_obstacles)
            if not (len(ring) <= 4 and len(set(ring) & arrow_inv_idxs) >= 2)
        ]

        nominal_span, cands = _build_arrow_candidates(
            arrow=arrow,
            prep_mol=prep_mol,
            map_to_idx=map_to_idx,
            atom_svg=atom_svg,
            scene_geom=scene_geom,
            l_bond_svg=l_bond_svg,
            ring_obstacles=arrow_ring_obstacles,
            anchor_options=anchor_opts,
            other_dots=other_dots_ref,
            preferred_sign=assigned_fishhook_sign.get(arrow.id),
            shared_bond_source_count=sb_cnt,
        )
        span_ratio = nominal_span / max(l_bond_svg, 1e-6)
        spans_in_bonds[arrow.id] = round(span_ratio, 3)

        if nominal_span > 3.5 * l_bond_svg:
            blocked = True
            collision_free = False
            diags.append(
                Diagnostic(
                    gate=6,
                    severity="error",
                    code=ERR_ARROW_SPAN_EXCEEDED,
                    message=(
                        f"Arrow {arrow.id!r} span ({span_ratio:.2f}x L_bond) exceeds "
                        "the 3.5x bond-length publication cap."
                    ),
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=list(arrow.referenced_maps()),
                )
            )
            continue

        if not cands:
            blocked = True
            collision_free = False
            diags.append(
                Diagnostic(
                    gate=6,
                    severity="error",
                    code=ERR_ARROW_COLLISION_BLOCKED,
                    message=(
                        f"Arrow {arrow.id!r} encountered structural or label collisions across "
                        "all candidate cubic Bezier trajectories."
                    ),
                    step_index=step_index,
                    arrow_id=arrow.id,
                    atom_maps=list(arrow.referenced_maps()),
                )
            )
            continue

        candidates_per_arrow.append((arrow, cands))

    # Bounded DFS backtracking across all arrows to guarantee ZERO arrow-arrow overlap/crossing (Rule 5!)
    chosen_arrows: list[_SolvedArrowCandidate] = []
    if candidates_per_arrow and not blocked:
        best_combo: list[_SolvedArrowCandidate] | None = None
        best_cost = float("inf")
        n_arrows = len(candidates_per_arrow)

        for min_arr_clr in (5.0, 3.6, 2.6):
            visits = 0
            max_visits = 1000
            pair_cache: dict[tuple[int, int], bool] = {}

            def _pair_collides(c1: _SolvedArrowCandidate, c2: _SolvedArrowCandidate) -> bool:
                key = (id(c1), id(c2))
                res = pair_cache.get(key)
                if res is None:
                    res = _arrows_collide(c1, c2, min_arr_clr)
                    pair_cache[key] = res
                return res

            def _dfs_arrows(
                k: int,
                acc: list[_SolvedArrowCandidate],
                acc_cost: float,
                chosen_anchors: dict[tuple[int, str], _ElectronAnchor],
            ) -> None:
                nonlocal best_combo, best_cost, visits
                if acc_cost >= best_cost or visits >= max_visits:
                    return
                if k == n_arrows:
                    best_cost = acc_cost
                    best_combo = list(acc)
                    return
                visits += 1
                _, cands_k = candidates_per_arrow[k]
                for cand in cands_k:
                    # Keep consistent anchor if two arrows share same LP/radical atom
                    new_anchors = chosen_anchors
                    if cand.anchor is not None:
                        akey = (cand.anchor.atom_idx, cand.anchor.kind)
                        if akey in chosen_anchors and chosen_anchors[akey] is not cand.anchor:
                            continue
                        if akey not in chosen_anchors:
                            dot_clash = False
                            for other_anc in chosen_anchors.values():
                                for d1 in cand.anchor.dots:
                                    for d2 in other_anc.dots:
                                        if math.hypot(float(d1[0] - d2[0]), float(d1[1] - d2[1])) < cand.anchor.radius + other_anc.radius + 2.0:
                                            dot_clash = True
                                            break
                                    if dot_clash:
                                        break
                                if dot_clash:
                                    break
                            if dot_clash:
                                continue
                            new_anchors = {**chosen_anchors, akey: cand.anchor}

                    # Exact non-crossing + clearance check vs every previously placed arrow
                    if any(_pair_collides(cand, prev) for prev in acc):
                        continue
                    _dfs_arrows(k + 1, [*acc, cand], acc_cost + cand.cost, new_anchors)
                    if best_combo is not None and visits > 60:
                        return

            _dfs_arrows(0, [], 0.0, {})
            if best_combo is not None:
                break

        if best_combo is not None:
            chosen_arrows = best_combo
        else:
            blocked = True
            collision_free = False
            # Greedy partial render for diagnostic visibility if blocked
            for arr_spec, cands_k in candidates_per_arrow:
                placed_ok = False
                for cand in cands_k:
                    if not any(_arrows_collide(cand, prev, 3.0) for prev in chosen_arrows):
                        chosen_arrows.append(cand)
                        placed_ok = True
                        break
                if not placed_ok:
                    diags.append(
                        Diagnostic(
                            gate=6,
                            severity="error",
                            code=ERR_ARROW_COLLISION_BLOCKED,
                            message=(
                                f"Arrow {arr_spec.id!r} could not be placed without overlapping "
                                "another arrow or molecular element."
                            ),
                            step_index=step_index,
                            arrow_id=arr_spec.id,
                            atom_maps=list(arr_spec.referenced_maps()),
                        )
                    )

    # Render final chosen electron anchors (active + passive)
    final_anchors_by_key: dict[tuple[int, str], _ElectronAnchor] = {}
    for anc in passive_anchors:
        final_anchors_by_key[(anc.atom_idx, anc.kind)] = anc
    for cand in chosen_arrows:
        if cand.anchor is not None:
            final_anchors_by_key[(cand.anchor.atom_idx, cand.anchor.kind)] = cand.anchor
    # Ensure active LP/rad sources still display dots even if blocked
    for idx, cands in lp_candidates_by_idx.items():
        if (idx, "lone_pair") not in final_anchors_by_key and cands:
            final_anchors_by_key[(idx, "lone_pair")] = cands[0]
    for idx, cands in rad_candidates_by_idx.items():
        if (idx, "radical") not in final_anchors_by_key and cands:
            final_anchors_by_key[(idx, "radical")] = cands[0]

    dots_svg = "".join(
        _render_electron_anchor_svg(anc)
        for _, anc in sorted(final_anchors_by_key.items())
    )

    arrow_svg_parts: list[str] = []
    for cand in chosen_arrows:
        arrow = cand.arrow
        p0, p1, p2, p3 = cand.p0, cand.p1, cand.p2, cand.p3
        _, w_l, w_mid, w_r = cand.head_pts
        stroke = "#B91C1C" if arrow.kind == "fishhook_1e" else "#1D4ED8"
        path_d = (
            f"M {p0[0]:.2f} {p0[1]:.2f} "
            f"C {p1[0]:.2f} {p1[1]:.2f}, {p2[0]:.2f} {p2[1]:.2f}, {p3[0]:.2f} {p3[1]:.2f}"
        )
        if arrow.kind == "fishhook_1e":
            chord = p3 - p0
            cn = max(float(np.linalg.norm(chord)), 1e-6)
            e_perp = np.array([-chord[1] / cn, chord[0] / cn], dtype=float)
            wing = w_l if float(np.dot(w_l - p3, cand.sign * e_perp)) > 0 else w_r
            head_d = (
                f"M {p3[0]:.2f} {p3[1]:.2f} "
                f"L {wing[0]:.2f} {wing[1]:.2f} "
                f"L {w_mid[0]:.2f} {w_mid[1]:.2f} Z"
            )
        else:
            head_d = (
                f"M {p3[0]:.2f} {p3[1]:.2f} "
                f"L {w_l[0]:.2f} {w_l[1]:.2f} "
                f"L {w_mid[0]:.2f} {w_mid[1]:.2f} "
                f"L {w_r[0]:.2f} {w_r[1]:.2f} Z"
            )
        arrow_svg_parts.append(
            f'<g class="mechanism-arrow" data-arrow-id="{arrow.id}" data-kind="{arrow.kind}">'
            f'<path d="{path_d}" fill="none" stroke="{stroke}" stroke-width="1.75" stroke-linecap="round"/>'
            f'<path d="{head_d}" fill="{stroke}" stroke="none"/>'
            f"</g>"
        )

    overlay_svg = f"{dots_svg}{''.join(arrow_svg_parts)}"
    return SolvedPanelOverlay(
        width=width,
        height=height,
        rdkit_svg=svg_text,
        overlay_svg=overlay_svg,
        bond_length_svg=l_bond_svg,
        arrow_spans_in_bond_lengths=spans_in_bonds,
        collision_free=collision_free,
        blocked_for_publication=blocked,
        diagnostics=diags,
        used_pose_rank=layout.pose_rank,
        fragment_boxes=frag_boxes,
    )


def solve_panel_arrows_with_backtracking(
    candidate_layouts: list[PreparedPanelLayout],
    arrows: list[ArrowSpec],
    step_index: int,
    lone_pair_display: LonePairDisplay,
) -> SolvedPanelOverlay:
    """Try candidate docking poses in preference order until all arrows clear obstacles."""
    best_fallback: SolvedPanelOverlay | None = None
    for layout in candidate_layouts:
        solved = _solve_arrows_on_pose(
            layout, arrows, step_index, lone_pair_display
        )
        if not solved.blocked_for_publication and solved.collision_free:
            return solved
        if best_fallback is None or len(solved.diagnostics) < len(best_fallback.diagnostics):
            best_fallback = solved
    assert best_fallback is not None
    return best_fallback
