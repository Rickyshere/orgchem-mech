"""Exact RDKit SVG geometry extraction, charge relocation, and collision primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import numpy as np
from rdkit import Chem


_PATH_TAG_RE = re.compile(r"<path\b[^>]*?/>", flags=re.DOTALL)
_CLASS_RE = re.compile(r"""class=['"]([^'"]+)['"]""")
_D_RE = re.compile(r"""\bd=['"]([^'"]+)['"]""")
_STROKE_W_RE = re.compile(r"stroke-width:\s*([0-9.]+)px")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_ATOM_CLS_RE = re.compile(r"^atom-(\d+)$")
_BOND_CLS_RE = re.compile(r"^bond-(\d+)$")


@dataclass
class GlyphBox:
    """Exact pixel bounding box of one rendered RDKit atom glyph <path>."""

    atom_idx: int
    glyph_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    is_charge: bool = False
    is_primary: bool = False
    start_pos: int = 0
    end_pos: int = 0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def translated(self, dx: float, dy: float) -> GlyphBox:
        return GlyphBox(
            atom_idx=self.atom_idx,
            glyph_index=self.glyph_index,
            x1=self.x1 + dx,
            y1=self.y1 + dy,
            x2=self.x2 + dx,
            y2=self.y2 + dy,
            is_charge=self.is_charge,
            is_primary=self.is_primary,
            start_pos=self.start_pos,
            end_pos=self.end_pos,
        )


@dataclass
class BondStroke:
    """One rendered line segment belonging to an RDKit bond <path>."""

    bond_idx: int
    atom_u: int
    atom_v: int
    p1: np.ndarray
    p2: np.ndarray
    stroke_width: float = 2.0


@dataclass
class SvgSceneGeometry:
    """Exact parsed pixel-space geometry of an RDKit MolDraw2DSVG panel."""

    glyphs: list[GlyphBox] = field(default_factory=list)
    glyphs_by_atom: dict[int, list[GlyphBox]] = field(default_factory=dict)
    primary_bbox_by_atom: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    full_bbox_by_atom: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    charge_glyphs_by_atom: dict[int, list[GlyphBox]] = field(default_factory=dict)
    bond_strokes: list[BondStroke] = field(default_factory=list)
    bond_strokes_by_pair: dict[tuple[int, int], list[BondStroke]] = field(default_factory=dict)

    def bond_half_width(self, u: int, v: int, atom_svg: list[np.ndarray]) -> float:
        """Compute exact rendered half-width perpendicular to bond (u, v)."""
        key = (min(u, v), max(u, v))
        strokes = self.bond_strokes_by_pair.get(key, [])
        if not strokes:
            return 1.2
        pu, pv = atom_svg[u], atom_svg[v]
        bv = pv - pu
        bl = float(np.linalg.norm(bv))
        if bl < 1e-4:
            return 1.2
        b_perp = np.array([-bv[1] / bl, bv[0] / bl], dtype=float)
        max_off = 0.0
        for st in strokes:
            mid = 0.5 * (st.p1 + st.p2)
            off = abs(float(np.dot(mid - pu, b_perp))) + 0.5 * st.stroke_width
            if off > max_off:
                max_off = off
        return max(1.2, max_off)

    def bond_visual_midpoint(self, u: int, v: int, atom_svg: list[np.ndarray]) -> np.ndarray:
        """Return midpoint of the actual rendered bond strokes between u and v."""
        key = (min(u, v), max(u, v))
        strokes = self.bond_strokes_by_pair.get(key, [])
        if not strokes:
            return 0.5 * (atom_svg[u] + atom_svg[v])
        pts = np.array([0.5 * (st.p1 + st.p2) for st in strokes], dtype=float)
        return np.mean(pts, axis=0)


def _union_boxes(boxes: list[GlyphBox]) -> tuple[float, float, float, float]:
    return (
        min(b.x1 for b in boxes),
        min(b.y1 for b in boxes),
        max(b.x2 for b in boxes),
        max(b.y2 for b in boxes),
    )


def _parse_path_points(d_attr: str) -> list[tuple[float, float]]:
    """Parse coordinate pairs from RDKit's absolute M/L/Q/C path data."""
    nums = [float(x) for x in _NUM_RE.findall(d_attr)]
    if len(nums) < 2:
        return []
    n_pairs = len(nums) // 2
    return [(nums[2 * i], nums[2 * i + 1]) for i in range(n_pairs)]


def point_to_box_dist(p: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """Euclidean distance from point ``p`` to axis-aligned rectangle ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    dx = max(x1 - float(p[0]), 0.0, float(p[0]) - x2)
    dy = max(y1 - float(p[1]), 0.0, float(p[1]) - y2)
    return math.hypot(dx, dy)


def box_to_box_dist(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Minimum Euclidean distance between two axis-aligned boxes (0.0 if overlapping)."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _orient2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def segments_intersect(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    eps: float = 1e-6,
) -> bool:
    """Return True if closed 2D line segments a1-a2 and b1-b2 intersect."""
    ax1, ay1 = float(a1[0]), float(a1[1])
    ax2, ay2 = float(a2[0]), float(a2[1])
    bx1, by1 = float(b1[0]), float(b1[1])
    bx2, by2 = float(b2[0]), float(b2[1])
    if (
        (ax1 if ax1 > ax2 else ax2) + eps < (bx1 if bx1 < bx2 else bx2)
        or (bx1 if bx1 > bx2 else bx2) + eps < (ax1 if ax1 < ax2 else ax2)
        or (ay1 if ay1 > ay2 else ay2) + eps < (by1 if by1 < by2 else by2)
        or (by1 if by1 > by2 else by2) + eps < (ay1 if ay1 < ay2 else ay2)
    ):
        return False
    abx = ax2 - ax1
    aby = ay2 - ay1
    cdx = bx2 - bx1
    cdy = by2 - by1
    o1 = abx * (by1 - ay1) - aby * (bx1 - ax1)
    o2 = abx * (by2 - ay1) - aby * (bx2 - ax1)
    o3 = cdx * (ay1 - by1) - cdy * (ax1 - bx1)
    o4 = cdx * (ay2 - by1) - cdy * (ax2 - bx1)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    if abs(o1) <= eps and min(ax1, ax2) - eps <= bx1 <= max(ax1, ax2) + eps and min(ay1, ay2) - eps <= by1 <= max(ay1, ay2) + eps:
        return True
    if abs(o2) <= eps and min(ax1, ax2) - eps <= bx2 <= max(ax1, ax2) + eps and min(ay1, ay2) - eps <= by2 <= max(ay1, ay2) + eps:
        return True
    if abs(o3) <= eps and min(bx1, bx2) - eps <= ax1 <= max(bx1, bx2) + eps and min(by1, by2) - eps <= ay1 <= max(by1, by2) + eps:
        return True
    if abs(o4) <= eps and min(bx1, bx2) - eps <= ax2 <= max(bx1, bx2) + eps and min(by1, by2) - eps <= ay2 <= max(by1, by2) + eps:
        return True
    return False


def _p2s_scalar(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    abx = x2 - x1
    aby = y2 - y1
    denom = abx * abx + aby * aby
    if denom < 1e-8:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * abx + (py - y1) * aby) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (x1 + t * abx), py - (y1 + t * aby))


def segment_to_segment_dist(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> float:
    """Minimum Euclidean distance between two 2D segments."""
    if segments_intersect(a1, a2, b1, b2):
        return 0.0
    ax1, ay1 = float(a1[0]), float(a1[1])
    ax2, ay2 = float(a2[0]), float(a2[1])
    bx1, by1 = float(b1[0]), float(b1[1])
    bx2, by2 = float(b2[0]), float(b2[1])
    d1 = _p2s_scalar(ax1, ay1, bx1, by1, bx2, by2)
    d2 = _p2s_scalar(ax2, ay2, bx1, by1, bx2, by2)
    d3 = _p2s_scalar(bx1, by1, ax1, ay1, ax2, ay2)
    d4 = _p2s_scalar(bx2, by2, ax1, ay1, ax2, ay2)
    return min(d1, d2, d3, d4)


def segment_to_box_dist(
    p1: np.ndarray,
    p2: np.ndarray,
    box: tuple[float, float, float, float],
) -> float:
    """Exact minimum Euclidean distance from segment p1-p2 to box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = box
    px1, py1 = float(p1[0]), float(p1[1])
    px2, py2 = float(p2[0]), float(p2[1])
    if (x1 <= px1 <= x2 and y1 <= py1 <= y2) or (x1 <= px2 <= x2 and y1 <= py2 <= y2):
        return 0.0
    # Fast reject if segment doesn't cross box and we only need edge distances
    c00 = np.array([x1, y1], dtype=float)
    c10 = np.array([x2, y1], dtype=float)
    c11 = np.array([x2, y2], dtype=float)
    c01 = np.array([x1, y2], dtype=float)
    return min(
        segment_to_segment_dist(p1, p2, c00, c10),
        segment_to_segment_dist(p1, p2, c10, c11),
        segment_to_segment_dist(p1, p2, c11, c01),
        segment_to_segment_dist(p1, p2, c01, c00),
    )


def ray_exit_bbox_distance(
    origin: np.ndarray,
    direction: np.ndarray,
    box: tuple[float, float, float, float],
    pad: float = 0.0,
) -> float:
    """Distance along unit ``direction`` from ``origin`` to exit ``box`` expanded by ``pad``."""
    x1, y1, x2, y2 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    ox, oy = float(origin[0]), float(origin[1])
    dx, dy = float(direction[0]), float(direction[1])
    # Slab intersection for ray origin + t * direction, t >= 0
    t_exit = float("inf")
    if abs(dx) > 1e-8:
        tx = (x2 - ox) / dx if dx > 0 else (x1 - ox) / dx
        if tx > 0:
            t_exit = min(t_exit, tx)
    if abs(dy) > 1e-8:
        ty = (y2 - oy) / dy if dy > 0 else (y1 - oy) / dy
        if ty > 0:
            t_exit = min(t_exit, ty)
    if not math.isfinite(t_exit):
        return pad
    return max(0.0, t_exit)


def parse_rdkit_svg_geometry(
    svg_text: str,
    prep_mol: Chem.Mol,
    atom_svg: list[np.ndarray],
) -> SvgSceneGeometry:
    """Parse exact glyph bounding boxes and bond strokes from RDKit MolDraw2DSVG."""
    scene = SvgSceneGeometry()
    raw_atom_glyphs: dict[int, list[GlyphBox]] = {}

    for match in _PATH_TAG_RE.finditer(svg_text):
        tag = match.group(0)
        cls_m = _CLASS_RE.search(tag)
        if cls_m is None:
            continue
        classes = cls_m.group(1).split()
        d_m = _D_RE.search(tag)
        if d_m is None:
            continue
        pts = _parse_path_points(d_m.group(1))
        if not pts:
            continue

        bond_idx: int | None = None
        atom_idxs: list[int] = []
        for c in classes:
            bm = _BOND_CLS_RE.match(c)
            if bm:
                bond_idx = int(bm.group(1))
            am = _ATOM_CLS_RE.match(c)
            if am:
                atom_idxs.append(int(am.group(1)))

        if bond_idx is not None and len(atom_idxs) >= 2:
            sw_m = _STROKE_W_RE.search(tag)
            sw = float(sw_m.group(1)) if sw_m else 2.0
            u, v = atom_idxs[0], atom_idxs[1]
            key = (min(u, v), max(u, v))
            # Handle line segments (2 pts) and filled wedges (3+ pts polygon)
            if len(pts) == 2:
                st = BondStroke(
                    bond_idx=bond_idx,
                    atom_u=u,
                    atom_v=v,
                    p1=np.array(pts[0], dtype=float),
                    p2=np.array(pts[1], dtype=float),
                    stroke_width=sw,
                )
                scene.bond_strokes.append(st)
                scene.bond_strokes_by_pair.setdefault(key, []).append(st)
            else:
                for k in range(len(pts)):
                    p_a = np.array(pts[k], dtype=float)
                    p_b = np.array(pts[(k + 1) % len(pts)], dtype=float)
                    if float(np.linalg.norm(p_b - p_a)) > 0.5:
                        st = BondStroke(
                            bond_idx=bond_idx,
                            atom_u=u,
                            atom_v=v,
                            p1=p_a,
                            p2=p_b,
                            stroke_width=sw,
                        )
                        scene.bond_strokes.append(st)
                        scene.bond_strokes_by_pair.setdefault(key, []).append(st)
        elif bond_idx is None and len(atom_idxs) == 1:
            ai = atom_idxs[0]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            lst = raw_atom_glyphs.setdefault(ai, [])
            gb = GlyphBox(
                atom_idx=ai,
                glyph_index=len(lst),
                x1=min(xs),
                y1=min(ys),
                x2=max(xs),
                y2=max(ys),
                start_pos=match.start(),
                end_pos=match.end(),
            )
            lst.append(gb)

    # Classify primary symbol glyphs vs H/subscript vs formal charge glyphs per atom
    n_atoms = prep_mol.GetNumAtoms()
    for ai, gls in raw_atom_glyphs.items():
        if ai >= n_atoms or not gls:
            continue
        atom = prep_mol.GetAtomWithIdx(ai)
        q = int(atom.GetFormalCharge())
        n_charge = 0 if q == 0 else (1 if abs(q) == 1 else len(str(abs(q))) + 1)
        if n_charge > 0 and len(gls) > n_charge:
            for g in gls[-n_charge:]:
                g.is_charge = True

        non_charge = [g for g in gls if not g.is_charge]
        if non_charge:
            sym_len = max(1, len(atom.GetSymbol()))
            p_atom = atom_svg[ai]
            # Primary heavy-atom symbol glyphs are closest to atom_svg[ai]
            ranked = sorted(
                non_charge,
                key=lambda g: math.hypot(g.cx - float(p_atom[0]), g.cy - float(p_atom[1])),
            )
            primary_set = ranked[: min(sym_len, len(ranked))]
            for g in primary_set:
                g.is_primary = True
            scene.primary_bbox_by_atom[ai] = _union_boxes(primary_set)
        else:
            scene.primary_bbox_by_atom[ai] = _union_boxes(gls)

        scene.glyphs_by_atom[ai] = gls
        scene.glyphs.extend(gls)
        scene.full_bbox_by_atom[ai] = _union_boxes(gls)
        charge_gls = [g for g in gls if g.is_charge]
        if charge_gls:
            scene.charge_glyphs_by_atom[ai] = charge_gls

    return scene


def relocate_colliding_charges(
    svg_text: str,
    prep_mol: Chem.Mol,
    atom_svg: list[np.ndarray],
    l_bond_svg: float,
) -> tuple[str, SvgSceneGeometry]:
    """Relocate any formal charge (+ / -) glyph that collides with a bond or atom glyph.

    Returns ``(updated_svg_text, updated_scene_geometry)``.
    """
    scene = parse_rdkit_svg_geometry(svg_text, prep_mol, atom_svg)
    if not scene.charge_glyphs_by_atom:
        return svg_text, scene

    min_bond_clr = max(2.6, 0.075 * l_bond_svg)
    min_glyph_clr = max(2.4, 0.068 * l_bond_svg)

    # Collect per-path (start_pos, end_pos, dx, dy) edits to apply right-to-left
    edits: list[tuple[int, int, float, float]] = []

    for ai, charge_gls in sorted(scene.charge_glyphs_by_atom.items()):
        c_box = _union_boxes(charge_gls)
        c_w = c_box[2] - c_box[0]
        c_h = c_box[3] - c_box[1]
        c_cx = 0.5 * (c_box[0] + c_box[2])
        c_cy = 0.5 * (c_box[1] + c_box[3])
        cull_r = 2.6 * l_bond_svg

        other_glyphs = [
            g.as_tuple()
            for g in scene.glyphs
            if not (g.atom_idx == ai and g.is_charge)
            and abs(g.cx - c_cx) < cull_r
            and abs(g.cy - c_cy) < cull_r
        ]
        local_strokes = [
            st
            for st in scene.bond_strokes
            if (
                max(float(st.p1[0]), float(st.p2[0])) >= c_cx - cull_r
                and min(float(st.p1[0]), float(st.p2[0])) <= c_cx + cull_r
                and max(float(st.p1[1]), float(st.p2[1])) >= c_cy - cull_r
                and min(float(st.p1[1]), float(st.p2[1])) <= c_cy + cull_r
            )
        ]
        non_charge_self = [
            g for g in scene.glyphs_by_atom.get(ai, []) if not g.is_charge
        ]
        if not non_charge_self:
            continue
        lbl_box = _union_boxes(non_charge_self)
        prim_box = scene.primary_bbox_by_atom.get(ai, lbl_box)

        def _min_clearance(test_box: tuple[float, float, float, float]) -> tuple[float, float]:
            min_b = float("inf")
            for st in local_strokes:
                d = segment_to_box_dist(st.p1, st.p2, test_box) - 0.5 * st.stroke_width
                if d < min_b:
                    min_b = d
            min_g = float("inf")
            for og in other_glyphs:
                d = box_to_box_dist(test_box, og)
                if d < min_g:
                    min_g = d
            return min_b, min_g

        cur_b, cur_g = _min_clearance(c_box)
        if cur_b >= min_bond_clr and cur_g >= min_glyph_clr:
            continue  # Already clean!

        # Search clean placements around the label box and primary symbol box
        lx1, ly1, lx2, ly2 = lbl_box
        px1, py1, px2, py2 = prim_box
        p_cx = 0.5 * (px1 + px2)
        p_cy = 0.5 * (py1 + py2)
        gap = max(2.8, 0.08 * l_bond_svg)

        # Ordered preference candidates (cx, cy, style_penalty)
        # Prefer right, above, and below before left so e.g. S+ renders as S^+ rather than +S.
        candidates: list[tuple[float, float, float]] = [
            # Slightly shifted top-right of full label / primary symbol
            (lx2 + gap + 0.5 * c_w, ly1 - 0.1 * c_h, 0.2),
            (lx2 + gap + 0.5 * c_w + 2.5, ly1 - 0.5 * c_h - 1.5, 0.35),
            # Directly above primary / label
            (p_cx + 0.4 * (px2 - px1), py1 - gap - 0.5 * c_h, 0.4),
            (p_cx, py1 - gap - 0.5 * c_h, 0.45),
            (p_cx - 0.3 * (px2 - px1), py1 - gap - 0.5 * c_h, 0.55),
            # Bottom-right and directly below primary
            (lx2 + gap + 0.5 * c_w, ly2 - 0.1 * c_h, 0.6),
            (p_cx, py2 + gap + 0.5 * c_h, 0.7),
            # Far right mid-height
            (lx2 + gap + 0.5 * c_w, 0.5 * (ly1 + ly2), 0.8),
            # Top-left, bottom-left, far-left fallbacks
            (lx1 - gap - 0.5 * c_w, ly1 + 0.2 * c_h, 1.05),
            (px1 - gap - 0.5 * c_w, py1 - 0.2 * c_h, 1.1),
            (lx1 - gap - 0.5 * c_w, ly2 - 0.1 * c_h, 1.2),
            (lx1 - gap - 0.5 * c_w, 0.5 * (ly1 + ly2), 1.3),
        ]

        # Radial sweep around primary symbol center as guaranteed fallback
        rx = 0.5 * (px2 - px1) + 0.5 * c_w
        ry = 0.5 * (py2 - py1) + 0.5 * c_h
        for extra in (gap, gap + 3.0, gap + 6.0):
            for deg in range(0, 360, 15):
                ang = math.radians(deg)
                ux, uy = math.cos(ang), math.sin(ang)
                r_dir = 1.0 / max(abs(ux) / max(rx, 4.0), abs(uy) / max(ry, 4.0))
                cand_cx = p_cx + (r_dir + extra) * ux
                cand_cy = p_cy + (r_dir + extra) * uy
                candidates.append((cand_cx, cand_cy, 1.4 + 0.15 * extra))

        best_shift: tuple[float, float] | None = None
        best_score = float("inf")
        fallback_shift: tuple[float, float] | None = None
        fallback_clr = min(cur_b, cur_g)

        for cand_cx, cand_cy, style_pen in candidates:
            dx = cand_cx - c_cx
            dy = cand_cy - c_cy
            test_box = (c_box[0] + dx, c_box[1] + dy, c_box[2] + dx, c_box[3] + dy)
            mb, mg = _min_clearance(test_box)
            eff_clr = min(mb, mg)
            if eff_clr > fallback_clr + 0.25:
                fallback_clr = eff_clr
                fallback_shift = (dx, dy)
            if mb >= min_bond_clr and mg >= min_glyph_clr:
                dist_from_prim = math.hypot(cand_cx - p_cx, cand_cy - p_cy) / max(l_bond_svg, 1.0)
                score = style_pen + 1.5 * dist_from_prim - 0.08 * min(eff_clr, 12.0)
                if score < best_score:
                    best_score = score
                    best_shift = (dx, dy)

        chosen = best_shift or fallback_shift
        if chosen is not None and (abs(chosen[0]) > 0.2 or abs(chosen[1]) > 0.2):
            dx, dy = chosen
            for cg in charge_gls:
                edits.append((cg.start_pos, cg.end_pos, dx, dy))
            # Update in-memory scene immediately so subsequent charged atoms see the moved charge
            moved = [cg.translated(dx, dy) for cg in charge_gls]
            scene.charge_glyphs_by_atom[ai] = moved
            updated_atom_gls = [
                (moved.pop(0) if g.is_charge else g) for g in scene.glyphs_by_atom[ai]
            ]
            scene.glyphs_by_atom[ai] = updated_atom_gls
            scene.full_bbox_by_atom[ai] = _union_boxes(updated_atom_gls)
            scene.glyphs = [g for gls in scene.glyphs_by_atom.values() for g in gls]

    if not edits:
        return svg_text, scene

    # Apply SVG path translations from end to start so character offsets remain valid
    updated_svg = svg_text
    for start_pos, end_pos, dx, dy in sorted(edits, key=lambda e: e[0], reverse=True):
        orig_tag = updated_svg[start_pos:end_pos]
        if "transform=" in orig_tag:
            new_tag = orig_tag
        else:
            new_tag = orig_tag.replace(
                "<path ",
                f"<path transform='translate({dx:.2f},{dy:.2f})' ",
                1,
            )
        updated_svg = updated_svg[:start_pos] + new_tag + updated_svg[end_pos:]

    # Re-parse updated SVG cleanly? No, transform='translate(...)' wouldn't change `d` nums,
    # so keep the already-updated `scene` which reflects the exact translated coordinates!
    return updated_svg, scene
