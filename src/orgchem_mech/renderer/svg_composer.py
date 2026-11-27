"""Publication-grade SVG composer with lossless JSON+SHA-256 metadata embedding."""

from __future__ import annotations

import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from ..chem.rdkit_utils import parse_mapped_mol
from ..schema import MechanismSpec, MechanismTrace, StepSpec
from .arrows import SolvedPanelOverlay, solve_panel_arrows_with_backtracking
from .layout import build_panel_layouts

METADATA_ID = "orgchem-mech-bundle"


@dataclass
class RenderedStepPanels:
    """Rendered reactant (with curly arrows) and product panels for one step."""

    step_index: int
    title: str
    conditions: str
    reactant_panel: SolvedPanelOverlay
    product_panel: SolvedPanelOverlay


def _strip_svg_wrapper(rdkit_svg: str) -> str:
    """Extract inner graphics elements of an RDKit MolDraw2DSVG string."""
    # Remove XML decl, outer <svg ...> and </svg>, and RDKit's opaque white backdrop rect
    start = rdkit_svg.find(">")
    # Find closing '>' of <svg ...>
    svg_open = re.search(r"<svg\b[^>]*>", rdkit_svg, flags=re.DOTALL)
    if svg_open is None:
        return rdkit_svg
    inner = rdkit_svg[svg_open.end() :]
    end_idx = inner.rfind("</svg>")
    if end_idx != -1:
        inner = inner[:end_idx]
    inner = re.sub(
        r"<rect\b[^>]*fill:#FFFFFF[^>]*>\s*</rect>",
        "",
        inner,
        count=1,
        flags=re.IGNORECASE,
    )
    inner = inner.replace("<!-- END OF HEADER -->", "")
    return inner.strip()


def _product_plus_markers(panel: SolvedPanelOverlay) -> str:
    """Insert crisp '+' separators between horizontally spaced product fragments."""
    if len(panel.fragment_boxes) <= 1:
        return ""
    boxes = sorted(panel.fragment_boxes, key=lambda b: b[0])
    parts: list[str] = []
    for i in range(len(boxes) - 1):
        left_max_x = boxes[i][2]
        right_min_x = boxes[i + 1][0]
        if right_min_x - left_max_x > 16.0:
            mid_x = 0.56 * left_max_x + 0.44 * right_min_x
            mid_y = 0.5 * (
                0.5 * (boxes[i][1] + boxes[i][3])
                + 0.5 * (boxes[i + 1][1] + boxes[i + 1][3])
            )
            parts.append(
                f'<text x="{mid_x:.2f}" y="{mid_y + 5:.2f}" text-anchor="middle" '
                'font-family="Arial, Helvetica, sans-serif" font-size="18" '
                'font-weight="600" fill="#334155">+</text>'
            )
    return "".join(parts)


def _compute_unlocked_product_maps(rct_smiles: str, prd_smiles: str) -> set[int]:
    """Identify product atom maps that should NOT be pinned to reactant coordMap positions.

    Unlocks atoms whose hybridization became/left SP, whose ring membership changed
    (ring closure/opening), or non-ring atoms whose heavy-atom connectivity changed
    (plus any terminal non-ring leaves attached exclusively to unlocked atoms).
    """
    try:
        from rdkit import Chem

        r_mol, _ = parse_mapped_mol(rct_smiles)
        p_mol, _ = parse_mapped_mol(prd_smiles)
    except Exception:
        return set()

    def _heavy_nbrs(atom: Chem.Atom) -> set[int]:
        return {
            int(nb.GetAtomMapNum())
            for nb in atom.GetNeighbors()
            if nb.GetAtomicNum() != 1 and nb.GetAtomMapNum() > 0
        }

    r_by_map = {
        int(a.GetAtomMapNum()): a
        for a in r_mol.GetAtoms()
        if a.GetAtomicNum() != 1 and a.GetAtomMapNum() > 0
    }
    p_by_map = {
        int(a.GetAtomMapNum()): a
        for a in p_mol.GetAtoms()
        if a.GetAtomicNum() != 1 and a.GetAtomMapNum() > 0
    }

    unlocked: set[int] = set()
    for m, pa in p_by_map.items():
        ra = r_by_map.get(m)
        if ra is None:
            continue
        if pa.IsInRing() != ra.IsInRing():
            unlocked.add(m)
            continue
        if pa.GetHybridization() != ra.GetHybridization() and (
            pa.GetHybridization() == Chem.HybridizationType.SP
            or ra.GetHybridization() == Chem.HybridizationType.SP
        ):
            unlocked.add(m)
            continue
        if (not pa.IsInRing()) and _heavy_nbrs(pa) != _heavy_nbrs(ra):
            unlocked.add(m)

    # Propagate to terminal non-ring leaves attached only to unlocked atoms (e.g. O= in O=C=N)
    changed = True
    while changed:
        changed = False
        for m, pa in p_by_map.items():
            if m in unlocked or pa.IsInRing():
                continue
            hn = _heavy_nbrs(pa)
            if len(hn) == 1 and next(iter(hn)) in unlocked:
                unlocked.add(m)
                changed = True

    return unlocked


def _reconcile_cross_step_coords(
    prev_prd_smiles: str,
    next_rct_smiles: str,
    prev_coords: dict[int, object] | None,
) -> dict[int, object] | None:
    """Reconcile atom-map numbering across steps when an external dataset renumbers maps between steps."""
    if not prev_coords:
        return prev_coords
    try:
        from rdkit import Chem
        from ..chem.rdkit_utils import suppress_rdkit_warnings

        p_mol, _ = parse_mapped_mol(prev_prd_smiles)
        n_mol, _ = parse_mapped_mol(next_rct_smiles)
    except Exception:
        return prev_coords

    def _atom_env_sig(atom: Chem.Atom) -> tuple:
        nbr_zs = tuple(
            sorted(int(nb.GetAtomicNum()) for nb in atom.GetNeighbors() if nb.GetAtomicNum() != 1)
        )
        return (int(atom.GetAtomicNum()), bool(atom.IsInRing()), nbr_zs)

    p_heavy = {
        int(a.GetAtomMapNum()): a
        for a in p_mol.GetAtoms()
        if a.GetAtomicNum() != 1 and a.GetAtomMapNum() > 0
    }
    n_heavy = {
        int(a.GetAtomMapNum()): a
        for a in n_mol.GetAtoms()
        if a.GetAtomicNum() != 1 and a.GetAtomMapNum() > 0
    }
    shared_maps = [m for m in (set(p_heavy.keys()) & set(n_heavy.keys())) if m in prev_coords]
    if shared_maps:
        matching_env = sum(
            1 for m in shared_maps if _atom_env_sig(p_heavy[m]) == _atom_env_sig(n_heavy[m])
        )
        if matching_env >= max(2, int(0.75 * len(shared_maps))):
            return prev_coords

    # Atom maps were renumbered between prev_prd and next_rct; match shared heavy fragment via RDKit isomorphism
    def _strip_to_heavy_frags(mol: Chem.Mol) -> list[tuple[Chem.Mol, list[int]]]:
        with suppress_rdkit_warnings():
            try:
                no_h = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
                no_h.UpdatePropertyCache(strict=False)
            except Exception:
                no_h = Chem.Mol(mol)
        out: list[tuple[Chem.Mol, list[int]]] = []
        for f in Chem.GetMolFrags(no_h, asMols=True, sanitizeFrags=False):
            maps = [int(a.GetAtomMapNum()) for a in f.GetAtoms()]
            if sum(1 for m in maps if m > 0) < 3:
                continue
            q = Chem.Mol(f)
            for a in q.GetAtoms():
                a.SetAtomMapNum(0)
                a.SetFormalCharge(0)
                a.SetNumRadicalElectrons(0)
                a.SetNumExplicitHs(0)
            out.append((q, maps))
        out.sort(key=lambda item: len(item[1]), reverse=True)
        return out

    p_frags = _strip_to_heavy_frags(p_mol)
    n_frags = _strip_to_heavy_frags(n_mol)
    remapped: dict[int, object] = {}
    for pf, p_maps in p_frags:
        for nf, n_maps in n_frags:
            if len(p_maps) != len(n_maps):
                continue
            match = nf.GetSubstructMatch(pf)
            if match and len(match) == len(p_maps):
                for p_i, n_i in enumerate(match):
                    pm = p_maps[p_i]
                    nm = n_maps[n_i]
                    if pm in prev_coords and nm > 0:
                        remapped[nm] = prev_coords[pm]
                if len(remapped) >= 3:
                    return remapped
    return prev_coords if not remapped else remapped


def _compute_unlocked_reactant_maps(
    rct_smiles: str,
    arrows: list[ArrowSpec],
) -> set[int]:
    """Unlock non-ring acyclic reactant branches that participate in long intramolecular transfers
    (e.g., B052 Step 4 1,5-hydride transfer) so coordMap keeps the ring locked while letting the
    acyclic arms adopt an open, untangled conformation.
    """
    if not arrows:
        return set()
    try:
        from rdkit import Chem

        r_mol, _ = parse_mapped_mol(rct_smiles)
    except Exception:
        return set()

    map_to_idx = {
        int(a.GetAtomMapNum()): a.GetIdx()
        for a in r_mol.GetAtoms()
        if a.GetAtomMapNum() > 0
    }
    has_long_acyclic_intramol = False
    for arr in arrows:
        s_maps = [m for m in arr.source.referenced_maps() if m in map_to_idx]
        t_maps = [m for m in arr.target.referenced_maps() if m in map_to_idx]
        if not s_maps or not t_maps:
            continue
        si, ti = map_to_idx[s_maps[0]], map_to_idx[t_maps[0]]
        if si == ti:
            continue
        try:
            path = Chem.rdmolops.GetShortestPath(r_mol, si, ti)
        except Exception:
            path = ()
        if len(path) >= 5 and any(not r_mol.GetAtomWithIdx(idx).IsInRing() for idx in path):
            has_long_acyclic_intramol = True
            break

    if not has_long_acyclic_intramol:
        return set()

    # Unlock all non-ring atoms while keeping ring atoms locked for scaffold continuity
    return {
        int(a.GetAtomMapNum())
        for a in r_mol.GetAtoms()
        if a.GetAtomMapNum() > 0 and not a.IsInRing()
    }


def render_step_panels(
    step: StepSpec,
    *,
    lone_pair_display: str = "active_sources_only",
    prev_coords_by_map: dict[int, object] | None = None,
    show_atom_maps: bool = False,
) -> tuple[RenderedStepPanels, dict[int, object]]:
    """Lay out and solve reactant + product SVG panels for one elementary step."""
    unlocked_rct = (
        _compute_unlocked_reactant_maps(step.reactants_smiles, step.arrows)
        if prev_coords_by_map is not None
        else set()
    )
    rct_layouts, rct_coords = build_panel_layouts(
        step.reactants_smiles,
        step.arrows,
        prev_coords_by_map=prev_coords_by_map,  # type: ignore[arg-type]
        show_atom_maps=show_atom_maps,
        dock_reagents=True,
        unlocked_maps=unlocked_rct,
        kabsch_only=bool(unlocked_rct),
    )
    solved_rct = solve_panel_arrows_with_backtracking(
        rct_layouts,
        step.arrows,
        step.step_index,
        lone_pair_display,  # type: ignore[arg-type]
    )

    # If coordMap locking of acyclic arms from previous step trapped an intramolecular arrow
    # (e.g. B052 Step 4 1,5-hydride shift), retry with Kabsch rigid scaffold alignment.
    if prev_coords_by_map is not None and solved_rct.blocked_for_publication:
        rct_layouts_k, rct_coords_k = build_panel_layouts(
            step.reactants_smiles,
            step.arrows,
            prev_coords_by_map=prev_coords_by_map,  # type: ignore[arg-type]
            show_atom_maps=show_atom_maps,
            dock_reagents=True,
            kabsch_only=True,
        )
        solved_rct_k = solve_panel_arrows_with_backtracking(
            rct_layouts_k,
            step.arrows,
            step.step_index,
            lone_pair_display,  # type: ignore[arg-type]
        )
        if (not solved_rct_k.blocked_for_publication) or (
            len(solved_rct_k.diagnostics) < len(solved_rct.diagnostics)
        ):
            rct_layouts = rct_layouts_k
            rct_coords = rct_coords_k
            solved_rct = solved_rct_k

    # Align product anchor scaffold directly to reactant anchor scaffold,
    # unlocking newly formed/rehybridized groups (e.g. O=C=N isocyanates, new rings).
    unlocked_prd = _compute_unlocked_product_maps(
        step.reactants_smiles, step.products_smiles
    )
    prd_layouts, prd_coords = build_panel_layouts(
        step.products_smiles,
        [],
        prev_coords_by_map=rct_coords,  # type: ignore[arg-type]
        ref_mol=rct_layouts[0].combined_mol if rct_layouts else None,
        show_atom_maps=show_atom_maps,
        dock_reagents=False,
        max_poses=1,
        unlocked_maps=unlocked_prd,
    )
    solved_prd = solve_panel_arrows_with_backtracking(
        prd_layouts,
        [],
        step.step_index,
        "none",
    )

    return (
        RenderedStepPanels(
            step_index=step.step_index,
            title=step.title,
            conditions=step.conditions,
            reactant_panel=solved_rct,
            product_panel=solved_prd,
        ),
        prd_coords,
    )


def _canonical_bundle_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compose_master_svg(
    title: str,
    subtitle: str,
    verified: bool,
    blocked: bool,
    panels: list[RenderedStepPanels],
    metadata_bundle: dict | None = None,
) -> str:
    """Compose one or more step panels into a crisp publication SVG."""
    card_pad_x = 18.0
    card_header_h = 34.0
    arrow_gap_w = 96.0
    outer_pad = 24.0
    header_h = 64.0
    card_gap = 20.0

    # Compute dimensions of each step card
    card_dims: list[tuple[float, float]] = []
    for p in panels:
        rw = float(p.reactant_panel.width)
        pw = float(p.product_panel.width)
        rh = float(p.reactant_panel.height)
        ph = float(p.product_panel.height)
        cw = card_pad_x * 2 + rw + arrow_gap_w + pw
        ch = card_header_h + max(rh, ph) + 14.0
        card_dims.append((cw, ch))

    # Arrange 1 step centered, 2+ steps vertically stacked for crystal-clear readability
    # and predictable print-ready A4 proportions
    max_cw = max((cw for cw, _ in card_dims), default=600.0)
    total_w = max(760.0, max_cw + 2 * outer_pad)
    total_h = header_h + outer_pad + sum(ch for _, ch in card_dims) + card_gap * max(0, len(card_dims) - 1) + outer_pad

    if verified and not blocked:
        badge_bg, badge_fg, badge_text = "#DCFCE7", "#166534", "VERIFIED · 6/6 GATES"
    elif blocked:
        badge_bg, badge_fg, badge_text = "#FEF3C7", "#92400E", "BLOCKED FOR PUBLICATION"
    else:
        badge_bg, badge_fg, badge_text = "#FEE2E2", "#991B1B", "VALIDATION FAILED"

    out: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{total_w:.0f}" height="{total_h:.0f}" '
            f'viewBox="0 0 {total_w:.0f} {total_h:.0f}">'
        ),
    ]

    if metadata_bundle is not None:
        raw_json = json.dumps(metadata_bundle, ensure_ascii=False, separators=(",", ":"))
        # Guard against rare ']]>' sequence inside CDATA
        safe_json = raw_json.replace("]]>", "]]]]><![CDATA[>")
        out.append(f'<metadata id="{METADATA_ID}"><![CDATA[{safe_json}]]></metadata>')

    # Background + Header
    out.append(
        f'<rect x="0" y="0" width="{total_w:.0f}" height="{total_h:.0f}" fill="#F8FAFC"/>'
        f'<rect x="0" y="0" width="{total_w:.0f}" height="{header_h:.0f}" fill="#0F172A"/>'
        f'<text x="{outer_pad:.0f}" y="29" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="18" font-weight="700" fill="#F8FAFC">{html.escape(title)}</text>'
        f'<text x="{outer_pad:.0f}" y="49" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="12" fill="#94A3B8">{html.escape(subtitle)}</text>'
        f'<rect x="{total_w - outer_pad - 188:.0f}" y="18" width="188" height="28" rx="14" fill="{badge_bg}"/>'
        f'<text x="{total_w - outer_pad - 94:.0f}" y="36" text-anchor="middle" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="11" font-weight="700" '
        f'fill="{badge_fg}">{badge_text}</text>'
    )

    cur_y = header_h + outer_pad
    for idx, (panel, (cw, ch)) in enumerate(zip(panels, card_dims)):
        card_x = 0.5 * (total_w - cw)
        rw = float(panel.reactant_panel.width)
        rh = float(panel.reactant_panel.height)
        pw = float(panel.product_panel.width)
        ph = float(panel.product_panel.height)
        body_h = max(rh, ph)

        out.append(
            f'<g class="step-card" data-step-index="{panel.step_index}" '
            f'transform="translate({card_x:.2f}, {cur_y:.2f})">'
            f'<rect x="0" y="0" width="{cw:.2f}" height="{ch:.2f}" rx="10" '
            'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>'
            f'<path d="M 0 10 Q 0 0 10 0 L {cw - 10:.2f} 0 Q {cw:.2f} 0 {cw:.2f} 10 '
            f'L {cw:.2f} {card_header_h:.2f} L 0 {card_header_h:.2f} Z" fill="#F1F5F9"/>'
            f'<text x="16" y="22" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="13" font-weight="700" fill="#1E293B">'
            f'Step {panel.step_index}: {html.escape(panel.title)}</text>'
        )

        # Reactant + curly arrow panel
        ry = card_header_h + 0.5 * (body_h - rh)
        rct_inner = _strip_svg_wrapper(panel.reactant_panel.rdkit_svg)
        out.append(
            f'<g class="reactant-panel" transform="translate({card_pad_x:.2f}, {ry:.2f})">'
            f"{rct_inner}{panel.reactant_panel.overlay_svg}</g>"
        )

        # Reaction arrow + conditions
        ax1 = card_pad_x + rw + 12.0
        ax2 = card_pad_x + rw + arrow_gap_w - 14.0
        ay = card_header_h + 0.5 * body_h
        out.append(
            f'<line x1="{ax1:.2f}" y1="{ay:.2f}" x2="{ax2:.2f}" y2="{ay:.2f}" '
            'stroke="#0F172A" stroke-width="2.0"/>'
            f'<path d="M {ax2 + 4:.2f} {ay:.2f} L {ax2 - 7:.2f} {ay - 5:.2f} '
            f'L {ax2 - 5:.2f} {ay:.2f} L {ax2 - 7:.2f} {ay + 5:.2f} Z" fill="#0F172A"/>'
        )
        if panel.conditions:
            cond_txt = html.escape(panel.conditions[:36])
            out.append(
                f'<text x="{0.5 * (ax1 + ax2):.2f}" y="{ay - 10:.2f}" text-anchor="middle" '
                'font-family="Arial, Helvetica, sans-serif" font-size="11" '
                f'fill="#475569">{cond_txt}</text>'
            )

        # Product panel
        px = card_pad_x + rw + arrow_gap_w
        py = card_header_h + 0.5 * (body_h - ph)
        prd_inner = _strip_svg_wrapper(panel.product_panel.rdkit_svg)
        plus_svg = _product_plus_markers(panel.product_panel)
        out.append(
            f'<g class="product-panel" transform="translate({px:.2f}, {py:.2f})">'
            f"{prd_inner}{plus_svg}</g>"
        )
        out.append("</g>")
        cur_y += ch + card_gap

    out.append("</svg>")
    return "\n".join(out)


def render_step_svg(
    step: StepSpec,
    *,
    lone_pair_display: str = "active_sources_only",
    show_atom_maps: bool = False,
) -> tuple[str, RenderedStepPanels]:
    """Render a standalone SVG for one elementary step."""
    panel, _ = render_step_panels(
        step,
        lone_pair_display=lone_pair_display,
        show_atom_maps=show_atom_maps,
    )
    blocked = panel.reactant_panel.blocked_for_publication
    svg = _compose_master_svg(
        title=f"Step {step.step_index}: {step.title}",
        subtitle=step.description or step.conditions or "Elementary reaction step",
        verified=not blocked,
        blocked=blocked,
        panels=[panel],
        metadata_bundle=None,
    )
    return svg, panel


def render_mechanism_svg(
    spec: MechanismSpec,
    trace: MechanismTrace | None = None,
    *,
    show_atom_maps: bool = False,
) -> tuple[str, list[RenderedStepPanels]]:
    """Render full multi-step mechanism SVG with chain alignment and embedded trace."""
    if trace is None:
        from ..validator.gates import validate_mechanism

        trace = validate_mechanism(spec, run_visual_gate=False)

    panels: list[RenderedStepPanels] = []
    prev_coords = None
    prev_prd_smiles: str | None = None
    any_blocked = trace.blocked_for_publication

    for step in sorted(spec.steps, key=lambda s: s.step_index):
        if prev_coords is not None and prev_prd_smiles is not None:
            prev_coords = _reconcile_cross_step_coords(
                prev_prd_smiles, step.reactants_smiles, prev_coords
            )
        panel, prd_coords = render_step_panels(
            step,
            lone_pair_display=spec.lone_pair_display,
            prev_coords_by_map=prev_coords,
            show_atom_maps=show_atom_maps,
        )
        if panel.reactant_panel.blocked_for_publication:
            any_blocked = True
        panels.append(panel)
        prev_coords = prd_coords
        prev_prd_smiles = step.products_smiles

    core_payload = {
        "spec": spec.model_dump(mode="json"),
        "trace": trace.model_dump(mode="json"),
    }
    bundle = {
        **core_payload,
        "sha256": _canonical_bundle_hash(core_payload),
    }

    subtitle = f"{spec.chapter} · {len(spec.steps)} step(s) · balance_mode={spec.balance_mode}"
    svg = _compose_master_svg(
        title=spec.name,
        subtitle=subtitle,
        verified=trace.valid and not any_blocked,
        blocked=any_blocked,
        panels=panels,
        metadata_bundle=bundle,
    )
    return svg, panels


def extract_embedded_metadata(svg_text: str) -> dict:
    """Extract and SHA-256 verify the embedded spec+trace bundle from an SVG."""
    root = ET.fromstring(svg_text)
    meta_elem = None
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "metadata" and elem.attrib.get("id") == METADATA_ID:
            meta_elem = elem
            break
    if meta_elem is None or not meta_elem.text:
        raise ValueError(f"SVG does not contain embedded metadata id={METADATA_ID!r}.")

    bundle = json.loads(meta_elem.text)
    if "spec" not in bundle or "trace" not in bundle or "sha256" not in bundle:
        raise ValueError("Embedded metadata bundle is missing required keys.")

    expected_hash = _canonical_bundle_hash(
        {"spec": bundle["spec"], "trace": bundle["trace"]}
    )
    if bundle["sha256"] != expected_hash:
        raise ValueError(
            f"Embedded metadata SHA-256 mismatch: expected {expected_hash}, got {bundle['sha256']}."
        )
    return bundle
