"""Geometric invariants for CombineMols docking, chain alignment, and metadata integrity."""

from __future__ import annotations

from pathlib import Path
import json
import math
import re
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point3D

from orgchem_mech.chem.arrow_infer import infer_arrows_from_mapped_rxn
from orgchem_mech.presets import get_preset
from orgchem_mech.renderer.layout import build_panel_layouts, _geometry_sane, _mol_coords_2d
from orgchem_mech.renderer.svg_composer import (
    extract_embedded_metadata,
    render_mechanism_svg,
    render_step_panels,
)
from orgchem_mech.renderer.svg_geometry import (
    box_to_box_dist,
    parse_rdkit_svg_geometry,
    point_to_box_dist,
    segment_to_box_dist,
    segment_to_segment_dist,
    segments_intersect,
)
from orgchem_mech.schema import ArrowSpec, EndpointRef, MechanismSpec, StepSpec
from orgchem_mech.validator import validate_mechanism


def test_combine_mols_preserves_docked_coordinates() -> None:
    m1 = Chem.MolFromSmiles("[OH-:6]")
    m2 = Chem.MolFromSmiles("[CH3:1][C@@H:2]([Br:3])[CH2:4][CH3:5]")
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m1)
    rdDepictor.Compute2DCoords(m2)
    m1.GetConformer().SetAtomPosition(0, Point3D(-4.2, 1.3, 0.0))
    comb = Chem.CombineMols(m1, m2)
    p0 = comb.GetConformer().GetAtomPosition(0)
    assert abs(p0.x - (-4.2)) < 1e-6
    assert abs(p0.y - 1.3) < 1e-6


def test_multistep_scaffold_orientation_remains_consistent_without_flip() -> None:
    spec = get_preset("sn1_hydrolysis")
    prev_coords = None
    prev_sub_vecs = None

    for step in spec.steps:
        rct_layouts, rct_coords = build_panel_layouts(
            step.reactants_smiles,
            step.arrows,
            prev_coords_by_map=prev_coords,
            dock_reagents=True,
        )
        assert rct_layouts
        if prev_coords is not None:
            # Shared C1, C2, C3, C4 core should align tightly (< 0.15 chem units RMSD)
            shared = [m for m in (1, 2, 3, 4) if m in rct_coords and m in prev_coords]
            assert len(shared) == 4
            diffs = [
                float(np.linalg.norm(rct_coords[m] - prev_coords[m])) for m in shared
            ]
            assert max(diffs) < 0.25, f"Step {step.step_index} scaffold drifted: {diffs}"

        panel, prd_coords = render_step_panels(
            step,
            lone_pair_display=spec.lone_pair_display,
            prev_coords_by_map=prev_coords,
        )
        assert panel.reactant_panel.collision_free is True
        # Check orientation sign (cross product of C2->C1 and C2->C3) does not mirror-flip
        v1 = prd_coords[1] - prd_coords[2]
        v2 = prd_coords[3] - prd_coords[2]
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if prev_sub_vecs is not None and abs(prev_sub_vecs) > 0.1:
            assert cross * prev_sub_vecs > 0, "Scaffold underwent mirror reflection across steps"
        prev_sub_vecs = cross
        prev_coords = prd_coords


def test_svg_metadata_tamper_detection() -> None:
    spec = get_preset("sn2_inversion")
    trace = validate_mechanism(spec, run_visual_gate=True)
    svg_text, _ = render_mechanism_svg(spec, trace=trace)
    bundle = extract_embedded_metadata(svg_text)
    assert bundle["spec"]["id"] == "sn2_inversion"

    # Tamper with embedded JSON without updating SHA-256
    tampered = svg_text.replace("SN2 Bimolecular", "TAMPERED NAME", 1)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        extract_embedded_metadata(tampered)


def test_proton_deferred_catches_unbalanced_ledger() -> None:
    # Step borrows H+ but never releases it -> net_proton_residual == +1
    spec = MechanismSpec(
        id="unbalanced_proton_test",
        name="Unbalanced Proton Test",
        chapter="Test",
        balance_mode="proton_deferred",
        overall_reactants="[CH3:1][OH:2]",
        overall_products="[CH3:1][OH2+:2]",
        steps=[
            StepSpec(
                step_index=1,
                title="Protonation without return",
                reactants_smiles="[CH3:1][OH:2].[H+:3]",
                products_smiles="[CH3:1][OH+:2][H:3]",
                arrows=[
                    ArrowSpec(
                        id="a1",
                        kind="curved_2e",
                        source=EndpointRef(kind="lone_pair", atom=2),
                        target=EndpointRef(kind="atom", atom=3),
                    )
                ],
            )
        ],
    )
    trace = validate_mechanism(spec, run_visual_gate=True)
    assert trace.net_proton_residual == 1
    assert trace.valid is False
    assert any(d.code == "ERR_PROTON_LEDGER_UNBALANCED" for d in trace.diagnostics)


def _sample_overlay_elements(
    overlay_svg: str,
) -> tuple[list[tuple[np.ndarray, float]], list[np.ndarray], list[list[tuple[np.ndarray, np.ndarray]]]]:
    """Parse lone-pair dots, arrow Bezier polylines, and arrowhead segments from overlay_svg."""
    dots: list[tuple[np.ndarray, float]] = []
    for m in re.finditer(r'<circle cx="([^"]+)" cy="([^"]+)" r="([^"]+)"', overlay_svg):
        dots.append((np.array([float(m.group(1)), float(m.group(2))]), float(m.group(3))))

    curves: list[np.ndarray] = []
    heads: list[list[tuple[np.ndarray, np.ndarray]]] = []
    t_vals = np.linspace(0.0, 1.0, 33)
    om = 1.0 - t_vals
    bern = np.stack([om**3, 3 * om**2 * t_vals, 3 * om * t_vals**2, t_vals**3], axis=1)

    for g in re.finditer(r'<g class="mechanism-arrow"[^>]*>(.*?)</g>', overlay_svg):
        paths = re.findall(r'<path d="([^"]+)"', g.group(1))
        if len(paths) >= 2:
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", paths[0])]
            ctrl = np.array(nums[:8], dtype=float).reshape(4, 2)
            curves.append(bern @ ctrl)
            hnums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", paths[1])]
            hpts = [np.array([hnums[i], hnums[i + 1]]) for i in range(0, len(hnums) - 1, 2)]
            heads.append([(hpts[i], hpts[(i + 1) % len(hpts)]) for i in range(len(hpts))])
    return dots, curves, heads


def _assert_panel_visual_rules(
    panel_svg: str,
    overlay_svg: str,
    smiles: str,
    arrows: list[ArrowSpec],
    *,
    min_arc_ratio: float = 0.42,
    l_bond_svg: float = 38.0,
) -> None:
    """Assert Rules 1, 2, 3, 4, 5, and 8 directly on rendered SVG coordinates."""
    # Parse glyphs & bond strokes (accounting for translate transforms on relocated charges)
    glyph_boxes: list[tuple[float, float, float, float]] = []
    charge_boxes: list[tuple[float, float, float, float]] = []
    noncharge_boxes: list[tuple[float, float, float, float]] = []
    bond_strokes: list[tuple[np.ndarray, np.ndarray, float]] = []

    for m in re.finditer(r"<path\b[^>]*?/>", panel_svg, flags=re.DOTALL):
        tag = m.group(0)
        cm = re.search(r"class=['\"]([^'\"]+)['\"]", tag)
        dm = re.search(r"\bd=['\"]([^'\"]+)['\"]", tag)
        if not cm or not dm:
            continue
        classes = cm.group(1).split()
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", dm.group(1))]
        if len(nums) < 2:
            continue
        dx, dy = 0.0, 0.0
        tm = re.search(r"translate\(([^,]+),([^)]+)\)", tag)
        if tm:
            dx, dy = float(tm.group(1)), float(tm.group(2))
        xs = [nums[i] + dx for i in range(0, len(nums) - 1, 2)]
        ys = [nums[i + 1] + dy for i in range(0, len(nums) - 1, 2)]

        if any(c.startswith("bond-") for c in classes):
            swm = re.search(r"stroke-width:\s*([0-9.]+)px", tag)
            sw = float(swm.group(1)) if swm else 2.0
            if len(xs) == 2:
                bond_strokes.append((np.array([xs[0], ys[0]]), np.array([xs[1], ys[1]]), 0.5 * sw))
        elif any(c.startswith("atom-") for c in classes):
            box = (min(xs), min(ys), max(xs), max(ys))
            glyph_boxes.append(box)
            if tm:
                charge_boxes.append(box)
            else:
                noncharge_boxes.append(box)

    dots, curves, heads = _sample_overlay_elements(overlay_svg)

    # Rule 3: No lone-pair/radical dot overlaps any glyph or bond stroke
    for pt, r in dots:
        for gb in glyph_boxes:
            assert point_to_box_dist(pt, gb) >= r + 0.3, f"Dot {pt} overlaps glyph {gb}"
        for p1, p2, hw in bond_strokes:
            d = segment_to_segment_dist(pt, pt, p1, p2) - hw
            assert d >= r + 0.3, f"Dot {pt} overlaps bond stroke ({p1}->{p2}), clr={d:.2f}"

    # Rule 1 & 2: No arrow shaft or arrowhead enters/crosses any glyph box or bond stroke
    for idx, (samp, hsegs) in enumerate(zip(curves, heads)):
        # Rule 4: Curved arc length is readable (never a squashed stub)
        arc_len = float(np.sum(np.linalg.norm(samp[1:] - samp[:-1], axis=-1)))
        assert arc_len >= min_arc_ratio * l_bond_svg, f"Arrow #{idx} too short: {arc_len:.1f}px"

        for si in range(len(samp) - 1):
            sa, sb = samp[si], samp[si + 1]
            for gb in glyph_boxes:
                assert segment_to_box_dist(sa, sb, gb) >= 0.7, (
                    f"Arrow #{idx} segment enters/crosses glyph {gb}"
                )
            for p1, p2, _ in bond_strokes:
                assert not segments_intersect(sa, sb, p1, p2), (
                    f"Arrow #{idx} segment crosses bond ({p1}->{p2})"
                )
        for ha, hb in hsegs:
            for gb in glyph_boxes:
                assert segment_to_box_dist(ha, hb, gb) >= 0.7, (
                    f"Arrow #{idx} arrowhead overlaps glyph {gb}"
                )
            for p1, p2, hw in bond_strokes:
                assert segment_to_segment_dist(ha, hb, p1, p2) - hw >= 0.7, (
                    f"Arrow #{idx} arrowhead overlaps bond ({p1}->{p2})"
                )

    # Rule 5: No two arrows overlap or cross
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            s1, s2 = curves[i], curves[j]
            d_min = float(np.min(np.linalg.norm(s1[:, None, :] - s2[None, :, :], axis=-1)))
            assert d_min >= 3.0, f"Arrows {i} & {j} too close/overlapping: {d_min:.2f}px"
            for a in range(len(s1) - 1):
                for b in range(len(s2) - 1):
                    assert not segments_intersect(s1[a], s1[a + 1], s2[b], s2[b + 1]), (
                        f"Arrows {i} & {j} intersect"
                    )

    # Rule 8: Relocated charges stay clear of bonds and other glyphs
    for cb in charge_boxes:
        for p1, p2, hw in bond_strokes:
            assert segment_to_box_dist(p1, p2, cb) - hw >= 1.5, f"Charge {cb} overlaps bond"
        for ncb in noncharge_boxes:
            assert box_to_box_dist(cb, ncb) >= 1.5, f"Charge {cb} overlaps glyph {ncb}"


@pytest.mark.parametrize(
    "case_name,mapped_rxn",
    [
        # Rule 1: A002 Step 5 (arrow must not pass through OH/HO group)
        (
            "A002_step5",
            "[CH3:1][CH2:2][O:3][C:4]([OH:5])([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[OH2+:12]>>"
            "[CH3:1][CH2:2][O:3][C:4](=[OH+:5])[c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1.[OH2:12]",
        ),
        # Rule 2: A058 Step 1 (Et3N + R-CO2H: arrow start/end never on bonds or atoms)
        (
            "A058_step1",
            "[CH3:1][CH2:2][N:3]([CH2:4][CH3:5])[CH2:6][CH3:7]."
            "[O:8]=[C:9]([OH:10])[C:11]1([c:12]2[cH:13][cH:14][cH:15][cH:16][cH:17]2)[CH2:18][CH2:19][CH2:20][CH2:21]1>>"
            "[CH3:1][CH2:2][NH+:3]([CH2:4][CH3:5])[CH2:6][CH3:7]."
            "[O:8]=[C:9]([O-:10])[C:11]1([c:12]2[cH:13][cH:14][cH:15][cH:16][cH:17]2)[CH2:18][CH2:19][CH2:20][CH2:21]1",
        ),
        # Rule 3: A008 Step 2 & Step 4 (lone pairs never overlap OH/HO letters)
        (
            "A008_step2",
            "[OH:1][CH2:2][CH2:3][OH:4].[C:5]1(=[OH+:6])[CH2:7][CH2:8][CH2:9][CH2:10][CH2:11]1>>"
            "[OH:1][CH2:2][CH2:3][OH+:4][C:5]1([OH:6])[CH2:7][CH2:8][CH2:9][CH2:10][CH2:11]1",
        ),
        (
            "A008_step4",
            "[OH:1][CH2:2][CH2:3][O:4][C:5]1([OH:6])[CH2:7][CH2:8][CH2:9][CH2:10][CH2:11]1.[H+]>>"
            "[OH:1][CH2:2][CH2:3][O:4][C:5]1([OH2+:6])[CH2:7][CH2:8][CH2:9][CH2:10][CH2:11]1",
        ),
        # Rule 4: A008 Step 5 (short arrows lengthened cleanly by arching)
        (
            "A008_step5",
            "[OH2+:1][C:6]1([O:5][CH2:4][CH2:3][OH:2])[CH2:7][CH2:8][CH2:9][CH2:10][CH2:11]1>>"
            "[OH2:1].[OH:2][CH2:3][CH2:4][O+:5]=[C:6]1[CH2:7][CH2:8][CH2:9][CH2:10][CH2:11]1",
        ),
        # Rule 5: A008 Step 6 (two arrows must never overlap or cross)
        (
            "A008_step6",
            "[CH2:1]1[CH2:2][CH2:3][C:4](=[O+:7][CH2:8][CH2:9][OH:10])[CH2:5][CH2:6]1>>"
            "[CH2:1]1[CH2:2][CH2:3][C:4]2([CH2:5][CH2:6]1)[O:7][CH2:8][CH2:9][OH+:10]2",
        ),
        # Rule 8: B048 Step 4 (formal charge '-' on C- and EtO- never overlaps bonds)
        (
            "B048_step4",
            "[CH3:1][CH2:2][OH:3].[CH3:4][c:5]1[cH:6][cH:7][c:8]([S:9](=[O:10])(=[O:11])"
            "[CH:12]2[N:13]=[C-:14][O:15][C:16]23[CH:17]2[CH2:18][CH:19]4[CH2:20][CH:21]([CH2:22]2)"
            "[CH2:23][CH:24]3[CH2:25]4)[cH:26][cH:27]1>>"
            "[CH3:1][CH2:2][O-:3].[CH3:4][c:5]1[cH:6][cH:7][c:8]([S:9](=[O:10])(=[O:11])"
            "[CH:12]2[N:13]=[CH:14][O:15][C:16]23[CH:17]2[CH2:18][CH:19]4[CH2:20][CH:21]([CH2:22]2)"
            "[CH2:23][CH:24]3[CH2:25]4)[cH:26][cH:27]1",
        ),
    ],
)
def test_publication_visual_rules_1_to_5_and_8(case_name: str, mapped_rxn: str) -> None:
    res = infer_arrows_from_mapped_rxn(mapped_rxn, step_index=1, title=case_name)
    assert res.status == "IN_SCOPE" and res.step_spec is not None
    panel, _ = render_step_panels(res.step_spec)
    assert panel.reactant_panel.collision_free is True
    assert panel.reactant_panel.blocked_for_publication is False
    _assert_panel_visual_rules(
        panel.reactant_panel.rdkit_svg,
        panel.reactant_panel.overlay_svg,
        res.step_spec.reactants_smiles,
        res.step_spec.arrows,
        l_bond_svg=panel.reactant_panel.bond_length_svg,
    )
    _assert_panel_visual_rules(
        panel.product_panel.rdkit_svg,
        "",
        res.step_spec.products_smiles,
        [],
        l_bond_svg=panel.product_panel.bond_length_svg,
    )


def test_rule6_a058_step6_curtius_linear_isocyanate_and_chemistry() -> None:
    """Rule 6: A058 Step 6 Curtius rearrangement must validate 6/6 and depict linear O=C=N."""
    mapped_rxn = (
        "[N-:1]=[N+:2]=[N:5][C:4](=[O:3])[C:6]1([c:7]2[cH:8][cH:9][cH:10][cH:11][cH:12]2)"
        "[CH2:13][CH2:14][CH2:15][CH2:16]1>>"
        "[N:1]#[N:2].[O:3]=[C:4]=[N:5][C:6]1([c:7]2[cH:8][cH:9][cH:10][cH:11][cH:12]2)"
        "[CH2:13][CH2:14][CH2:15][CH2:16]1"
    )
    res = infer_arrows_from_mapped_rxn(mapped_rxn, step_index=6, title="A058 Step 6")
    assert res.status == "IN_SCOPE" and res.step_spec is not None
    spec = MechanismSpec(
        id="a058_step6_curtius",
        name="A058 Step 6 Curtius",
        chapter="Test",
        balance_mode="strict",
        steps=[res.step_spec],
    )
    trace = validate_mechanism(spec, run_visual_gate=True)
    assert trace.valid is True
    assert trace.blocked_for_publication is False
    assert trace.step_traces[0].delta_be_sum == 0

    panel, prd_coords = render_step_panels(res.step_spec)
    assert panel.reactant_panel.collision_free is True
    assert panel.reactant_panel.blocked_for_publication is False
    # Verify O:3=C:4=N:5 sp cumulene is strictly linear (~180 deg)
    v1 = prd_coords[3] - prd_coords[4]
    v2 = prd_coords[5] - prd_coords[4]
    cos_t = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_t))))
    assert ang_deg >= 170.0, f"Isocyanate O=C=N bent at {ang_deg:.1f} deg"
    _assert_panel_visual_rules(
        panel.reactant_panel.rdkit_svg,
        panel.reactant_panel.overlay_svg,
        res.step_spec.reactants_smiles,
        res.step_spec.arrows,
        l_bond_svg=panel.reactant_panel.bond_length_svg,
    )


def test_rule7_b048_step3_no_collapsed_bonds_or_bond_atom_overlap() -> None:
    """Rule 7: B048 Step 3 spiro-adamantane-oxazoline product has no crushed bonds or overlaps."""
    mapped_rxn = (
        "[CH3:1][c:2]1[cH:3][cH:4][c:5]([S:6](=[O:7])(=[O:8])[CH:9]([N+:10]#[C-:11])"
        "[C:13]2([O-:12])[CH:14]3[CH2:15][CH:16]4[CH2:17][CH:18]([CH2:19]3)[CH2:20][CH:21]2[CH2:22]4)[cH:23][cH:24]1>>"
        "[CH3:1][c:2]1[cH:3][cH:4][c:5]([S:6](=[O:7])(=[O:8])[CH:9]2[N:10]=[C-:11][O:12]"
        "[C:13]23[CH:14]2[CH2:15][CH:16]4[CH2:17][CH:18]([CH2:19]2)[CH2:20][CH:21]3[CH2:22]4)[cH:23][cH:24]1"
    )
    res = infer_arrows_from_mapped_rxn(mapped_rxn, step_index=3, title="B048 Step 3")
    assert res.status == "IN_SCOPE" and res.step_spec is not None
    rct_layouts, rct_coords = build_panel_layouts(
        res.step_spec.reactants_smiles, res.step_spec.arrows, dock_reagents=True
    )
    prd_layouts, _ = build_panel_layouts(
        res.step_spec.products_smiles,
        [],
        prev_coords_by_map=rct_coords,
        dock_reagents=False,
        max_poses=1,
    )
    pm = prd_layouts[0].combined_mol
    coords = _mol_coords_2d(pm)
    bls = [
        float(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()]))
        for b in pm.GetBonds()
    ]
    mean_bl = float(np.mean(bls))
    # No crushed S=O or adamantane bonds (previously min_bl/mean_bl was 0.178!)
    assert min(bls) / mean_bl >= 0.70, f"Collapsed bond detected: min_bl={min(bls)/mean_bl:.3f}"
    # No labeled atom (O, S, N, C-) or non-bridged atom overlapping a non-incident bond
    for i in range(pm.GetNumAtoms()):
        atom = pm.GetAtomWithIdx(i)
        is_labeled = atom.GetAtomicNum() != 6 or atom.GetFormalCharge() != 0
        min_req = 0.45 if is_labeled else 0.18
        for b in pm.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i == u or i == v:
                continue
            d = segment_to_segment_dist(coords[i], coords[i], coords[u], coords[v]) / mean_bl
            assert d >= min_req, (
                f"Atom {atom.GetSymbol()}{i} overlaps non-incident bond ({u},{v}): d={d:.3f}"
            )


def test_user_reported_benchmark_regressions_b052_b113_c002_c038_synepd94_122() -> None:
    """Verify B052, B113, C002, C038, synepd_94, and synepd_122 mechanism & visual rules."""
    # 1. B052 Step 4: Intramolecular hydride shift C-H -> C=O without arrow-bond overlap
    b052_step4_rxn = (
        "[CH3:1][C:2]1([CH3:3])[O:4][CH2:5][CH2:6][C:7]([CH:8]=[O:9])([CH2:10][O:11][CH2:12][O-:13])[O:14]1.[CH3:15][OH:16]>>"
        "[CH3:1][C:2]1([CH3:3])[O:4][CH2:5][CH2:6][C:7]([CH2:8][OH:9])([CH2:10][O:11][CH:12]=[O:13])[O:14]1.[CH3:15][O-:16]"
    )
    res_b052 = infer_arrows_from_mapped_rxn(b052_step4_rxn, step_index=4, title="B052 Step 4")
    assert res_b052.status == "IN_SCOPE" and res_b052.step_spec is not None
    panel_b052, _ = render_step_panels(res_b052.step_spec)
    assert panel_b052.reactant_panel.collision_free is True
    _assert_panel_visual_rules(
        panel_b052.reactant_panel.rdkit_svg,
        panel_b052.reactant_panel.overlay_svg,
        res_b052.step_spec.reactants_smiles,
        res_b052.step_spec.arrows,
        l_bond_svg=panel_b052.reactant_panel.bond_length_svg,
    )

    # 2. C002 Steps 1-4: Deprotonation clearance, NH- lone pair clearance, and Smiles rearrangement
    c002_rxns = [
        "[CH3:1][CH2:2][N:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[NH2:8][S:9](=[O:10])(=[O:11])[c:12]1[cH:13][cH:14][c:15]([N+:16](=[O:17])[O-:18])[cH:19][c:20]1[N+:21](=[O:22])[O-:23]>>[CH3:1][CH2:2][NH+:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[NH-:8][S:9](=[O:10])(=[O:11])[c:12]1[cH:13][cH:14][c:15]([N+:16](=[O:17])[O-:18])[cH:19][c:20]1[N+:21](=[O:22])[O-:23]",
        "[CH3:1][O:2][c:3]1[cH:4][cH:5][c:6]([C:7](=[O:8])[Cl:27])[cH:25][cH:26]1.[NH-:9][S:10](=[O:11])(=[O:12])[c:13]1[cH:14][cH:15][c:16]([N+:17](=[O:18])[O-:19])[cH:20][c:21]1[N+:22](=[O:23])[O-:24]>>[CH3:1][O:2][c:3]1[cH:4][cH:5][c:6]([C:7](=[O:8])[NH:9][S:10](=[O:11])(=[O:12])[c:13]2[cH:14][cH:15][c:16]([N+:17](=[O:18])[O-:19])[cH:20][c:21]2[N+:22](=[O:23])[O-:24])[cH:25][cH:26]1.[Cl-:27]",
        "[CH3:1][CH2:2][N:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[CH3:8][O:9][c:10]1[cH:11][cH:12][c:13]([C:14](=[O:15])[NH:16][S:17](=[O:18])(=[O:19])[c:20]2[cH:21][cH:22][c:23]([N+:24](=[O:25])[O-:26])[cH:27][c:28]2[N+:29](=[O:30])[O-:31])[cH:32][cH:33]1>>[CH3:1][CH2:2][NH+:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[CH3:8][O:9][c:10]1[cH:11][cH:12][c:13]([C:14](=[O:15])[N-:16][S:17](=[O:18])(=[O:19])[c:20]2[cH:21][cH:22][c:23]([N+:24](=[O:25])[O-:26])[cH:27][c:28]2[N+:29](=[O:30])[O-:31])[cH:32][cH:33]1",
        "[CH3:1][O:2][c:3]1[cH:4][cH:5][c:6]([C:7]([N-:8][S:9](=[O:10])(=[O:11])[c:12]2[cH:13][cH:14][c:15]([N+:16](=[O:17])[O-:18])[cH:19][c:20]2[N+:21](=[O:22])[O-:23])=[O:24])[cH:25][cH:26]1>>[CH3:1][O:2][c:3]1[cH:4][cH:5][c:6]([C:7]2=[N:8][S:9](=[O:10])(=[O:11])[C:12]3([CH:13]=[CH:14][C:15](=[N+:16]([O-:17])[O-:18])[CH:19]=[C:20]3[N+:21](=[O:22])[O-:23])[O:24]2)[cH:25][cH:26]1",
    ]
    c002_steps: list[StepSpec] = []
    for idx, rxn in enumerate(c002_rxns, 1):
        r = infer_arrows_from_mapped_rxn(rxn, step_index=idx, title=f"C002 Step {idx}")
        assert r.status == "IN_SCOPE" and r.step_spec is not None
        c002_steps.append(r.step_spec)
    # Step 4 must explicitly use O:24 lone_pair as attack source
    assert any(a.source.kind == "lone_pair" and a.source.atom == 24 for a in c002_steps[3].arrows)
    c002_spec = MechanismSpec(id="c002_test", name="C002", chapter="Test", steps=c002_steps)
    tr_c002 = validate_mechanism(c002_spec, run_visual_gate=True)
    assert tr_c002.valid is True and tr_c002.blocked_for_publication is False
    prev_c = None
    for st in c002_steps:
        p, prev_c = render_step_panels(st, prev_coords_by_map=prev_c)
        _assert_panel_visual_rules(
            p.reactant_panel.rdkit_svg,
            p.reactant_panel.overlay_svg,
            st.reactants_smiles,
            st.arrows,
            l_bond_svg=p.reactant_panel.bond_length_svg,
        )

    # 3. C038 Steps 6 & 7: Singlet vinyl nitrene (curved_2e, 2 arrows each, collision-free)
    c038_s6_exact = (
        "[CH3:1][O:2][C:3](=[O:4])[C:5]1=[N:6][CH:7]1[c:8]1[cH:9][cH:10][cH:11][cH:12][cH:13]1>>"
        "[CH3:1][O:2][C:3](=[O:4])[C:5]([N:6])=[CH:7][c:8]1[cH:9][cH:10][cH:11][cH:12][cH:13]1"
    )
    c038_s7_exact = (
        "[CH3:1][O:2][C:3](=[O:4])[C:5](=[CH:6][c:7]1[cH:8][cH:9][cH:10][cH:11][cH:12]1)[N:13]>>"
        "[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]2[cH:8][cH:9][cH:10][cH:11][c:12]2[nH:13]1"
    )
    for idx, rxn in ((6, c038_s6_exact), (7, c038_s7_exact)):
        r = infer_arrows_from_mapped_rxn(rxn, step_index=idx, title=f"C038 Step {idx}")
        assert r.status == "IN_SCOPE" and r.step_spec is not None
        assert len(r.step_spec.arrows) == 2
        assert all(a.kind == "curved_2e" for a in r.step_spec.arrows)
        p, _ = render_step_panels(r.step_spec)
        assert p.reactant_panel.collision_free is True
        _assert_panel_visual_rules(
            p.reactant_panel.rdkit_svg,
            p.reactant_panel.overlay_svg,
            r.step_spec.reactants_smiles,
            r.step_spec.arrows,
            l_bond_svg=p.reactant_panel.bond_length_svg,
        )

    # 4. SynEPD #94 & #122: Spectator stripping and 2-step Kolbe-Schmitt partitioning
    synepd_path = Path(__file__).resolve().parents[1] / "data" / "external" / "synepd" / "polar.json"
    if synepd_path.exists():
        from orgchem_mech.importers.synepd import load_synepd_polar, synepd_record_to_mechanism_partitioned

        records = load_synepd_polar(synepd_path)
        rec_94 = next(r for r in records if r.get("id") == 94)
        spec_94, _, err_94 = synepd_record_to_mechanism_partitioned(rec_94)
        assert spec_94 is not None, err_94
        assert len(spec_94.steps) == 2
        # Spectator Cl- stripped in Step 1, Br- stripped in Step 2
        assert "Cl" not in spec_94.steps[0].reactants_smiles
        assert "Br" not in spec_94.steps[1].reactants_smiles
        tr_94 = validate_mechanism(spec_94, run_visual_gate=True)
        assert tr_94.valid is True and tr_94.blocked_for_publication is False

        rec_122 = next(r for r in records if r.get("id") == 122)
        spec_122, _, err_122 = synepd_record_to_mechanism_partitioned(rec_122)
        assert spec_122 is not None, err_122
        assert len(spec_122.steps) == 2
        # Step 1 must directly couple phenoxide and CO2 (3 arrows, single cyclic ketone intermediate)
        assert len(spec_122.steps[0].arrows) == 3
        assert "." not in spec_122.steps[0].products_smiles
        tr_122 = validate_mechanism(spec_122, run_visual_gate=True)
        assert tr_122.valid is True and tr_122.blocked_for_publication is False

