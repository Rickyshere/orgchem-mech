"""Command-line interface for orgchem-mech."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .gallery import build_gallery
from .presets.undergrad_library import get_preset, list_presets
from .renderer.svg_composer import extract_embedded_metadata, render_mechanism_svg
from .schema import MechanismSpec
from .validator.gates import validate_mechanism


def _load_spec(spec_path: str | None, preset_id: str | None) -> MechanismSpec:
    if preset_id:
        return get_preset(preset_id)
    if spec_path:
        raw = Path(spec_path).read_text(encoding="utf-8")
        return MechanismSpec.model_validate_json(raw)
    raise ValueError("Provide either a spec.json path or --preset ID.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="orgchem-mech",
        description="Deterministic organic mechanism validator & arrow-pushing SVG renderer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-presets
    sub.add_parser("list-presets", help="List built-in undergraduate mechanisms.")

    # validate
    p_val = sub.add_parser("validate", help="Validate a mechanism spec across 6 gates.")
    p_val.add_argument("spec", nargs="?", help="Path to mechanism.spec.json")
    p_val.add_argument("--preset", help="Built-in preset ID")
    p_val.add_argument(
        "--mode",
        choices=["strict", "proton_deferred"],
        default=None,
        help="Override balance_mode",
    )
    p_val.add_argument("--no-visual", action="store_true", help="Skip Gate 6 visual check")

    # render
    p_ren = sub.add_parser("render", help="Validate and render a mechanism to SVG.")
    p_ren.add_argument("spec", nargs="?", help="Path to mechanism.spec.json")
    p_ren.add_argument("--preset", help="Built-in preset ID")
    p_ren.add_argument("-o", "--output", required=True, help="Output SVG file path")
    p_ren.add_argument("--show-atom-maps", action="store_true", help="Display atom-map numbers")

    # inspect-svg
    p_ins = sub.add_parser("inspect-svg", help="Extract & verify SHA-256 metadata in SVG.")
    p_ins.add_argument("svg_file", help="Path to rendered SVG file")

    # build-gallery
    p_gal = sub.add_parser("build-gallery", help="Validate & render all 24 presets + HTML gallery.")
    p_gal.add_argument("-o", "--output-dir", required=True, help="Output directory")

    # predict
    p_pred = sub.add_parser("predict", help="Predict reaction mechanism & products from reactant + conditions (QEM-Flow).")
    p_pred.add_argument("--reactant", "-r", required=True, help="Reactant name or SMILES")
    p_pred.add_argument("--conditions", "-c", default="", help="Reagents and reaction conditions")
    p_pred.add_argument("-o", "--output", help="Optional output SVG path for primary predicted mechanism")

    # serve
    p_srv = sub.add_parser("serve", help="Start the local FastAPI + React web interface.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_srv.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args(argv)

    if args.command == "list-presets":
        for spec in list_presets():
            print(f"{spec.id:32s} | {spec.chapter:44s} | {len(spec.steps)} step(s) | {spec.name}")
        return 0

    if args.command == "validate":
        spec = _load_spec(args.spec, args.preset)
        if args.mode is not None:
            spec = spec.model_copy(update={"balance_mode": args.mode})
        trace = validate_mechanism(spec, run_visual_gate=not args.no_visual)
        print(json.dumps(trace.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return 0 if trace.valid and not trace.blocked_for_publication else 1

    if args.command == "render":
        spec = _load_spec(args.spec, args.preset)
        trace = validate_mechanism(spec, run_visual_gate=True)
        svg_text, _ = render_mechanism_svg(
            spec, trace=trace, show_atom_maps=args.show_atom_maps
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(svg_text, encoding="utf-8")
        print(
            f"Rendered {spec.id} -> {out_path} "
            f"(valid={trace.valid}, blocked={trace.blocked_for_publication})"
        )
        return 0 if trace.valid and not trace.blocked_for_publication else 1

    if args.command == "inspect-svg":
        svg_text = Path(args.svg_file).read_text(encoding="utf-8")
        bundle = extract_embedded_metadata(svg_text)
        summary = {
            "sha256_verified": True,
            "sha256": bundle["sha256"],
            "mechanism_id": bundle["spec"]["id"],
            "name": bundle["spec"]["name"],
            "valid": bundle["trace"]["valid"],
            "blocked_for_publication": bundle["trace"]["blocked_for_publication"],
            "quality_v2": bundle["trace"]["quality_v2"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "build-gallery":
        html_path, results = build_gallery(args.output_dir)
        passed = sum(1 for _, tr in results if tr.valid and not tr.blocked_for_publication)
        print(f"Gallery written to {html_path} ({passed}/{len(results)} verified)")
        return 0 if passed == len(results) else 1

    if args.command == "predict":
        from .api.knowledge_base import resolve_compound
        from .chem.forward_predictor import predict_substrate_reaction_pathways

        res_r = resolve_compound(args.reactant)
        r_smi = res_r[0] if res_r is not None else args.reactant
        r_zh = res_r[1] if res_r is not None else args.reactant
        q_profs, _, cands = predict_substrate_reaction_pathways(r_smi, args.conditions)
        if not cands:
            print(json.dumps({"found": False, "reactant": r_smi, "conditions": args.conditions}, ensure_ascii=False))
            return 1
        primary = cands[0]
        if args.output and primary.verified_spec is not None:
            tr = validate_mechanism(primary.verified_spec, run_visual_gate=True)
            svg_text, _ = render_mechanism_svg(primary.verified_spec, trace=tr)
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(svg_text, encoding="utf-8")
        out_summary = {
            "found": True,
            "reactant_name_zh": r_zh,
            "reactant_smiles": r_smi,
            "conditions": args.conditions or primary.reagents_display,
            "primary_reaction": primary.reaction_name_zh,
            "major_product_smiles": primary.major_product_smiles,
            "selectivity_type": primary.selectivity_type,
            "selectivity_rationale_zh": primary.selectivity_rationale_zh,
            "klopman_salem_score": primary.klopman_salem_score,
            "quantum_homo_ev": round(q_profs[0].homo_energy_ev, 3) if q_profs else None,
            "quantum_lumo_ev": round(q_profs[0].lumo_energy_ev, 3) if q_profs else None,
            "competing_pathways": [
                {
                    "pathway_id": c.pathway_id,
                    "reaction_name_zh": c.reaction_name_zh,
                    "major_product_smiles": c.major_product_smiles,
                    "klopman_salem_score": c.klopman_salem_score,
                }
                for c in cands
            ],
        }
        print(json.dumps(out_summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "orgchem_mech.api.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
