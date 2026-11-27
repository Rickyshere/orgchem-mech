"""Validate and render all 24 curated undergraduate organic chemistry presets."""

from __future__ import annotations

import pytest

from orgchem_mech.presets import list_presets
from orgchem_mech.renderer.svg_composer import (
    extract_embedded_metadata,
    render_mechanism_svg,
)
from orgchem_mech.validator import validate_mechanism


@pytest.mark.parametrize("spec", list_presets(), ids=lambda s: s.id)
def test_undergrad_preset_6gates_and_svg(spec) -> None:
    trace = validate_mechanism(spec, run_visual_gate=True)
    assert trace.valid is True, f"{spec.id} diagnostics: {trace.diagnostics + [d for t in trace.step_traces for d in t.diagnostics]}"
    assert trace.blocked_for_publication is False
    if spec.balance_mode == "proton_deferred":
        assert trace.net_proton_residual == 0

    for st in trace.step_traces:
        assert st.valid is True
        assert st.delta_be_sum == 0
        assert st.collision_free is True
        assert st.blocked_for_publication is False
        for aid, span_ratio in st.arrow_spans_in_bond_lengths.items():
            assert span_ratio <= 3.5, f"{spec.id} step {st.step_index} arrow {aid} span={span_ratio}"

    svg_text, panels = render_mechanism_svg(spec, trace=trace)
    assert len(panels) == len(spec.steps)
    for panel in panels:
        assert panel.reactant_panel.collision_free is True
        assert panel.reactant_panel.blocked_for_publication is False

    bundle = extract_embedded_metadata(svg_text)
    assert bundle["spec"]["id"] == spec.id
    assert bundle["trace"]["valid"] is True
