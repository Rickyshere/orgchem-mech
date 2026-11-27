"""orgchem_mech: Neuro-symbolic organic mechanism validator and SVG renderer."""

from .schema import (
    ArrowSpec,
    Diagnostic,
    EndpointRef,
    MechanismSpec,
    MechanismTrace,
    StepSpec,
    StepTrace,
)
from .validator.gates import validate_mechanism, validate_step
from .renderer.svg_composer import (
    extract_embedded_metadata,
    render_mechanism_svg,
    render_step_svg,
)

__all__ = [
    "ArrowSpec",
    "Diagnostic",
    "EndpointRef",
    "MechanismSpec",
    "MechanismTrace",
    "StepSpec",
    "StepTrace",
    "extract_embedded_metadata",
    "render_mechanism_svg",
    "render_step_svg",
    "validate_mechanism",
    "validate_step",
]
__version__ = "0.1.0"
