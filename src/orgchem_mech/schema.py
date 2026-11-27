"""Pydantic v2 schema definitions for mechanism.spec.json (v2.1) and traces."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

EndpointKind = Literal["lone_pair", "radical", "atom", "bond"]
ArrowKind = Literal["curved_2e", "fishhook_1e"]
BalanceMode = Literal["strict", "proton_deferred"]
LonePairDisplay = Literal["active_sources_only", "all", "none"]
ReactionClass = Literal["polar", "radical", "pericyclic"]


class EndpointRef(BaseModel):
    """Typed endpoint anchored by atom-map number(s)."""

    kind: EndpointKind
    atom: int | None = None
    bond: tuple[int, int] | None = None

    @model_validator(mode="after")
    def _validate_endpoint(self) -> "EndpointRef":
        if self.kind == "bond":
            if self.atom is not None:
                raise ValueError("Bond endpoint must not specify 'atom'.")
            if self.bond is None or len(self.bond) != 2:
                raise ValueError("Bond endpoint must specify a 2-tuple 'bond'.")
            u, v = self.bond
            if u <= 0 or v <= 0 or u == v:
                raise ValueError(
                    f"Bond endpoint atoms must be distinct positive ints, got {self.bond}."
                )
        else:
            if self.bond is not None:
                raise ValueError("Atom-anchored endpoint must not specify 'bond'.")
            if self.atom is None or self.atom <= 0:
                raise ValueError(
                    f"Atom-anchored endpoint must specify a positive 'atom', got {self.atom}."
                )
        return self

    def referenced_maps(self) -> list[int]:
        """Return atom-map numbers referenced by this endpoint."""
        if self.kind == "bond":
            assert self.bond is not None
            return [self.bond[0], self.bond[1]]
        assert self.atom is not None
        return [self.atom]


class ArrowSpec(BaseModel):
    """One curved (2e) or fishhook (1e) electron-pushing arrow."""

    id: str
    kind: ArrowKind = "curved_2e"
    source: EndpointRef
    target: EndpointRef
    forming_bond_pivot: int | None = None
    label: str | None = None

    def referenced_maps(self) -> set[int]:
        """Return all atom-map numbers mentioned in source, target, or pivot."""
        maps = set(self.source.referenced_maps()) | set(self.target.referenced_maps())
        if self.forming_bond_pivot is not None:
            maps.add(self.forming_bond_pivot)
        return maps


class StereoAnnotation(BaseModel):
    """Optional stereochemistry expectation on a mapped atom or bond."""

    atom_map: int | None = None
    bond: tuple[int, int] | None = None
    configuration: Literal["R", "S", "racemic", "achiral", "E", "Z"]


class StepSpec(BaseModel):
    """One elementary step in an organic reaction mechanism."""

    step_index: int
    title: str
    description: str = ""
    reaction_class: ReactionClass = "polar"
    conditions: str = ""
    reactants_smiles: str
    products_smiles: str
    arrows: list[ArrowSpec]
    expected_stereo_changes: list[str] = Field(default_factory=list)
    spectator_species: list[str] = Field(default_factory=list)


class MechanismSpec(BaseModel):
    """Top-level mechanism specification compatible with spec_version '2.1'."""

    spec_version: Literal["2.1"] = "2.1"
    id: str
    name: str
    chapter: str
    summary: str = ""
    balance_mode: BalanceMode = "strict"
    lone_pair_display: LonePairDisplay = "active_sources_only"
    overall_reactants: str = ""
    overall_products: str = ""
    steps: list[StepSpec]


class Diagnostic(BaseModel):
    """Structured diagnostic emitted by any validation gate or post-loop audit."""

    gate: int
    severity: Literal["error", "warning"]
    code: str
    message: str
    step_index: int | None = None
    arrow_id: str | None = None
    atom_maps: list[int] = Field(default_factory=list)
    hint: str = ""


class StepTrace(BaseModel):
    """Deterministic verification and layout trace for one elementary step."""

    step_index: int
    title: str
    valid: bool
    replayed_smiles: str = ""
    delta_be_sum: int | None = None
    proton_residual: int = 0
    reactant_state_hash: str = ""
    product_state_hash: str = ""
    arrow_spans_in_bond_lengths: dict[str, float] = Field(default_factory=dict)
    collision_free: bool = True
    blocked_for_publication: bool = False
    stereo_snapshot: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class MechanismTrace(BaseModel):
    """Full audit and verification trace for a MechanismSpec."""

    spec_version: str = "2.1"
    mechanism_id: str
    valid: bool
    blocked_for_publication: bool = False
    net_proton_residual: int = 0
    step_traces: list[StepTrace] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    quality_v2: dict[str, float] = Field(default_factory=dict)
