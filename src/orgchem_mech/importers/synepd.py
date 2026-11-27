"""Importer converting SynEPD typed EPD records into MechanismSpec / StepSpec v2.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rdkit import Chem

from ..chem.arrow_infer import TRANSITION_METAL_Z
from ..chem.lewis_graph import LewisGraph
from ..chem.rdkit_utils import SmilesParseError, canonical_state_hash, parse_mapped_mol
from ..chem.replay import replay_arrows
from ..schema import ArrowSpec, EndpointRef, MechanismSpec, StepSpec
from ..validator.gates import validate_mechanism, validate_step


class SynEPDConversionError(ValueError):
    """Raised when a SynEPD record cannot be mapped cleanly to StepSpec."""


def load_synepd_polar(json_path: str | Path) -> list[dict[str, Any]]:
    """Load SynEPD ``polar.json`` records."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return list(data.get("records", []))


def _epd_item_to_arrow(idx: int, item: list[Any]) -> ArrowSpec:
    if len(item) < 3:
        raise SynEPDConversionError(f"Malformed EPD item: {item!r}")
    action = str(item[0])
    src = [int(x) for x in item[1]]
    tgt = [int(x) for x in item[2]]
    aid = f"a{idx}"

    if "/" not in action:
        raise SynEPDConversionError(f"Unsupported EPD action {action!r}")
    consumed, produced = action.split("/", 1)

    if consumed == "LP-":
        if len(src) != 1 or len(tgt) not in (1, 2):
            raise SynEPDConversionError(f"Unexpected LP- lengths in {item!r}")
        u = src[0]
        if produced == "Sigma+":
            if len(tgt) == 2 and u in tgt:
                w = tgt[1] if tgt[0] == u else tgt[0]
            elif len(tgt) == 1:
                w = tgt[0]
            else:
                # Pass non-incident atom to let validator catch non-locality if invalid
                w = tgt[0]
            return ArrowSpec(
                id=aid,
                kind="curved_2e",
                source=EndpointRef(kind="lone_pair", atom=u),
                target=EndpointRef(kind="atom", atom=w),
                label=action,
            )
        if produced == "Pi+":
            if len(tgt) != 2:
                raise SynEPDConversionError(f"LP-/Pi+ expects 2 target maps, got {item!r}")
            return ArrowSpec(
                id=aid,
                kind="curved_2e",
                source=EndpointRef(kind="lone_pair", atom=u),
                target=EndpointRef(kind="bond", bond=(tgt[0], tgt[1])),
                label=action,
            )
        raise SynEPDConversionError(f"Unsupported LP- produced state {action!r}")

    if consumed in ("Pi-", "Sigma-"):
        if len(src) != 2:
            raise SynEPDConversionError(f"{action} expects 2 source maps, got {item!r}")
        src_edge = (src[0], src[1])
        if produced == "LP+":
            if len(tgt) != 1:
                raise SynEPDConversionError(f"{action} expects 1 target map, got {item!r}")
            return ArrowSpec(
                id=aid,
                kind="curved_2e",
                source=EndpointRef(kind="bond", bond=src_edge),
                target=EndpointRef(kind="atom", atom=tgt[0]),
                label=action,
            )
        if produced == "Pi+":
            if len(tgt) != 2:
                raise SynEPDConversionError(f"{action} expects 2 target maps, got {item!r}")
            shared = set(src) & set(tgt)
            pivot = next(iter(shared)) if len(shared) == 1 else None
            return ArrowSpec(
                id=aid,
                kind="curved_2e",
                source=EndpointRef(kind="bond", bond=src_edge),
                target=EndpointRef(kind="bond", bond=(tgt[0], tgt[1])),
                forming_bond_pivot=pivot,
                label=action,
            )
        if produced == "Sigma+":
            if len(tgt) != 2:
                raise SynEPDConversionError(f"{action} expects 2 target maps, got {item!r}")
            shared = set(src) & set(tgt)
            if len(shared) == 1:
                pivot = next(iter(shared))
                w = next(iter(set(tgt) - shared))
                return ArrowSpec(
                    id=aid,
                    kind="curved_2e",
                    source=EndpointRef(kind="bond", bond=src_edge),
                    target=EndpointRef(kind="atom", atom=w),
                    forming_bond_pivot=pivot,
                    label=action,
                )
            # Fallback if degenerate/ambiguous
            return ArrowSpec(
                id=aid,
                kind="curved_2e",
                source=EndpointRef(kind="bond", bond=src_edge),
                target=EndpointRef(kind="bond", bond=(tgt[0], tgt[1])),
                label=action,
            )
        raise SynEPDConversionError(f"Unsupported produced state in {action!r}")

    raise SynEPDConversionError(f"Unsupported EPD action {action!r}")


def synepd_record_to_step(record: dict[str, Any]) -> StepSpec:
    """Convert one SynEPD polar record into an orgchem_mech StepSpec."""
    rsmi = str(record.get("rsmi", "")).strip()
    if ">>" not in rsmi:
        raise SynEPDConversionError(f"Record {record.get('id')} lacks '>>' in rsmi.")
    reactants_smiles, products_smiles = rsmi.split(">>", 1)
    arrows = [
        _epd_item_to_arrow(i + 1, item)
        for i, item in enumerate(record.get("epd", []))
    ]
    return StepSpec(
        step_index=1,
        title=str(record.get("reaction_name") or record.get("entry_code") or f"SynEPD-{record.get('id')}"),
        description=f"{record.get('tax_code', '')} | {record.get('entry_code', '')}".strip(" |"),
        reaction_class="polar",
        conditions=str(record.get("tax_code", "")),
        reactants_smiles=reactants_smiles,
        products_smiles=products_smiles,
        arrows=arrows,
    )


def synepd_record_to_mechanism(record: dict[str, Any]) -> MechanismSpec:
    """Wrap one SynEPD elementary record as a 1-step MechanismSpec v2.1."""
    step = synepd_record_to_step(record)
    rid = str(record.get("entry_code") or f"synepd_{record.get('id')}")
    return MechanismSpec(
        id=f"synepd_{record.get('id')}",
        name=f"{step.title} ({rid})",
        chapter=f"SynEPD · {record.get('tax_code', 'POLAR')}",
        summary=f"Ground-truth SynEPD record #{record.get('id')} ({rid})",
        balance_mode="strict",
        steps=[step],
    )


def _chunk_has_cyclic_bond_reversal(arrows: list[ArrowSpec]) -> bool:
    """Return True if a candidate chunk both forms/increments and breaks/decrements the same bond edge."""
    broken_edges: set[tuple[int, int]] = set()
    formed_edges: set[tuple[int, int]] = set()
    for a in arrows:
        if a.source.kind == "bond" and a.source.bond is not None:
            u, v = a.source.bond
            broken_edges.add((min(u, v), max(u, v)))
        if a.target.kind == "bond" and a.target.bond is not None:
            u, v = a.target.bond
            formed_edges.add((min(u, v), max(u, v)))
        elif a.target.kind == "atom" and a.target.atom is not None:
            w = a.target.atom
            if a.source.kind == "lone_pair" and a.source.atom is not None and a.source.atom != w:
                u = a.source.atom
                formed_edges.add((min(u, w), max(u, w)))
            elif a.source.kind == "bond" and a.forming_bond_pivot is not None and a.forming_bond_pivot != w:
                u = a.forming_bond_pivot
                formed_edges.add((min(u, w), max(u, w)))
    return bool(broken_edges & formed_edges)


def _coalesce_transient_lp_relays(
    arrows: list[ArrowSpec],
    graph: LewisGraph,
) -> list[ArrowSpec]:
    """Coalesce ``bond(u,v)->atom(v)`` + ``lone_pair(v)->target`` when ``v`` has 0 available LPs.

    SynEPD occasionally decomposes a concerted pi-bond attack (e.g., Kolbe-Schmitt
    ortho-carbon attack in #122) into a 2-item relay through a transient carbanion LP
    on pivot atom ``v`` (``Pi-/LP+ [u,v]->[v]`` followed by ``LP-/Sigma+ [v]->[v,w]``).
    Coalescing that relay restores the true concerted ``bond(u,v)->atom(w) (piv=v)`` arrow.
    """
    out: list[ArrowSpec] = []
    skip: set[int] = set()
    for i, a in enumerate(arrows):
        if i in skip:
            continue
        if (
            a.kind == "curved_2e"
            and a.source.kind == "bond"
            and a.source.bond is not None
            and a.target.kind == "atom"
            and a.target.atom is not None
        ):
            v = a.target.atom
            su, sv = a.source.bond
            if (
                v in a.source.bond
                and graph.bond_order(su, sv) >= 2
                and v in graph.atoms
                and graph.atoms[v].available_lp == 0
            ):
                paired_j: int | None = None
                for j in range(i + 1, len(arrows)):
                    if j in skip:
                        continue
                    b = arrows[j]
                    if b.kind == "curved_2e" and b.source.kind == "lone_pair" and b.source.atom == v:
                        paired_j = j
                        break
                if paired_j is not None:
                    b = arrows[paired_j]
                    if b.target.kind == "atom" and b.target.atom is not None and b.target.atom != v:
                        w = b.target.atom
                        skip.add(paired_j)
                        if graph.bond_order(v, w) > 0:
                            out.append(
                                ArrowSpec(
                                    id=f"a{len(out) + 1}",
                                    kind="curved_2e",
                                    source=a.source,
                                    target=EndpointRef(kind="bond", bond=(v, w)),
                                    forming_bond_pivot=v,
                                    label=f"{a.label}+{b.label}",
                                )
                            )
                        else:
                            out.append(
                                ArrowSpec(
                                    id=f"a{len(out) + 1}",
                                    kind="curved_2e",
                                    source=a.source,
                                    target=EndpointRef(kind="atom", atom=w),
                                    forming_bond_pivot=v,
                                    label=f"{a.label}+{b.label}",
                                )
                            )
                        continue
                    if b.target.kind == "bond" and b.target.bond is not None and v in b.target.bond:
                        skip.add(paired_j)
                        out.append(
                            ArrowSpec(
                                id=f"a{len(out) + 1}",
                                kind="curved_2e",
                                source=a.source,
                                target=b.target,
                                forming_bond_pivot=v,
                                label=f"{a.label}+{b.label}",
                            )
                        )
                        continue
        out.append(a.model_copy(update={"id": f"a{len(out) + 1}"}))
    return out


def _strip_step_spectator_fragments(
    rct_smiles: str,
    prd_smiles: str,
    arrows: list[ArrowSpec],
) -> tuple[str, str]:
    """Strip disconnected fragments untouched by ``arrows`` that appear identically on both sides."""
    active_maps: set[int] = set()
    for a in arrows:
        active_maps.update(a.referenced_maps())
    try:
        r_mol, _ = parse_mapped_mol(rct_smiles)
        p_mol, _ = parse_mapped_mol(prd_smiles)
    except Exception:
        return rct_smiles, prd_smiles

    r_frags = Chem.GetMolFrags(r_mol, asMols=True, sanitizeFrags=False)
    p_frags = Chem.GetMolFrags(p_mol, asMols=True, sanitizeFrags=False)
    if len(r_frags) <= 1 or len(p_frags) <= 1:
        return rct_smiles, prd_smiles

    def _frag_maps(f: Chem.Mol) -> frozenset[int]:
        return frozenset(int(a.GetAtomMapNum()) for a in f.GetAtoms() if a.GetAtomMapNum() > 0)

    r_map_sets = [_frag_maps(f) for f in r_frags]
    p_map_sets = [_frag_maps(f) for f in p_frags]
    common_spectators = {
        mset
        for mset in (set(r_map_sets) & set(p_map_sets))
        if mset and not (mset & active_maps)
    }
    if not common_spectators:
        return rct_smiles, prd_smiles

    r_kept = [
        Chem.MolToSmiles(f, isomericSmiles=True, canonical=False)
        for f, mset in zip(r_frags, r_map_sets)
        if mset not in common_spectators
    ]
    p_kept = [
        Chem.MolToSmiles(f, isomericSmiles=True, canonical=False)
        for f, mset in zip(p_frags, p_map_sets)
        if mset not in common_spectators
    ]
    if not r_kept or not p_kept:
        return rct_smiles, prd_smiles
    return ".".join(r_kept), ".".join(p_kept)


def synepd_record_to_mechanism_partitioned(
    record: dict[str, Any],
) -> tuple[MechanismSpec | None, str, str]:
    """Convert a SynEPD record into a 1-step or multi-step MechanismSpec.

    SynEPD ``polar.json`` sometimes packs a multi-step textbook transformation
    (e.g., ketalization, Favorskii, HWE, NGP, Kolbe-Schmitt) into a single ordered
    ``epd`` arrow sequence. This helper:
      1. Detects d-block transition metals (deferred to Phase 3).
      2. Attempts direct 1-step validation (including coalescing transient-LP relays).
      3. Otherwise partitions the ordered ``epd`` sequence via memoized DFS into
         consecutive closed-shell elementary steps that reach the target products,
         forbidding pure-resonance pseudo-steps and stripping step-local spectator ions.

    Returns ``(spec_or_none, category_tag, diagnostic_summary)``.
    """
    try:
        step1 = synepd_record_to_step(record)
    except SynEPDConversionError as exc:
        return None, "CONVERSION_ERROR", str(exc)

    try:
        r_mol, _ = parse_mapped_mol(step1.reactants_smiles)
        p_mol, _ = parse_mapped_mol(step1.products_smiles)
    except SmilesParseError as exc:
        return None, "INVALID_SMILES", str(exc)

    if any(int(a.GetAtomicNum()) in TRANSITION_METAL_Z for a in list(r_mol.GetAtoms()) + list(p_mol.GetAtoms())):
        return None, "TRANSITION_METAL_PHASE3", "Contains d-block transition metal."

    rid = str(record.get("entry_code") or f"synepd_{record.get('id')}")
    base_name = f"{step1.title} ({rid})"
    base_chapter = f"SynEPD · {record.get('tax_code', 'POLAR')}"

    # Fast path: single elementary step
    tr1 = validate_step(step1, balance_mode="strict", run_visual_gate=False)
    if tr1.valid and tr1.delta_be_sum == 0:
        spec = MechanismSpec(
            id=f"synepd_{record.get('id')}",
            name=base_name,
            chapter=base_chapter,
            summary=f"Ground-truth SynEPD single-step record #{record.get('id')} ({rid})",
            balance_mode="strict",
            steps=[step1],
        )
        return spec, "SINGLE_STEP", ""

    try:
        g_start, _, _ = LewisGraph.from_smiles(step1.reactants_smiles)
    except Exception as exc:
        return None, "INVALID_SMILES", str(exc)

    # Try 1-step after coalescing transient-LP relays on 0-LP pivots (only if no cyclic bond reversal)
    coalesced_1 = _coalesce_transient_lp_relays(step1.arrows, g_start)
    if len(coalesced_1) != len(step1.arrows) and not _chunk_has_cyclic_bond_reversal(coalesced_1):
        step1_c = step1.model_copy(update={"arrows": coalesced_1})
        tr1_c = validate_step(step1_c, balance_mode="strict", run_visual_gate=False)
        if tr1_c.valid and tr1_c.delta_be_sum == 0:
            spec = MechanismSpec(
                id=f"synepd_{record.get('id')}",
                name=base_name,
                chapter=base_chapter,
                summary=f"Ground-truth SynEPD single-step record #{record.get('id')} ({rid})",
                balance_mode="strict",
                steps=[step1_c],
            )
            return spec, "SINGLE_STEP", ""

    # Multi-step partitioning over ordered arrows
    arrows_all = step1.arrows
    n = len(arrows_all)
    if n <= 1:
        err_txt = "; ".join(f"{d.code}:{d.message}" for d in tr1.diagnostics)
        return None, "SINGLE_STEP_FAILED", err_txt

    target_hash = canonical_state_hash(step1.products_smiles)
    failed_states: set[tuple[int, str]] = set()

    def _dfs(
        pos: int,
        cur_smiles: str,
        cur_graph: LewisGraph,
        acc_steps: list[StepSpec],
        visited: set[str],
        *,
        forbid_pure_resonance: bool = True,
    ) -> list[StepSpec] | None:
        if pos == n:
            if canonical_state_hash(cur_smiles) == target_hash:
                return list(acc_steps)
            return None
        state_key = (pos, canonical_state_hash(cur_smiles))
        if state_key in failed_states:
            return None

        cur_sigma_edges = {e for e, bo in cur_graph.bonds.items() if bo > 0}
        max_end = min(n, pos + 6)
        for end in range(pos + 1, max_end + 1):
            raw_chunk = [
                arr.model_copy(update={"id": f"a{k + 1}"})
                for k, arr in enumerate(arrows_all[pos:end])
            ]
            chunk = _coalesce_transient_lp_relays(raw_chunk, cur_graph)
            if forbid_pure_resonance and _chunk_has_cyclic_bond_reversal(chunk):
                continue
            out = replay_arrows(cur_graph, chunk, step_index=len(acc_steps) + 1)
            if not out.success or out.replayed_graph is None or not out.replayed_smiles:
                continue
            if forbid_pure_resonance:
                nxt_sigma_edges = {e for e, bo in out.replayed_graph.bonds.items() if bo > 0}
                if nxt_sigma_edges == cur_sigma_edges:
                    # Pure intramolecular resonance redistribution (no sigma bond formed or broken)
                    continue
            nxt_smiles = step1.products_smiles if end == n else out.replayed_smiles
            nxt_hash = canonical_state_hash(nxt_smiles)
            if nxt_hash in visited:
                continue
            cand_step = StepSpec(
                step_index=len(acc_steps) + 1,
                title=f"{step1.title} (Part {len(acc_steps) + 1})",
                description=step1.description,
                reaction_class="polar",
                conditions=step1.conditions,
                reactants_smiles=cur_smiles,
                products_smiles=nxt_smiles,
                arrows=chunk,
            )
            st_tr = validate_step(cand_step, balance_mode="strict", run_visual_gate=False)
            if not st_tr.valid:
                continue
            if end < n:
                try:
                    nxt_graph, _, _ = LewisGraph.from_smiles(nxt_smiles)
                except SmilesParseError:
                    continue
            else:
                nxt_graph = out.replayed_graph
            res = _dfs(
                end,
                nxt_smiles,
                nxt_graph,
                [*acc_steps, cand_step],
                visited | {nxt_hash},
                forbid_pure_resonance=forbid_pure_resonance,
            )
            if res is not None:
                return res

        failed_states.add(state_key)
        return None

    init_hash = canonical_state_hash(step1.reactants_smiles)
    steps_split = _dfs(0, step1.reactants_smiles, g_start, [], {init_hash}, forbid_pure_resonance=True)
    if steps_split is None:
        failed_states.clear()
        steps_split = _dfs(0, step1.reactants_smiles, g_start, [], {init_hash}, forbid_pure_resonance=False)

    if steps_split is not None:
        # Strip step-local passive spectator fragments (e.g. Cl- in Step 1 of synepd_94)
        stripped_steps: list[StepSpec] = []
        for st in steps_split:
            r_clean, p_clean = _strip_step_spectator_fragments(
                st.reactants_smiles, st.products_smiles, st.arrows
            )
            stripped_steps.append(
                st.model_copy(
                    update={
                        "reactants_smiles": r_clean,
                        "products_smiles": p_clean,
                    }
                )
            )
        spec_clean = MechanismSpec(
            id=f"synepd_{record.get('id')}",
            name=base_name,
            chapter=base_chapter,
            summary=f"Ground-truth SynEPD partitioned {len(stripped_steps)}-step record #{record.get('id')} ({rid})",
            balance_mode="strict",
            steps=stripped_steps,
        )
        m_tr_clean = validate_mechanism(spec_clean, run_visual_gate=False)
        if m_tr_clean.valid:
            return spec_clean, "MULTI_STEP_PARTITIONED", ""

        spec = MechanismSpec(
            id=f"synepd_{record.get('id')}",
            name=base_name,
            chapter=base_chapter,
            summary=f"Ground-truth SynEPD partitioned {len(steps_split)}-step record #{record.get('id')} ({rid})",
            balance_mode="strict",
            steps=steps_split,
        )
        m_tr = validate_mechanism(spec, run_visual_gate=False)
        if m_tr.valid:
            return spec, "MULTI_STEP_PARTITIONED", ""

    err_txt = "; ".join(f"{d.code}:{d.message}" for d in tr1.diagnostics)
    return None, "MULTI_STEP_FAILED", err_txt

