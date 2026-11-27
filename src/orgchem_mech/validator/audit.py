"""Post-loop mechanism audit: proton ledger, repeated/undo states, and quality_v2."""

from __future__ import annotations

from collections import Counter

from rdkit import Chem

from ..chem.rdkit_utils import (
    SmilesParseError,
    canonical_state_hash,
    normalize_smiles_for_state_hash,
    parse_mapped_mol,
)
from ..errors import (
    ERR_PROTON_LEDGER_UNBALANCED,
    ERR_REPEATED_STATE,
    ERR_STEP_DISCONTINUITY,
    ERR_UNDO_STEP_DETECTED,
)
from ..schema import Diagnostic, MechanismSpec, MechanismTrace, StepSpec, StepTrace


def _fragment_signature_multiset(smiles: str) -> Counter[str]:
    """Return canonical map-stripped fragment SMILES multiset for continuity checks."""
    sig = normalize_smiles_for_state_hash(smiles).split("|", 1)[0]
    frags = [f for f in sig.split(".") if f]
    return Counter(frags)


def _heavy_fragment_multiset(smiles: str) -> Counter[str]:
    """Return non-proton/non-H-only fragment multiset."""
    return Counter(
        frag
        for frag, cnt in _fragment_signature_multiset(smiles).items()
        if frag not in ("[H+]", "[H-]", "[H]")
        for _ in range(cnt)
    )


def _count_standalone_protons(smiles: str) -> int:
    try:
        mol, _ = parse_mapped_mol(smiles)
    except SmilesParseError:
        return 0
    return sum(
        1
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 1
        and a.GetDegree() == 0
        and a.GetFormalCharge() == 1
        and a.GetNumRadicalElectrons() == 0
    )


def _core_substrate_continuity(prev_products: str, next_reactants: str) -> bool:
    """Verify at least one major heavy fragment (or >=2 shared mapped heavy atoms) carries forward."""
    try:
        p_mol, _ = parse_mapped_mol(prev_products)
        n_mol, _ = parse_mapped_mol(next_reactants)
    except SmilesParseError:
        return False

    p_heavy_maps = {
        a.GetAtomMapNum()
        for a in p_mol.GetAtoms()
        if a.GetAtomMapNum() > 0 and a.GetAtomicNum() != 1
    }
    n_heavy_maps = {
        a.GetAtomMapNum()
        for a in n_mol.GetAtoms()
        if a.GetAtomMapNum() > 0 and a.GetAtomicNum() != 1
    }
    if p_heavy_maps & n_heavy_maps:
        return True

    p_frags = _heavy_fragment_multiset(prev_products)
    n_frags = _heavy_fragment_multiset(next_reactants)
    return bool(set(p_frags.keys()) & set(n_frags.keys()))


def audit_mechanism(spec: MechanismSpec, step_traces: list[StepTrace]) -> MechanismTrace:
    """Run post-loop audit across all steps and compute quality_v2 6D scorecard."""
    audit_diags: list[Diagnostic] = []
    ordered_steps = sorted(spec.steps, key=lambda s: s.step_index)
    trace_by_idx = {t.step_index: t for t in step_traces}

    # 1. Repeated-state and Undo-step detection via visited_states
    visited_hashes: list[str] = []
    repeated_or_undo_steps = 0
    if step_traces:
        if step_traces[0].reactant_state_hash:
            visited_hashes.append(step_traces[0].reactant_state_hash)

    for pos, step in enumerate(ordered_steps):
        st = trace_by_idx[step.step_index]
        p_hash = st.product_state_hash
        if not p_hash:
            continue
        same_vessel_as_prev = (
            pos == 0
            or st.reactant_state_hash == trace_by_idx[ordered_steps[pos - 1].step_index].product_state_hash
        )
        if (len(visited_hashes) >= 1 and p_hash == visited_hashes[-1]) or p_hash == st.reactant_state_hash:
            # Reactant == Product (no-op / self-loop)
            repeated_or_undo_steps += 1
            audit_diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_REPEATED_STATE,
                    message=f"Step {step.step_index} produces the exact same molecular state as its input.",
                    step_index=step.step_index,
                )
            )
        elif same_vessel_as_prev and len(visited_hashes) >= 2 and p_hash == visited_hashes[-2]:
            repeated_or_undo_steps += 1
            audit_diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_UNDO_STEP_DETECTED,
                    message=(
                        f"Step {step.step_index} directly undoes Step {ordered_steps[pos - 1].step_index}, "
                        "returning to a previously visited state."
                    ),
                    step_index=step.step_index,
                )
            )
        elif same_vessel_as_prev and p_hash in visited_hashes:
            repeated_or_undo_steps += 1
            audit_diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_REPEATED_STATE,
                    message=f"Step {step.step_index} revisits a previously visited intermediate state.",
                    step_index=step.step_index,
                )
            )
        visited_hashes.append(p_hash)

    # 2. Step-to-step connectivity & inter-step proton ledger accounting
    discontinuous_links = 0
    inter_step_proton_delta = 0

    if spec.overall_reactants and ordered_steps:
        init_h_plus = _count_standalone_protons(ordered_steps[0].reactants_smiles)
        overall_h_plus = _count_standalone_protons(spec.overall_reactants)
        inter_step_proton_delta += init_h_plus - overall_h_plus

    for i in range(len(ordered_steps) - 1):
        cur_step = ordered_steps[i]
        nxt_step = ordered_steps[i + 1]
        if not _core_substrate_continuity(cur_step.products_smiles, nxt_step.reactants_smiles):
            discontinuous_links += 1
            audit_diags.append(
                Diagnostic(
                    gate=5,
                    severity="error",
                    code=ERR_STEP_DISCONTINUITY,
                    message=(
                        f"Discontinuity between Step {cur_step.step_index} products and "
                        f"Step {nxt_step.step_index} reactants."
                    ),
                    step_index=nxt_step.step_index,
                )
            )
        cur_p_protons = _count_standalone_protons(cur_step.products_smiles)
        nxt_r_protons = _count_standalone_protons(nxt_step.reactants_smiles)
        inter_step_proton_delta += nxt_r_protons - cur_p_protons

    # 3. Proton ledger reconciliation
    within_step_protons = sum(t.proton_residual for t in step_traces)
    net_proton_residual = within_step_protons + inter_step_proton_delta
    if spec.balance_mode == "proton_deferred" and net_proton_residual != 0:
        audit_diags.append(
            Diagnostic(
                gate=5,
                severity="error",
                code=ERR_PROTON_LEDGER_UNBALANCED,
                message=(
                    f"Deferred proton ledger is unbalanced at mechanism completion "
                    f"(net_proton_residual={net_proton_residual:+d}, expected 0)."
                ),
                step_index=None,
                hint="Ensure every borrowed/deferred proton is neutralized by a conjugate acid-base step.",
            )
        )

    # 4. Compute quality_v2 6D scorecard
    n_steps = max(1, len(step_traces))
    all_step_diags = [d for t in step_traces for d in t.diagnostics]

    def _frac_without(codes: set[str]) -> float:
        bad_steps = {
            d.step_index
            for d in all_step_diags
            if d.code in codes and d.step_index is not None
        }
        return round(max(0.0, (n_steps - len(bad_steps)) / n_steps), 3)

    product_match = _frac_without({"ERR_PRODUCT_MISMATCH"})
    arrow_validity = _frac_without(
        {
            "ERR_INVALID_SMILES",
            "ERR_NON_INTEGER_ELECTRONS",
            "ERR_INITIAL_VALENCE_INVALID",
            "ERR_UNAVAILABLE_LP",
            "ERR_UNAVAILABLE_RADICAL",
            "ERR_INSUFFICIENT_BOND_ORDER",
            "ERR_UNKNOWN_ATOM_MAP",
            "ERR_NONEXISTENT_SOURCE_BOND",
            "ERR_BARE_ATOM_SOURCE",
            "ERR_ENDPOINT_NONLOCAL",
            "ERR_AMBIGUOUS_BOND_ATTACK",
            "ERR_INVALID_PIVOT",
            "ERR_DUPLICATE_ARROW",
            "ERR_INCOMPLETE_FISHHOOK_GROUP",
            "ERR_MIXED_POLAR_RADICAL_CONFLICT",
            "ERR_EMPTY_ARROWS",
        }
    )
    electron_conservation = _frac_without(
        {
            "ERR_VALENCE_VIOLATION",
            "ERR_OCTET_VIOLATION",
            "ERR_DUET_VIOLATION",
            "ERR_NEGATIVE_BOND_ORDER",
            "ERR_BOND_ORDER_OVERFLOW",
            "ERR_BE_CONSERVATION_FAILED",
        }
    )
    mass_balance = _frac_without(
        {"ERR_HEAVY_ATOM_IMBALANCE", "ERR_ATOM_IDENTITY_CHANGED", "ERR_HYDROGEN_IMBALANCE", "ERR_CHARGE_IMBALANCE"}
    )
    if spec.balance_mode == "proton_deferred" and net_proton_residual != 0:
        mass_balance = round(max(0.0, mass_balance - 0.5), 3)

    connectivity_penalties = repeated_or_undo_steps + discontinuous_links
    step_connectivity = round(max(0.0, (n_steps - min(n_steps, connectivity_penalties)) / n_steps), 3)
    pub_ok = sum(
        1 for t in step_traces if t.collision_free and not t.blocked_for_publication
    )
    publication_readiness = round(pub_ok / n_steps, 3)

    quality_v2 = {
        "product_match": product_match,
        "step_connectivity": step_connectivity,
        "mass_balance": mass_balance,
        "arrow_validity": arrow_validity,
        "electron_conservation": electron_conservation,
        "publication_readiness": publication_readiness,
    }

    any_step_invalid = any(not t.valid for t in step_traces)
    any_audit_err = any(d.severity == "error" for d in audit_diags)
    any_blocked = any(t.blocked_for_publication for t in step_traces)

    return MechanismTrace(
        spec_version=spec.spec_version,
        mechanism_id=spec.id,
        valid=not (any_step_invalid or any_audit_err),
        blocked_for_publication=any_blocked,
        net_proton_residual=net_proton_residual,
        step_traces=step_traces,
        diagnostics=audit_diags,
        quality_v2=quality_v2,
    )
