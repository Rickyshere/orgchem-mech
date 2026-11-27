"""External non-preset regression suite verifying 500+ real FukuyamaBench & SynEPD mechanisms."""

from __future__ import annotations

from pathlib import Path
import pytest

from orgchem_mech.chem.arrow_infer import infer_arrows_from_mapped_rxn
from orgchem_mech.importers.fukuyama import load_fukuyama_mechanisms
from orgchem_mech.importers.synepd import (
    load_synepd_polar,
    synepd_record_to_mechanism_partitioned,
)
from orgchem_mech.schema import MechanismSpec, StepSpec
from orgchem_mech.validator import validate_mechanism, validate_step

ROOT = Path(__file__).resolve().parents[1]
FUKUYAMA_ROOT = ROOT / "data" / "external" / "ReactionMechanismReasoning"
SYNEPD_JSON = ROOT / "data" / "external" / "synepd" / "polar.json"


@pytest.mark.skipif(not FUKUYAMA_ROOT.exists(), reason="External FukuyamaBench corpus not downloaded.")
def test_fukuyamabench_in_scope_multistep_mechanisms() -> None:
    mechs = load_fukuyama_mechanisms(FUKUYAMA_ROOT)
    assert len(mechs) == 319

    verified_full = 0
    in_scope_steps_ok = 0
    in_scope_steps_total = 0

    for m in mechs:
        cid = m["id"]
        inferred: list[StepSpec] = []
        statuses: list[str] = []
        for idx, st in enumerate(m["steps"], start=1):
            res = infer_arrows_from_mapped_rxn(
                st.get("mapped_rxn", ""),
                step_index=idx,
                title=f"{cid} Step {idx}",
            )
            statuses.append(res.status)
            if res.status == "IN_SCOPE" and res.step_spec is not None:
                in_scope_steps_total += 1
                tr = validate_step(res.step_spec, balance_mode="strict", run_visual_gate=False)
                if tr.valid:
                    in_scope_steps_ok += 1
                    inferred.append(res.step_spec)

        if m["steps"] and all(s == "IN_SCOPE" for s in statuses) and len(inferred) == len(m["steps"]):
            spec = MechanismSpec(
                id=f"fukuyama_{cid}",
                name=f"FukuyamaBench {cid}",
                chapter=f"FukuyamaBench Set {m['partition']}",
                steps=inferred,
            )
            mtr = validate_mechanism(spec, run_visual_gate=False)
            assert mtr.valid is True, f"{cid} failed mechanism validation: {mtr.diagnostics}"
            verified_full += 1

    assert in_scope_steps_total >= 1500
    assert in_scope_steps_ok / in_scope_steps_total >= 0.99
    assert verified_full >= 150


@pytest.mark.skipif(not SYNEPD_JSON.exists(), reason="External SynEPD corpus not downloaded.")
def test_synepd_500_plus_mechanisms_and_2pyridone_regression() -> None:
    records = load_synepd_polar(SYNEPD_JSON)
    assert len(records) >= 1900

    # Regression tests:
    # - 2-pyridone (SynEPD #23) is a 6-membered aromatic lactam, not pyrrole
    # - SynEPD #57 (iminium) and #254 (alkynyl sulfone) must partition cleanly once LP state updates
    rec_23 = next(r for r in records if r.get("id") == 23)
    spec_23, tag_23, err_23 = synepd_record_to_mechanism_partitioned(rec_23)
    assert spec_23 is not None, f"2-pyridone (#23) failed: {tag_23} {err_23}"
    for rid in (57, 254):
        rec_k = next(r for r in records if r.get("id") == rid)
        spec_k, tag_k, err_k = synepd_record_to_mechanism_partitioned(rec_k)
        assert spec_k is not None and tag_k == "MULTI_STEP_PARTITIONED", (
            f"SynEPD #{rid} failed partitioning: {tag_k} {err_k}"
        )

    # Evaluate a stratified 600-record sample (>= 500 non-preset mechanisms)
    stride = max(1, len(records) // 600)
    sample = records[::stride][:600]
    assert len(sample) >= 550

    main_group_total = 0
    main_group_passed = 0
    vis_tested = 0
    vis_passed = 0

    for i, rec in enumerate(sample):
        spec, tag, _ = synepd_record_to_mechanism_partitioned(rec)
        if tag == "TRANSITION_METAL_PHASE3":
            continue
        main_group_total += 1
        if spec is not None:
            main_group_passed += 1
            if i % 3 == 0:  # >= 180 visual checks
                vis_tested += 1
                vtr = validate_mechanism(spec, run_visual_gate=True)
                if vtr.valid and not vtr.blocked_for_publication:
                    vis_passed += 1

    assert main_group_total >= 550
    assert main_group_passed >= 500
    assert main_group_passed / main_group_total >= 0.95
    assert vis_tested >= 150
    assert vis_passed / vis_tested >= 0.75
