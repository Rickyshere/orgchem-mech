"""Integrity tests for the frozen unused 'both' confirmation cohort."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import freeze_polar_confirm as fc
from scripts.split_polar_steps import PROTOCOL


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(rid: str, states: list[str], scaffold: str, signature: str, all_scaffolds: list[str] | None = None) -> dict:
    return {
        "id": rid,
        "states": states,
        "steps": [{"b": [[0, 1, 1]], "q": [], "pairs": [[0, 1]]} for _ in range(len(states) - 1)],
        "net": {"b": [[0, 1, 1]], "q": []},
        "scaffold": scaffold,
        "signature": signature,
        "all_scaffolds": all_scaffolds if all_scaffolds is not None else [scaffold],
    }


def _setup_fixture(tmp_path: Path):
    work = tmp_path / "work"
    logs = tmp_path / "logs"
    work.mkdir()
    logs.mkdir()
    source = tmp_path / "source.parquet"
    source.write_bytes(b"synthetic-source-v1")

    old_train = _row("MECH_1", ["C", "CO"], "scaf_t", "sig_t")
    old_dev = _row("MECH_2", ["CC", "CCO"], "scaf_d", "sig_d")
    old_both = _row("MECH_3", ["CCC", "CCCO"], "scaf_old_b", "sig_old_b")
    rem_b1 = _row("MECH_10", ["CCCC", "CCCCO"], "scaf_new_1", "sig_new_1")
    rem_b2 = _row("MECH_4", ["CCCCC", "CCCCCO"], "scaf_new_2", "sig_old_b")
    rem_scaf_only = _row("MECH_5", ["CCCCCC", "CCCCCCO"], "scaf_new_3", "sig_t")

    all_rows = [old_train, old_dev, old_both, rem_b1, rem_b2, rem_scaf_only]
    verified_path = work / "verified.jsonl"
    verified_path.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")

    verify_report = {"sha256": _sha256_file(verified_path), "source": _sha256_file(source)}
    (work / "verify.json").write_text(json.dumps(verify_report), encoding="utf-8")

    pool_rows = [
        {"id": f"{r['id']}_{j}", "trajectory": [r["id"]], "reactant_smiles": s}
        for r in all_rows
        for j, s in enumerate(r["states"])
    ]
    train_pool = work / "train.jsonl"
    train_pool.write_text("\n".join(json.dumps(r) for r in pool_rows) + "\n", encoding="utf-8")

    cohorts = {
        "train": [old_train],
        "dev": [old_dev],
        "both": [old_both],
        "scaffold_only": [],
        "signature_only": [],
        "seen": [],
    }
    cohorts_path = work / "cohorts.json"
    cohorts_path.write_text(json.dumps(cohorts), encoding="utf-8")

    audit_path = logs / "audit_polar_steps.json"
    audit_path.write_text(
        json.dumps({"tier3_zero_leakage_ok": True, "tier1_vs_tier2_sub_key_overlaps": {"polar_steps": 0}}),
        encoding="utf-8",
    )

    split_path = logs / "polar_steps_split.json"
    split_path.write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "audit": _sha256_file(audit_path),
                "audited_pool": _sha256_file(train_pool),
                "cohort_hash": _sha256_file(cohorts_path),
                "verification": verify_report,
            }
        ),
        encoding="utf-8",
    )
    return dict(work_dir=work, logs_dir=logs, source_path=source, split_path=split_path, audit_path=audit_path)


def test_build_is_idempotent_and_orders_ids_stably(tmp_path):
    kw = _setup_fixture(tmp_path)
    m1 = fc.build_confirm_split(**kw)
    c1 = (kw["work_dir"] / "confirm_cohorts.json").read_bytes()
    s1 = (kw["logs_dir"] / "polar_steps_confirm_split.json").read_bytes()

    m2 = fc.build_confirm_split(**kw)
    c2 = (kw["work_dir"] / "confirm_cohorts.json").read_bytes()
    s2 = (kw["logs_dir"] / "polar_steps_confirm_split.json").read_bytes()

    assert c1 == c2 and s1 == s2 and m1 == m2
    assert m1["ids"] == ["MECH_4", "MECH_10"]
    assert m1["descriptive_unseen_in_old_both96"]["ids"] == ["MECH_10"]
    assert m1["descriptive_unseen_in_old_both96"]["n"] == 1
    assert len(fc.load_confirm_split(**kw)) == 2


def test_rejects_duplicate_normalized_states(tmp_path):
    kw = _setup_fixture(tmp_path)
    fc.build_confirm_split(**kw)
    cohorts_p = kw["work_dir"] / "confirm_cohorts.json"
    manifest_p = kw["logs_dir"] / "polar_steps_confirm_split.json"

    data = json.loads(cohorts_p.read_text(encoding="utf-8"))
    data["confirm_both"][1]["states"][0] = "C.C.CCCC"
    data["confirm_both"][0]["states"][0] = "C.CCCC"
    # Even if hashes are recomputed, duplicate normalized states must be rejected.
    cohorts_p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["cohort_sha256"] = _sha256_file(cohorts_p)
    manifest["sample_hashes"] = {r["id"]: fc.row_digest(r) for r in data["confirm_both"]}
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate normalized state|Missing audited pool"):
        fc.load_confirm_split(**kw)


def test_rejects_cross_group_contamination(tmp_path):
    kw = _setup_fixture(tmp_path)
    fc.build_confirm_split(**kw)
    cohorts_p = kw["work_dir"] / "confirm_cohorts.json"
    manifest_p = kw["logs_dir"] / "polar_steps_confirm_split.json"

    data = json.loads(cohorts_p.read_text(encoding="utf-8"))
    data["confirm_both"][0]["scaffold"] = "scaf_t"
    cohorts_p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["cohort_sha256"] = _sha256_file(cohorts_p)
    manifest["sample_hashes"] = {r["id"]: fc.row_digest(r) for r in data["confirm_both"]}
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Cross-group contamination"):
        fc.load_confirm_split(**kw)


def test_rejects_missing_audit_pool_entry(tmp_path):
    kw = _setup_fixture(tmp_path)
    fc.build_confirm_split(**kw)
    pool_p = kw["work_dir"] / "train.jsonl"
    kept = [
        line
        for line in pool_p.read_text(encoding="utf-8").splitlines()
        if '"MECH_10_0"' not in line
    ]
    pool_p.write_text("\n".join(kept) + "\n", encoding="utf-8")

    split_p = kw["logs_dir"] / "polar_steps_split.json"
    split = json.loads(split_p.read_text(encoding="utf-8"))
    split["audited_pool"] = _sha256_file(pool_p)
    split_p.write_text(json.dumps(split), encoding="utf-8")

    manifest_p = kw["logs_dir"] / "polar_steps_confirm_split.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["old_split_sha256"] = _sha256_file(split_p)
    manifest["audited_pool_sha256"] = _sha256_file(pool_p)
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Missing audited pool record"):
        fc.load_confirm_split(**kw)


def test_rejects_hash_tampering(tmp_path):
    kw = _setup_fixture(tmp_path)
    fc.build_confirm_split(**kw)
    manifest_p = kw["logs_dir"] / "polar_steps_confirm_split.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["sample_hashes"]["MECH_4"] = "0" * 64
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Tampered trajectory content"):
        fc.load_confirm_split(**kw)

    manifest["sample_hashes"]["MECH_4"] = fc.row_digest(
        json.loads((kw["work_dir"] / "confirm_cohorts.json").read_text(encoding="utf-8"))["confirm_both"][0]
    )
    manifest["cohort_sha256"] = "f" * 64
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Confirm split integrity mismatch on cohort_sha256"):
        fc.load_confirm_split(**kw)
