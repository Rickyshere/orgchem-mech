"""Freeze the unused remainder of verified polar trajectories for one-shot confirmation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.polar_edit_data import scaffold_key  # noqa: E402
from scripts.split_polar_steps import (  # noqa: E402
    AUDIT,
    LOGS,
    PROTOCOL,
    SOURCE,
    SPLIT,
    WORK,
    digest,
    group_of,
    key,
    load_split,
    read_rows,
    stats,
)

CONFIRM_COHORTS = WORK / "confirm_cohorts.json"
CONFIRM_SPLIT = LOGS / "polar_steps_confirm_split.json"
CONFIRM_SCHEMA = "orgchem_mech.polar_steps_confirm_split.v1"


def stable_id_key(row_id: str) -> tuple[int, int, str]:
    """Sort MECH_<int> identifiers numerically and deterministically."""
    if row_id.startswith("MECH_") and row_id[5:].isdigit():
        return (0, int(row_id[5:]), row_id)
    return (1, 0, row_id)


def row_digest(row: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a trajectory record's content."""
    payload = {
        k: row[k]
        for k in ("id", "states", "steps", "net", "scaffold", "signature", "all_scaffolds")
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_old_split(
    *,
    work_dir: Path,
    logs_dir: Path,
    source_path: Path,
    split_path: Path,
    audit_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    if (
        work_dir.resolve() == WORK.resolve()
        and logs_dir.resolve() == LOGS.resolve()
        and source_path.resolve() == SOURCE.resolve()
        and split_path.resolve() == SPLIT.resolve()
        and audit_path.resolve() == AUDIT.resolve()
    ):
        old_cohorts = load_split()
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
        verify_report = json.loads((work_dir / "verify.json").read_text(encoding="utf-8"))
        return old_cohorts, split_manifest, verify_report

    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    verify_report = json.loads((work_dir / "verify.json").read_text(encoding="utf-8"))
    if (
        split_manifest["protocol"] != PROTOCOL
        or split_manifest["audit"] != digest(audit_path)
        or split_manifest["audited_pool"] != digest(work_dir / "train.jsonl")
        or split_manifest["cohort_hash"] != digest(work_dir / "cohorts.json")
        or split_manifest["verification"]["source"] != digest(source_path)
    ):
        raise ValueError("Training or evaluation manifest changed")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit["tier3_zero_leakage_ok"] or audit["tier1_vs_tier2_sub_key_overlaps"]["polar_steps"]:
        raise ValueError("Failed data isolation")
    old_cohorts = json.loads((work_dir / "cohorts.json").read_text(encoding="utf-8"))
    return old_cohorts, split_manifest, verify_report


def build_confirm_split(
    *,
    work_dir: Path = WORK,
    logs_dir: Path = LOGS,
    source_path: Path = SOURCE,
    split_path: Path = SPLIT,
    audit_path: Path = AUDIT,
    confirm_cohorts_path: Path | None = None,
    confirm_split_path: Path | None = None,
) -> dict[str, Any]:
    """Build and freeze the unused `both` validation cohort without touching predictions."""
    RDLogger.DisableLog("rdApp.*")
    old_cohorts, split_manifest, verify_report = _validate_old_split(
        work_dir=work_dir,
        logs_dir=logs_dir,
        source_path=source_path,
        split_path=split_path,
        audit_path=audit_path,
    )

    verified_path = work_dir / "verified.jsonl"
    train_pool_path = work_dir / "train.jsonl"
    old_cohorts_path = work_dir / "cohorts.json"
    out_cohorts = confirm_cohorts_path or (work_dir / "confirm_cohorts.json")
    out_manifest = confirm_split_path or (logs_dir / "polar_steps_confirm_split.json")

    if digest(verified_path) != verify_report["sha256"] or digest(source_path) != verify_report["source"]:
        raise ValueError("Unverified training records")
    if split_manifest["verification"] != verify_report:
        raise ValueError("Split verification metadata mismatch")

    rows = read_rows(verified_path)
    freq = Counter(key(s) for r in rows for s in r["states"])
    distinct = [r for r in rows if all(freq[key(s)] == 1 for s in r["states"])]
    pool_pairs = {(r["trajectory"][0], r["reactant_smiles"]) for r in read_rows(train_pool_path)}
    eligible = [r for r in distinct if all((r["id"], s) in pool_pairs for s in r["states"])]
    for r in eligible:
        r["all_scaffolds"] = sorted({scaffold_key(s) for s in r["states"]})

    old_ids = {r["id"] for g in old_cohorts.values() for r in g}
    old_states = {key(s) for g in old_cohorts.values() for r in g for s in r["states"]}
    known = old_cohorts["train"] + old_cohorts["dev"]
    known_scaffolds = {s for r in known for s in r["all_scaffolds"]}
    known_signatures = {r["signature"] for r in known}

    confirm_both = sorted(
        (
            r
            for r in eligible
            if r["id"] not in old_ids and group_of(r, known_scaffolds, known_signatures) == "both"
        ),
        key=lambda r: stable_id_key(r["id"]),
    )

    confirm_states = [key(s) for r in confirm_both for s in r["states"]]
    old_both96_sigs = {r["signature"] for r in old_cohorts["both"]}
    unseen_in_old96 = [r for r in confirm_both if r["signature"] not in old_both96_sigs]
    unseen_sig_counts = Counter(r["signature"] for r in unseen_in_old96)
    zero_all_scaffolds_overlap = sum(not (set(r["all_scaffolds"]) & known_scaffolds) for r in confirm_both)

    out_cohorts.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_cohorts.write_text(
        json.dumps({"confirm_both": confirm_both}, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "schema": CONFIRM_SCHEMA,
        "definition_note": (
            "Held-out 'both' is defined strictly relative to the frozen train+dev cohorts "
            "(scaffold not in train+dev all_scaffolds, net edit signature not in train+dev signatures), "
            "excluding all IDs in the six original cohorts. It makes no claim of novel reaction families "
            "or project-wide non-use."
        ),
        "source_sha256": digest(source_path),
        "verify_report_sha256": digest(work_dir / "verify.json"),
        "verified_sha256": digest(verified_path),
        "old_split_sha256": digest(split_path),
        "old_cohorts_sha256": digest(old_cohorts_path),
        "audited_pool_sha256": digest(train_pool_path),
        "audit_report_sha256": digest(audit_path),
        "cohort_sha256": digest(out_cohorts),
        "counts": {
            "verified": len(rows),
            "distinct": len(distinct),
            "eligible": len(eligible),
            "old_six_total": len(old_ids),
            "confirm_both": len(confirm_both),
            "initial_scaffolds": len({r["scaffold"] for r in confirm_both}),
            "zero_all_scaffolds_overlap_with_train_dev": zero_all_scaffolds_overlap,
            "signatures": len({r["signature"] for r in confirm_both}),
            "single_step": sum(len(r["steps"]) == 1 for r in confirm_both),
            "multi_step": sum(len(r["steps"]) > 1 for r in confirm_both),
            "old_id_overlap": len({r["id"] for r in confirm_both} & old_ids),
            "old_state_overlap": len(set(confirm_states) & old_states),
            "internal_duplicate_states": len(confirm_states) - len(set(confirm_states)),
        },
        "stats": stats(confirm_both),
        "descriptive_unseen_in_old_both96": {
            "note": "Descriptive statistics only; trajectories whose signature did not appear in the original 96-item 'both' cohort.",
            "n": len(unseen_in_old96),
            "distinct_signatures": len(unseen_sig_counts),
            "by_signature": dict(sorted(unseen_sig_counts.items())),
            "ids": [r["id"] for r in unseen_in_old96],
        },
        "ids": [r["id"] for r in confirm_both],
        "sample_hashes": {r["id"]: row_digest(r) for r in confirm_both},
    }
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    load_confirm_split(
        work_dir=work_dir,
        logs_dir=logs_dir,
        source_path=source_path,
        split_path=split_path,
        audit_path=audit_path,
        confirm_cohorts_path=out_cohorts,
        confirm_split_path=out_manifest,
    )
    return manifest


def load_confirm_split(
    *,
    work_dir: Path = WORK,
    logs_dir: Path = LOGS,
    source_path: Path = SOURCE,
    split_path: Path = SPLIT,
    audit_path: Path = AUDIT,
    confirm_cohorts_path: Path | None = None,
    confirm_split_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load and cryptographically verify the frozen confirmation cohort."""
    old_cohorts, _, _ = _validate_old_split(
        work_dir=work_dir,
        logs_dir=logs_dir,
        source_path=source_path,
        split_path=split_path,
        audit_path=audit_path,
    )
    in_cohorts = confirm_cohorts_path or (work_dir / "confirm_cohorts.json")
    in_manifest = confirm_split_path or (logs_dir / "polar_steps_confirm_split.json")
    train_pool_path = work_dir / "train.jsonl"
    verified_path = work_dir / "verified.jsonl"
    old_cohorts_path = work_dir / "cohorts.json"

    manifest = json.loads(in_manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != CONFIRM_SCHEMA:
        raise ValueError("Unexpected confirm split manifest schema")
    expected_digests = {
        "source_sha256": digest(source_path),
        "verify_report_sha256": digest(work_dir / "verify.json"),
        "verified_sha256": digest(verified_path),
        "old_split_sha256": digest(split_path),
        "old_cohorts_sha256": digest(old_cohorts_path),
        "audited_pool_sha256": digest(train_pool_path),
        "audit_report_sha256": digest(audit_path),
        "cohort_sha256": digest(in_cohorts),
    }
    for field, actual in expected_digests.items():
        if manifest.get(field) != actual:
            raise ValueError(f"Confirm split integrity mismatch on {field}")

    data = json.loads(in_cohorts.read_text(encoding="utf-8"))
    rows = data.get("confirm_both")
    if not isinstance(rows, list) or len(rows) != manifest["counts"]["confirm_both"]:
        raise ValueError("Corrupt confirm cohort count")

    row_ids = [r["id"] for r in rows]
    if row_ids != manifest.get("ids"):
        raise ValueError("Confirm cohort ID list mismatch")
    if row_ids != sorted(row_ids, key=stable_id_key) or len(row_ids) != len(set(row_ids)):
        raise ValueError("Confirm cohort IDs are unsorted or duplicated")

    sample_hashes = manifest.get("sample_hashes") or {}
    if set(sample_hashes) != set(row_ids):
        raise ValueError("Confirm cohort sample_hashes key mismatch")
    for r in rows:
        if row_digest(r) != sample_hashes[r["id"]]:
            raise ValueError(f"Tampered trajectory content for {r['id']}")

    pool_pairs = {(r["trajectory"][0], r["reactant_smiles"]) for r in read_rows(train_pool_path)}
    old_ids = {r["id"] for g in old_cohorts.values() for r in g}
    old_states = {key(s) for g in old_cohorts.values() for r in g for s in r["states"]}
    known = old_cohorts["train"] + old_cohorts["dev"]
    known_scaffolds = {s for r in known for s in r["all_scaffolds"]}
    known_signatures = {r["signature"] for r in known}

    seen_states: set[str] = set()
    for r in rows:
        if r["id"] in old_ids:
            raise ValueError(f"Old cohort ID overlap: {r['id']}")
        if group_of(r, known_scaffolds, known_signatures) != "both":
            raise ValueError(f"Cross-group contamination in confirm_both: {r['id']}")
        for s in r["states"]:
            ks = key(s)
            if ks in seen_states:
                raise ValueError(f"Duplicate normalized state in confirm_both: {ks}")
            if ks in old_states:
                raise ValueError(f"Normalized state overlaps old cohorts: {ks}")
            if (r["id"], s) not in pool_pairs:
                raise ValueError(f"Missing audited pool record for ({r['id']}, {s})")
            seen_states.add(ks)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze unused verified 'both' trajectories.")
    parser.add_argument("--verify-only", action="store_true", help="Validate existing confirm split without writing.")
    args = parser.parse_args()
    if args.verify_only:
        rows = load_confirm_split()
        print(f"Verified frozen confirm_both: n={len(rows)}", flush=True)
        return
    manifest = build_confirm_split()
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print(json.dumps(manifest["descriptive_unseen_in_old_both96"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
