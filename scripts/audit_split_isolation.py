"""Strict 3-Tier Split Isolation & Fukuyama Coverage Auditor (#15 / #11).

Audits zero canonical-reactant and sample-ID leakage across:
  - Tier 1 (Train / OOF / SFT): `l4c_dual_oof_pool.jsonl`, `rsi_train_pool.jsonl[:400]`,
    `jev_10x_oof_pool.jsonl`, `llm_cond_sft_train.jsonl`, `llm_cond_sft_val.jsonl`
  - Tier 2 (Dev-918 + NL-Cond): `blind_test_300.jsonl`, `blind_suite_b_human_150.jsonl`,
    `blind_suite_c_fukuyama_120.jsonl`, `blind_suite_c_fukuyama_120_with_cond.jsonl`,
    `blind_suite_d_ome_200.jsonl`, `blind_suite_e_synepd_150.jsonl`, `nl_cond_bench.jsonl`
  - Tier 3 (Locked Sealed Vault v2): `data/splits/sealed_vault_v2/*.jsonl`

Never prints or logs any Tier-3 SMILES or reaction details; reports summary counts only.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402


def _canon_no_map(smi: str) -> str:
    if not smi or not str(smi).strip():
        return ""
    m = Chem.MolFromSmiles(str(smi).strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _canon_key_list(smiles_list: list[str]) -> str:
    parts: list[str] = []
    for s in smiles_list:
        for tok in str(s).split("."):
            c = _canon_no_map(tok)
            if c:
                parts.append(c)
    return ".".join(sorted(set(parts)))


def _extract_row_keys(row: dict[str, Any]) -> tuple[str, str, str]:
    rid = str(row.get("id") or row.get("sample_id") or "").strip()
    subs = row.get("substrate_smiles")
    reags = row.get("reagent_smiles")
    if isinstance(subs, list) and subs:
        k_sub = _canon_key_list([str(s) for s in subs if s])
        k_both = _canon_key_list([str(s) for s in subs if s] + [str(r) for r in (reags or []) if r]) if reags else k_sub
        return rid, k_sub, k_both
    rct_s = str(row.get("reactant_smiles") or row.get("rxn_smiles") or "").strip()
    if ">>" in rct_s:
        rct_s = rct_s.split(">>", 1)[0]
    if ">" in rct_s:
        rct_part, reag_part = rct_s.split(">", 1)
    else:
        rct_part, reag_part = rct_s, ""
    k_sub = _canon_key_list([rct_part]) if rct_part else ""
    k_both = _canon_key_list([rct_part, reag_part]) if reag_part else k_sub
    return rid, k_sub, k_both


def _load_split_stats(
    path: Path,
    *,
    slice_end: int | None = None,
) -> dict[str, Any]:
    if not path.exists():
        return {
            "exists": False,
            "n_rows": 0,
            "cond_nonempty": 0,
            "reag_nonempty": 0,
            "ids": set(),
            "sub_keys": set(),
            "both_keys": set(),
        }
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if slice_end is not None:
        lines = lines[:slice_end]
    ids: set[str] = set()
    sub_keys: set[str] = set()
    both_keys: set[str] = set()
    cond_nonempty = 0
    reag_nonempty = 0
    for line in lines:
        row = json.loads(line)
        rid, k_sub, k_both = _extract_row_keys(row)
        if rid:
            ids.add(rid)
        if k_sub:
            sub_keys.add(k_sub)
        if k_both:
            both_keys.add(k_both)
        if str(row.get("conditions") or row.get("raw_conditions") or "").strip():
            cond_nonempty += 1
        if row.get("reagent_smiles"):
            reag_nonempty += 1
    return {
        "exists": True,
        "n_rows": len(lines),
        "cond_nonempty": cond_nonempty,
        "reag_nonempty": reag_nonempty,
        "ids": ids,
        "sub_keys": sub_keys,
        "both_keys": both_keys,
    }


def _isolate_polar_pool(folder: Path, protected_keys: set[str], protected_ids: set[str]) -> dict[str, int]:
    """Blind anti-join within the auditor. Emit only eligible training rows and counts."""
    source = folder / 'candidates.jsonl'
    blocked, trajectories = set(), set()
    with source.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            rid, sub, _ = _extract_row_keys(row)
            if not rid or not sub:
                raise ValueError('Missing training identity')
            if rid in protected_ids or sub in protected_keys:
                blocked.add(rid)
                trajectories.update(row.get('trajectory', []))
    seen = kept = 0
    with source.open(encoding='utf-8') as f, (folder / 'train.jsonl').open('w', encoding='utf-8') as out:
        for line in f:
            row = json.loads(line)
            seen += 1
            if row['id'] in blocked or trajectories.intersection(row.get('trajectory', [])):
                continue
            out.write(line)
            kept += 1
    return {'candidate_rows': seen, 'blocked_rows': len(blocked), 'related_rows': seen - kept - len(blocked), 'kept': kept}


def run_audit(*, polar_scale: bool = False, prepare_polar: bool = False,
              polar_steps: bool = False) -> tuple[int, dict[str, Any]]:
    if polar_steps and polar_scale:
        raise ValueError('Select one audited pool')
    pool = 'polar_steps' if polar_steps else 'polar_scale'
    splits_dir = ROOT / "data" / "splits"
    vault_dir = splits_dir / "sealed_vault_v2"
    out_path = ROOT / "data" / "rsi_logs" / "audit_split_isolation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tier1_specs: list[tuple[str, Path, int | None]] = [
        ("l4c_dual_oof_pool", splits_dir / "l4c_dual_oof_pool.jsonl", None),
        ("rsi_train_pool_head400", splits_dir / "rsi_train_pool.jsonl", 400),
        ("jev_10x_oof_pool", splits_dir / "jev_10x_oof_pool.jsonl", None),
        ("llm_cond_sft_train", splits_dir / "llm_cond_sft_train.jsonl", None),
        ("llm_cond_sft_val", splits_dir / "llm_cond_sft_val.jsonl", None),
    ]
    if polar_scale or polar_steps:
        # Extend the aggregate audit to the actual training subset. Never expose vault keys.
        tier1_specs.append((pool, ROOT / 'out/tmp' / pool / 'train.jsonl', None))
        out_path = out_path.with_name(f'audit_{pool}.json')
    tier2_specs: list[tuple[str, Path, int | None]] = [
        ("blind_test_300", splits_dir / "blind_test_300.jsonl", None),
        ("blind_suite_b_human_150", splits_dir / "blind_suite_b_human_150.jsonl", None),
        ("blind_suite_c_fukuyama_120", splits_dir / "blind_suite_c_fukuyama_120.jsonl", None),
        ("blind_suite_c_fukuyama_120_with_cond", splits_dir / "blind_suite_c_fukuyama_120_with_cond.jsonl", None),
        ("blind_suite_d_ome_200", splits_dir / "blind_suite_d_ome_200.jsonl", None),
        ("blind_suite_e_synepd_150", splits_dir / "blind_suite_e_synepd_150.jsonl", None),
        ("nl_cond_bench", splits_dir / "nl_cond_bench.jsonl", None),
    ]
    tier3_paths = sorted(vault_dir.glob("*.jsonl")) if vault_dir.exists() else []

    filtering = None
    with suppress_rdkit_warnings():
        t2_stats = {name: _load_split_stats(p, slice_end=s_end) for name, p, s_end in tier2_specs}
        t3_stats = {p.stem: _load_split_stats(p) for p in tier3_paths}
        if prepare_polar:
            if not (polar_scale or polar_steps) or len(t3_stats) < 6 or not all(s['n_rows'] for s in t3_stats.values()):
                raise ValueError('Incomplete split audit. Training pool was not issued.')
            protected = [*t2_stats.values(), *t3_stats.values()]
            filtering = _isolate_polar_pool(ROOT / 'out/tmp' / pool,
                                           set().union(*(s['sub_keys'] for s in protected)),
                                           set().union(*(s['ids'] for s in protected)))
        t1_stats = {name: _load_split_stats(p, slice_end=s_end) for name, p, s_end in tier1_specs}

    t1_sub = set().union(*(v["sub_keys"] for v in t1_stats.values())) if t1_stats else set()
    t1_ids = set().union(*(v["ids"] for v in t1_stats.values())) if t1_stats else set()
    t2_sub = set().union(*(v["sub_keys"] for v in t2_stats.values())) if t2_stats else set()
    t2_ids = set().union(*(v["ids"] for v in t2_stats.values())) if t2_stats else set()

    tier3_leaks: dict[str, dict[str, int]] = {}
    total_tier3_leak_count = 0
    for name, st in t3_stats.items():
        ov_t1_sub = len(st["sub_keys"] & t1_sub)
        ov_t2_sub = len(st["sub_keys"] & t2_sub)
        ov_t1_id = len(st["ids"] & t1_ids)
        ov_t2_id = len(st["ids"] & t2_ids)
        # Note: Tier-3 vs Tier-1/2 exact substrate key overlap is what build_sealed_vault_v2 guarantees = 0.
        leak = ov_t1_sub + ov_t2_sub + ov_t1_id + ov_t2_id
        total_tier3_leak_count += leak
        tier3_leaks[name] = {
            "n_rows": st["n_rows"],
            "cond_nonempty": st["cond_nonempty"],
            "cond_pct": round(100.0 * st["cond_nonempty"] / max(1, st["n_rows"]), 1),
            "overlap_tier1_sub_keys": ov_t1_sub,
            "overlap_tier2_sub_keys": ov_t2_sub,
            "overlap_tier1_ids": ov_t1_id,
            "overlap_tier2_ids": ov_t2_id,
        }

    # Check Tier-1 OOF pools vs Tier-2 Dev-918 (especially jev_10x_oof_pool vs Dev-918)
    t1_vs_t2_overlaps: dict[str, int] = {}
    for name, st in t1_stats.items():
        t1_vs_t2_overlaps[name] = len(st["sub_keys"] & t2_sub)

    # Audit Fukuyama mechanisms coverage
    fuk_dir = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms"
    all_fuk_ids = {p.name for p in fuk_dir.iterdir() if p.is_dir()} if fuk_dir.exists() else set()
    tier2_fuk_ids = {rid.replace("BLIND_C_", "") for rid in t2_stats["blind_suite_c_fukuyama_120"]["ids"]}
    tier3_fuk_ids = {
        rid.replace("VAULT_V3_FUK_", "")
        for rid in t3_stats.get("vault_c_fukuyama_80", {}).get("ids", set())
    }
    remaining_fuk_ids = all_fuk_ids - tier2_fuk_ids - tier3_fuk_ids

    def _summarize(stats_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {
            k: {
                "exists": v["exists"],
                "n_rows": v["n_rows"],
                "reag_nonempty": v["reag_nonempty"],
                "cond_nonempty": v["cond_nonempty"],
                "cond_pct": round(100.0 * v["cond_nonempty"] / max(1, v["n_rows"]), 1),
            }
            for k, v in stats_map.items()
        }

    report: dict[str, Any] = {
        "tier1_summary": _summarize(t1_stats),
        "tier2_summary": _summarize(t2_stats),
        "tier3_vault_audit": tier3_leaks,
        "tier1_vs_tier2_sub_key_overlaps": t1_vs_t2_overlaps,
        "fukuyama_mechanisms_audit": {
            "total_external_mechanisms": len(all_fuk_ids),
            "tier2_blind_c_count": len(tier2_fuk_ids),
            "tier3_vault_c_count": len(tier3_fuk_ids),
            "tier2_tier3_id_overlap": len(tier2_fuk_ids & tier3_fuk_ids),
            "remaining_unsealed_count": len(remaining_fuk_ids),
        },
        "total_tier3_leak_count": total_tier3_leak_count,
        "tier3_zero_leakage_ok": total_tier3_leak_count == 0,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 3-Tier Split Isolation Audit ===")
    print("\n[Tier 1: Train / OOF / SFT]")
    for k, v in report["tier1_summary"].items():
        print(f"  {k:36s} | n={v['n_rows']:5d} | tier2_sub_ov={t1_vs_t2_overlaps[k]:3d}")
    print("\n[Tier 2: Dev-918 + NL-Cond]")
    for k, v in report["tier2_summary"].items():
        print(f"  {k:36s} | n={v['n_rows']:5d} | reag={v['reag_nonempty']:4d} | cond={v['cond_nonempty']:4d} ({v['cond_pct']:5.1f}%)")
    print("\n[Tier 3: Sealed Vault v2 (Locked)]")
    for k, v in tier3_leaks.items():
        ov = v["overlap_tier1_sub_keys"] + v["overlap_tier2_sub_keys"] + v["overlap_tier1_ids"] + v["overlap_tier2_ids"]
        print(f"  {k:36s} | n={v['n_rows']:5d} | cond={v['cond_nonempty']:4d} ({v['cond_pct']:5.1f}%) | total_leak={ov}")
    fa = report["fukuyama_mechanisms_audit"]
    print(
        f"\n[Fukuyama Mechanisms] total={fa['total_external_mechanisms']} | "
        f"Tier2={fa['tier2_blind_c_count']} | Tier3={fa['tier3_vault_c_count']} | "
        f"Tier2∩Tier3={fa['tier2_tier3_id_overlap']} | Remaining={fa['remaining_unsealed_count']}"
    )
    print(f"Tier-3 zero leakage: {'PASS' if report['tier3_zero_leakage_ok'] else 'FAIL'} (leaks={total_tier3_leak_count})")
    print(f"Saved report -> {out_path}")

    if filtering is not None:
        report['training_exclusions'] = filtering
    if (polar_scale or polar_steps) and (len(t3_stats) < 6 or not all(v['n_rows'] for v in [*t1_stats.values(), *t2_stats.values(), *t3_stats.values()])
                        or t1_vs_t2_overlaps[pool] or len(t1_stats[pool]['sub_keys']) != t1_stats[pool]['n_rows']):
        return 1, report
    return (0 if total_tier3_leak_count == 0 else 1), report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--polar-scale', action='store_true', help='Include the frozen scale-study training pool')
    parser.add_argument('--polar-steps', action='store_true', help='Check every supervised state in the trajectory study')
    args = parser.parse_args()
    code, _ = run_audit(polar_scale=args.polar_scale, polar_steps=args.polar_steps)
    raise SystemExit(code)
