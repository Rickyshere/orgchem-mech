"""Consistency tests for offline terminal product coverage & ranking diagnostic."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import diagnose_polar_terminal_coverage as diag  # noqa: E402


def _make_synthetic_dataset() -> tuple[dict[int, dict], dict[str, dict]]:
    both_gt = {
        "P1": {"id": "P1", "steps": 2, "states": ["S0", "I1", "T1"]},
        "P2": {"id": "P2", "steps": 1, "states": ["S0", "T2"]},
    }

    def _row(pid: str, seed: int, steps: int, prod: str, path: list[str], rank: int, exact: bool, f8: bool) -> dict:
        arm_metric = {
            "rank": rank,
            "conf": 0.9,
            "exact_path": exact,
            "depth": len(path),
            "n": 1,
            "intermediates": max(0, len(path) - 1),
            "products": [prod],
            "top_path": path,
            "expansions": 2,
            "counters": {"accepted": 4},
        }
        arm_first = {
            "state_rank": 1 if f8 else 0,
            "in_top1": f8,
            "in_top8": f8,
            "stage": "in_beam" if f8 else "missing_pos_only",
            "raw_edit_rank": 1 if f8 else 0,
        }
        return {
            "id": pid,
            "seed": seed,
            "steps": steps,
            "scaffold": "C",
            "signature": "+1/1/6",
            "metrics": {arm: copy.deepcopy(arm_metric) for arm in ("C", "D", "E")},
            "first": {arm: copy.deepcopy(arm_first) for arm in ("C", "D", "E")},
        }

    payloads = {
        42: {
            "seed": 42,
            "cohort": "both",
            "rows": [
                _row("P1", 42, 2, "T1", ["I1", "T1"], 1, True, True),
                _row("P2", 42, 1, "WRONG", ["WRONG"], 0, False, False),
            ],
        },
        7: {
            "seed": 7,
            "cohort": "both",
            "rows": [
                _row("P1", 7, 2, "T1", ["I1", "T1"], 1, True, True),
                _row("P2", 7, 1, "T2", ["T2"], 1, True, True),
            ],
        },
    }
    return payloads, both_gt


def test_pairing_detects_duplicates_omissions_and_rank_tampering() -> None:
    payloads, both_gt = _make_synthetic_dataset()
    ok = diag.verify_and_pair_records(payloads, both_gt, seeds=(42, 7))
    assert ok["pairing"]["paired_count"] == 4

    # Duplicate row inside one seed
    dup = copy.deepcopy(payloads)
    dup[42]["rows"][1]["id"] = "P1"
    with pytest.raises(ValueError, match="Duplicate"):
        diag.verify_and_pair_records(dup, both_gt, seeds=(42, 7))

    # Missing row
    missing = copy.deepcopy(payloads)
    missing[7]["rows"].pop()
    with pytest.raises(ValueError, match="expected 2 rows"):
        diag.verify_and_pair_records(missing, both_gt, seeds=(42, 7))

    # Non-unique products list
    non_unique = copy.deepcopy(payloads)
    non_unique[42]["rows"][0]["metrics"]["C"]["products"] = ["T1", "T1"]
    non_unique[42]["rows"][0]["metrics"]["C"]["n"] = 2
    with pytest.raises(ValueError, match="Products list invariant"):
        diag.verify_and_pair_records(non_unique, both_gt, seeds=(42, 7))

    # Tampered rank vs frozen ground-truth terminal product
    tampered_rank = copy.deepcopy(payloads)
    tampered_rank[42]["rows"][0]["metrics"]["C"]["rank"] = 0
    with pytest.raises(ValueError, match="Rank mismatch"):
        diag.verify_and_pair_records(tampered_rank, both_gt, seeds=(42, 7))


def test_complementarity_rule_thresholds() -> None:
    # Observed old-96 pattern: 4 across 1 seed -> limited
    obs = diag.evaluate_complementarity_rule({"42": 4, "7": 0, "123": 0})
    assert obs["judgment"] == "limited_theoretical_gain"
    assert obs["is_complementary_signal"] is False
    assert obs["fusion_implemented"] is False

    # Count >= 9 but concentrated in only 1 seed -> limited
    one_seed = diag.evaluate_complementarity_rule({"42": 9, "7": 0, "123": 0})
    assert one_seed["meets_min_total"] is True
    assert one_seed["meets_min_seeds"] is False
    assert one_seed["judgment"] == "limited_theoretical_gain"

    # Spread across 2 seeds but count 8 < 9 -> limited
    low_total = diag.evaluate_complementarity_rule({"42": 5, "7": 3, "123": 0})
    assert low_total["meets_min_total"] is False
    assert low_total["meets_min_seeds"] is True
    assert low_total["judgment"] == "limited_theoretical_gain"

    # Count >= 9 AND >= 2 seeds -> complementary signal worth further study
    pass_rule = diag.evaluate_complementarity_rule({"42": 5, "7": 4, "123": 0})
    assert pass_rule["is_complementary_signal"] is True
    assert pass_rule["judgment"] == "complementary_signal_worth_studying"
    assert pass_rule["fusion_implemented"] is False


def test_end_to_end_offline_summary_invariants_and_zero_torch_import(tmp_path: Path) -> None:
    assert "torch" not in sys.modules or sys.modules["torch"] is not None
    diag_imports_torch = "torch" in set(diag.__dict__.keys())
    assert diag_imports_torch is False

    out_items = tmp_path / "items.json"
    out_summary = tmp_path / "summary.json"
    summary = diag.run_offline_diagnostic(
        output_items_path=out_items,
        output_summary_path=out_summary,
    )

    assert out_items.exists() and out_summary.exists()
    guard = summary["execution_guardrails"]
    assert guard["offline_only"] is True
    assert guard["model_inference_executed"] is False
    assert guard["confirm_380_touched"] is False
    assert guard["tier3_touched"] is False
    assert guard["reranker_or_fusion_built"] is False

    # Section 1: 288/288 pairing and 12 baselines
    s1 = summary["section1_pairing_and_baselines"]
    assert s1["pairing"]["paired_count"] == 288
    assert s1["pairing"]["duplicate_pairs"] == 0
    assert s1["pairing"]["missing_pairs"] == 0
    assert all(v == 0 for v in s1["pairing"]["recomputation_discrepancies"].values())
    assert s1["baseline_12_verification"]["all_12_matched"] is True

    # Section 2: Arm C decomposition & oracle ceiling
    s2 = summary["section2_arm_c_decomposition"]
    p2 = s2["pooled"]
    assert p2["rank_1"] == 79
    assert p2["rank_2_to_4"] == 25
    assert p2["rank_2"] + p2["rank_3"] + p2["rank_4"] == 25
    assert p2["rank_2"] == 16 and p2["rank_3"] == 4 and p2["rank_4"] == 5
    assert p2["not_in_top4_rank_0"] == 184
    assert p2["rank_1"] + p2["rank_2_to_4"] + p2["not_in_top4_rank_0"] == 288
    assert s2["oracle_ceiling"]["fixed_pool_oracle_pct"] == 36.11
    assert s2["oracle_ceiling"]["max_gain_pp"] == 8.68
    assert s2["oracle_ceiling"]["is_post_hoc_upper_bound_only"] is True
    assert s2["oracle_ceiling"]["not_in_top4_implies_never_generated_internally"] is False
    assert sum(int(v["rank_2_to_4"]) for v in s2["per_seed"].values()) == 25

    # Section 3: C/E Top-4 2x2 contingency table & deduplicated stats
    s3 = summary["section3_ce_top4_contingency"]
    p3 = s3["pooled_288"]
    assert p3["both_hit"] + p3["c_only"] + p3["e_only"] + p3["neither"] == 288
    assert p3["c_marginal"] == 104 and p3["e_marginal"] == 106
    assert p3["both_hit"] == 102 and p3["c_only"] == 2 and p3["e_only"] == 4 and p3["neither"] == 180
    assert p3["union_hit"] == 108 and p3["union_coverage_pct"] == 37.5
    assert s3["complementarity_rule"]["judgment"] == "limited_theoretical_gain"
    assert s3["dedup_per_problem_96"]["ever_hit_ge_1_of_3_seeds"]["n"] == 96

    # Section 4: C->E first_top8 gained/lost + unobservable intermediate logs
    s4 = summary["section4_ce_first_step_transitions"]
    net = s4["net_first_top8_accounting"]
    assert net["c_first_top8"] == 147 and net["e_first_top8"] == 162
    assert net["gained_count"] == 18 and net["lost_count"] == 3
    assert net["net_gained_minus_lost"] == 15
    assert (
        s4["per_seed_96"]["42"]["net_first_top8_delta"]
        + s4["per_seed_96"]["7"]["net_first_top8_delta"]
        + s4["per_seed_96"]["123"]["net_first_top8_delta"]
        == 15
    )
    assert s4["observability"]["intermediate_beam_logs_present"] is False
    assert "不可观察" in s4["observability"]["intermediate_elimination_cause"]
