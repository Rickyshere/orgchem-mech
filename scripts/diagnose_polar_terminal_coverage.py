"""Offline terminal product coverage and ranking diagnostic on frozen old-96 C/D/E logs.

Strictly offline analysis of:
- data/rsi_logs/polar_ablation_cde_old96_{42,7,123}.json
- data/rsi_logs/polar_ablation_cde_old96_summary.json
- frozen old-96 ground-truth `both` cohort from out/tmp/polar_steps/cohorts.json (verified against
  data/rsi_logs/polar_steps_split.json)

Zero model loading, zero PyTorch/RDKit search, zero tuning, zero fusion implementation,
and zero access to confirm_380, Tier-3 (sealed_vault_v2), or external datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_JSON = REPO_ROOT / "data/rsi_logs/polar_steps_split.json"
DEFAULT_COHORTS_JSON = REPO_ROOT / "out/tmp/polar_steps/cohorts.json"
DEFAULT_ABLATION_DIR = REPO_ROOT / "data/rsi_logs"
DEFAULT_OUTPUT_ITEMS = REPO_ROOT / "data/rsi_logs/polar_terminal_coverage_old96_items.json"
DEFAULT_OUTPUT_SUMMARY = REPO_ROOT / "data/rsi_logs/polar_terminal_coverage_old96_summary.json"

SEEDS: tuple[int, ...] = (42, 7, 123)
ARMS: tuple[str, ...] = ("C", "D", "E")

EXPECTED_SPLIT_SHA256 = "132dea006b0ca13297b6e387a9a034af5ce25d77e63f20f15541549b830cb860"
EXPECTED_SUMMARY_SHA256 = "45817063ae710411d1b2b9a95c91bba5702c77167ef27632b257218077058c3c"

EXPECTED_BASELINE_12: dict[str, dict[str, int]] = {
    "C": {"first_top8": 147, "top1": 79, "top4": 104, "exact_path": 72},
    "D": {"first_top8": 153, "top1": 58, "top4": 88, "exact_path": 42},
    "E": {"first_top8": 162, "top1": 75, "top4": 106, "exact_path": 72},
}

UNOBSERVABLE_INTERMEDIATE_REASON = (
    "不可观察（已有离线日志仅记录首步 Top-8 诊断与终态前四输出，未保存第 2 步起逐轮束搜索展开快照、"
    "STOP 概率及中间剪枝轨迹，故不推断具体淘汰原因）"
)


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total > 0 else 0.0


def _rate(count: int, total: int) -> float:
    return (count / total) if total > 0 else 0.0


def load_frozen_both_cohort(
    split_path: Path = DEFAULT_SPLIT_JSON,
    cohorts_path: Path = DEFAULT_COHORTS_JSON,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load ONLY cohorts['both'] from frozen old-96 cohorts after SHA-256 verification."""
    split_sha = sha256_file(split_path)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"split SHA-256 mismatch: {split_sha} != {EXPECTED_SPLIT_SHA256}")
    split_obj = json.loads(split_path.read_text(encoding="utf-8"))
    cohorts_sha = sha256_file(cohorts_path)
    if cohorts_sha != split_obj["cohort_hash"]:
        raise ValueError(f"cohorts SHA-256 mismatch: {cohorts_sha} != {split_obj['cohort_hash']}")
    cohorts_raw = json.loads(cohorts_path.read_text(encoding="utf-8"))
    both_list = cohorts_raw["both"]
    if len(both_list) != 96:
        raise ValueError(f"Expected 96 problems in cohorts['both'], got {len(both_list)}")
    by_id: dict[str, dict[str, Any]] = {}
    for row in both_list:
        pid = str(row["id"])
        if pid in by_id:
            raise ValueError(f"Duplicate problem id in cohorts['both']: {pid}")
        by_id[pid] = row
    hashes = {
        "polar_steps_split_json": split_sha,
        "polar_steps_cohorts_json": cohorts_sha,
    }
    return by_id, hashes


def verify_and_pair_records(
    seed_payloads: dict[int, dict[str, Any]],
    both_gt: dict[str, dict[str, Any]],
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    """Validate 288/288 pairing, zero duplicates/omissions, and recompute 12 baseline totals."""
    expected_ids = set(both_gt.keys())
    paired_items: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, str]] = set()
    discrepancies: dict[str, int] = {
        "rank": 0,
        "exact_path": 0,
        "first_in_top8": 0,
        "products_invariant": 0,
    }
    per_seed_totals: dict[str, dict[str, dict[str, int]]] = {}
    pooled_totals: dict[str, dict[str, int]] = {
        arm: {"first_top8": 0, "top1": 0, "top4": 0, "exact_path": 0} for arm in ARMS
    }

    for seed in seeds:
        if seed not in seed_payloads:
            raise ValueError(f"Missing seed payload for seed={seed}")
        payload = seed_payloads[seed]
        if int(payload["seed"]) != seed or payload.get("cohort") != "both":
            raise ValueError(f"Unexpected metadata in seed {seed} payload")
        rows = payload["rows"]
        if len(rows) != len(expected_ids):
            raise ValueError(f"Seed {seed}: expected {len(expected_ids)} rows, got {len(rows)}")

        seen_in_seed: set[str] = set()
        seed_arm_totals: dict[str, dict[str, int]] = {
            arm: {"first_top8": 0, "top1": 0, "top4": 0, "exact_path": 0} for arm in ARMS
        }

        for row in rows:
            pid = str(row["id"])
            if int(row["seed"]) != seed:
                raise ValueError(f"Row seed mismatch: expected {seed}, got {row['seed']} ({pid})")
            if pid in seen_in_seed or (seed, pid) in seen_pairs:
                raise ValueError(f"Duplicate (seed, id) pair: ({seed}, {pid})")
            if pid not in expected_ids:
                raise ValueError(f"Unexpected problem id not in cohorts['both']: {pid}")
            seen_in_seed.add(pid)
            seen_pairs.add((seed, pid))

            gt_states = both_gt[pid]["states"]
            n_steps = len(gt_states) - 1
            if int(row["steps"]) != n_steps:
                raise ValueError(
                    f"Step count mismatch for ({seed}, {pid}): row={row['steps']} vs states={n_steps}"
                )
            ref_product = gt_states[-1]
            ref_path = gt_states[1:]

            recomputed_arms: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                m = row["metrics"][arm]
                f = row["first"][arm]
                products = m["products"]
                if len(products) != len(set(products)) or len(products) != int(m["n"]) or len(products) > 4:
                    discrepancies["products_invariant"] += 1
                    raise ValueError(f"Products list invariant failed for ({seed}, {pid}, {arm})")

                re_rank = (products.index(ref_product) + 1) if ref_product in products else 0
                re_top1 = re_rank == 1
                re_top4 = 1 <= re_rank <= 4
                re_exact_path = m["top_path"] == ref_path
                re_first_top8 = 1 <= int(f["state_rank"]) <= 8

                if re_rank != int(m["rank"]):
                    discrepancies["rank"] += 1
                    raise ValueError(f"Rank mismatch vs frozen ground truth for ({seed}, {pid}, {arm})")
                if re_exact_path != bool(m["exact_path"]):
                    discrepancies["exact_path"] += 1
                    raise ValueError(f"Exact-path mismatch vs frozen ground truth for ({seed}, {pid}, {arm})")
                if re_first_top8 != bool(f["in_top8"]):
                    discrepancies["first_in_top8"] += 1
                    raise ValueError(f"first.in_top8 mismatch vs state_rank for ({seed}, {pid}, {arm})")

                seed_arm_totals[arm]["first_top8"] += int(re_first_top8)
                seed_arm_totals[arm]["top1"] += int(re_top1)
                seed_arm_totals[arm]["top4"] += int(re_top4)
                seed_arm_totals[arm]["exact_path"] += int(re_exact_path)

                pooled_totals[arm]["first_top8"] += int(re_first_top8)
                pooled_totals[arm]["top1"] += int(re_top1)
                pooled_totals[arm]["top4"] += int(re_top4)
                pooled_totals[arm]["exact_path"] += int(re_exact_path)

                recomputed_arms[arm] = {
                    "rank": re_rank,
                    "top1": re_top1,
                    "top4": re_top4,
                    "exact_path": re_exact_path,
                    "conf": float(m["conf"]),
                    "depth": int(m["depth"]),
                    "n_products": int(m["n"]),
                    "intermediates": int(m["intermediates"]),
                    "expansions": int(m["expansions"]),
                    "counters": dict(m["counters"]),
                    "first_state_rank": int(f["state_rank"]),
                    "first_in_top1": bool(f["in_top1"]),
                    "first_in_top8": re_first_top8,
                    "first_stage": str(f["stage"]),
                    "first_raw_edit_rank": int(f["raw_edit_rank"]),
                }

            c_rank = recomputed_arms["C"]["rank"]
            e_rank = recomputed_arms["E"]["rank"]
            c_t4 = recomputed_arms["C"]["top4"]
            e_t4 = recomputed_arms["E"]["top4"]
            c_f8 = recomputed_arms["C"]["first_in_top8"]
            e_f8 = recomputed_arms["E"]["first_in_top8"]

            ce_top4_cell = (
                "both_hit"
                if (c_t4 and e_t4)
                else "c_only"
                if (c_t4 and not e_t4)
                else "e_only"
                if (not c_t4 and e_t4)
                else "neither"
            )
            ce_step0_transition = (
                "retained"
                if (c_f8 and e_f8)
                else "lost"
                if (c_f8 and not e_f8)
                else "gained"
                if (not c_f8 and e_f8)
                else "neither"
            )

            paired_items.append(
                {
                    "seed": seed,
                    "id": pid,
                    "steps": n_steps,
                    "is_single_step": n_steps == 1,
                    "scaffold": str(row["scaffold"]),
                    "signature": str(row["signature"]),
                    "arms": recomputed_arms,
                    "ce_top4_cell": ce_top4_cell,
                    "ce_step0_transition": ce_step0_transition,
                    "intermediate_elimination_cause": UNOBSERVABLE_INTERMEDIATE_REASON,
                }
            )

        if seen_in_seed != expected_ids:
            missing = sorted(expected_ids - seen_in_seed)
            raise ValueError(f"Seed {seed} missing IDs: {missing}")
        per_seed_totals[str(seed)] = seed_arm_totals

    expected_total = len(expected_ids) * len(seeds)
    if len(paired_items) != expected_total or len(seen_pairs) != expected_total:
        raise ValueError(f"Expected {expected_total} paired records, got {len(paired_items)}")

    return {
        "pairing": {
            "expected_pairs": expected_total,
            "paired_count": len(paired_items),
            "unique_problem_count": len(expected_ids),
            "seeds": list(seeds),
            "duplicate_pairs": 0,
            "missing_pairs": 0,
            "recomputation_discrepancies": discrepancies,
        },
        "per_seed_totals": per_seed_totals,
        "pooled_totals": pooled_totals,
        "items": paired_items,
    }


def _rank_bucket_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(subset)
    ranks = [item["arms"]["C"]["rank"] for item in subset]
    c1 = ranks.count(1)
    c2 = ranks.count(2)
    c3 = ranks.count(3)
    c4 = ranks.count(4)
    c2_4 = c2 + c3 + c4
    c0 = ranks.count(0)
    top4 = c1 + c2_4
    assert c1 + c2_4 + c0 == total
    return {
        "n": total,
        "rank_1": c1,
        "rank_1_pct": _pct(c1, total),
        "rank_2_to_4": c2_4,
        "rank_2_to_4_pct": _pct(c2_4, total),
        "rank_2": c2,
        "rank_3": c3,
        "rank_4": c4,
        "not_in_top4_rank_0": c0,
        "not_in_top4_pct": _pct(c0, total),
        "top4_oracle_ceiling_count": top4,
        "top4_oracle_ceiling_pct": _pct(top4, total),
        "max_gain_over_top1_pp": round(_pct(top4, total) - _pct(c1, total), 2),
    }


def analyze_arm_c_decomposition(
    items: list[dict[str, Any]],
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    """Decompose Arm C outcomes into rank=1, rank=2..4 (by rank & seed), and rank=0."""
    pooled = _rank_bucket_stats(items)
    per_seed = {
        str(s): _rank_bucket_stats([x for x in items if x["seed"] == s]) for s in seeds
    }
    single_step = _rank_bucket_stats([x for x in items if x["is_single_step"]])
    multi_step = _rank_bucket_stats([x for x in items if not x["is_single_step"]])

    # Observable Step-0 cross-tabulation for C (without inferring post-Step-0 causes)
    step0_in = _rank_bucket_stats([x for x in items if x["arms"]["C"]["first_in_top8"]])
    step0_out = _rank_bucket_stats([x for x in items if not x["arms"]["C"]["first_in_top8"]])

    rank_2_to_4_cases = [
        {
            "seed": x["seed"],
            "id": x["id"],
            "steps": x["steps"],
            "c_rank": x["arms"]["C"]["rank"],
            "c_conf": x["arms"]["C"]["conf"],
            "c_first_in_top8": x["arms"]["C"]["first_in_top8"],
            "c_first_state_rank": x["arms"]["C"]["first_state_rank"],
            "c_depth": x["arms"]["C"]["depth"],
            "c_expansions": x["arms"]["C"]["expansions"],
            "e_rank": x["arms"]["E"]["rank"],
        }
        for x in sorted(
            (i for i in items if i["arms"]["C"]["rank"] in (2, 3, 4)),
            key=lambda i: (SEEDS.index(i["seed"]), i["arms"]["C"]["rank"], i["id"]),
        )
    ]

    return {
        "pooled": pooled,
        "per_seed": per_seed,
        "by_step_count": {
            "single_step": single_step,
            "multi_step": multi_step,
        },
        "by_step0_first_top8": {
            "c_first_in_top8_true": step0_in,
            "c_first_in_top8_false": step0_out,
        },
        "oracle_ceiling": {
            "current_top1_count": pooled["rank_1"],
            "current_top1_pct": pooled["rank_1_pct"],
            "fixed_pool_top4_count": pooled["top4_oracle_ceiling_count"],
            "fixed_pool_oracle_pct": pooled["top4_oracle_ceiling_pct"],
            "max_gain_count": pooled["rank_2_to_4"],
            "max_gain_pp": round(100.0 * pooled["rank_2_to_4"] / pooled["n"], 2),
            "is_post_hoc_upper_bound_only": True,
            "not_expected_reranker_gain": True,
            "not_in_top4_implies_never_generated_internally": False,
            "caveat_zh": (
                "36.11%（相对现状 27.43% 最多 +8.68 个百分点）仅是固定 Top-4 输出池上的事后理想排序上限，"
                "不是可预期涨幅；未进前四（184/288）只说明未进入最终输出的 4 个去重终产物，"
                "不能表述为内部束搜索从未生成过正确结构。"
            ),
        },
        "rank_2_to_4_cases": rank_2_to_4_cases,
    }


def _contingency_from_pairs(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    both_hit = sum(1 for c, e in pairs if c and e)
    c_only = sum(1 for c, e in pairs if c and not e)
    e_only = sum(1 for c, e in pairs if (not c) and e)
    neither = sum(1 for c, e in pairs if (not c) and (not e))
    total = len(pairs)
    assert both_hit + c_only + e_only + neither == total
    c_total = both_hit + c_only
    e_total = both_hit + e_only
    union_hit = both_hit + c_only + e_only
    return {
        "n": total,
        "both_hit": both_hit,
        "c_only": c_only,
        "e_only": e_only,
        "neither": neither,
        "c_marginal": c_total,
        "c_marginal_pct": _pct(c_total, total),
        "e_marginal": e_total,
        "e_marginal_pct": _pct(e_total, total),
        "union_hit": union_hit,
        "union_coverage_pct": _pct(union_hit, total),
        "union_gain_over_c_count": e_only,
        "union_gain_over_c_pp": round(_pct(union_hit, total) - _pct(c_total, total), 2),
        "union_gain_over_e_count": c_only,
        "union_gain_over_e_pp": round(_pct(union_hit, total) - _pct(e_total, total), 2),
    }


def evaluate_complementarity_rule(
    per_seed_e_only: dict[str, int],
    min_total: int = 9,
    min_seeds: int = 2,
) -> dict[str, Any]:
    """Evaluate the pre-registered C/E complementarity rule strictly for interpretation."""
    total_e_only = sum(int(v) for v in per_seed_e_only.values())
    seeds_with_e_only = [s for s, v in per_seed_e_only.items() if int(v) > 0]
    meets_count = total_e_only >= min_total
    meets_seed_spread = len(seeds_with_e_only) >= min_seeds
    passed = meets_count and meets_seed_spread
    return {
        "min_e_only_total": min_total,
        "min_seeds_with_e_only": min_seeds,
        "observed_e_only_total": total_e_only,
        "observed_seeds_with_e_only_count": len(seeds_with_e_only),
        "observed_seeds_with_e_only": seeds_with_e_only,
        "meets_min_total": meets_count,
        "meets_min_seeds": meets_seed_spread,
        "is_complementary_signal": passed,
        "judgment": "complementary_signal_worth_studying" if passed else "limited_theoretical_gain",
        "judgment_zh": "值得继续研究的互补信号" if passed else "理论收益有限",
        "fusion_implemented": False,
    }


def analyze_ce_top4_contingency(
    items: list[dict[str, Any]],
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    """Build C vs E Top-4 2x2 tables (pooled, per-seed, and deduplicated per-problem)."""
    pooled = _contingency_from_pairs(
        [(x["arms"]["C"]["top4"], x["arms"]["E"]["top4"]) for x in items]
    )
    per_seed = {
        str(s): _contingency_from_pairs(
            [(x["arms"]["C"]["top4"], x["arms"]["E"]["top4"]) for x in items if x["seed"] == s]
        )
        for s in seeds
    }

    by_problem: dict[str, dict[int, dict[str, Any]]] = {}
    for item in items:
        by_problem.setdefault(item["id"], {})[item["seed"]] = item

    ever_pairs: list[tuple[bool, bool]] = []
    majority_pairs: list[tuple[bool, bool]] = []
    all3_pairs: list[tuple[bool, bool]] = []
    per_problem_union_rates: list[float] = []

    for pid in sorted(by_problem):
        seed_map = by_problem[pid]
        c_hits = [seed_map[s]["arms"]["C"]["top4"] for s in seeds]
        e_hits = [seed_map[s]["arms"]["E"]["top4"] for s in seeds]
        ever_pairs.append((any(c_hits), any(e_hits)))
        majority_pairs.append((sum(c_hits) >= 2, sum(e_hits) >= 2))
        all3_pairs.append((all(c_hits), all(e_hits)))
        per_problem_union_rates.append(sum(1 for c, e in zip(c_hits, e_hits) if c or e) / len(seeds))

    discordant_records = [
        {
            "seed": x["seed"],
            "id": x["id"],
            "cell": x["ce_top4_cell"],
            "steps": x["steps"],
            "c_rank": x["arms"]["C"]["rank"],
            "e_rank": x["arms"]["E"]["rank"],
            "c_first_in_top8": x["arms"]["C"]["first_in_top8"],
            "e_first_in_top8": x["arms"]["E"]["first_in_top8"],
        }
        for x in sorted(
            (i for i in items if i["ce_top4_cell"] in ("c_only", "e_only")),
            key=lambda i: (i["ce_top4_cell"], SEEDS.index(i["seed"]), i["id"]),
        )
    ]

    e_only_unique_ids = sorted({r["id"] for r in discordant_records if r["cell"] == "e_only"})
    c_only_unique_ids = sorted({r["id"] for r in discordant_records if r["cell"] == "c_only"})

    per_problem_cross_seed_detail: dict[str, list[dict[str, Any]]] = {}
    for pid in sorted(set(e_only_unique_ids) | set(c_only_unique_ids)):
        per_problem_cross_seed_detail[pid] = [
            {
                "seed": s,
                "c_rank": by_problem[pid][s]["arms"]["C"]["rank"],
                "e_rank": by_problem[pid][s]["arms"]["E"]["rank"],
                "ce_top4_cell": by_problem[pid][s]["ce_top4_cell"],
                "c_first_in_top8": by_problem[pid][s]["arms"]["C"]["first_in_top8"],
                "e_first_in_top8": by_problem[pid][s]["arms"]["E"]["first_in_top8"],
            }
            for s in seeds
        ]

    rule_result = evaluate_complementarity_rule(
        {str(s): per_seed[str(s)]["e_only"] for s in seeds}
    )

    return {
        "pooled_288": pooled,
        "per_seed_96": per_seed,
        "dedup_per_problem_96": {
            "ever_hit_ge_1_of_3_seeds": _contingency_from_pairs(ever_pairs),
            "majority_hit_ge_2_of_3_seeds": _contingency_from_pairs(majority_pairs),
            "all_3_seeds_hit": _contingency_from_pairs(all3_pairs),
            "seed_averaged_union_rate_pct": round(
                100.0 * sum(per_problem_union_rates) / len(per_problem_union_rates), 2
            ),
            "distinct_e_only_problem_ids": e_only_unique_ids,
            "distinct_e_only_problem_count": len(e_only_unique_ids),
            "distinct_c_only_problem_ids": c_only_unique_ids,
            "distinct_c_only_problem_count": len(c_only_unique_ids),
            "discordant_problems_all_seeds": per_problem_cross_seed_detail,
        },
        "discordant_predictions": discordant_records,
        "complementarity_rule": rule_result,
    }


def _transition_metrics(subset: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(subset)
    c_t1 = sum(1 for x in subset if x["arms"]["C"]["top1"])
    c_t4 = sum(1 for x in subset if x["arms"]["C"]["top4"])
    c_ep = sum(1 for x in subset if x["arms"]["C"]["exact_path"])
    e_t1 = sum(1 for x in subset if x["arms"]["E"]["top1"])
    e_t4 = sum(1 for x in subset if x["arms"]["E"]["top4"])
    e_ep = sum(1 for x in subset if x["arms"]["E"]["exact_path"])
    return {
        "n": n,
        "C": {
            "top1": c_t1,
            "top1_rate": round(_rate(c_t1, n), 4),
            "top1_pct": _pct(c_t1, n),
            "top4": c_t4,
            "top4_rate": round(_rate(c_t4, n), 4),
            "top4_pct": _pct(c_t4, n),
            "exact_path": c_ep,
            "exact_path_rate": round(_rate(c_ep, n), 4),
            "exact_path_pct": _pct(c_ep, n),
        },
        "E": {
            "top1": e_t1,
            "top1_rate": round(_rate(e_t1, n), 4),
            "top1_pct": _pct(e_t1, n),
            "top4": e_t4,
            "top4_rate": round(_rate(e_t4, n), 4),
            "top4_pct": _pct(e_t4, n),
            "exact_path": e_ep,
            "exact_path_rate": round(_rate(e_ep, n), 4),
            "exact_path_pct": _pct(e_ep, n),
        },
        "delta_E_minus_C": {
            "top1": e_t1 - c_t1,
            "top4": e_t4 - c_t4,
            "exact_path": e_ep - c_ep,
        },
        "intermediate_elimination_cause": UNOBSERVABLE_INTERMEDIATE_REASON,
    }


def _observable_case_record(item: dict[str, Any]) -> dict[str, Any]:
    c = item["arms"]["C"]
    e = item["arms"]["E"]
    return {
        "seed": item["seed"],
        "id": item["id"],
        "steps": item["steps"],
        "transition": item["ce_step0_transition"],
        "c_first_state_rank": c["first_state_rank"],
        "e_first_state_rank": e["first_state_rank"],
        "c_first_stage": c["first_stage"],
        "e_first_stage": e["first_stage"],
        "c_terminal_rank": c["rank"],
        "e_terminal_rank": e["rank"],
        "c_exact_path": c["exact_path"],
        "e_exact_path": e["exact_path"],
        "c_depth": c["depth"],
        "e_depth": e["depth"],
        "c_intermediates": c["intermediates"],
        "e_intermediates": e["intermediates"],
        "c_expansions": c["expansions"],
        "e_expansions": e["expansions"],
        "c_conf": c["conf"],
        "e_conf": e["conf"],
        "intermediate_elimination_cause": UNOBSERVABLE_INTERMEDIATE_REASON,
    }


def analyze_ce_first_step_transitions(
    items: list[dict[str, Any]],
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    """Track C->E first-step Top-8 gained/lost/retained/neither and terminal outcomes."""
    buckets = ("gained", "lost", "retained", "neither")
    pooled_groups = {
        b: [x for x in items if x["ce_step0_transition"] == b] for b in buckets
    }
    net_delta = len(pooled_groups["gained"]) - len(pooled_groups["lost"])
    assert net_delta == 15, f"Expected C->E first_top8 net +15, got {net_delta}"

    per_seed: dict[str, Any] = {}
    for s in seeds:
        seed_items = [x for x in items if x["seed"] == s]
        groups = {b: [x for x in seed_items if x["ce_step0_transition"] == b] for b in buckets}
        per_seed[str(s)] = {
            "net_first_top8_delta": len(groups["gained"]) - len(groups["lost"]),
            "groups": {b: _transition_metrics(groups[b]) for b in buckets},
        }

    terminal_changed_in_retained_or_neither = [
        _observable_case_record(x)
        for x in items
        if x["ce_step0_transition"] in ("retained", "neither")
        and (
            x["arms"]["C"]["top1"] != x["arms"]["E"]["top1"]
            or x["arms"]["C"]["top4"] != x["arms"]["E"]["top4"]
            or x["arms"]["C"]["exact_path"] != x["arms"]["E"]["exact_path"]
        )
    ]

    return {
        "net_first_top8_accounting": {
            "c_first_top8": sum(1 for x in items if x["arms"]["C"]["first_in_top8"]),
            "e_first_top8": sum(1 for x in items if x["arms"]["E"]["first_in_top8"]),
            "gained_count": len(pooled_groups["gained"]),
            "lost_count": len(pooled_groups["lost"]),
            "retained_count": len(pooled_groups["retained"]),
            "neither_count": len(pooled_groups["neither"]),
            "net_gained_minus_lost": net_delta,
        },
        "pooled_288": {b: _transition_metrics(pooled_groups[b]) for b in buckets},
        "per_seed_96": per_seed,
        "gained_cases": [_observable_case_record(x) for x in pooled_groups["gained"]],
        "lost_cases": [_observable_case_record(x) for x in pooled_groups["lost"]],
        "unchanged_step0_terminal_diff_cases": terminal_changed_in_retained_or_neither,
        "observability": {
            "intermediate_beam_logs_present": False,
            "intermediate_elimination_cause": UNOBSERVABLE_INTERMEDIATE_REASON,
        },
    }


def check_12_baseline_invariants(
    pooled_totals: dict[str, dict[str, int]],
    summary_obj: dict[str, Any],
) -> dict[str, Any]:
    """Verify all 12 recomputed totals match expected ground truth and old summary JSON."""
    checks: list[dict[str, Any]] = []
    all_matched = True
    summary_pooled = summary_obj["pooled"]

    for arm in ARMS:
        for key, exp_val in EXPECTED_BASELINE_12[arm].items():
            obs_val = int(pooled_totals[arm][key])
            if key == "first_top8":
                sum_val = int(summary_pooled[arm]["first_step"]["in_top8"])
            else:
                sum_val = int(summary_pooled[arm][key])
            matched = (obs_val == exp_val) and (obs_val == sum_val)
            if not matched:
                all_matched = False
            checks.append(
                {
                    "arm": arm,
                    "metric": key,
                    "expected": exp_val,
                    "recomputed": obs_val,
                    "summary_json": sum_val,
                    "matched": matched,
                }
            )
    if not all_matched:
        raise ValueError(f"12-item baseline check failed: {checks}")
    return {"all_12_matched": all_matched, "checks": checks}


def run_offline_diagnostic(
    ablation_dir: Path = DEFAULT_ABLATION_DIR,
    split_path: Path = DEFAULT_SPLIT_JSON,
    cohorts_path: Path = DEFAULT_COHORTS_JSON,
    output_items_path: Path | None = DEFAULT_OUTPUT_ITEMS,
    output_summary_path: Path | None = DEFAULT_OUTPUT_SUMMARY,
) -> dict[str, Any]:
    """Run full strictly offline terminal product coverage & ranking diagnostic."""
    summary_in_path = ablation_dir / "polar_ablation_cde_old96_summary.json"
    summary_in_sha = sha256_file(summary_in_path)
    if summary_in_sha != EXPECTED_SUMMARY_SHA256:
        raise ValueError(
            f"ablation summary SHA-256 mismatch: {summary_in_sha} != {EXPECTED_SUMMARY_SHA256}"
        )
    summary_in_obj = json.loads(summary_in_path.read_text(encoding="utf-8"))

    both_gt, gt_hashes = load_frozen_both_cohort(split_path=split_path, cohorts_path=cohorts_path)

    seed_payloads: dict[int, dict[str, Any]] = {}
    seed_hashes: dict[str, str] = {}
    for seed in SEEDS:
        seed_path = ablation_dir / f"polar_ablation_cde_old96_{seed}.json"
        seed_sha = sha256_file(seed_path)
        expected_seed_sha = summary_in_obj["report_hashes"][str(seed)]
        if seed_sha != expected_seed_sha:
            raise ValueError(f"Seed {seed} JSON SHA-256 mismatch: {seed_sha} != {expected_seed_sha}")
        seed_hashes[str(seed)] = seed_sha
        seed_payloads[seed] = json.loads(seed_path.read_text(encoding="utf-8"))

    paired = verify_and_pair_records(seed_payloads=seed_payloads, both_gt=both_gt, seeds=SEEDS)
    baseline_check = check_12_baseline_invariants(paired["pooled_totals"], summary_in_obj)
    arm_c_decomp = analyze_arm_c_decomposition(paired["items"], seeds=SEEDS)
    ce_top4 = analyze_ce_top4_contingency(paired["items"], seeds=SEEDS)
    ce_step0 = analyze_ce_first_step_transitions(paired["items"], seeds=SEEDS)

    items_doc = {
        "schema": "orgchem_mech.polar_terminal_coverage_items.v1",
        "cohort": "both",
        "n_problems": 96,
        "seeds": list(SEEDS),
        "n_predictions": len(paired["items"]),
        "input_hashes": {
            **gt_hashes,
            "polar_ablation_cde_old96_summary_json": summary_in_sha,
            "polar_ablation_cde_old96_seed_json": seed_hashes,
        },
        "items": paired["items"],
    }

    items_sha = ""
    if output_items_path is not None:
        output_items_path.parent.mkdir(parents=True, exist_ok=True)
        items_text = json.dumps(items_doc, ensure_ascii=False, indent=2) + "\n"
        output_items_path.write_text(items_text, encoding="utf-8")
        items_sha = sha256_file(output_items_path)

    summary_doc = {
        "schema": "orgchem_mech.polar_terminal_coverage_summary.v1",
        "cohort": "both",
        "n_problems": 96,
        "seeds": list(SEEDS),
        "n_predictions": len(paired["items"]),
        "execution_guardrails": {
            "offline_only": True,
            "model_inference_executed": False,
            "new_search_executed": False,
            "reranker_or_fusion_built": False,
            "confirm_380_touched": False,
            "tier3_touched": False,
            "external_data_touched": False,
            "default_arm_changed": False,
        },
        "input_hashes": items_doc["input_hashes"],
        "output_items_path": str(output_items_path) if output_items_path is not None else None,
        "output_items_sha256": items_sha or None,
        "section1_pairing_and_baselines": {
            "pairing": paired["pairing"],
            "per_seed_totals": paired["per_seed_totals"],
            "pooled_totals": paired["pooled_totals"],
            "baseline_12_verification": baseline_check,
        },
        "section2_arm_c_decomposition": arm_c_decomp,
        "section3_ce_top4_contingency": ce_top4,
        "section4_ce_first_step_transitions": ce_step0,
    }

    if output_summary_path is not None:
        output_summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_text = json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n"
        output_summary_path.write_text(summary_text, encoding="utf-8")

    return summary_doc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline terminal product coverage & ranking diagnostic on old-96 C/D/E logs."
    )
    parser.add_argument("--ablation-dir", type=Path, default=DEFAULT_ABLATION_DIR)
    parser.add_argument("--split-json", type=Path, default=DEFAULT_SPLIT_JSON)
    parser.add_argument("--cohorts-json", type=Path, default=DEFAULT_COHORTS_JSON)
    parser.add_argument("--output-items", type=Path, default=DEFAULT_OUTPUT_ITEMS)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_offline_diagnostic(
        ablation_dir=args.ablation_dir,
        split_path=args.split_json,
        cohorts_path=args.cohorts_json,
        output_items_path=args.output_items,
        output_summary_path=args.output_summary,
    )
    s1 = summary["section1_pairing_and_baselines"]
    s2 = summary["section2_arm_c_decomposition"]["pooled"]
    s3 = summary["section3_ce_top4_contingency"]
    s4 = summary["section4_ce_first_step_transitions"]["net_first_top8_accounting"]
    print(
        f"Paired: {s1['pairing']['paired_count']}/{s1['pairing']['expected_pairs']} | "
        f"12-baseline match: {s1['baseline_12_verification']['all_12_matched']}"
    )
    print(
        f"C decomposition: rank1={s2['rank_1']}, rank2_4={s2['rank_2_to_4']} "
        f"(r2={s2['rank_2']}, r3={s2['rank_3']}, r4={s2['rank_4']}), "
        f"miss_top4={s2['not_in_top4_rank_0']} | ceiling={s2['top4_oracle_ceiling_pct']}%"
    )
    p3 = s3["pooled_288"]
    print(
        f"C/E Top-4 2x2 (288): both={p3['both_hit']}, C_only={p3['c_only']}, "
        f"E_only={p3['e_only']}, neither={p3['neither']}, union={p3['union_hit']}/288 "
        f"({p3['union_coverage_pct']}%) | rule={s3['complementarity_rule']['judgment']}"
    )
    print(
        f"Step-0 C->E Top-8: gained={s4['gained_count']}, lost={s4['lost_count']}, "
        f"net=+{s4['net_gained_minus_lost']} ({s4['c_first_top8']}->{s4['e_first_top8']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
