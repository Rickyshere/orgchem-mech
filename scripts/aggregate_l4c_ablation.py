"""Aggregate the 117-group vs expanded-pool L4c 3-seed A/B.

The baseline arm is the sealed round-10 replicate archive
(`data/rsi_logs/replicates_round10_summary.json`), produced by the identical
`run_parallel_replicates.py` code path on 117 RSI-Explore groups.  The expanded
arm is the three `eval_l4c_expanded_seed*.json` reports written by
`eval_multi_blind_suites.py --l4c-model ...`.

Usage:
  python scripts/aggregate_l4c_ablation.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    "Suite_A_Blind300",
    "Suite_B_Human150",
    "Suite_C_Fukuyama120",
    "Suite_D_oMe200",
    "Suite_E_SynEPD150",
    "OVERALL",
]
METRICS = [("top1_pct", "Top-1"), ("top4_pct", "Top-4"), ("mech_gate_pct", "Gate")]


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def _summarize(replicates: list[dict]) -> dict:
    out: dict = {}
    for suite in SUITES:
        out[suite] = {}
        for metric, _ in METRICS:
            out[suite][metric] = _mean_std(
                [float(rep["results"][suite][metric]) for rep in replicates]
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data/rsi_logs/replicates_round10_summary.json")
    ap.add_argument("--expanded-glob", default="data/rsi_logs/eval_l4c_expanded_seed*.json")
    ap.add_argument("--out", default="data/rsi_logs/l4c_ablation_3seed.json")
    ap.add_argument("--max-suite-drop", type=float, default=2.0, help="allowed per-suite Top-1/Top-4 drop (points)")
    args = ap.parse_args()

    baseline_path = ROOT / args.baseline
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_reps = baseline["replicates"]
    baseline_summary = _summarize(baseline_reps)

    expanded_files = sorted(ROOT.glob(args.expanded_glob))
    if len(expanded_files) != 3:
        raise SystemExit(f"Expected 3 expanded eval reports, found {len(expanded_files)}: {expanded_files}")

    expanded_reps: list[dict] = []
    for path in expanded_files:
        report = json.loads(path.read_text(encoding="utf-8"))
        if "pure" not in report.get("results", {}):
            raise SystemExit(f"{path} has no results.pure block")
        seed = int(path.stem.rsplit("seed", 1)[1])
        expanded_reps.append(
            {
                "seed": seed,
                "model": report.get("l4c_model"),
                "source": str(path.relative_to(ROOT)),
                "results": report["results"]["pure"],
            }
        )
    expanded_reps.sort(key=lambda rep: rep["seed"])
    expanded_summary = _summarize(expanded_reps)

    delta: dict = {}
    for suite in SUITES:
        delta[suite] = {}
        for metric, _ in METRICS:
            delta[suite][metric] = round(
                expanded_summary[suite][metric]["mean"] - baseline_summary[suite][metric]["mean"], 2
            )

    overall = delta["OVERALL"]
    suite_drops = {
        suite: max(-delta[suite]["top1_pct"], -delta[suite]["top4_pct"])
        for suite in SUITES
        if suite != "OVERALL"
    }
    worst_suite = max(suite_drops, key=suite_drops.get) if suite_drops else "OVERALL"
    recommend = (
        overall["top1_pct"] >= 0.0
        and overall["top4_pct"] >= 0.0
        and suite_drops.get(worst_suite, 0.0) <= args.max_suite_drop
    )

    payload = {
        "baseline": {
            "source": str(baseline_path.relative_to(ROOT)),
            "seeds": [int(rep["seed"]) for rep in baseline_reps],
            "summary": baseline_summary,
        },
        "expanded": {
            "seeds": [int(rep["seed"]) for rep in expanded_reps],
            "replicates": expanded_reps,
            "summary": expanded_summary,
        },
        "delta_expanded_minus_baseline": delta,
        "decision": {
            "rule": (
                "overall Top-1 and Top-4 deltas >= 0 and every suite Top-1/Top-4 "
                f"drop <= {args.max_suite_drop:.2f} points"
            ),
            "worst_suite": worst_suite,
            "worst_suite_drop": round(float(suite_drops.get(worst_suite, 0.0)), 2),
            "recommend_replace_default": bool(recommend),
        },
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'suite':22s} {'arm':9s} {'Top-1':>14s} {'Top-4':>14s} {'Gate':>14s}")
    for suite in SUITES:
        for arm, summary in (("117", baseline_summary), ("expanded", expanded_summary)):
            vals = []
            for metric, _ in METRICS:
                m = summary[suite][metric]
                vals.append(f"{m['mean']:5.2f}±{m['std']:4.2f}")
            print(f"{suite:22s} {arm:9s} {vals[0]:>14s} {vals[1]:>14s} {vals[2]:>14s}")
        d = delta[suite]
        print(
            f"{'':22s} {'delta':9s} {d['top1_pct']:+14.2f} {d['top4_pct']:+14.2f} {d['mech_gate_pct']:+14.2f}"
        )
    print(
        f"\nDecision: recommend_replace_default={recommend} | worst suite={worst_suite} "
        f"drop={suite_drops.get(worst_suite, 0.0):.2f} points"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
