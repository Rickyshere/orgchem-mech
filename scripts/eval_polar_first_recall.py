"""Paired evaluation of Task 2 (first-step donor-sink bond recall) on old_both96 or confirm_both380."""
from __future__ import annotations

import argparse
from collections import Counter
from heapq import nlargest
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.polar_edit_decoder import (  # noqa: E402
    decode,
    merge_donor_sink_first_scores,
    paths,
)
from orgchem_mech.chem.polar_edit_graph import materialize  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from scripts import eval_polar_steps as ev  # noqa: E402
from scripts.compare_polar_steps import calibration, cluster_ci, decision  # noqa: E402
from scripts.freeze_polar_confirm import CONFIRM_SPLIT, load_confirm_split  # noqa: E402
from scripts.train_polar_steps import LOGS, PROTOCOL as P, SPLIT, TRAIN, digest, load_split  # noqa: E402

OLD96_EXPECTED_C_FIRST8 = {42: 46, 7: 56, 123: 45}
OLD96_EXPECTED_C_TOP1 = {42: 24, 7: 30, 123: 25}


def first_scorer_d(graph, scores, out):
    """Frozen Task 2 first-step donor-sink bond-forming scorer (selected on train/dev only)."""
    return merge_donor_sink_first_scores(
        graph,
        scores,
        out[4].numpy(),
        out[5].numpy(),
        width=P["width"],
        n_donors=4,
        per_donor=2,
        base_keep=4,
        sink_bond_weight=0.5,
        alpha=1.0,
    )


def _pos(items, target) -> int:
    return next((idx for idx, item in enumerate(items, 1) if item == target), 0)


def first_diagnostic_detailed(
    model: torch.nn.Module,
    row: dict[str, Any],
    root: list[Any],
    *,
    first_scorer=None,
) -> dict[str, Any]:
    """Post-blind first-step diagnostic covering edges, top-48 actions, gate, and valid-state rank."""
    g = ev.make_graph(row["states"][0])
    scores, out = ev.predict(model, g)
    if first_scorer is not None:
        scores = first_scorer(g, scores, out)

    width = P["width"]
    proposals = decode(g, scores, width=width, limit=6 * width, compute_plausibility=False)
    if proposals[: P["beam"]] != root or any(not p.is_macro_only for p in proposals):
        raise ValueError(f"Diagnostic mismatch on first-step proposals for {row['id']}")

    ref = row["steps"][0]
    u, v = g.pairs
    pos_ranks, neg_ranks, all_ranks = [], [], []
    for i, j, sign in ref["b"]:
        indices = np.flatnonzero(g.orders > 0 if sign < 0 else g.orders < 3)
        order = indices[np.argsort(-scores.bonds[indices, int(sign > 0)], kind="stable")]
        rank = _pos(zip(u[order], v[order]), (i, j))
        all_ranks.append(rank)
        if sign > 0:
            pos_ranks.append(rank)
        else:
            neg_ranks.append(rank)

    actions = nlargest(6 * width, paths(g, scores, width))
    ref_b = sorted(map(tuple, ref["b"]))
    ref_q = sorted(map(tuple, ref["q"]))
    raw_edit_rank = _pos(((list(e), list(q)) for _, e, q in actions), (ref_b, ref_q))
    materialized_match = raw_edit_rank > 0
    if not materialized_match:
        for _, edits, charges in actions:
            prod = materialize(g, edits, charges, counts=Counter())
            if prod == row["states"][1]:
                materialized_match = True
                break

    state_rank = _pos((p.product for p in proposals), row["states"][1])
    pos_ok = all(0 < r <= width for r in pos_ranks)
    neg_ok = all(0 < r <= width for r in neg_ranks)

    if 0 < state_rank <= P["beam"]:
        stage = "in_beam"
    elif not (pos_ok and neg_ok):
        if (not pos_ok) and neg_ok:
            stage = "missing_pos_only"
        elif pos_ok and (not neg_ok):
            stage = "missing_neg_only"
        else:
            stage = "missing_both_dirs"
    elif state_rank > P["beam"]:
        stage = "valid_state_ranked_gt8"
    elif materialized_match:
        stage = "gate_eliminated"
    else:
        stage = "edit_not_in_top48"

    return {
        "state_rank": state_rank,
        "in_top8": 0 < state_rank <= P["beam"],
        "all_edges_top8": pos_ok and neg_ok,
        "pos_ok_top8": pos_ok,
        "neg_ok_top8": neg_ok,
        "raw_edit_rank": raw_edit_rank,
        "available": len(proposals),
        "stage": stage,
        "is_single_step": len(row["steps"]) == 1,
    }


def _summarize_seed(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    metrics = [r["metrics"][arm] for r in rows]
    latency = [m["ms"] for m in metrics]
    top1_rows = [r for r in rows if r["metrics"][arm]["rank"] == 1]
    freq = Counter(r["signature"] for r in rows)
    diag = [r["first"][arm] for r in rows]
    stages = Counter(d["stage"] for d in diag)
    single_diag = [d for d in diag if d["is_single_step"]]
    single_stages = Counter(d["stage"] for d in single_diag)
    counts = Counter()
    for m in metrics:
        counts.update(m["counters"])
    return {
        "n": len(rows),
        "top1": len(top1_rows),
        "top4": sum(m["rank"] > 0 for m in metrics),
        "exact_path": sum(m["exact_path"] for m in metrics),
        "empty": sum(m["n"] == 0 for m in metrics),
        "timed_top1": sum(m["timed_rank"] == 1 for m in metrics),
        "single_top1": sum(len(r["states"]) == 2 for r in top1_rows),
        "multi_top1": sum(len(r["states"]) > 2 for r in top1_rows),
        "signature_macro": sum(1 / freq[r["signature"]] for r in top1_rows) / len(freq),
        "mean_ms": float(np.mean(latency)),
        "p50_ms": float(np.percentile(latency, 50)),
        "p95_ms": float(np.percentile(latency, 95)),
        "counters": dict(counts),
        "first_step": {
            "in_top8": sum(d["in_top8"] for d in diag),
            "all_edges_top8": sum(d["all_edges_top8"] for d in diag),
            "stages": dict(stages),
            "single_step_n": len(single_diag),
            "single_step_in_top8": sum(d["in_top8"] for d in single_diag),
            "single_step_stages": dict(single_stages),
        },
        **calibration(metrics),
    }


def run_cohort(cohort_name: str, *, seeds: list[int], max_rows: int = 0) -> dict[str, Any]:
    """Run blind paired C vs D evaluation across seeds on old_both96 or confirm_both380."""
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.*")
    with suppress_rdkit_warnings():
        old_groups = load_split()
        manifest = json.loads(TRAIN.read_text(encoding="utf-8"))
        if cohort_name == "old_both96":
            rows = old_groups[P["primary"]]
            split_sha = digest(SPLIT)
            prefix = "polar_first_recall_old96"
        elif cohort_name == "confirm_both380":
            rows = load_confirm_split()
            split_sha = digest(CONFIRM_SPLIT)
            prefix = "polar_confirm_380"
        else:
            raise ValueError(f"Unknown cohort: {cohort_name}")

        if max_rows > 0:
            rows = rows[:max_rows]
        warmup_smiles = old_groups["dev"][0]["states"][0]

        paired: list[dict[str, Any]] = []
        per_seed_summary: dict[str, Any] = {}
        report_hashes: dict[str, str] = {}

        for seed in seeds:
            bc = ev.restore("BC", seed, manifest)
            ev.recursive(bc, warmup_smiles, Counter(), fast=True, top_one=False)
            ev.recursive(bc, warmup_smiles, Counter(), fast=True, top_one=False, first_scorer=first_scorer_d)

            rng = random.Random(seed)
            arms = ["C", "D"]
            seed_rows: list[dict[str, Any]] = []
            t_seed = time.perf_counter()

            for row in rows:
                rng.shuffle(arms)
                states = row["states"]
                out_map: dict[str, Any] = {}
                for arm in arms:
                    cnt = Counter()
                    scorer = first_scorer_d if arm == "D" else None
                    root, _, snaps = ev.recursive(
                        bc, states[0], cnt, fast=True, top_one=False, first_scorer=scorer
                    )
                    out_map[arm] = (root, snaps, cnt)

                metrics: dict[str, Any] = {}
                for arm in ("C", "D"):
                    _, snaps, cnt = out_map[arm]
                    ms, cands = snaps[-1]
                    timed = next((v for t, v in reversed(snaps) if t <= P["time_ms"]), [])
                    m = ev.result(cands, ms, states)
                    m.update(
                        timed_rank=ev.result(timed, 0, states)["rank"],
                        counters=dict(cnt),
                        expansions=len(snaps),
                        is_macro_only=True,
                    )
                    metrics[arm] = m

                first_diag = {
                    "C": first_diagnostic_detailed(bc, row, out_map["C"][0], first_scorer=None),
                    "D": first_diagnostic_detailed(bc, row, out_map["D"][0], first_scorer=first_scorer_d),
                }
                rec = {
                    "id": row["id"],
                    "seed": seed,
                    "steps": len(row["steps"]),
                    "scaffold": row["scaffold"],
                    "signature": row["signature"],
                    "states": states,
                    "metrics": metrics,
                    "first": first_diag,
                }
                seed_rows.append(rec)

            seed_report = {
                "seed": seed,
                "cohort": cohort_name,
                "n": len(seed_rows),
                "split_sha256": split_sha,
                "training_sha256": digest(TRAIN),
                "device": "cpu",
                "threads": 1,
                "seconds": round(time.perf_counter() - t_seed, 3),
                "rows": [
                    {k: v for k, v in r.items() if k != "states"} for r in seed_rows
                ],
            }
            out_file = LOGS / f"{prefix}_{seed}.json"
            out_file.write_text(json.dumps(seed_report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            report_hashes[str(seed)] = digest(out_file)
            paired.extend(seed_rows)

            s_c = _summarize_seed(seed_rows, "C")
            s_d = _summarize_seed(seed_rows, "D")
            if cohort_name == "old_both96" and max_rows == 0:
                if s_c["first_step"]["in_top8"] != OLD96_EXPECTED_C_FIRST8[seed]:
                    raise AssertionError(
                        f"Old96 baseline C first@8 mismatch seed={seed}: "
                        f"{s_c['first_step']['in_top8']} != {OLD96_EXPECTED_C_FIRST8[seed]}"
                    )
                if s_c["top1"] != OLD96_EXPECTED_C_TOP1[seed]:
                    raise AssertionError(
                        f"Old96 baseline C Top-1 mismatch seed={seed}: "
                        f"{s_c['top1']} != {OLD96_EXPECTED_C_TOP1[seed]}"
                    )
            per_seed_summary[str(seed)] = {"C": s_c, "D": s_d}
            print(
                f"{cohort_name} seed={seed} | C: first@8={s_c['first_step']['in_top8']}/{len(seed_rows)} "
                f"Top1={s_c['top1']} Top4={s_c['top4']} | D: first@8={s_d['first_step']['in_top8']}/{len(seed_rows)} "
                f"Top1={s_d['top1']} Top4={s_d['top4']}",
                flush=True,
            )

        ci_d_vs_c = cluster_ci(paired, other="C", method="D")
        contrasts = {}
        for seed in seeds:
            sc = per_seed_summary[str(seed)]["C"]
            sd = per_seed_summary[str(seed)]["D"]
            contrasts[seed] = {
                "A": sc,
                "C": sd,
                "C_vs_A": {"delta_pp": 100.0 * (sd["top1"] - sc["top1"]) / len(rows)},
            }
        decision_d_vs_c = decision(contrasts, ci_d_vs_c)

        tot_stages = {
            arm: dict(
                sum(
                    (Counter(per_seed_summary[str(s)][arm]["first_step"]["stages"]) for s in seeds),
                    Counter(),
                )
            )
            for arm in ("C", "D")
        }
        summary = {
            "schema": "orgchem_mech.polar_first_recall_summary.v1",
            "cohort": cohort_name,
            "n": len(rows),
            "single_step_n": sum(len(r["steps"]) == 1 for r in rows),
            "split_sha256": split_sha,
            "training_sha256": digest(TRAIN),
            "report_hashes": report_hashes,
            "frozen_params": {
                "width": P["width"],
                "n_donors": 4,
                "per_donor": 2,
                "base_keep": 4,
                "sink_bond_weight": 0.5,
                "alpha": 1.0,
            },
            "per_seed": per_seed_summary,
            "pooled_first_step_in_top8": {
                arm: sum(per_seed_summary[str(s)][arm]["first_step"]["in_top8"] for s in seeds)
                for arm in ("C", "D")
            },
            "pooled_first_step_stages": tot_stages,
            "D_vs_C_cluster_ci": ci_d_vs_c,
            "D_vs_C_decision": decision_d_vs_c,
        }
        summary_file = LOGS / f"{prefix}_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["old_both96", "confirm_both380"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=P["seeds"], choices=P["seeds"])
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()
    summary = run_cohort(args.cohort, seeds=args.seeds, max_rows=args.max_rows)
    print(json.dumps(summary["D_vs_C_cluster_ci"], indent=2), flush=True)
    print(json.dumps(summary["D_vs_C_decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
