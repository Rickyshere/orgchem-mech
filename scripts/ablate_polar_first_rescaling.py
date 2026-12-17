"""Night Handoff 1: Single ablation Arm E decoupling donor-sink edge selection from score rescaling."""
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
    order_pos_edges_by_scores,
    paths,
    select_donor_sink_pos_edges,
    select_global_pos_edges,
)
from orgchem_mech.chem.polar_edit_graph import materialize  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from scripts import eval_polar_steps as ev  # noqa: E402
from scripts.compare_polar_steps import calibration, cluster_ci  # noqa: E402
from scripts.eval_polar_first_recall import first_scorer_d  # noqa: E402
from scripts.train_polar_steps import LOGS, PROTOCOL as P, SPLIT, TRAIN, digest, load_split  # noqa: E402

ARMS = ("C", "D", "E")
FROZEN_SELECT_KW = dict(width=P["width"], n_donors=4, per_donor=2, base_keep=4, sink_bond_weight=0.5)


def first_scorer_e(graph, scores, out):
    """Arm E: exact same positive edge set as D, scored with C's unmodified EditScores."""
    chosen, _, _ = select_donor_sink_pos_edges(
        graph,
        scores,
        out[4].numpy(),
        out[5].numpy(),
        **FROZEN_SELECT_KW,
    )
    return scores, order_pos_edges_by_scores(chosen, scores)


def _pos(items, target) -> int:
    return next((idx for idx, item in enumerate(items, 1) if item == target), 0)


def _proposal_score_from_orig(scores, edits, charges) -> float:
    charge_val = (
        float(
            scores.charges[charges[0][0], int(charges[0][1] > 0)]
            + scores.charges[charges[1][0], int(charges[1][1] > 0)]
        )
        if charges
        else 0.0
    )
    return float(
        sum(float(scores.bonds[k, int(sign > 0)]) for k, sign in edits)
        + float(scores.lengths[len(edits) - 1])
        + charge_val
    )


def verify_on_dev64(
    models_by_seed: dict[int, torch.nn.Module],
    dev_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify Arm E decoupling, zero pos-set diff vs D, and exact orig score formula on 64 dev."""
    total_checks = 0
    ed_pos_diffs = 0
    neg_diffs = 0
    same_as_c = 0
    diff_from_c = 0
    same_as_c_root_diffs = 0
    max_score_err = 0.0

    for seed, bc in models_by_seed.items():
        for row in dev_rows:
            smiles = row["states"][0]
            g = ev.make_graph(smiles)
            orig_scores, out = ev.predict(bc, g)
            d_scores = first_scorer_d(g, orig_scores, out)
            e_scores, e_pos_edges = first_scorer_e(g, orig_scores, out)

            pos_c = set(select_global_pos_edges(g, orig_scores, width=P["width"]))
            pos_d = set(select_global_pos_edges(g, d_scores, width=P["width"]))
            pos_e = set(e_pos_edges)
            if pos_e != pos_d:
                ed_pos_diffs += 1
                raise AssertionError(f"Dev pos-edge set mismatch E!=D on {row['id']} seed={seed}")

            neg_allowed = np.flatnonzero(g.orders > 0)
            neg_c = set(neg_allowed[np.argsort(-orig_scores.bonds[neg_allowed, 0], kind="stable")[: P["width"]]].tolist())
            neg_d = set(neg_allowed[np.argsort(-d_scores.bonds[neg_allowed, 0], kind="stable")[: P["width"]]].tolist())
            neg_e = set(neg_allowed[np.argsort(-e_scores.bonds[neg_allowed, 0], kind="stable")[: P["width"]]].tolist())
            if not (neg_c == neg_d == neg_e):
                neg_diffs += 1
                raise AssertionError(f"Dev neg-edge set mismatch on {row['id']} seed={seed}")

            root_c = ev.one_step(bc, smiles, Counter(), compute_plausibility=False, graph=g)
            root_e = ev.one_step(bc, smiles, Counter(), compute_plausibility=False, graph=g, first_scorer=first_scorer_e)
            if any(not p.is_macro_only for p in root_e):
                raise AssertionError(f"Non-macro proposal in Arm E on {row['id']} seed={seed}")

            u, v = g.pairs
            pair_map = {(int(u[k]), int(v[k])): k for k in range(len(u))}
            for p in root_e:
                indexed_edits = [(pair_map[(i, j)], s) for i, j, s in p.edits]
                for k, s in indexed_edits:
                    if s > 0 and k not in pos_e:
                        raise AssertionError(f"Arm E used out-of-set positive edge {k} on {row['id']}")
                expected_score = _proposal_score_from_orig(orig_scores, indexed_edits, p.charges)
                max_score_err = max(max_score_err, abs(p.score - expected_score))
                if abs(p.score - expected_score) > 1e-12:
                    raise AssertionError(f"Arm E score deviated from orig_scores on {row['id']}: {p.score} vs {expected_score}")

            if pos_e == pos_c:
                same_as_c += 1
                if root_e != root_c:
                    same_as_c_root_diffs += 1
                    raise AssertionError(f"Arm E differed from C when pos_set==pos_set_C on {row['id']}")
            else:
                diff_from_c += 1
            total_checks += 1

    return {
        "n_dev": len(dev_rows),
        "seeds": list(models_by_seed),
        "total_checks": total_checks,
        "ed_pos_set_diffs": ed_pos_diffs,
        "neg_set_diffs": neg_diffs,
        "same_pos_set_as_c_count": same_as_c,
        "diff_pos_set_from_c_count": diff_from_c,
        "same_pos_set_root_diffs": same_as_c_root_diffs,
        "score_formula_max_abs_err": max_score_err,
    }


def first_diagnostic_cde(
    model: torch.nn.Module,
    row: dict[str, Any],
    root: list[Any],
    *,
    arm: str,
) -> dict[str, Any]:
    """Post-blind first-step diagnostic with explicit positive/negative edge set tracking."""
    g = ev.make_graph(row["states"][0])
    orig_scores, out = ev.predict(model, g)
    width = P["width"]

    if arm == "C":
        scores = orig_scores
        pos_edges = select_global_pos_edges(g, orig_scores, width=width)
        proposals = decode(g, scores, width=width, limit=6 * width, compute_plausibility=False)
        action_iter = paths(g, scores, width)
    elif arm == "D":
        scores = first_scorer_d(g, orig_scores, out)
        pos_edges = select_global_pos_edges(g, scores, width=width)
        proposals = decode(g, scores, width=width, limit=6 * width, compute_plausibility=False)
        action_iter = paths(g, scores, width)
    elif arm == "E":
        scores, pos_edges = first_scorer_e(g, orig_scores, out)
        proposals = decode(g, scores, width=width, limit=6 * width, compute_plausibility=False, pos_edges=pos_edges)
        action_iter = paths(g, scores, width, pos_edges=pos_edges)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    if proposals[: P["beam"]] != root or any(not p.is_macro_only for p in proposals):
        raise ValueError(f"Diagnostic mismatch on first-step proposals for {row['id']} arm={arm}")

    u, v = g.pairs
    pair_map = {(int(u[k]), int(v[k])): k for k in range(len(u))}
    pos_set = set(pos_edges)
    neg_allowed = np.flatnonzero(g.orders > 0)
    neg_edges = tuple(int(k) for k in neg_allowed[np.argsort(-scores.bonds[neg_allowed, 0], kind="stable")[:width]])
    neg_set = set(neg_edges)

    ref = row["steps"][0]
    pos_covered = 0
    pos_total = 0
    neg_covered = 0
    neg_total = 0
    for i, j, sign in ref["b"]:
        k = pair_map[(i, j)]
        if sign > 0:
            pos_total += 1
            pos_covered += int(k in pos_set)
        else:
            neg_total += 1
            neg_covered += int(k in neg_set)

    actions = nlargest(6 * width, action_iter)
    ref_b = sorted(map(tuple, ref["b"]))
    ref_q = sorted(map(tuple, ref["q"]))
    raw_edit_rank = _pos(((list(e), list(q)) for _, e, q in actions), (ref_b, ref_q))
    materialized_match = raw_edit_rank > 0
    if not materialized_match:
        for _, edits, charges in actions:
            if materialize(g, edits, charges, counts=Counter()) == row["states"][1]:
                materialized_match = True
                break

    state_rank = _pos((p.product for p in proposals), row["states"][1])
    pos_ok = pos_covered == pos_total
    neg_ok = neg_covered == neg_total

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
        "selected_pos_edges": sorted(pos_set),
        "selected_neg_edges": sorted(neg_set),
        "state_rank": state_rank,
        "in_top1": state_rank == 1,
        "in_top8": 0 < state_rank <= P["beam"],
        "all_edges_top8": pos_ok and neg_ok,
        "pos_ok_top8": pos_ok,
        "neg_ok_top8": neg_ok,
        "pos_ref_covered": pos_covered,
        "pos_ref_total": pos_total,
        "neg_ref_covered": neg_covered,
        "neg_ref_total": neg_total,
        "raw_edit_rank": raw_edit_rank,
        "raw_edit_in_top48": raw_edit_rank > 0,
        "target_materialized_in_top48": materialized_match,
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
    pos_cov = sum(d["pos_ref_covered"] for d in diag)
    pos_tot = sum(d["pos_ref_total"] for d in diag)
    neg_cov = sum(d["neg_ref_covered"] for d in diag)
    neg_tot = sum(d["neg_ref_total"] for d in diag)
    return {
        "n": len(rows),
        "top1": len(top1_rows),
        "top1_pct": round(100.0 * len(top1_rows) / len(rows), 2),
        "top4": sum(m["rank"] > 0 for m in metrics),
        "top4_pct": round(100.0 * sum(m["rank"] > 0 for m in metrics) / len(rows), 2),
        "exact_path": sum(m["exact_path"] for m in metrics),
        "exact_path_pct": round(100.0 * sum(m["exact_path"] for m in metrics) / len(rows), 2),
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
            "in_top1": sum(d["in_top1"] for d in diag),
            "in_top8": sum(d["in_top8"] for d in diag),
            "all_edges_top8": sum(d["all_edges_top8"] for d in diag),
            "pos_ok_top8": sum(d["pos_ok_top8"] for d in diag),
            "neg_ok_top8": sum(d["neg_ok_top8"] for d in diag),
            "pos_ref_covered": pos_cov,
            "pos_ref_total": pos_tot,
            "neg_ref_covered": neg_cov,
            "neg_ref_total": neg_tot,
            "all_ref_covered": pos_cov + neg_cov,
            "all_ref_total": pos_tot + neg_tot,
            "raw_edit_in_top48": sum(d["raw_edit_in_top48"] for d in diag),
            "target_materialized_in_top48": sum(d["target_materialized_in_top48"] for d in diag),
            "stages": dict(stages),
            "single_step_n": len(single_diag),
            "single_step_in_top1": sum(d["in_top1"] for d in single_diag),
            "single_step_in_top8": sum(d["in_top8"] for d in single_diag),
            "single_step_stages": dict(single_stages),
        },
        **calibration(metrics),
    }


def _cluster_ci_from_indicator(rows: list[dict[str, Any]], indicator_fn, other: str, method: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)
    sets = list(grouped.values())
    delta = np.array(
        [np.mean([int(indicator_fn(r, method)) - int(indicator_fn(r, other)) for r in group]) for group in sets]
    )
    rng = np.random.default_rng(P["seed"])
    w = np.ones((P["bootstrap_draws"], len(sets)), dtype=np.int32)
    sizes = {}
    for name in ("signature", "scaffold"):
        _, ids = np.unique([g[0][name] for g in sets], return_inverse=True)
        sizes[name] = len(np.unique(ids))
        w *= rng.multinomial(sizes[name], np.full(sizes[name], 1 / sizes[name]), size=len(w))[:, ids].astype(np.int32)
    w = w[w.sum(1) > 0]
    dist = (w @ delta) * 100 / w.sum(1)
    return {
        "delta_pp": float(100 * delta.mean()),
        "interval_pp": np.percentile(dist, [2.5, 97.5]).tolist(),
        "groups": sizes,
        "draws": len(dist),
        "n": len(sets),
    }


def _pairwise_contrast(paired: list[dict[str, Any]], seeds: list[int], method: str, other: str) -> dict[str, Any]:
    by_seed: dict[str, Any] = {}
    tot_w = tot_l = tot_t = 0
    for seed in seeds:
        sub = [r for r in paired if r["seed"] == seed]
        gained = [r["id"] for r in sub if r["metrics"][method]["rank"] == 1 and r["metrics"][other]["rank"] != 1]
        lost = [r["id"] for r in sub if r["metrics"][method]["rank"] != 1 and r["metrics"][other]["rank"] == 1]
        ties = len(sub) - len(gained) - len(lost)
        tot_w += len(gained)
        tot_l += len(lost)
        tot_t += ties
        by_seed[str(seed)] = {
            "wins": len(gained),
            "losses": len(lost),
            "ties": ties,
            "net_hits": len(gained) - len(lost),
            "delta_pp": round(100.0 * (len(gained) - len(lost)) / len(sub), 2),
            "gained_ids": gained,
            "lost_ids": lost,
        }

    same_set = [r for r in paired if r["first"]["D"]["selected_pos_edges"] == r["first"]["C"]["selected_pos_edges"]]
    diff_set = [r for r in paired if r["first"]["D"]["selected_pos_edges"] != r["first"]["C"]["selected_pos_edges"]]

    def _subset_tally(items: list[dict[str, Any]]) -> dict[str, Any]:
        w = sum(r["metrics"][method]["rank"] == 1 and r["metrics"][other]["rank"] != 1 for r in items)
        l = sum(r["metrics"][method]["rank"] != 1 and r["metrics"][other]["rank"] == 1 for r in items)
        m_hits = sum(r["metrics"][method]["rank"] == 1 for r in items)
        o_hits = sum(r["metrics"][other]["rank"] == 1 for r in items)
        return {
            "n_predictions": len(items),
            f"{method}_top1": m_hits,
            f"{other}_top1": o_hits,
            "wins": w,
            "losses": l,
            "net_hits": w - l,
        }

    return {
        "by_seed": by_seed,
        "pooled": {
            "n": len(paired),
            "wins": tot_w,
            "losses": tot_l,
            "ties": tot_t,
            "net_hits": tot_w - tot_l,
            "delta_pp": round(100.0 * (tot_w - tot_l) / len(paired), 4),
        },
        "by_edge_set_change": {
            "unchanged_pos_set_vs_C": _subset_tally(same_set),
            "changed_pos_set_vs_C": _subset_tally(diff_set),
        },
        "top1_cluster_ci": cluster_ci(paired, other=other, method=method),
        "top4_cluster_ci": _cluster_ci_from_indicator(
            paired, lambda r, m: r["metrics"][m]["rank"] > 0, other=other, method=method
        ),
        "first_top8_cluster_ci": _cluster_ci_from_indicator(
            paired, lambda r, m: r["first"][m]["in_top8"], other=other, method=method
        ),
    }


def evaluate_rescaling_hypothesis(per_seed: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    """Evaluate pre-registered attribution thresholds for H_rescaling (attribution only, no adoption)."""
    pooled_top1 = {arm: sum(per_seed[str(s)][arm]["top1"] for s in seeds) for arm in ARMS}
    mean_ece = {arm: float(np.mean([per_seed[str(s)][arm]["ece"] for s in seeds])) for arm in ARMS}
    mean_brier = {arm: float(np.mean([per_seed[str(s)][arm]["brier"] for s in seeds])) for arm in ARMS}

    seeds_better_than_d = sum(per_seed[str(s)]["E"]["top1"] > per_seed[str(s)]["D"]["top1"] for s in seeds)
    criteria = {
        "e_top1_ge_69_of_288": bool(pooled_top1["E"] >= 69),
        "at_least_2_seeds_better_than_d": bool(seeds_better_than_d >= 2),
        "mean_ece_better_than_d": bool(mean_ece["E"] < mean_ece["D"]),
        "mean_brier_better_than_d": bool(mean_brier["E"] < mean_brier["D"]),
    }
    supported = all(criteria.values())
    if supported:
        attribution = "score_rescaling_primary"
        conclusion_zh = (
            "支持假设：保持 D 选边集合不变、仅恢复 C 原模型评分的 E 在旧 96 题×3 种子上收回过半损失"
            f"（Top-1={pooled_top1['E']}/288 ≥ 69，{seeds_better_than_d}/3 种子高于 D，均值 ECE 与 Brier 均优于 D），"
            "说明 D 的掉分主要由正边分数重标定引起。"
        )
    elif pooled_top1["E"] <= pooled_top1["D"] + 5:
        attribution = "edge_selection_cost"
        conclusion_zh = (
            "不支持假设（归因指向选边集合变化代价）：即使恢复 C 原模型评分，E 的产物 Top-1 仍明显落后于 C"
            f"（C={pooled_top1['C']}/288, D={pooled_top1['D']}/288, E={pooled_top1['E']}/288），"
            "说明 D 掉分不仅因分数重标定，选边集合替换已显著改变了前 48 动作枚举与后续搜索分支。"
        )
    else:
        attribution = "inconclusive_evidence"
        conclusion_zh = (
            "证据不足（未完整满足四项支持门槛或存在种子/校准分化）：E 虽部分优于 D"
            f"（Top-1: C={pooled_top1['C']}, D={pooled_top1['D']}, E={pooled_top1['E']}），"
            "但未全部满足 Top-1≥69、≥2 种子提升且均值 ECE/Brier 同时改善的条件，分数重标定与选边变化的共同作用无法完全剥离。"
        )

    return {
        "for_attribution_only": True,
        "adoption_decision": "none (retain default C)",
        "hypothesis_supported": supported,
        "attribution": attribution,
        "criteria": criteria,
        "pooled_top1": pooled_top1,
        "e_minus_d_top1": pooled_top1["E"] - pooled_top1["D"],
        "e_minus_c_top1": pooled_top1["E"] - pooled_top1["C"],
        "seeds_e_gt_d": seeds_better_than_d,
        "mean_ece": {k: round(v, 6) for k, v in mean_ece.items()},
        "mean_brier": {k: round(v, 6) for k, v in mean_brier.items()},
        "conclusion_zh": conclusion_zh,
    }


def _verify_old96_baseline_match(seed: int, rec: dict[str, Any], ref_row: dict[str, Any]) -> None:
    for arm in ("C", "D"):
        m_new = rec["metrics"][arm]
        m_ref = ref_row["metrics"][arm]
        for field in ("rank", "conf", "exact_path", "depth", "n", "intermediates", "products", "top_path", "counters"):
            if m_new[field] != m_ref[field]:
                raise AssertionError(
                    f"Baseline mismatch vs polar_first_recall_old96_{seed}.json on {rec['id']} arm={arm} field={field}"
                )
        f_new = rec["first"][arm]
        f_ref = ref_row["first"][arm]
        for field in ("state_rank", "in_top8", "all_edges_top8", "raw_edit_rank", "stage"):
            if f_new[field] != f_ref[field]:
                raise AssertionError(
                    f"Diagnostic mismatch vs polar_first_recall_old96_{seed}.json on {rec['id']} arm={arm} field={field}"
                )


def run_ablation(*, seeds: list[int]) -> dict[str, Any]:
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.*")
    with suppress_rdkit_warnings():
        groups = load_split()
        manifest = json.loads(TRAIN.read_text(encoding="utf-8"))
        models_by_seed = {s: ev.restore("BC", s, manifest) for s in seeds}

        dev_check = verify_on_dev64(models_by_seed, groups["dev"])
        print("dev64_verification:", json.dumps(dev_check), flush=True)

        rows = groups[P["primary"]]
        warmup_smiles = groups["dev"][0]["states"][0]

        paired: list[dict[str, Any]] = []
        per_seed_summary: dict[str, Any] = {}
        report_hashes: dict[str, str] = {}
        ed_pos_diffs = 0
        ed_neg_diffs = 0
        old96_exact_checks = 0

        for seed in seeds:
            bc = models_by_seed[seed]
            ref_path = LOGS / f"polar_first_recall_old96_{seed}.json"
            ref_by_id = {r["id"]: r for r in json.loads(ref_path.read_text(encoding="utf-8"))["rows"]}

            ev.recursive(bc, warmup_smiles, Counter(), fast=True, top_one=False)
            ev.recursive(bc, warmup_smiles, Counter(), fast=True, top_one=False, first_scorer=first_scorer_d)
            ev.recursive(bc, warmup_smiles, Counter(), fast=True, top_one=False, first_scorer=first_scorer_e)

            seed_rows: list[dict[str, Any]] = []
            t_seed = time.perf_counter()
            for row in rows:
                arms = list(ARMS)
                random.Random(f"cde:{seed}:{row['id']}").shuffle(arms)
                states = row["states"]
                out_map: dict[str, Any] = {}
                for arm in arms:
                    cnt = Counter()
                    scorer = None if arm == "C" else (first_scorer_d if arm == "D" else first_scorer_e)
                    root, _, snaps = ev.recursive(
                        bc, states[0], cnt, fast=True, top_one=False, first_scorer=scorer
                    )
                    out_map[arm] = (root, snaps, cnt)

                metrics: dict[str, Any] = {}
                for arm in ARMS:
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
                    arm: first_diagnostic_cde(bc, row, out_map[arm][0], arm=arm) for arm in ARMS
                }
                if first_diag["E"]["selected_pos_edges"] != first_diag["D"]["selected_pos_edges"]:
                    ed_pos_diffs += 1
                    raise AssertionError(f"E/D selected positive edge set mismatch on {row['id']} seed={seed}")
                if not (
                    first_diag["E"]["selected_neg_edges"]
                    == first_diag["D"]["selected_neg_edges"]
                    == first_diag["C"]["selected_neg_edges"]
                ):
                    ed_neg_diffs += 1
                    raise AssertionError(f"Negative edge set mismatch on {row['id']} seed={seed}")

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
                _verify_old96_baseline_match(seed, rec, ref_by_id[row["id"]])
                old96_exact_checks += 1
                seed_rows.append(rec)

            seed_report = {
                "schema": "orgchem_mech.polar_ablation_cde_seed.v1",
                "seed": seed,
                "cohort": P["primary"],
                "n": len(seed_rows),
                "split_sha256": digest(SPLIT),
                "training_sha256": digest(TRAIN),
                "reference_task2_sha256": digest(ref_path),
                "device": "cpu",
                "threads": 1,
                "seconds": round(time.perf_counter() - t_seed, 3),
                "rows": [{k: v for k, v in r.items() if k != "states"} for r in seed_rows],
            }
            out_file = LOGS / f"polar_ablation_cde_old96_{seed}.json"
            out_file.write_text(json.dumps(seed_report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            report_hashes[str(seed)] = digest(out_file)
            paired.extend(seed_rows)

            per_seed_summary[str(seed)] = {arm: _summarize_seed(seed_rows, arm) for arm in ARMS}
            print(
                f"old_both96 seed={seed} | "
                + " | ".join(
                    f"{arm}: first@1={per_seed_summary[str(seed)][arm]['first_step']['in_top1']},"
                    f"first@8={per_seed_summary[str(seed)][arm]['first_step']['in_top8']},"
                    f"top1={per_seed_summary[str(seed)][arm]['top1']},"
                    f"top4={per_seed_summary[str(seed)][arm]['top4']}"
                    for arm in ARMS
                ),
                flush=True,
            )

        pooled = {}
        for arm in ARMS:
            sub = [per_seed_summary[str(s)][arm] for s in seeds]
            pooled[arm] = {
                "n": sum(x["n"] for x in sub),
                "top1": sum(x["top1"] for x in sub),
                "top1_pct": round(100.0 * sum(x["top1"] for x in sub) / sum(x["n"] for x in sub), 2),
                "top4": sum(x["top4"] for x in sub),
                "top4_pct": round(100.0 * sum(x["top4"] for x in sub) / sum(x["n"] for x in sub), 2),
                "exact_path": sum(x["exact_path"] for x in sub),
                "exact_path_pct": round(100.0 * sum(x["exact_path"] for x in sub) / sum(x["n"] for x in sub), 2),
                "empty": sum(x["empty"] for x in sub),
                "timed_top1": sum(x["timed_top1"] for x in sub),
                "mean_ece": float(np.mean([x["ece"] for x in sub])),
                "mean_brier": float(np.mean([x["brier"] for x in sub])),
                "mean_p95_ms": float(np.mean([x["p95_ms"] for x in sub])),
                "first_step": {
                    "in_top1": sum(x["first_step"]["in_top1"] for x in sub),
                    "in_top8": sum(x["first_step"]["in_top8"] for x in sub),
                    "all_edges_top8": sum(x["first_step"]["all_edges_top8"] for x in sub),
                    "pos_ok_top8": sum(x["first_step"]["pos_ok_top8"] for x in sub),
                    "neg_ok_top8": sum(x["first_step"]["neg_ok_top8"] for x in sub),
                    "pos_ref_covered": sum(x["first_step"]["pos_ref_covered"] for x in sub),
                    "pos_ref_total": sum(x["first_step"]["pos_ref_total"] for x in sub),
                    "neg_ref_covered": sum(x["first_step"]["neg_ref_covered"] for x in sub),
                    "neg_ref_total": sum(x["first_step"]["neg_ref_total"] for x in sub),
                    "all_ref_covered": sum(x["first_step"]["all_ref_covered"] for x in sub),
                    "all_ref_total": sum(x["first_step"]["all_ref_total"] for x in sub),
                    "raw_edit_in_top48": sum(x["first_step"]["raw_edit_in_top48"] for x in sub),
                    "target_materialized_in_top48": sum(x["first_step"]["target_materialized_in_top48"] for x in sub),
                    "stages": dict(sum((Counter(x["first_step"]["stages"]) for x in sub), Counter())),
                    "single_step_in_top1": sum(x["first_step"]["single_step_in_top1"] for x in sub),
                    "single_step_in_top8": sum(x["first_step"]["single_step_in_top8"] for x in sub),
                },
                "counters": dict(sum((Counter(x["counters"]) for x in sub), Counter())),
            }

        contrasts = {
            "E_vs_D": _pairwise_contrast(paired, seeds, "E", "D"),
            "E_vs_C": _pairwise_contrast(paired, seeds, "E", "C"),
            "D_vs_C": _pairwise_contrast(paired, seeds, "D", "C"),
        }
        verdict = evaluate_rescaling_hypothesis(per_seed_summary, seeds)

        summary = {
            "schema": "orgchem_mech.polar_ablation_cde_summary.v1",
            "cohort": P["primary"],
            "n": len(rows),
            "single_step_n": sum(len(r["steps"]) == 1 for r in rows),
            "seeds": seeds,
            "split_sha256": digest(SPLIT),
            "training_sha256": digest(TRAIN),
            "report_hashes": report_hashes,
            "frozen_select_params": FROZEN_SELECT_KW,
            "dev64_verification": dev_check,
            "invariant_checks": {
                "ed_pos_set_diffs_old96": ed_pos_diffs,
                "ed_neg_set_diffs_old96": ed_neg_diffs,
                "old96_exact_c_d_checks": old96_exact_checks,
                "confirm_380_touched": False,
                "tier3_touched": False,
            },
            "per_seed": per_seed_summary,
            "pooled": pooled,
            "contrasts": contrasts,
            "hypothesis_evaluation": verdict,
        }
        out_summary = LOGS / "polar_ablation_cde_old96_summary.json"
        out_summary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=P["seeds"], choices=P["seeds"])
    args = parser.parse_args()
    summary = run_ablation(seeds=args.seeds)
    print(json.dumps(summary["hypothesis_evaluation"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
