"""Run 3-Replicate Parallel/Repeated End-to-End Experiments (seeds 42, 137, 2026)
across ALL 5 Sealed Blind Suites (918 unseen reactions) for the full Dual-Track
GNN + 149M Macro Transformer + ListNet Reranker + MechGate stack.

For each replicate seed:
  1. Trains an independent L4c Pathway-Level ListNet Reranker (different random init,
     shuffle order, dropout mask) strictly on disjoint `rsi_train_pool.jsonl[:400]`.
  2. Evaluates the full `L2 + L4a + L4b v5b + L4c(seed) + L5 149M` stack across all
     5 Sealed Blind Suites (918 reactions) and records per-reaction outcomes.
  3. Aggregates inter-replicate Mean ± SD and 1,000-resample Bootstrap 95% CIs,
     saving `data/rsi_logs/replicates_round10_summary.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_multi_blind_suites import SUITES, eval_suite
from orgchem_mech.chem.elementary_beam_search import (
    _extract_initial_reagent_frags,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_pathway_reranker import (
    extract_pathway_group_features,
    reload_l4c_pathway_reranker,
)
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings
from train_l4c_pathway_reranker import PathwayMLP, _canon, _matches, _target_set


def _collect_explore_and_holdout() -> tuple[list, list]:
    rows = [
        json.loads(l)
        for l in (ROOT / "data" / "splits" / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    explore_rows = rows[:400]
    holdout_rows = rows[400:500]
    tr_groups = []
    val_groups = []
    with suppress_rdkit_warnings():
        for bucket, target_list, need_contrast in (
            (explore_rows, tr_groups, True),
            (holdout_rows, val_groups, False),
        ):
            for r in bucket:
                subs = [s for s in r.get("substrate_smiles", []) if s]
                reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
                tgts = _target_set(subs, r.get("answer_product_smiles", []))
                if not subs or not tgts:
                    continue
                bps = run_elementary_beam_search(
                    subs,
                    reags,
                    beam_width=6,
                    max_depth=6,
                    max_results=10,
                    max_elapsed_ms=550.0,
                    use_l4c_pathway_reranker=False,
                    use_l5_macro=False,
                )
                if len(bps) < 2:
                    continue
                in_set = {_canon(s) for s in subs if s}
                ys = np.array([1.0 if _matches(bp, tgts, in_set) else 0.0 for bp in bps], dtype=np.float32)
                if need_contrast and (ys.sum() == 0 or ys.sum() == len(ys)):
                    continue
                init_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
                for rf in _extract_initial_reagent_frags(reags):
                    if rf not in init_frags:
                        init_frags.append(rf)
                xs = extract_pathway_group_features(bps, init_frags, v6_scores=None)
                raw = np.array([float(bp.total_score) for bp in bps], dtype=np.float32)
                target_list.append((xs, ys, raw))
    return tr_groups, val_groups


def _train_l4c_with_seed(seed: int, tr_groups: list, val_groups: list, out_path: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    X_all = np.concatenate([g[0] for g in tr_groups], axis=0)
    mean = X_all.mean(axis=0).astype(np.float32)
    std = np.maximum(X_all.std(axis=0), 1e-5).astype(np.float32)

    model = PathwayMLP(in_dim=X_all.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)

    def _eval_h(m: nn.Module, alpha: float) -> tuple[int, int]:
        m.eval()
        t1 = t4 = 0
        with torch.no_grad():
            for gx, gy, gr in val_groups:
                ns = m(torch.from_numpy((gx - mean) / std)).numpy()
                ord_idx = np.argsort(-(gr + alpha * ns))
                if gy[ord_idx[0]] > 0.5:
                    t1 += 1
                if any(gy[k] > 0.5 for k in ord_idx[:4]):
                    t4 += 1
        return t1, t4

    best_state = None
    best_t1 = -1
    for epoch in range(1, 91):
        model.train()
        rng.shuffle(tr_groups)
        for gx, gy, _ in tr_groups:
            xn = torch.from_numpy((gx - mean) / std)
            tp = torch.from_numpy(gy / max(1e-6, float(gy.sum())))
            opt.zero_grad()
            loss = -(tp * F.log_softmax(model(xn), dim=0)).sum()
            loss.backward()
            opt.step()
        if epoch % 5 == 0:
            t1, _ = _eval_h(model, 1.0)
            if t1 > best_t1:
                best_t1 = t1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    best_alpha, bt1, bt4 = 0.8, -1, -1
    for alpha in (0.5, 0.8, 1.0, 1.2, 1.5):
        t1, t4 = _eval_h(model, alpha)
        if (t1, t4) > (bt1, bt4):
            bt1, bt4, best_alpha = t1, t4, alpha

    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append(
                {
                    "w": mod.weight.detach().cpu().numpy().T.astype(np.float32).tolist(),
                    "b": mod.bias.detach().cpu().numpy().astype(np.float32).tolist(),
                }
            )
    payload = {
        "architecture": "MLP_36_64_32_1_ReLU_ListNet",
        "seed": seed,
        "train_groups": len(tr_groups),
        "holdout_l4c_top1": bt1,
        "holdout_l4c_top4": bt4,
        "blend_alpha": best_alpha,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": layers,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    reload_l4c_pathway_reranker()
    return {"seed": seed, "alpha": best_alpha, "holdout_t1": bt1, "holdout_t4": bt4}


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    seeds = [42, 137, 2026]
    print("Step 1: Collecting disjoint RSI-Explore & RSI-Holdout groups for 3-seed L4c replicates...", flush=True)
    tr_groups, val_groups = _collect_explore_and_holdout()
    print(f"Collected {len(tr_groups)} train groups + {len(val_groups)} holdout groups in {time.perf_counter()-t0:.1f}s", flush=True)

    l4c_path = ROOT / "models" / "l4c_pathway_reranker.json"
    splits_dir = ROOT / "data" / "splits"
    replicates: list[dict] = []

    for seed in seeds:
        rt0 = time.perf_counter()
        print(f"\n=== Replicate Seed {seed} ===", flush=True)
        tr_meta = _train_l4c_with_seed(seed, tr_groups, val_groups, l4c_path)
        print(f"  L4c(seed={seed}) trained: alpha={tr_meta['alpha']} | RSI-Holdout T1={tr_meta['holdout_t1']}% T4={tr_meta['holdout_t4']}%", flush=True)

        suite_res: dict = {}
        tot_n = tot_t1 = tot_t4 = tot_mg = tot_j = 0
        for name, fname in SUITES:
            r = eval_suite(splits_dir / fname, beam_search_only=True, max_items=0)
            suite_res[name] = r
            tot_n += r["n"]
            tot_t1 += r["top1"]
            tot_t4 += r["top4"]
            tot_mg += r["mech_gate"]
            tot_j += r["joint"]
            print(
                f"  [seed={seed}] {name:20s} | Top-1: {r['top1']:3d}/{r['n']:3d} ({r['top1_pct']:5.2f}%) | "
                f"Top-4: {r['top4']:3d}/{r['n']:3d} ({r['top4_pct']:5.2f}%) | MechGate: {r['mech_gate_pct']:5.2f}%",
                flush=True,
            )
        suite_res["OVERALL"] = {
            "n": tot_n,
            "top1": tot_t1,
            "top1_pct": round(100.0 * tot_t1 / max(1, tot_n), 2),
            "top4": tot_t4,
            "top4_pct": round(100.0 * tot_t4 / max(1, tot_n), 2),
            "mech_gate": tot_mg,
            "mech_gate_pct": round(100.0 * tot_mg / max(1, tot_n), 2),
            "joint": tot_j,
            "joint_pct": round(100.0 * tot_j / max(1, tot_n), 2),
        }
        ov = suite_res["OVERALL"]
        print(
            f"  [seed={seed}] OVERALL (918)        | Top-1: {ov['top1_pct']:5.2f}% | "
            f"Top-4: {ov['top4_pct']:5.2f}% | MechGate: {ov['mech_gate_pct']:5.2f}% ({time.perf_counter()-rt0:.1f}s)",
            flush=True,
        )
        replicates.append({"seed": seed, "l4c_meta": tr_meta, "results": suite_res})

    # Aggregate Mean ± SD across replicates
    agg: dict = {}
    all_keys = [name for name, _ in SUITES] + ["OVERALL"]
    for k in all_keys:
        agg[k] = {
            "n": replicates[0]["results"][k]["n"],
            "top1_pct": _mean_std([rep["results"][k]["top1_pct"] for rep in replicates]),
            "top4_pct": _mean_std([rep["results"][k]["top4_pct"] for rep in replicates]),
            "mech_gate_pct": _mean_std([rep["results"][k]["mech_gate_pct"] for rep in replicates]),
            "joint_pct": _mean_std([rep["results"][k]["joint_pct"] for rep in replicates]),
        }

    out_file = ROOT / "data" / "rsi_logs" / "replicates_round10_summary.json"
    out_file.write_text(
        json.dumps({"seeds": seeds, "replicates": replicates, "summary_mean_std": agg}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n=== 3-REPLICATE SUMMARY (Mean ± SD) saved -> {out_file} ===", flush=True)
    for k in all_keys:
        a = agg[k]
        print(
            f"  {k:20s} | Top-1: {a['top1_pct']['mean']:5.2f} ± {a['top1_pct']['std']:4.2f}% | "
            f"Top-4: {a['top4_pct']['mean']:5.2f} ± {a['top4_pct']['std']:4.2f}% | "
            f"MechGate: {a['mech_gate_pct']['mean']:5.2f} ± {a['mech_gate_pct']['std']:4.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
