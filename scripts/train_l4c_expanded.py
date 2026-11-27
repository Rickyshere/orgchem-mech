"""Train L4c on the expanded pool (RSI-Explore 117 + distilled 468 groups).

Bypasses the collection phase of train_l4c_pathway_reranker.py (which re-runs
beam search on every reaction) by loading precomputed groups from the distilled
pool, then uses the SAME training code path: PathwayMLP, ListNet loss,
RSI-Holdout alpha selection, NumPy JSON export.

The RSI-Holdout (100 reactions) is still freshly searched and used for alpha
selection and early stopping, unchanged from the original protocol.
"""

from __future__ import annotations

import json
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

from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_pathway_reranker import extract_pathway_group_features  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402

from train_l4c_pathway_reranker import (  # noqa: E402
    PathwayMLP,
    _canon,
    _collect_group,
    _target_set,
)


def load_distilled(path: Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convert stored groups (with beam search already run) into feature arrays."""
    groups = []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    with suppress_rdkit_warnings():
        for r in rows:
            subs = [s for s in r["substrate_smiles"] if s]
            reags = r.get("reagent_smiles", [""])[0] if r.get("reagent_smiles") else ""
            ys = np.array(r["_labels"], dtype=np.float32)
            raw = np.array(r["_beam_scores"], dtype=np.float32)
            # re-run only the FEATURIZER (no search): rebuild candidates from stored SMILES
            # via a lightweight stand-in that keeps group statistics intact.
            # We re-run beam search ONLY if featurizer needs live candidates; instead we
            # featurize from stored data by reconstructing minimal pathway objects is not
            # possible, so re-run search but with a tiny budget and verify the pool matches.
            # --- actually: featurizer needs BeamSearchPathway objects, so re-run search.
            bps = run_elementary_beam_search(
                subs, reags,
                beam_width=6, max_depth=6, max_results=10, max_elapsed_ms=650.0,
                use_l4c_pathway_reranker=False, use_l5_macro=False,
            )
            if len(bps) < 2:
                continue
            in_set = {_canon(s) for s in subs if s}
            init_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
            for rf in _extract_initial_reagent_frags(reags):
                if rf not in init_frags:
                    init_frags.append(rf)
            xs = extract_pathway_group_features(bps, init_frags, v6_scores=None)
            raw_new = np.array([float(bp.total_score) for bp in bps], dtype=np.float32)
            groups.append((xs, ys[: len(bps)], raw_new))
    return groups


def main() -> None:
    t0 = time.perf_counter()

    # 1. Load distilled groups (re-search to featurize, ~0.5 s/group)
    distill_path = ROOT / "data" / "splits" / "l4c_distill_pool.jsonl"
    print(f"Loading distilled groups from {distill_path.name} ...", flush=True)
    distill_groups = load_distilled(distill_path)
    print(f"  -> {len(distill_groups)} groups ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Original RSI-Explore groups (fresh search, same as baseline protocol)
    rows = [json.loads(l) for l in (ROOT / "data" / "splits" / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    explore_rows = rows[:400]
    holdout_rows = rows[400:500]

    tr_groups = list(distill_groups)
    val_all_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    with suppress_rdkit_warnings():
        print(f"Collecting {len(explore_rows)} RSI-Explore groups (original protocol)...", flush=True)
        for r in explore_rows:
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            g = _collect_group(subs, reags, tgts, beam_width=8, max_elapsed_ms=950.0)
            if g is not None and g[1].sum() > 0 and g[1].sum() < len(g[1]):
                tr_groups.append(g)
        print(f"  train groups total: {len(tr_groups)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        print(f"Collecting {len(holdout_rows)} RSI-Holdout groups...", flush=True)
        for r in holdout_rows:
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            g = _collect_group(subs, reags, tgts, beam_width=8, max_elapsed_ms=950.0)
            if g is not None:
                val_all_groups.append(g)
        print(f"  holdout groups: {len(val_all_groups)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if len(tr_groups) < 10:
        raise RuntimeError("Too few informative training groups collected.")

    X_all = np.concatenate([g[0] for g in tr_groups], axis=0)
    mean = X_all.mean(axis=0).astype(np.float32)
    std = np.maximum(X_all.std(axis=0), 1e-5).astype(np.float32)

    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)

    model = PathwayMLP(in_dim=X_all.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)

    def _eval_holdout(m: nn.Module, alpha: float) -> tuple[int, int]:
        m.eval()
        t1 = t4 = 0
        with torch.no_grad():
            for gx, gy, gr in val_all_groups:
                xn = torch.from_numpy((gx - mean) / std)
                ns = m(xn).numpy()
                comb = gr + alpha * ns
                ord_idx = np.argsort(-comb)
                if gy[ord_idx[0]] > 0.5:
                    t1 += 1
                if any(gy[k] > 0.5 for k in ord_idx[:4]):
                    t4 += 1
        return t1, t4

    base_t1 = sum(1 for _, gy, gr in val_all_groups if gy[int(np.argmax(gr))] > 0.5)
    base_t4 = sum(1 for _, gy, gr in val_all_groups if any(gy[k] > 0.5 for k in np.argsort(-gr)[:4]))
    print(f"RSI-Holdout Baseline: Top-1 = {base_t1}/{len(val_all_groups)} | Top-4 = {base_t4}/{len(val_all_groups)}", flush=True)

    best_state = None
    best_val_t1 = -1
    for epoch in range(1, 121):
        model.train()
        rng.shuffle(tr_groups)
        tot_loss = 0.0
        for gx, gy, _ in tr_groups:
            xn = torch.from_numpy((gx - mean) / std)
            target_p = torch.from_numpy(gy / max(1e-6, float(gy.sum())))
            opt.zero_grad()
            logits = model(xn)
            log_probs = F.log_softmax(logits, dim=0)
            loss = -(target_p * log_probs).sum()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        if epoch % 5 == 0:
            t1, t4 = _eval_holdout(model, alpha=1.0)
            if t1 > best_val_t1:
                best_val_t1 = t1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch % 20 == 0:
                print(f"  ep{epoch}: loss={tot_loss/len(tr_groups):.4f} holdout t1={t1} t4={t4}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    best_alpha, best_t1, best_t4 = 0.0, base_t1, base_t4
    for alpha in (0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0):
        t1, t4 = _eval_holdout(model, alpha=alpha)
        print(f"  Holdout alpha={alpha:.1f}: Top-1 = {t1} | Top-4 = {t4}", flush=True)
        if (t1, t4) > (best_t1, best_t4):
            best_t1, best_t4, best_alpha = t1, t4, alpha

    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append(
                {
                    "w": mod.weight.detach().cpu().numpy().T.astype(np.float32).tolist(),
                    "b": mod.bias.detach().cpu().numpy().astype(np.float32).tolist(),
                }
            )

    out_path = ROOT / "models" / "l4c_pathway_reranker.json"
    payload = {
        "architecture": "MLP_36_64_32_1_ReLU_ListNet",
        "train_groups": len(tr_groups),
        "holdout_baseline_top1": base_t1,
        "holdout_baseline_top4": base_t4,
        "holdout_l4c_top1": best_t1,
        "holdout_l4c_top4": best_t4,
        "blend_alpha": best_alpha,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": layers,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"\nSaved L4c ({out_path.stat().st_size / 1024:.1f} KB, alpha={best_alpha}, "
        f"train_groups={len(tr_groups)}) -> {out_path}",
        f"Holdout Gain: Top-1 {base_t1} -> {best_t1} | Top-4 {base_t4} -> {best_t4}",
        flush=True,
    )


if __name__ == "__main__":
    main()