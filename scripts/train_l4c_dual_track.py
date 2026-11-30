"""Train the Unified Post-Fusion Dual-Track Neural Reranker (L4c-v2, 50 features)
on strictly Out-of-Fold (OOF) reactions (`data/splits/l4c_dual_oof_pool.jsonl`).

Strictly Zero-Leakage:
  - Feature collection runs the full upgraded Dual-Track pipeline (`use_l4c_dual_reranker=False`,
    `admit_low_conf_macro=True`, real `l4b_v6` terminal Stop/Value scores) on the 1,200 OOF
    reactions unseen by Phase 2 L5 fine-tuning, plus 100 RSI-Holdout dev reactions.
  - Trains 3 independent seeds (42, 137, 2026) of MLP (50 -> 96 -> 48 -> 1) with ListNet +
    pairwise margin loss, selecting epoch & `(raw_weight, blend_alpha)` strictly on RSI-Holdout.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
import random
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
import torch
import torch.nn as nn
import torch.nn.functional as F

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    compute_v6_terminal_scores,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_pathway_reranker import extract_dual_track_group_features  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_l4c_pathway_reranker import _canon, _matches, _target_set  # noqa: E402


class DualTrackMLP(nn.Module):
    def __init__(self, in_dim: int = 50) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _collect_group(subs: list[str], reags: str, tgts: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    bps = run_elementary_beam_search(
        subs,
        reags,
        beam_width=6,
        max_depth=6,
        max_results=14,
        use_l4c_pathway_reranker=True,
        use_l4c_dual_reranker=False,
        admit_low_conf_macro=True,
        use_l5_macro=True,
    )
    if len(bps) < 2:
        return None
    in_set = {_canon(s) for s in subs if s}
    ys = np.array([1.0 if _matches(bp, tgts, in_set) else 0.0 for bp in bps], dtype=np.float32)
    init_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
    for rf in _extract_initial_reagent_frags(reags):
        if rf not in init_frags:
            init_frags.append(rf)
    v6_scores = compute_v6_terminal_scores(bps, reags)
    xs = extract_dual_track_group_features(bps, init_frags, v6_scores=v6_scores)
    raw = np.array([float(bp.total_score) for bp in bps], dtype=np.float32)
    return xs, ys, raw


def _collect_all(oof_path: Path, rsi_path: Path, cache_path: Path, rebuild: bool) -> tuple[list, list]:
    if cache_path.exists() and not rebuild:
        data = pickle.loads(cache_path.read_bytes())
        print(f"Loaded cached dual-track OOF groups from {cache_path}", flush=True)
        return data["train_groups"], data["val_groups"]

    t0 = time.perf_counter()
    oof_rows = [json.loads(l) for l in oof_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rsi_holdout = [json.loads(l) for l in rsi_path.read_text(encoding="utf-8").splitlines() if l.strip()][400:500]

    tr_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    val_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    with suppress_rdkit_warnings():
        for idx, r in enumerate(oof_rows, 1):
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            g = _collect_group(subs, reags, tgts)
            if g is not None and 0.0 < float(g[1].sum()) < float(len(g[1])):
                tr_groups.append(g)
            if idx % 200 == 0:
                print(
                    f"  OOF {idx}/{len(oof_rows)} -> {len(tr_groups)} contrastive groups ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        for r in rsi_holdout:
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            g = _collect_group(subs, reags, tgts)
            if g is not None:
                val_groups.append(g)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(pickle.dumps({"train_groups": tr_groups, "val_groups": val_groups}, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"Cached {len(tr_groups)} train groups + {len(val_groups)} val groups -> {cache_path}", flush=True)
    return tr_groups, val_groups


def _pairwise_margin_loss(logits: torch.Tensor, ys: torch.Tensor, margin: float = 0.6) -> torch.Tensor:
    pos = logits[ys > 0.5]
    neg = logits[ys <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.zeros((), dtype=logits.dtype, device=logits.device)
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)  # [P, N]
    return F.relu(margin - diff).mean()


def _train_seed(seed: int, tr_groups: list, val_groups: list, out_path: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    X_all = np.concatenate([g[0] for g in tr_groups], axis=0)
    mean = X_all.mean(axis=0).astype(np.float32)
    std = np.maximum(X_all.std(axis=0), 1e-5).astype(np.float32)

    model = DualTrackMLP(in_dim=X_all.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)

    def _eval_h(m: nn.Module, raw_w: float, alpha: float) -> tuple[int, int]:
        m.eval()
        t1 = t4 = 0
        with torch.no_grad():
            for gx, gy, gr in val_groups:
                ns = m(torch.from_numpy((gx - mean) / std)).numpy()
                ord_idx = np.argsort(-(raw_w * gr + alpha * ns))
                if gy[ord_idx[0]] > 0.5:
                    t1 += 1
                if any(gy[k] > 0.5 for k in ord_idx[:4]):
                    t4 += 1
        return t1, t4

    base_t1 = sum(1 for _, gy, gr in val_groups if gy[int(np.argmax(gr))] > 0.5)
    base_t4 = sum(1 for _, gy, gr in val_groups if any(gy[k] > 0.5 for k in np.argsort(-gr)[:4]))

    best_state = None
    best_score = (-1, -1)
    for epoch in range(1, 101):
        model.train()
        rng.shuffle(tr_groups)
        for gx, gy, _ in tr_groups:
            xn = torch.from_numpy((gx - mean) / std)
            yt = torch.from_numpy(gy)
            tp = yt / max(1e-6, float(gy.sum()))
            opt.zero_grad()
            logits = model(xn)
            loss_list = -(tp * F.log_softmax(logits, dim=0)).sum()
            loss_pair = _pairwise_margin_loss(logits, yt, margin=0.6)
            loss = 0.7 * loss_list + 0.3 * loss_pair
            loss.backward()
            opt.step()
        if epoch % 5 == 0:
            t1_p, t4_p = _eval_h(model, 0.0, 1.0)
            t1_b, t4_b = _eval_h(model, 1.0, 1.5)
            cur = max((t1_p, t4_p), (t1_b, t4_b))
            if cur > best_score:
                best_score = cur
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    candidates_cfg = [(0.0, 1.0)] + [(1.0, a) for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)]
    best_rw, best_alpha, bt1, bt4 = 1.0, 1.5, -1, -1
    for rw, alpha in candidates_cfg:
        t1, t4 = _eval_h(model, rw, alpha)
        if (t1, t4) > (bt1, bt4):
            bt1, bt4, best_rw, best_alpha = t1, t4, rw, alpha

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
        "architecture": "MLP_50_96_48_1_ReLU_ListNetMargin",
        "seed": seed,
        "train_groups": len(tr_groups),
        "holdout_baseline_top1": base_t1,
        "holdout_baseline_top4": base_t4,
        "holdout_dual_top1": bt1,
        "holdout_dual_top4": bt4,
        "raw_weight": best_rw,
        "blend_alpha": best_alpha,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": layers,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "seed": seed,
        "raw_weight": best_rw,
        "alpha": best_alpha,
        "base_t1": base_t1,
        "base_t4": base_t4,
        "holdout_t1": bt1,
        "holdout_t4": bt4,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-pool", default="data/splits/l4c_dual_oof_pool.jsonl")
    ap.add_argument("--rsi-pool", default="data/splits/rsi_train_pool.jsonl")
    ap.add_argument("--cache", default="out/tmp/l4c_dual_oof_groups.pkl")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    args = ap.parse_args()

    tr_groups, val_groups = _collect_all(
        ROOT / args.oof_pool, ROOT / args.rsi_pool, ROOT / args.cache, args.rebuild
    )
    if len(tr_groups) < 20:
        raise SystemExit(f"Too few informative OOF groups: {len(tr_groups)}")

    metas = []
    for seed in args.seeds:
        dst = ROOT / "models" / f"l4c_dual_track_seed{seed}.json"
        m = _train_seed(seed, tr_groups, val_groups, dst)
        metas.append(m)
        print(f"Saved seed={seed} -> {dst} | {m}", flush=True)

    # Set seed 42 (or best holdout) as default l4c_dual_track_reranker.json
    best_m = max(metas, key=lambda m: (m["holdout_t1"], m["holdout_t4"]))
    src_best = ROOT / "models" / f"l4c_dual_track_seed{best_m['seed']}.json"
    dst_default = ROOT / "models" / "l4c_dual_track_reranker.json"
    dst_default.write_text(src_best.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Promoted seed={best_m['seed']} -> {dst_default}", flush=True)


if __name__ == "__main__":
    main()
