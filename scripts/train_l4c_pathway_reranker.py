"""Train L4c Pathway-Level Listwise Neural Reranker (36 -> 64 -> 32 -> 1 MLP, ListNet Loss).

Strictly Zero-Leakage:
  - Trains ONLY on `data/splits/rsi_train_pool.jsonl[:400]` (400 RSI-Explore reactions)
    + optional strictly-disjoint multi-step / elementary reactions from `l4_v4_train_steps.jsonl`.
  - Validates & selects blend alpha strictly on `data/splits/rsi_train_pool.jsonl[400:500]` (100 RSI-Holdout).
  - NEVER reads ANY of the 5 Sealed Blind Suites (A/B/C/D/E).
"""

from __future__ import annotations

import argparse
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

from orgchem_mech.chem.elementary_beam_search import (
    _extract_initial_reagent_frags,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_explicit_h_gnn import build_reactive_explicit_h_mol
from orgchem_mech.chem.l4_graph_transformer_v6 import get_l4b_v6_session, predict_v6_all
from orgchem_mech.chem.l4_pathway_reranker import extract_pathway_group_features
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi.strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _target_set(subs: list[str], prods: list[str]) -> set[str]:
    in_set = {_canon(s) for s in subs if s}
    out = [_canon(s) for s in prods if s]
    ch = [s for s in out if s not in in_set]
    pool = ch if ch else out
    if not pool:
        return set()

    def _h(s: str) -> int:
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 0

    mh = max(_h(s) for s in pool)
    return {s for s in pool if _h(s) >= max(1, mh - 2)}


def _matches(bp, targets: set[str], in_set: set[str]) -> bool:
    if _canon(bp.major_product_smiles) in targets:
        return True
    for tok in (bp.all_product_smiles or "").split("."):
        ct = _canon(tok)
        if ct and ct not in in_set and ct in targets:
            return True
    return False


def _score_v6_terminals(bps: list, reags: str) -> list[tuple[float, float]]:
    if get_l4b_v6_session() is None:
        return [(0.5, 0.5)] * len(bps)
    out: list[tuple[float, float]] = []
    for bp in bps:
        vp, ps = 0.5, 0.5
        m = Chem.MolFromSmiles(bp.major_product_smiles)
        if m is not None and 2 <= m.GetNumAtoms() <= 85:
            mh = build_reactive_explicit_h_mol(m, max_total_atoms=92)
            pr = predict_v6_all(mh, reags)
            if pr is not None:
                vp, ps = float(pr[4]), float(pr[5])
        out.append((vp, ps))
    return out


def _collect_group(
    subs: list[str],
    reags: str,
    targets: set[str],
    *,
    beam_width: int = 8,
    max_elapsed_ms: float = 950.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    bps = run_elementary_beam_search(
        subs,
        reags,
        beam_width=beam_width,
        max_depth=6,
        max_results=10,
        max_elapsed_ms=max_elapsed_ms,
        use_l4c_pathway_reranker=False,
    )
    if len(bps) < 2:
        return None
    in_set = {_canon(s) for s in subs if s}
    ys = np.array([1.0 if _matches(bp, targets, in_set) else 0.0 for bp in bps], dtype=np.float32)
    init_frags = [_canon(s) for s in subs if Chem.MolFromSmiles(s) is not None]
    for rf in _extract_initial_reagent_frags(reags):
        if rf not in init_frags:
            init_frags.append(rf)
    xs = extract_pathway_group_features(bps, init_frags, v6_scores=None)
    raw = np.array([float(bp.total_score) for bp in bps], dtype=np.float32)
    return xs, ys, raw


class PathwayMLP(nn.Module):
    def __init__(self, in_dim: int = 36) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rsi-pool", default="data/splits/rsi_train_pool.jsonl")
    ap.add_argument("--extra-v4-steps", type=int, default=400, help="Extra strictly-disjoint reactions from l4_v4_train_steps.jsonl")
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--max-elapsed-ms", type=float, default=950.0)
    ap.add_argument("--out-json", default="models/l4c_pathway_reranker.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows = [json.loads(l) for l in (ROOT / args.rsi_pool).read_text(encoding="utf-8").splitlines() if l.strip()]
    explore_rows = rows[:400]
    holdout_rows = rows[400:500]

    tr_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    val_all_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    with suppress_rdkit_warnings():
        print(f"Collecting Beam Search candidate groups on {len(explore_rows)} RSI-Explore reactions...", flush=True)
        for idx, r in enumerate(explore_rows):
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            g = _collect_group(subs, reags, tgts, beam_width=args.beam_width, max_elapsed_ms=args.max_elapsed_ms)
            if g is not None and g[1].sum() > 0 and g[1].sum() < len(g[1]):
                tr_groups.append(g)
            if (idx + 1) % 100 == 0:
                print(f"  Explore {idx + 1}/{len(explore_rows)} -> {len(tr_groups)} informative ranking groups ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Optional extra strictly-disjoint reactions from l4_v4_train_steps.jsonl
        if args.extra_v4_steps > 0:
            v4p = ROOT / "data" / "splits" / "l4_v4_train_steps.jsonl"
            if v4p.exists():
                v4_rows = [json.loads(l) for l in v4p.read_text(encoding="utf-8").splitlines() if l.strip()]
                rng_e = random.Random(20261123)
                rng_e.shuffle(v4_rows)
                added_e = 0
                for r in v4_rows[: args.extra_v4_steps]:
                    sm = r.get("smirks", "")
                    if ">>" not in sm:
                        continue
                    lhs, rhs = sm.split(">>", 1)
                    subs = [_canon(t) for t in lhs.split(".") if t.strip()]
                    prods = [_canon(t) for t in rhs.split(".") if t.strip()]
                    tgts = _target_set(subs, prods)
                    if not subs or not tgts:
                        continue
                    g = _collect_group(subs, r.get("conditions", ""), tgts, beam_width=6, max_elapsed_ms=650.0)
                    if g is not None and g[1].sum() > 0 and g[1].sum() < len(g[1]):
                        tr_groups.append(g)
                        added_e += 1
                print(f"  Added {added_e} extra ranking groups from l4_v4_train_steps.jsonl ({time.perf_counter()-t0:.1f}s)", flush=True)

        print(f"Collecting evaluation groups on {len(holdout_rows)} RSI-Holdout reactions...", flush=True)
        for r in holdout_rows:
            subs = [s for s in r.get("substrate_smiles", []) if s]
            reags = ".".join(s for s in r.get("reagent_smiles", []) if s)
            tgts = _target_set(subs, r.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            g = _collect_group(subs, reags, tgts, beam_width=args.beam_width, max_elapsed_ms=args.max_elapsed_ms)
            if g is not None:
                val_all_groups.append(g)

    print(f"Total train ranking groups: {len(tr_groups)} | Holdout groups: {len(val_all_groups)} ({time.perf_counter()-t0:.1f}s)", flush=True)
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

    # ListNet (softmax cross-entropy over target distribution within each reaction group)
    best_state = None
    best_val_t1 = -1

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
    print(f"RSI-Holdout Baseline: Top-1 = {base_t1}/100 | Top-4 = {base_t4}/100", flush=True)

    for epoch in range(1, 91):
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
            t1, t4 = _eval_holdout(model, alpha=1.2)
            if t1 > best_val_t1:
                best_val_t1 = t1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    best_alpha = 0.0
    best_t1 = base_t1
    best_t4 = base_t4
    for alpha in (0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0):
        t1, t4 = _eval_holdout(model, alpha=alpha)
        print(f"  Holdout alpha={alpha:.1f}: Top-1 = {t1}/100 | Top-4 = {t4}/100", flush=True)
        if (t1, t4) > (best_t1, best_t4):
            best_t1, best_t4, best_alpha = t1, t4, alpha

    # Extract linear layers as pure-NumPy JSON weights
    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append(
                {
                    "w": mod.weight.detach().cpu().numpy().T.astype(np.float32).tolist(),
                    "b": mod.bias.detach().cpu().numpy().astype(np.float32).tolist(),
                }
            )

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
        f"\nSaved L4c Pathway Reranker ({out_path.stat().st_size / 1024:.1f} KB, alpha={best_alpha}) -> {out_path}\n"
        f"Holdout Gain: Top-1 {base_t1}% -> {best_t1}% | Top-4 {base_t4}% -> {best_t4}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
