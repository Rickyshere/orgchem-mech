"""Train L4a v2 Pure-Local Neural Reranker (3-layer MLP: 46 -> 128 -> 64 -> 32 -> 1)
strictly on disjoint `data/splits/l4_train_expanded.jsonl` (+ optional RSI hard negatives).

ZERO leakage: never reads Dev 600-Set or ANY of the 5 Sealed Blind Suites (A/B/C/D/E).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from rdkit import Chem
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.l4_neural_reranker import (
    _side_stats,
    extract_elementary_step_features,
)
from orgchem_mech.chem.polar_elementary_engine import run_polar_elementary_engine
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


@dataclass(frozen=True)
class _EmptyCond:
    raw_conditions: str = ""


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi.strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _extract_targets(lhs_canon: str, rhs_canon: str) -> set[str]:
    in_set = {_canon(t) for t in lhs_canon.split(".") if t.strip()}
    out_list = [_canon(t) for t in rhs_canon.split(".") if t.strip()]
    changed = [f for f in out_list if f not in in_set]
    pool = changed if changed else out_list
    if not pool:
        return set()
    def _h(s: str) -> int:
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 0
    mh = max(_h(f) for f in pool)
    return {f for f in pool if _h(f) >= max(1, mh - 2)}


def _build_group(lhs: str, rhs: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    frags = [_canon(t) for t in lhs.split(".") if t.strip()]
    frags = [f for f in frags if f]
    targets = _extract_targets(lhs, rhs)
    if not frags or not targets:
        return None
    cands = run_polar_elementary_engine(frags, [], _EmptyCond(), use_l4a_reranker=False)
    if len(cands) < 2:
        return None
    in_set = set(frags)
    ys = []
    for c in cands:
        pm = _canon(c.major_product_smiles)
        hit = (pm in targets) or any(
            _canon(p) in targets for p in c.all_product_smiles.split(".") if _canon(p) not in in_set
        )
        ys.append(1 if hit else 0)
    if sum(ys) == 0 or sum(ys) == len(ys):
        return None
    lhs_st = _side_stats(cands[0].reactant_smiles)
    xs = np.stack([extract_elementary_step_features(c, lhs_st) for c in cands], axis=0)
    rs = np.array([c.score for c in cands], dtype=np.float32)
    return xs, np.array(ys, dtype=np.int32), rs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default="data/splits/l4_train_expanded.jsonl")
    ap.add_argument("--hard-negatives-jsonl", default="", help="Optional RSI mined hard-negative SMIRKS")
    ap.add_argument("--hn-weight", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=5500)
    ap.add_argument("--out-json", default="models/l4a_polar_reranker.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    train_path = ROOT / args.train_jsonl
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    if args.max_rows > 0 and len(rows) > args.max_rows:
        rows = rows[: args.max_rows]
    print(f"Scanning {len(rows)} strictly disjoint training steps from {train_path.name}")

    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    with suppress_rdkit_warnings():
        for row in rows:
            sm = row.get("smirks", "")
            if ">>" in sm:
                lhs, rhs = sm.split(">>", 1)
            else:
                lhs, rhs = row.get("lhs_canon", ""), row.get("rhs_canon", "")
            if not lhs or not rhs:
                continue
            g = _build_group(lhs, rhs)
            if g is not None:
                groups.append(g)

        hn_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if args.hard_negatives_jsonl:
            hp = ROOT / args.hard_negatives_jsonl
            if hp.exists():
                for line in hp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sm = row.get("smirks", "")
                    if ">>" in sm:
                        lhs, rhs = sm.split(">>", 1)
                        g = _build_group(lhs, rhs)
                        if g is not None:
                            hn_groups.append(g)

    print(
        f"Constructed {len(groups)} base groups + {len(hn_groups)} RSI hard-negative groups "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    rng.shuffle(groups)
    n_val = max(80, int(0.15 * len(groups)))
    val_groups = groups[:n_val]
    tr_groups = groups[n_val:] + hn_groups * max(1, args.hn_weight)

    X_tr = np.concatenate([g[0] for g in tr_groups], axis=0)
    y_tr = np.concatenate([g[1] for g in tr_groups], axis=0)

    mean = X_tr.mean(axis=0)
    std = np.maximum(X_tr.std(axis=0), 1e-5)
    X_tr_n = (X_tr - mean) / std

    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        alpha=0.12,
        learning_rate_init=1e-3,
        max_iter=260,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=16,
        random_state=42,
    )
    clf.fit(X_tr_n, y_tr)

    layers = [(w.astype(np.float32), b.astype(np.float32)) for w, b in zip(clf.coefs_, clf.intercepts_)]

    def _nn_score(x: np.ndarray) -> np.ndarray:
        h = (x - mean) / std
        for idx, (w, b) in enumerate(layers):
            h = h @ w + b
            if idx < len(layers) - 1:
                h = np.maximum(0.0, h)
        return h.reshape(-1)

    base_val_t1 = sum(1 for _, y, r in val_groups if y[int(np.argmax(r))] == 1)
    best_alpha = 0.0
    best_val_t1 = base_val_t1
    for alpha in (0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 1.0):
        hits = 0
        for x, y, r in val_groups:
            ns = _nn_score(x)
            comb = r * (1.0 - 0.35 * alpha) + ns * 2.2 * alpha
            if y[int(np.argmax(comb))] == 1:
                hits += 1
        print(f"  Internal Val alpha={alpha:.2f}: Top-1 = {hits}/{len(val_groups)} ({100*hits/len(val_groups):.2f}%)")
        if hits > best_val_t1:
            best_val_t1 = hits
            best_alpha = alpha

    print(
        f"Internal Val Baseline: {base_val_t1}/{len(val_groups)} ({100*base_val_t1/len(val_groups):.2f}%) "
        f"-> L4a v2 (128-64-32, alpha={best_alpha:.2f}): {best_val_t1}/{len(val_groups)} ({100*best_val_t1/len(val_groups):.2f}%)"
    )

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": "MLP_46_128_64_32_1_ReLU",
        "train_groups": len(tr_groups),
        "val_groups": len(val_groups),
        "hard_neg_groups": len(hn_groups),
        "val_baseline_top1_pct": round(100.0 * base_val_t1 / len(val_groups), 2),
        "val_l4a_top1_pct": round(100.0 * best_val_t1 / len(val_groups), 2),
        "blend_alpha": best_alpha,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": [{"w": w.tolist(), "b": b.tolist()} for w, b in layers],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved L4a v2 weights ({out_path.stat().st_size / 1024:.1f} KB) -> {out_path}")


if __name__ == "__main__":
    main()
