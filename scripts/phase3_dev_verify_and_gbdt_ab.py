"""Phase 3 Dev Verification: MLP vs HistGBT check on OOF cache + full RSI-Holdout MechGate check.

Strictly Zero-Leakage: operates ONLY on `out/tmp/l4c_dual_oof_groups.pkl` and
`data/splits/rsi_train_pool.jsonl[400:500]` (RSI-Holdout dev set, n=100).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
from sklearn.ensemble import HistGradientBoostingClassifier

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.l4_pathway_reranker import (
    L4cPathwayReranker,
    reload_l4c_dual_track_reranker,
)
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings
from train_l4c_pathway_reranker import _canon, _target_set


def _eval_groups(groups: list, scorer) -> tuple[int, int]:
    t1 = t4 = 0
    for gx, gy, gr in groups:
        sc = scorer(gx, gr)
        ord_idx = np.argsort(-sc)
        if gy[ord_idx[0]] > 0.5:
            t1 += 1
        if any(gy[k] > 0.5 for k in ord_idx[:4]):
            t4 += 1
    return t1, t4


def _eval_end_to_end_rsi(rows: list[dict]) -> dict:
    n = len(rows)
    t1 = t4 = mg = joint = produced = 0
    t0 = time.perf_counter()
    with suppress_rdkit_warnings():
        for row in rows:
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = [s for s in row.get("reagent_smiles", []) if s]
            tgts = _target_set(subs, row.get("answer_product_smiles", []))
            if not subs or not tgts:
                continue
            in_set = {_canon(s) for s in subs}
            try:
                _, _, cands = predict_substrate_reaction_pathways(
                    ".".join(subs),
                    ".".join(reags),
                    beam_search_only=True,
                )
            except Exception:
                cands = []
            if not cands:
                continue
            produced += 1

            def _hit(cand) -> bool:
                if _canon(cand.major_product_smiles) in tgts:
                    return True
                if getattr(cand, "overall_rxn_smiles", "") and ">>" in cand.overall_rxn_smiles:
                    rhs = cand.overall_rxn_smiles.split(">>", 1)[1]
                    for tok in rhs.split("."):
                        ct = _canon(tok)
                        if ct and ct not in in_set and ct in tgts:
                            return True
                return False

            h1 = _hit(cands[0])
            h4 = any(_hit(c) for c in cands[:4])
            if h1:
                t1 += 1
            if h4:
                t4 += 1
            try:
                ok_m = bool(audit_predicted_pathway(cands[0]).passed_strict_gate)
            except Exception:
                ok_m = False
            if ok_m:
                mg += 1
            if h1 and ok_m:
                joint += 1
    dt = time.perf_counter() - t0
    return {
        "n": n,
        "produced": produced,
        "top1": t1,
        "top1_pct": round(100.0 * t1 / max(1, n), 2),
        "top4": t4,
        "top4_pct": round(100.0 * t4 / max(1, n), 2),
        "mech_gate": mg,
        "mech_gate_pct": round(100.0 * mg / max(1, n), 2),
        "joint": joint,
        "joint_pct": round(100.0 * joint / max(1, n), 2),
        "elapsed_s": round(dt, 2),
        "ms_per_rxn": round(1000.0 * dt / max(1, n), 2),
    }


def main() -> None:
    cache_p = ROOT / "out" / "tmp" / "l4c_dual_oof_groups.pkl"
    data = pickle.loads(cache_p.read_bytes())
    tr_groups = data["train_groups"]
    val_groups = data["val_groups"]

    out: dict = {
        "train_groups": len(tr_groups),
        "val_groups": len(val_groups),
        "seeds": {},
    }

    base_t1, base_t4 = _eval_groups(val_groups, lambda gx, gr: gr)
    out["raw_baseline_val_groups"] = {"t1": base_t1, "t4": base_t4}

    for seed in (42, 137, 2026):
        p = ROOT / "models" / f"l4c_dual_track_seed{seed}.json"
        if p.exists():
            rr = L4cPathwayReranker(p)
            t1, t4 = _eval_groups(
                val_groups,
                lambda gx, gr, r=rr: r.raw_weight * gr + r.blend_alpha * r.score_batch(gx),
            )
            out["seeds"][str(seed)] = {
                "raw_weight": rr.raw_weight,
                "blend_alpha": rr.blend_alpha,
                "val_groups_t1": t1,
                "val_groups_t4": t4,
            }

    # Compare against HistGradientBoostingClassifier on cached OOF features
    X_tr = np.concatenate([g[0] for g in tr_groups], axis=0)
    y_tr = np.concatenate([g[1] for g in tr_groups], axis=0).astype(np.int32)
    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=42
    )
    hgb.fit(X_tr, y_tr)

    best_hgb = (-1, -1, 0.0, 1.0)
    for rw, alpha in [(0.0, 1.0)] + [(1.0, a) for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]:
        t1, t4 = _eval_groups(
            val_groups,
            lambda gx, gr, w=rw, a=alpha: w * gr + a * hgb.decision_function(gx),
        )
        if (t1, t4) > (best_hgb[0], best_hgb[1]):
            best_hgb = (t1, t4, rw, alpha)
    out["hist_gbdt_val_groups"] = {
        "t1": best_hgb[0],
        "t4": best_hgb[1],
        "raw_weight": best_hgb[2],
        "blend_alpha": best_hgb[3],
    }

    # Full end-to-end RSI-Holdout verification with default promoted models
    rsi_rows = [
        json.loads(l)
        for l in (ROOT / "data" / "splits" / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ][400:500]
    os.environ["ORGCHEM_L5_TTA_VIEWS"] = os.environ.get("ORGCHEM_L5_TTA_VIEWS", "4")
    reload_l4c_dual_track_reranker()
    out["rsi_holdout_end_to_end_r11_full"] = _eval_end_to_end_rsi(rsi_rows)

    dst = ROOT / "out" / "tmp" / "phase3_dev_verify.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
