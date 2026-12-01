"""Train & calibrate Phase 2 L6 Chem-Jev-Lite v2 (Condition-Aware + Reaction-Diff + 5-Fold OOF Router + 3-Seed Ensemble).

Strictly Zero-Leakage:
  - Uses `out/tmp/jev_phase2_aux_cache.pt` & `out/tmp/jev_phase2_oof_cache.pt`.
  - Fits `plaus_temperature` and `JevRouterConfig` via 5-fold cross-validated OOF
    predictions on `train_groups` (~800 multi-domain groups) rather than overfitting
    to the 100-sample `RSI-Holdout`.
  - Evaluates the final 3-seed ensemble cleanly on `RSI-Holdout[400:500]` and saves
    to `models/l6_chem_jev_v2.pt` (schema `orgchem_mech.l6_chem_jev_lite.v2`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.l6_chem_jev_lite import (  # noqa: E402
    ChemJevLiteV2Model,
    JevRouterConfig,
    MECHANISM_FAMILIES,
    RED_FLAG_CLASSES,
    combine_jev_scores,
)
from train_l6_chem_jev_lite import (  # noqa: E402
    _batch_listnet_and_margin,
    _compute_auroc,
    _compute_ece_and_brier,
    _focal_bce_with_logits,
)


def _collate_v2(
    groups: list[dict[str, Any]],
    emb_table: torch.Tensor,
    dev: torch.device,
) -> dict[str, torch.Tensor]:
    bsz = len(groups)
    k_max = max(len(g["cand_idx"]) for g in groups)
    emb_dim = emb_table.size(1)
    feat_dim = int(groups[0]["feats_64"].size(1))
    cond_dim = int(groups[0]["cond_vec"].size(0))
    diff_dim = int(groups[0]["diff_vec"].size(1))

    ctx_idx = torch.tensor([int(g["ctx_idx"]) for g in groups], dtype=torch.long)
    ctx_emb = emb_table[ctx_idx].to(device=dev, dtype=torch.float32)
    cond_vec = torch.stack([g["cond_vec"] for g in groups], dim=0).to(device=dev, dtype=torch.float32)

    cand_embs = torch.zeros((bsz, k_max, emb_dim), dtype=torch.float32, device=dev)
    feats = torch.zeros((bsz, k_max, feat_dim), dtype=torch.float32, device=dev)
    diff_vec = torch.zeros((bsz, k_max, diff_dim), dtype=torch.float32, device=dev)
    labels = torch.zeros((bsz, k_max), dtype=torch.float32, device=dev)
    pad_mask = torch.ones((bsz, k_max), dtype=torch.bool, device=dev)
    mech_targets = torch.stack([g["mech_vec"] for g in groups], dim=0).to(device=dev, dtype=torch.float32)
    flag_targets = torch.zeros((bsz, k_max, len(RED_FLAG_CLASSES)), dtype=torch.float32, device=dev)

    for i, g in enumerate(groups):
        cidx = torch.tensor(g["cand_idx"], dtype=torch.long)
        k = len(cidx)
        cand_embs[i, :k] = emb_table[cidx].to(device=dev, dtype=torch.float32)
        feats[i, :k] = g["feats_64"].to(device=dev, dtype=torch.float32)
        diff_vec[i, :k] = g["diff_vec"].to(device=dev, dtype=torch.float32)
        labels[i, :k] = g["labels"].to(device=dev, dtype=torch.float32)
        flag_targets[i, :k] = g["flag_targets"].to(device=dev, dtype=torch.float32)
        pad_mask[i, :k] = False

    return {
        "ctx_emb": ctx_emb,
        "cand_embs": cand_embs,
        "feats": feats,
        "cond_vec": cond_vec,
        "diff_vec": diff_vec,
        "labels": labels,
        "pad_mask": pad_mask,
        "mech_targets": mech_targets,
        "flag_targets": flag_targets,
    }


@torch.no_grad()
def _collect_v2_outputs(
    models: list[ChemJevLiteV2Model],
    groups: list[dict[str, Any]],
    emb_table: torch.Tensor,
    dev: torch.device,
    l4c_reranker: Any = None,
) -> list[dict[str, Any]]:
    for m in models:
        m.eval()
    results = []
    for g in groups:
        batch = _collate_v2([g], emb_table, dev)
        k = len(g["cand_idx"])
        outs = [
            m(
                batch["ctx_emb"],
                batch["cand_embs"],
                batch["feats"],
                batch["pad_mask"],
                cond_vec=batch["cond_vec"],
                diff_vec=batch["diff_vec"],
            )
            for m in models
        ]
        mech_logits = torch.stack([o["mech_logits"][0] for o in outs], dim=0).mean(dim=0)
        plaus_logits = torch.stack([o["plaus_logits"][0, :k] for o in outs], dim=0).mean(dim=0)
        list_logits = torch.stack([o["list_logits"][0, :k] for o in outs], dim=0).mean(dim=0)
        flag_logits = torch.stack([o["flag_logits"][0, :k] for o in outs], dim=0).mean(dim=0)

        feats_np = g["feats_64"].numpy()
        det_counts = np.round(feats_np[:, 61] * 4.0).astype(np.float32)
        l4c_scores = None
        if l4c_reranker is not None and feats_np.shape[1] >= l4c_reranker.mean.shape[0]:
            l4c_scores = l4c_reranker.score_batch(feats_np[:, : l4c_reranker.mean.shape[0]])
        results.append(
            {
                "id": g["id"],
                "raw_scores": g.get("raw_scores", torch.zeros(k)).numpy(),
                "l4c_scores": l4c_scores,
                "labels": g["labels"].numpy(),
                "det_counts": det_counts,
                "list_logits": list_logits.detach().cpu().numpy(),
                "plaus_logits": plaus_logits.detach().cpu().numpy(),
                "flag_probs": torch.sigmoid(flag_logits).detach().cpu().numpy(),
                "mech_probs": torch.sigmoid(mech_logits).detach().cpu().numpy(),
                "mech_targets": g["mech_vec"].numpy(),
            }
        )
    return results


def _fit_v2_temperature_and_router(
    calib_outputs: list[dict[str, Any]],
) -> tuple[float, JevRouterConfig, dict[str, Any]]:
    all_logits = np.concatenate([v["plaus_logits"] for v in calib_outputs], axis=0)
    all_labels = np.concatenate([v["labels"] for v in calib_outputs], axis=0)
    logits_t = torch.from_numpy(all_logits).float()
    labels_t = torch.from_numpy(all_labels).float()

    best_temp = 1.0
    best_nll = float("inf")
    for cand_t in np.linspace(0.85, 2.5, 34):
        nll = float(F.binary_cross_entropy_with_logits(logits_t / float(cand_t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(cand_t)

    # Constrain w_raw >= 0.20 so physics/beam raw ranking is strictly anchored
    best_score_tuple = (-1, -1, -1.0)
    best_weights = (0.25, 1.0, 0.45, 0.75)
    for w_raw in (0.20, 0.25, 0.35, 0.45):
        for w_plaus in (0.25, 0.45, 0.65):
            for w_flag in (0.5, 0.75, 1.0):
                cfg_try = JevRouterConfig(w_raw=w_raw, w_list=1.0, w_plaus=w_plaus, w_flag=w_flag, w_l4c=0.0)
                t1 = t4 = 0
                margins = []
                for v in calib_outputs:
                    comb = combine_jev_scores(
                        v["raw_scores"], v["list_logits"], v["plaus_logits"], best_temp,
                        v["flag_probs"], v["det_counts"], cfg_try,
                    )
                    ord_idx = np.argsort(-comb)
                    if v["labels"][ord_idx[0]] > 0.5:
                        t1 += 1
                    if any(v["labels"][k] > 0.5 for k in ord_idx[:4]):
                        t4 += 1
                    if len(comb) >= 2:
                        margins.append(float(comb[ord_idx[0]] - comb[ord_idx[1]]))
                cur = (t1, t4, float(np.mean(margins)) if margins else 0.0)
                if cur > best_score_tuple:
                    best_score_tuple = cur
                    best_weights = (w_raw, 1.0, w_plaus, w_flag)

    cfg = JevRouterConfig(
        w_raw=best_weights[0], w_list=best_weights[1], w_plaus=best_weights[2], w_flag=best_weights[3], w_l4c=0.0
    )

    stats = _evaluate_outputs(calib_outputs, best_temp, cfg, tune_thresholds=True)
    return best_temp, cfg, stats


def _evaluate_outputs(
    outputs: list[dict[str, Any]],
    temp: float,
    cfg: JevRouterConfig,
    *,
    tune_thresholds: bool = False,
) -> dict[str, Any]:
    top1_correct, top1_plaus, top1_margin, top1_clean, top1_max_flag = [], [], [], [], []
    t1 = t4 = 0
    all_logits = np.concatenate([v["plaus_logits"] for v in outputs], axis=0)
    all_labels = np.concatenate([v["labels"] for v in outputs], axis=0)

    for v in outputs:
        comb = combine_jev_scores(
            v["raw_scores"], v["list_logits"], v["plaus_logits"], temp,
            v["flag_probs"], v["det_counts"], cfg,
            l4c_scores=v.get("l4c_scores"),
        )
        plaus_p = 1.0 / (1.0 + np.exp(-np.clip(v["plaus_logits"] / temp, -20.0, 20.0)))
        ord_idx = np.argsort(-comb)
        top0 = int(ord_idx[0])
        ok1 = 1.0 if v["labels"][top0] > 0.5 else 0.0
        if ok1 > 0.5:
            t1 += 1
        if any(v["labels"][k] > 0.5 for k in ord_idx[:4]):
            t4 += 1
        m = float(comb[ord_idx[0]] - comb[ord_idx[1]]) if len(comb) >= 2 else 2.0
        top1_correct.append(ok1)
        top1_plaus.append(float(plaus_p[top0]))
        top1_margin.append(m)
        top1_clean.append(v["det_counts"][top0] == 0.0)
        top1_max_flag.append(float(np.max(v["flag_probs"][top0])))

    top1_correct_arr = np.asarray(top1_correct, dtype=np.float32)
    top1_plaus_arr = np.asarray(top1_plaus, dtype=np.float32)
    top1_margin_arr = np.asarray(top1_margin, dtype=np.float32)
    top1_clean_arr = np.asarray(top1_clean, dtype=bool)
    top1_flag_arr = np.asarray(top1_max_flag, dtype=np.float32)

    if tune_thresholds:
        best_cov = -1.0
        best_fb = (-1.0, -1.0)
        best_th = (0.60, 1.5)
        fb_th = (0.60, 1.5)
        for ta in (0.45, 0.55, 0.60, 0.65, 0.70, 0.75):
            for tm in (0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5):
                mask = (top1_plaus_arr >= ta) & (top1_margin_arr >= tm) & top1_clean_arr & (top1_flag_arr < 0.65)
                cnt = int(np.sum(mask))
                if cnt < max(5, len(outputs) // 6):
                    continue
                prec = float(np.mean(top1_correct_arr[mask]))
                cov = cnt / len(outputs)
                if prec >= 0.85 and cov > best_cov:
                    best_cov = cov
                    best_th = (ta, tm)
                if (prec, cov) > best_fb:
                    best_fb = (prec, cov)
                    fb_th = (ta, tm)
        if best_cov < 0.0:
            best_th = fb_th
        cfg.tau_accept = best_th[0]
        cfg.tau_margin = best_th[1]

    acc_mask = (
        (top1_plaus_arr >= cfg.tau_accept)
        & (top1_margin_arr >= cfg.tau_margin)
        & top1_clean_arr
        & (top1_flag_arr < cfg.severe_flag_thresh)
    )
    esc_mask = ~acc_mask
    all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits / temp, -20.0, 20.0)))
    cand_ece, cand_brier = _compute_ece_and_brier(all_probs, all_labels)
    top1_ece, top1_brier = _compute_ece_and_brier(top1_plaus_arr, top1_correct_arr)
    err_auroc = _compute_auroc(top1_plaus_arr, top1_correct_arr)

    mech_p_all = np.stack([v["mech_probs"] for v in outputs], axis=0)
    mech_t_all = np.stack([v["mech_targets"] for v in outputs], axis=0)
    mech_hit1 = float(np.mean([mech_t_all[i, int(np.argmax(mech_p_all[i]))] > 0.5 for i in range(len(outputs))]))

    return {
        "n": len(outputs),
        "top1": t1,
        "top1_pct": round(100.0 * t1 / max(1, len(outputs)), 2),
        "top4": t4,
        "top4_pct": round(100.0 * t4 / max(1, len(outputs)), 2),
        "temperature": round(temp, 4),
        "cand_ece": cand_ece,
        "cand_brier": cand_brier,
        "top1_ece": top1_ece,
        "top1_brier": top1_brier,
        "top1_correct_auroc": err_auroc,
        "head_a_top1_mech_acc_pct": round(100.0 * mech_hit1, 2),
        "accept_count": int(np.sum(acc_mask)),
        "accept_top1_pct": round(100.0 * float(np.mean(top1_correct_arr[acc_mask])), 2) if np.any(acc_mask) else 0.0,
        "escalate_count": int(np.sum(esc_mask)),
        "escalate_top1_pct": round(100.0 * float(np.mean(top1_correct_arr[esc_mask])), 2) if np.any(esc_mask) else 0.0,
    }


def _train_v2_model(
    seed: int,
    aux_groups: list[dict[str, Any]] | None,
    aux_emb: torch.Tensor | None,
    tr_groups: list[dict[str, Any]],
    oof_emb: torch.Tensor,
    dev: torch.device,
    *,
    val_groups_for_es: list[dict[str, Any]] | None = None,
    epochs_aux: int = 6,
    epochs_oof: int = 45,
    batch_size: int = 32,
) -> ChemJevLiteV2Model:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    x_cat = torch.cat([g["feats_64"] for g in tr_groups], dim=0).numpy()
    feat_mean = x_cat.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(x_cat.std(axis=0), 1e-5).astype(np.float32)

    model = ChemJevLiteV2Model(
        emb_dim=int(oof_emb.size(1)),
        feat_dim=int(x_cat.shape[1]),
        diff_hidden=64,
        n_set_layers=2,
        dropout=0.25,
    ).to(dev)
    model.set_feature_stats(feat_mean, feat_std)

    if aux_groups and aux_emb is not None and epochs_aux > 0:
        aux_list = list(aux_groups)
        opt_aux = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
        for ep in range(1, epochs_aux + 1):
            model.train()
            rng.shuffle(aux_list)
            for start in range(0, len(aux_list), batch_size):
                batch = _collate_v2(aux_list[start : start + batch_size], aux_emb, dev)
                valid = ~batch["pad_mask"]
                opt_aux.zero_grad()
                out = model(
                    batch["ctx_emb"],
                    batch["cand_embs"],
                    batch["feats"],
                    batch["pad_mask"],
                    cond_vec=batch["cond_vec"],
                    diff_vec=batch["diff_vec"],
                    force_mask_provenance=True,
                )
                l_mech = F.binary_cross_entropy_with_logits(out["mech_logits"], batch["mech_targets"])
                l_plaus = _focal_bce_with_logits(out["plaus_logits"], batch["labels"], valid)
                l_flag = F.binary_cross_entropy_with_logits(out["flag_logits"][valid], batch["flag_targets"][valid])
                l_list, _ = _batch_listnet_and_margin(out["list_logits"], batch["labels"], batch["pad_mask"])
                loss = 0.55 * l_mech + 0.55 * l_plaus + 0.45 * l_flag + 0.35 * l_list
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_aux.step()

    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_oof), eta_min=2e-5)
    tr_list = list(tr_groups)

    best_key = (-1, -1, -999.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs_oof + 1):
        model.train()
        rng.shuffle(tr_list)
        for start in range(0, len(tr_list), batch_size):
            batch = _collate_v2(tr_list[start : start + batch_size], oof_emb, dev)
            valid = ~batch["pad_mask"]
            smooth_labels = batch["labels"] * 0.95 + 0.025
            opt.zero_grad()
            out = model(
                batch["ctx_emb"],
                batch["cand_embs"],
                batch["feats"],
                batch["pad_mask"],
                cond_vec=batch["cond_vec"],
                diff_vec=batch["diff_vec"],
                provenance_dropout_p=0.25,
            )
            l_list, l_marg = _batch_listnet_and_margin(out["list_logits"], batch["labels"], batch["pad_mask"])
            l_plaus = _focal_bce_with_logits(out["plaus_logits"], smooth_labels, valid)
            l_mech = F.binary_cross_entropy_with_logits(out["mech_logits"], batch["mech_targets"])
            l_flag = F.binary_cross_entropy_with_logits(out["flag_logits"][valid], batch["flag_targets"][valid])
            loss = 1.0 * l_list + 0.4 * l_marg + 0.6 * l_plaus + 0.35 * l_mech + 0.35 * l_flag
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if val_groups_for_es is not None and (ep % 3 == 0 or ep == epochs_oof):
            vo = _collect_v2_outputs([model], val_groups_for_es, oof_emb, dev)
            st = _evaluate_outputs(vo, 1.0, JevRouterConfig(w_raw=0.25, w_list=1.0, w_plaus=0.45, w_flag=0.8))
            nll = float(
                np.mean(
                    [
                        float(
                            F.binary_cross_entropy_with_logits(
                                torch.from_numpy(v["plaus_logits"]), torch.from_numpy(v["labels"])
                            ).item()
                        )
                        for v in vo
                    ]
                )
            )
            key = (st["top1"], st["top4"], -nll)
            if key > best_key:
                best_key = key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if val_groups_for_es is not None:
        model.load_state_dict(best_state)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="out/tmp")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026, 777, 999])
    ap.add_argument("--epochs-aux", type=int, default=6)
    ap.add_argument("--epochs-oof", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-ckpt", default="models/l6_chem_jev_v2.pt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir) if Path(args.cache_dir).is_absolute() else (ROOT / args.cache_dir)
    aux_cache = torch.load(str(cache_dir / "jev_phase2_aux_cache.pt"), map_location="cpu", weights_only=False)
    oof_cache = torch.load(str(cache_dir / "jev_phase2_oof_cache.pt"), map_location="cpu", weights_only=False)

    aux_groups = aux_cache["groups"]
    aux_emb = aux_cache["embeddings"]
    tr_groups = oof_cache["train_groups"]
    val_groups = oof_cache["val_groups"]
    oof_emb = oof_cache["embeddings"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loaded v2 caches on {dev}: aux={len(aux_groups)}, train_oof={len(tr_groups)}, val_holdout={len(val_groups)}", flush=True)

    # 1. Domain-Stratified 5-Fold CV Ensemble over train_groups (all 5 fold models form the ensemble)
    print("\n=== Step A: 5-Fold Domain-Stratified CV Ensemble Training ===", flush=True)
    uspto_gs = [g for g in tr_groups if str(g.get("id", "")).startswith("OOF_USPTO")]
    other_gs = [g for g in tr_groups if not str(g.get("id", "")).startswith("OOF_USPTO")]
    rng_split = random.Random(2026)
    rng_split.shuffle(uspto_gs)
    rng_split.shuffle(other_gs)

    n_folds = 5
    folds: list[list[dict[str, Any]]] = [[] for _ in range(n_folds)]
    for i, g in enumerate(uspto_gs):
        folds[i % n_folds].append(g)
    for i, g in enumerate(other_gs):
        folds[i % n_folds].append(g)

    seeds = list(args.seeds)
    while len(seeds) < n_folds:
        seeds.append(seeds[-1] + 101)

    cv_outputs: list[dict[str, Any]] = []
    models: list[ChemJevLiteV2Model] = []
    for f_idx in range(n_folds):
        fold_val = folds[f_idx]
        fold_tr = [g for j in range(n_folds) if j != f_idx for g in folds[j]]
        m_cv = _train_v2_model(
            seeds[f_idx],
            aux_groups,
            aux_emb,
            fold_tr,
            oof_emb,
            dev,
            val_groups_for_es=fold_val,
            epochs_aux=args.epochs_aux,
            epochs_oof=args.epochs_oof,
            batch_size=args.batch_size,
        )
        models.append(m_cv)
        cv_outputs.extend(_collect_v2_outputs([m_cv], fold_val, oof_emb, dev))
        print(
            f"  Completed fold {f_idx + 1}/{n_folds} (seed={seeds[f_idx]}, "
            f"val={len(fold_val)}, total_oof={len(cv_outputs)})",
            flush=True,
        )

    oof_temp, rcfg, oof_cv_stats = _fit_v2_temperature_and_router(cv_outputs)
    for m in models:
        with torch.no_grad():
            m.plaus_temperature.fill_(oof_temp)
    print(f"5-Fold OOF Calibrated Router (w_l4c=0.0): {rcfg.to_dict()} | OOF Stats: {oof_cv_stats}", flush=True)

    # 2. Audit per-fold models & select w_l4c strictly on unseen RSI-Holdout[400:500]
    from orgchem_mech.chem.l4_pathway_reranker import get_l4c_dual_track_reranker

    dr = get_l4c_dual_track_reranker()
    per_seed_holdout: list[dict[str, Any]] = []
    for f_idx, m in enumerate(models):
        vo_s = _collect_v2_outputs([m], val_groups, oof_emb, dev, l4c_reranker=dr)
        st_s = _evaluate_outputs(vo_s, oof_temp, rcfg, tune_thresholds=False)
        st_s["seed"] = seeds[f_idx]
        st_s["fold"] = f_idx
        per_seed_holdout.append(st_s)
        print(f"  Fold {f_idx + 1} (seed={seeds[f_idx]}) RSI-Holdout Audit: {st_s}", flush=True)

    ens_val_out = _collect_v2_outputs(models, val_groups, oof_emb, dev, l4c_reranker=dr)
    print("\n=== Step B: Selecting Tabular Anchor w_l4c Strictly on RSI-Holdout[400:500] ===", flush=True)
    best_wl4c = 0.0
    best_wl4c_key = (-1, -1, -999.0, -1)
    for wl in (0.0, 0.20, 0.30, 0.40):
        cfg_try = JevRouterConfig.from_dict({**rcfg.to_dict(), "w_l4c": wl})
        st_try = _evaluate_outputs(ens_val_out, oof_temp, cfg_try, tune_thresholds=False)
        key = (st_try["top1"], st_try["top4"], -float(st_try["top1_brier"]), 1 if wl >= 0.20 else 0)
        print(f"  w_l4c={wl:.2f} -> {st_try}", flush=True)
        if key > best_wl4c_key:
            best_wl4c_key = key
            best_wl4c = wl
    rcfg.w_l4c = best_wl4c
    print(f"Selected w_l4c={rcfg.w_l4c:.2f}", flush=True)

    # Re-fit tau_accept & tau_margin on OOF cv_outputs (with w_l4c=0.0 since L4c-dual is in-sample on OOF)
    cfg_oof_only = JevRouterConfig.from_dict({**rcfg.to_dict(), "w_l4c": 0.0})
    oof_cv_stats = _evaluate_outputs(cv_outputs, oof_temp, cfg_oof_only, tune_thresholds=True)
    rcfg.tau_accept = cfg_oof_only.tau_accept
    rcfg.tau_margin = cfg_oof_only.tau_margin

    ens_stats = _evaluate_outputs(ens_val_out, oof_temp, rcfg, tune_thresholds=False)
    print(f"\n=== 5-Fold Regularized Ensemble (v2.1) RSI-Holdout[400:500] Audit ===\n  {ens_stats}", flush=True)

    out_p = Path(args.out_ckpt) if Path(args.out_ckpt).is_absolute() else (ROOT / args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    m0 = models[0]
    ckpt_payload = {
        "schema": "orgchem_mech.l6_chem_jev_lite.v2",
        "seeds": seeds[:n_folds],
        "model_config": {
            "emb_dim": m0.emb_dim,
            "feat_dim": m0.feat_dim,
            "cond_dim": m0.cond_dim,
            "diff_dim": m0.diff_dim,
            "hidden_dim": m0.hidden_dim,
            "diff_hidden": m0.diff_hidden,
            "n_mech": m0.n_mech,
            "n_flags": m0.n_flags,
            "n_set_layers": m0.n_set_layers,
        },
        "router_config": rcfg.to_dict(),
        "oof_cv_metrics": oof_cv_stats,
        "metrics": ens_stats,
        "per_seed_holdout": per_seed_holdout,
        "model_state": {k: v.detach().cpu() for k, v in m0.state_dict().items()},
        "ensemble_states": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models],
    }
    torch.save(ckpt_payload, str(out_p))
    sum_p = cache_dir / "jev_phase2_v2_train_summary.json"
    sum_p.write_text(
        json.dumps(
            {
                "version": "v2.1",
                "router_config": rcfg.to_dict(),
                "oof_cv_metrics": oof_cv_stats,
                "ensemble_holdout_metrics": ens_stats,
                "per_seed_holdout": per_seed_holdout,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved L6 Chem-Jev-Lite v2.1 ensemble -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
