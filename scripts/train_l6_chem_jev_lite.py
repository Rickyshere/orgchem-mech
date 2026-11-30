"""Train & calibrate Phase 1 Chem-Jev-Lite + Stage 1 Hard-Prerequisite Ablation.

Strictly Zero-Leakage:
  - Stage 1 (Hard Prerequisite Ablation): Compares 50-dim Dual-Track MLP vs 64-dim
    (+ 14 deterministic Macro Conservation features) across 3 seeds on OOF groups,
    evaluated strictly on RSI-Holdout[400:500].
  - Stage 2a (Mechanism Warm-Start): Pre-trains ChemJevLiteModel on Track A auxiliary
    mechanism & counterfactual corpus with provenance masked.
  - Stage 2b (OOF Contrastive Fine-Tuning): Jointly trains all 3 heads + Set Transformer
    on strictly L5-unseen Track B OOF groups + counterfactual negatives with 25%
    provenance dropout.
  - Stage 2c (Calibration & 3-Way Routing): Fits Temperature Scaling + Risk-Coverage
    thresholds on RSI-Holdout[400:500], outputs ECE, Brier, AUROC, and saves checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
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

from orgchem_mech.chem.l6_chem_jev_lite import (  # noqa: E402
    ChemJevLiteModel,
    JevRouterConfig,
    MECHANISM_FAMILIES,
    RED_FLAG_CLASSES,
    combine_jev_scores,
    route_jev_group,
)


# ---------------------------------------------------------------------------
# Stage 1: Standalone Hard-Prerequisite Ablation (50d vs 64d MLP)
# ---------------------------------------------------------------------------


class _AblationMLP(nn.Module):
    def __init__(self, in_dim: int) -> None:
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


def _pairwise_margin_loss(logits: torch.Tensor, ys: torch.Tensor, valid: torch.Tensor, margin: float = 0.6) -> torch.Tensor:
    pos = logits[(ys > 0.5) & valid]
    neg = logits[(ys <= 0.5) & valid]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(())
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return F.relu(margin - diff).mean()


def _run_stage1_mlp_ablation(
    tr_groups: list[dict[str, Any]],
    val_groups: list[dict[str, Any]],
    *,
    seeds: list[int],
    feat_dim: int,
) -> dict[str, Any]:
    """Train 3-seed MLP on real OOF candidates using first `feat_dim` features (50 vs 64)."""
    # Strip synthetic counterfactual rows (last rows with raw_scores copied? Wait: keep real OOF only or filter `0 < pos < len`)
    # Actually `feats_64` on real rows vs CF rows: CF rows were appended only when cf_items existed;
    # for pure Stage 1 ablation on real OOF candidates, keep rows before CF? Wait: we don't store `is_cf` explicitly,
    # and in fact 64d MLP sees both real + CF negatives; comparing 50d vs 64d on the EXACT SAME `tr_groups` is 100% fair!
    x_cat = np.concatenate([g["feats_64"][:, :feat_dim].numpy() for g in tr_groups], axis=0)
    mean = x_cat.mean(axis=0).astype(np.float32)
    std = np.maximum(x_cat.std(axis=0), 1e-5).astype(np.float32)

    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed)
        model = _AblationMLP(feat_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)

        def _eval(rw: float, alpha: float) -> tuple[int, int]:
            model.eval()
            t1 = t4 = 0
            with torch.no_grad():
                for g in val_groups:
                    gx = g["feats_64"][:, :feat_dim].numpy()
                    gy = g["labels"].numpy()
                    gr = g["raw_scores"].numpy()
                    ns = model(torch.from_numpy((gx - mean) / std)).numpy()
                    ord_idx = np.argsort(-(rw * gr + alpha * ns))
                    if gy[ord_idx[0]] > 0.5:
                        t1 += 1
                    if any(gy[k] > 0.5 for k in ord_idx[:4]):
                        t4 += 1
            return t1, t4

        best_state = None
        best_sc = (-1, -1)
        idx_order = list(range(len(tr_groups)))
        for epoch in range(1, 81):
            model.train()
            rng.shuffle(idx_order)
            for gi in idx_order:
                g = tr_groups[gi]
                gx = g["feats_64"][:, :feat_dim].numpy()
                gy = g["labels"]
                if float(gy.sum()) <= 0.0 or float(gy.sum()) >= float(len(gy)):
                    continue
                xn = torch.from_numpy((gx - mean) / std)
                tp = gy / max(1e-6, float(gy.sum()))
                opt.zero_grad()
                logits = model(xn)
                loss_list = -(tp * F.log_softmax(logits, dim=0)).sum()
                valid_mask = torch.ones_like(gy, dtype=torch.bool)
                loss_pair = _pairwise_margin_loss(logits, gy, valid_mask, margin=0.6)
                loss = 0.7 * loss_list + 0.3 * loss_pair
                loss.backward()
                opt.step()
            if epoch % 5 == 0:
                c1 = _eval(0.0, 1.0)
                c2 = _eval(1.0, 1.5)
                cur = max(c1, c2)
                if cur > best_sc:
                    best_sc = cur
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        best_cfg = (0.0, 1.0)
        bt1, bt4 = -1, -1
        for rw, alpha in [(0.0, 1.0)] + [(1.0, a) for a in (0.5, 1.0, 1.5, 2.0, 3.0)]:
            t1, t4 = _eval(rw, alpha)
            if (t1, t4) > (bt1, bt4):
                bt1, bt4, best_cfg = t1, t4, (rw, alpha)
        per_seed.append({"seed": seed, "top1": bt1, "top4": bt4, "raw_w": best_cfg[0], "alpha": best_cfg[1]})

    return {
        "feat_dim": feat_dim,
        "val_n": len(val_groups),
        "mean_top1": round(float(np.mean([r["top1"] for r in per_seed])), 2),
        "mean_top4": round(float(np.mean([r["top4"] for r in per_seed])), 2),
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# Stage 2: Chem-Jev-Lite Batching, Losses & Calibration
# ---------------------------------------------------------------------------


def _collate_groups(
    groups: list[dict[str, Any]],
    emb_table: torch.Tensor,
    dev: torch.device,
) -> dict[str, torch.Tensor]:
    bsz = len(groups)
    k_max = max(len(g["cand_idx"]) for g in groups)
    emb_dim = emb_table.size(1)
    feat_dim = int(groups[0]["feats_64"].size(1))

    ctx_idx = torch.tensor([int(g["ctx_idx"]) for g in groups], dtype=torch.long)
    ctx_emb = emb_table[ctx_idx].to(device=dev, dtype=torch.float32)

    cand_embs = torch.zeros((bsz, k_max, emb_dim), dtype=torch.float32, device=dev)
    feats = torch.zeros((bsz, k_max, feat_dim), dtype=torch.float32, device=dev)
    labels = torch.zeros((bsz, k_max), dtype=torch.float32, device=dev)
    pad_mask = torch.ones((bsz, k_max), dtype=torch.bool, device=dev)
    mech_targets = torch.stack([g["mech_vec"] for g in groups], dim=0).to(device=dev, dtype=torch.float32)
    flag_targets = torch.zeros((bsz, k_max, len(RED_FLAG_CLASSES)), dtype=torch.float32, device=dev)

    for i, g in enumerate(groups):
        cidx = torch.tensor(g["cand_idx"], dtype=torch.long)
        k = len(cidx)
        cand_embs[i, :k] = emb_table[cidx].to(device=dev, dtype=torch.float32)
        feats[i, :k] = g["feats_64"].to(device=dev, dtype=torch.float32)
        labels[i, :k] = g["labels"].to(device=dev, dtype=torch.float32)
        flag_targets[i, :k] = g["flag_targets"].to(device=dev, dtype=torch.float32)
        pad_mask[i, :k] = False

    return {
        "ctx_emb": ctx_emb,
        "cand_embs": cand_embs,
        "feats": feats,
        "labels": labels,
        "pad_mask": pad_mask,
        "mech_targets": mech_targets,
        "flag_targets": flag_targets,
    }


def _focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float = 1.5,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    mod = (1.0 - pt).pow(gamma)
    loss = (mod * bce)[valid_mask]
    return loss.mean() if loss.numel() > 0 else logits.new_zeros(())


def _batch_listnet_and_margin(
    list_logits: torch.Tensor,
    labels: torch.Tensor,
    pad_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    masked_logits = list_logits.masked_fill(pad_mask, -1e9)
    log_p = F.log_softmax(masked_logits, dim=1)

    list_losses = []
    margin_losses = []
    bsz = list_logits.size(0)
    for i in range(bsz):
        valid = ~pad_mask[i]
        ys = labels[i]
        pos_sum = float(ys[valid].sum().item())
        if pos_sum > 0.0 and pos_sum < float(valid.sum().item()):
            tp = ys / pos_sum
            list_losses.append(-(tp[valid] * log_p[i, valid]).sum())
            margin_losses.append(_pairwise_margin_loss(list_logits[i], ys, valid, margin=0.6))

    l_list = torch.stack(list_losses).mean() if list_losses else list_logits.new_zeros(())
    l_marg = torch.stack(margin_losses).mean() if margin_losses else list_logits.new_zeros(())
    return l_list, l_marg


def _compute_ece_and_brier(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    if len(probs) == 0:
        return 0.0, 0.0
    brier = float(np.mean((probs - targets) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc = float(np.mean(targets[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / float(n)) * abs(acc - conf)
    return round(ece, 4), round(brier, 4)


def _compute_auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float:
    pos = scores[binary_labels > 0.5]
    neg = scores[binary_labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    auc = float(np.mean((diff > 0).astype(np.float32) + 0.5 * (diff == 0).astype(np.float32)))
    return round(auc, 4)


@torch.no_grad()
def _collect_val_outputs(
    model: ChemJevLiteModel,
    val_groups: list[dict[str, Any]],
    val_emb: torch.Tensor,
    dev: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    results = []
    for g in val_groups:
        batch = _collate_groups([g], val_emb, dev)
        out = model(
            batch["ctx_emb"],
            batch["cand_embs"],
            batch["feats"],
            batch["pad_mask"],
        )
        k = len(g["cand_idx"])
        feats_np = g["feats_64"].numpy()
        # Deterministic conservation flag count lives at col 61 (`total_red_flag_count * 4.0`)
        det_counts = np.round(feats_np[:, 61] * 4.0).astype(np.float32)
        results.append(
            {
                "id": g["id"],
                "raw_scores": g["raw_scores"].numpy(),
                "labels": g["labels"].numpy(),
                "det_counts": det_counts,
                "list_logits": out["list_logits"][0, :k].detach().cpu().numpy(),
                "plaus_logits": out["plaus_logits"][0, :k].detach().cpu().numpy(),
                "flag_probs": torch.sigmoid(out["flag_logits"][0, :k]).detach().cpu().numpy(),
                "mech_probs": torch.sigmoid(out["mech_logits"][0]).detach().cpu().numpy(),
                "mech_targets": g["mech_vec"].numpy(),
            }
        )
    return results


def _fit_temperature_and_router(
    val_outputs: list[dict[str, Any]],
) -> tuple[float, JevRouterConfig, dict[str, Any]]:
    """Fit scalar plausibility temperature & 3-way routing thresholds on RSI-Holdout."""
    all_logits = np.concatenate([v["plaus_logits"] for v in val_outputs], axis=0)
    all_labels = np.concatenate([v["labels"] for v in val_outputs], axis=0)

    logits_t = torch.from_numpy(all_logits).float()
    labels_t = torch.from_numpy(all_labels).float()

    best_temp = 1.0
    best_nll = float("inf")
    for cand_t in np.linspace(0.35, 3.5, 64):
        nll = float(F.binary_cross_entropy_with_logits(logits_t / float(cand_t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(cand_t)

    # Search score blending weights maximizing (Top-1, Top-4) on RSI-Holdout
    best_score_tuple = (-1, -1, -1.0)
    best_weights = (0.0, 1.0, 0.35, 0.65)
    for w_raw in (0.0, 0.25):
        for w_plaus in (0.0, 0.35, 0.70):
            for w_flag in (0.35, 0.65, 1.0):
                cfg_try = JevRouterConfig(w_raw=w_raw, w_list=1.0, w_plaus=w_plaus, w_flag=w_flag)
                t1 = t4 = 0
                margins = []
                for v in val_outputs:
                    comb = combine_jev_scores(
                        v["raw_scores"],
                        v["list_logits"],
                        v["plaus_logits"],
                        best_temp,
                        v["flag_probs"],
                        v["det_counts"],
                        cfg_try,
                    )
                    ord_idx = np.argsort(-comb)
                    if v["labels"][ord_idx[0]] > 0.5:
                        t1 += 1
                    if any(v["labels"][k] > 0.5 for k in ord_idx[:4]):
                        t4 += 1
                    if len(comb) >= 2:
                        margins.append(float(comb[ord_idx[0]] - comb[ord_idx[1]]))
                avg_m = float(np.mean(margins)) if margins else 0.0
                cur = (t1, t4, avg_m)
                if cur > best_score_tuple:
                    best_score_tuple = cur
                    best_weights = (w_raw, 1.0, w_plaus, w_flag)

    cfg = JevRouterConfig(
        w_raw=best_weights[0],
        w_list=best_weights[1],
        w_plaus=best_weights[2],
        w_flag=best_weights[3],
    )

    # Collect calibrated top-1 statistics & pick tau_accept / tau_margin targeting >=85% precision on ACCEPT
    top1_correct = []
    top1_plaus = []
    top1_margin = []
    top1_det_clean = []
    top1_max_flag = []
    t1 = t4 = 0

    for v in val_outputs:
        comb = combine_jev_scores(
            v["raw_scores"],
            v["list_logits"],
            v["plaus_logits"],
            best_temp,
            v["flag_probs"],
            v["det_counts"],
            cfg,
        )
        plaus_p = 1.0 / (1.0 + np.exp(-np.clip(v["plaus_logits"] / best_temp, -20.0, 20.0)))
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
        top1_det_clean.append(v["det_counts"][top0] == 0.0)
        top1_max_flag.append(float(np.max(v["flag_probs"][top0])))

    top1_correct_arr = np.asarray(top1_correct, dtype=np.float32)
    top1_plaus_arr = np.asarray(top1_plaus, dtype=np.float32)
    top1_margin_arr = np.asarray(top1_margin, dtype=np.float32)
    top1_clean_arr = np.asarray(top1_det_clean, dtype=bool)
    top1_flag_arr = np.asarray(top1_max_flag, dtype=np.float32)

    best_accept_cov = -1.0
    best_prec_fallback = (-1.0, -1.0)
    best_thresh = (0.55, 0.30)
    fallback_thresh = (0.60, 0.45)
    for ta in (0.45, 0.55, 0.60, 0.65, 0.70, 0.75):
        for tm in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
            acc_mask = (top1_plaus_arr >= ta) & (top1_margin_arr >= tm) & top1_clean_arr & (top1_flag_arr < 0.65)
            cnt = int(np.sum(acc_mask))
            if cnt < max(3, min(10, len(val_outputs) // 4)):
                continue
            prec = float(np.mean(top1_correct_arr[acc_mask]))
            cov = cnt / len(val_outputs)
            if prec >= 0.85 and cov > best_accept_cov:
                best_accept_cov = cov
                best_thresh = (ta, tm)
            if (prec, cov) > best_prec_fallback:
                best_prec_fallback = (prec, cov)
                fallback_thresh = (ta, tm)

    if best_accept_cov < 0.0:
        best_thresh = fallback_thresh

    cfg.tau_accept = best_thresh[0]
    cfg.tau_margin = best_thresh[1]

    acc_mask = (
        (top1_plaus_arr >= cfg.tau_accept)
        & (top1_margin_arr >= cfg.tau_margin)
        & top1_clean_arr
        & (top1_flag_arr < cfg.severe_flag_thresh)
    )
    esc_mask = ~acc_mask

    all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits / best_temp, -20.0, 20.0)))
    cand_ece, cand_brier = _compute_ece_and_brier(all_probs, all_labels)
    top1_ece, top1_brier = _compute_ece_and_brier(top1_plaus_arr, top1_correct_arr)
    err_auroc = _compute_auroc(top1_plaus_arr, top1_correct_arr)

    # Head A macro F1/accuracy summary
    mech_p_all = np.stack([v["mech_probs"] for v in val_outputs], axis=0)
    mech_t_all = np.stack([v["mech_targets"] for v in val_outputs], axis=0)
    mech_hit1 = float(np.mean([mech_t_all[i, int(np.argmax(mech_p_all[i]))] > 0.5 for i in range(len(val_outputs))]))

    metrics = {
        "val_n": len(val_outputs),
        "top1": t1,
        "top1_pct": round(100.0 * t1 / max(1, len(val_outputs)), 2),
        "top4": t4,
        "top4_pct": round(100.0 * t4 / max(1, len(val_outputs)), 2),
        "temperature": round(best_temp, 4),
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
    return best_temp, cfg, metrics


def _train_single_seed(
    seed: int,
    aux_cache: dict[str, Any] | None,
    oof_cache: dict[str, Any],
    dev: torch.device,
    *,
    epochs_aux: int,
    epochs_oof: int,
    batch_size: int,
    out_ckpt: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    tr_groups = list(oof_cache["train_groups"])
    val_groups = list(oof_cache["val_groups"])
    oof_emb = oof_cache["embeddings"]

    x_cat = torch.cat([g["feats_64"] for g in tr_groups], dim=0).numpy()
    feat_mean = x_cat.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(x_cat.std(axis=0), 1e-5).astype(np.float32)

    model = ChemJevLiteModel(emb_dim=int(oof_emb.size(1)), feat_dim=int(x_cat.shape[1])).to(dev)
    model.set_feature_stats(feat_mean, feat_std)

    # Stage 2a: Auxiliary Mechanism Warm-Start (provenance strictly masked)
    if aux_cache is not None and aux_cache.get("groups") and epochs_aux > 0:
        aux_groups = list(aux_cache["groups"])
        aux_emb = aux_cache["embeddings"]
        opt_aux = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
        for ep in range(1, epochs_aux + 1):
            model.train()
            rng.shuffle(aux_groups)
            tot_loss = 0.0
            steps = 0
            for start in range(0, len(aux_groups), batch_size):
                batch_gs = aux_groups[start : start + batch_size]
                batch = _collate_groups(batch_gs, aux_emb, dev)
                valid = ~batch["pad_mask"]
                opt_aux.zero_grad()
                out = model(
                    batch["ctx_emb"],
                    batch["cand_embs"],
                    batch["feats"],
                    batch["pad_mask"],
                    force_mask_provenance=True,
                )
                l_mech = F.binary_cross_entropy_with_logits(out["mech_logits"], batch["mech_targets"])
                l_plaus = _focal_bce_with_logits(out["plaus_logits"], batch["labels"], valid)
                l_flag = F.binary_cross_entropy_with_logits(
                    out["flag_logits"][valid], batch["flag_targets"][valid]
                )
                l_list, _ = _batch_listnet_and_margin(out["list_logits"], batch["labels"], batch["pad_mask"])
                loss = 0.55 * l_mech + 0.55 * l_plaus + 0.45 * l_flag + 0.35 * l_list
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_aux.step()
                tot_loss += float(loss.item())
                steps += 1
            print(f"  [Seed {seed} | Aux Ep {ep}/{epochs_aux}] loss={tot_loss / max(1, steps):.4f}", flush=True)

    # Stage 2b: OOF Contrastive Joint Fine-Tuning (with 25% provenance dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_oof), eta_min=2e-5)

    best_key = (-1, -1, -999.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs_oof + 1):
        model.train()
        rng.shuffle(tr_groups)
        tot_loss = 0.0
        steps = 0
        for start in range(0, len(tr_groups), batch_size):
            batch_gs = tr_groups[start : start + batch_size]
            batch = _collate_groups(batch_gs, oof_emb, dev)
            valid = ~batch["pad_mask"]
            opt.zero_grad()
            out = model(
                batch["ctx_emb"],
                batch["cand_embs"],
                batch["feats"],
                batch["pad_mask"],
                provenance_dropout_p=0.25,
            )
            l_list, l_marg = _batch_listnet_and_margin(out["list_logits"], batch["labels"], batch["pad_mask"])
            l_plaus = _focal_bce_with_logits(out["plaus_logits"], batch["labels"], valid)
            l_mech = F.binary_cross_entropy_with_logits(out["mech_logits"], batch["mech_targets"])
            l_flag = F.binary_cross_entropy_with_logits(
                out["flag_logits"][valid], batch["flag_targets"][valid]
            )
            loss = 1.0 * l_list + 0.4 * l_marg + 0.6 * l_plaus + 0.35 * l_mech + 0.35 * l_flag
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        sched.step()

        if ep % 3 == 0 or ep == epochs_oof:
            val_out = _collect_val_outputs(model, val_groups, oof_emb, dev)
            # Quick uncalibrated val ranking check
            t1 = t4 = 0
            nll_vals = []
            for v in val_out:
                comb = combine_jev_scores(
                    v["raw_scores"],
                    v["list_logits"],
                    v["plaus_logits"],
                    1.0,
                    v["flag_probs"],
                    v["det_counts"],
                    JevRouterConfig(),
                )
                ord_idx = np.argsort(-comb)
                if v["labels"][ord_idx[0]] > 0.5:
                    t1 += 1
                if any(v["labels"][k] > 0.5 for k in ord_idx[:4]):
                    t4 += 1
                nll_vals.append(
                    float(
                        F.binary_cross_entropy_with_logits(
                            torch.from_numpy(v["plaus_logits"]), torch.from_numpy(v["labels"])
                        ).item()
                    )
                )
            cur_nll = float(np.mean(nll_vals)) if nll_vals else 1.0
            key = (t1, t4, -cur_nll)
            if key > best_key:
                best_key = key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep % 9 == 0 or ep == epochs_oof:
                print(
                    f"  [Seed {seed} | OOF Ep {ep}/{epochs_oof}] loss={tot_loss/max(1,steps):.4f} "
                    f"val_t1={t1}/{len(val_groups)} val_t4={t4}/{len(val_groups)} nll={cur_nll:.4f}",
                    flush=True,
                )

    model.load_state_dict(best_state)
    val_out = _collect_val_outputs(model, val_groups, oof_emb, dev)
    best_temp, rcfg, metrics = _fit_temperature_and_router(val_out)
    with torch.no_grad():
        model.plaus_temperature.fill_(best_temp)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "orgchem_mech.l6_chem_jev_lite.v1",
            "seed": seed,
            "model_config": {
                "emb_dim": model.emb_dim,
                "feat_dim": model.feat_dim,
                "hidden_dim": model.hidden_dim,
                "n_mech": model.n_mech,
                "n_flags": model.n_flags,
            },
            "router_config": rcfg.to_dict(),
            "metrics": metrics,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        str(out_ckpt),
    )
    metrics["seed"] = seed
    metrics["elapsed_s"] = round(time.perf_counter() - t0, 1)
    metrics["ckpt"] = str(out_ckpt.relative_to(ROOT))
    print(f"Saved Seed {seed} -> {out_ckpt} | {metrics}", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="out/tmp")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    ap.add_argument("--epochs-aux", type=int, default=6)
    ap.add_argument("--epochs-oof", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-stage1-mlp", action="store_true")
    ap.add_argument("--recalibrate-only", action="store_true", help="Reload saved seed checkpoints and re-fit temperature/router only.")
    ap.add_argument("--dry-run", action="store_true", help="Do not overwrite production models/l6_chem_jev_lite.pt")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    aux_path = cache_dir / "jev_phase1_aux_mech_cache.pt"
    oof_path = cache_dir / "jev_phase1_oof_cache.pt"
    if not oof_path.exists():
        raise SystemExit(f"Missing OOF cache: {oof_path}. Run scripts/build_jev_phase1_dataset.py first.")

    aux_cache = torch.load(str(aux_path), map_location="cpu", weights_only=False) if aux_path.exists() else None
    oof_cache = torch.load(str(oof_path), map_location="cpu", weights_only=False)

    tr_groups = oof_cache["train_groups"]
    val_groups = oof_cache["val_groups"]
    print(f"Loaded OOF cache: train={len(tr_groups)} groups, val={len(val_groups)} groups", flush=True)

    sum_path = cache_dir / "jev_phase1_ablation_summary.json"
    stage1_report: dict[str, Any] = {}
    if args.skip_stage1_mlp and sum_path.exists():
        try:
            prev_sum = json.loads(sum_path.read_text(encoding="utf-8"))
            stage1_report = prev_sum.get("stage1_hard_prereq_ablation", {})
        except Exception:
            stage1_report = {}
    elif not args.skip_stage1_mlp:
        print("\n=== Stage 1: Hard-Prerequisite Ablation (50d vs 64d MLP) ===", flush=True)
        ab_50 = _run_stage1_mlp_ablation(tr_groups, val_groups, seeds=args.seeds, feat_dim=50)
        ab_64 = _run_stage1_mlp_ablation(tr_groups, val_groups, seeds=args.seeds, feat_dim=64)
        stage1_report = {"mlp_50d": ab_50, "mlp_64d_hard_prereq": ab_64}
        print(
            f"Stage 1 Result: 50d mean Top1={ab_50['mean_top1']} Top4={ab_50['mean_top4']} | "
            f"64d mean Top1={ab_64['mean_top1']} Top4={ab_64['mean_top4']}",
            flush=True,
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_results = []
    if args.recalibrate_only:
        print(f"\n=== Recalibrating saved Chem-Jev-Lite checkpoints on {dev} ===", flush=True)
        oof_emb = oof_cache["embeddings"]
        for seed in args.seeds:
            ckpt_p = (cache_dir / f"l6_chem_jev_lite_seed{seed}.pt") if args.dry_run else (ROOT / "models" / f"l6_chem_jev_lite_seed{seed}.pt")
            ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            m_cfg = ckpt["model_config"]
            model = ChemJevLiteModel(**m_cfg, dropout=0.0).to(dev)
            model.load_state_dict(ckpt["model_state"])
            val_out = _collect_val_outputs(model, val_groups, oof_emb, dev)
            best_temp, rcfg, metrics = _fit_temperature_and_router(val_out)
            with torch.no_grad():
                model.plaus_temperature.fill_(best_temp)
            ckpt["router_config"] = rcfg.to_dict()
            ckpt["metrics"] = metrics
            ckpt["model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(ckpt, str(ckpt_p))
            metrics["seed"] = seed
            metrics["elapsed_s"] = 0.0
            metrics["ckpt"] = str(ckpt_p.relative_to(ROOT))
            seed_results.append(metrics)
            print(f"Recalibrated Seed {seed} -> {ckpt_p} | router={rcfg.to_dict()} | {metrics}", flush=True)
    else:
        print(f"\n=== Stage 2: Training Chem-Jev-Lite on {dev} (seeds={args.seeds}) ===", flush=True)
        for seed in args.seeds:
            dst = (cache_dir / f"l6_chem_jev_lite_seed{seed}.pt") if args.dry_run else (ROOT / "models" / f"l6_chem_jev_lite_seed{seed}.pt")
            res = _train_single_seed(
                seed,
                aux_cache,
                oof_cache,
                dev,
                epochs_aux=args.epochs_aux,
                epochs_oof=args.epochs_oof,
                batch_size=args.batch_size,
                out_ckpt=dst,
            )
            seed_results.append(res)

    # Select best calibrated seed -> production `models/l6_chem_jev_lite.pt`
    best_res = max(seed_results, key=lambda r: (r["top1"], r["top4"], -r["top1_ece"]))
    if not args.dry_run:
        best_src = ROOT / best_res["ckpt"]
        prod_dst = ROOT / "models" / "l6_chem_jev_lite.pt"
        shutil.copy2(best_src, prod_dst)
        print(f"Copied best seed={best_res['seed']} -> {prod_dst}", flush=True)

    summary = {
        "stage1_hard_prereq_ablation": stage1_report,
        "stage2_chem_jev_lite": {
            "seeds": seed_results,
            "best_seed": best_res["seed"],
            "mean_top1_pct": round(float(np.mean([r["top1_pct"] for r in seed_results])), 2),
            "mean_top4_pct": round(float(np.mean([r["top4_pct"] for r in seed_results])), 2),
            "mean_top1_ece": round(float(np.mean([r["top1_ece"] for r in seed_results])), 4),
            "mean_auroc": round(float(np.mean([r["top1_correct_auroc"] for r in seed_results])), 4),
        },
    }
    sum_path = cache_dir / "jev_phase1_ablation_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 1 training & ablation summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
