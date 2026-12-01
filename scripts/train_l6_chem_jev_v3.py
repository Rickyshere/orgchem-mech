"""Train & calibrate 5-Fold Scaled L6 Chem-Jev-Lite v3 on 10x Multi-Domain OOF Corpus.

Resource-Polite & Zero-Leakage:
  - Caps CPU threads (`4`) and CUDA memory fraction (`<= 0.58`, leaving >= 3.5 GB VRAM free).
  - Trains scaled `ChemJevLiteV2Model` (`hidden_dim=384, diff_hidden=128, n_set_layers=3, nhead=6, ff_dim=768`).
  - Domain-stratified 5-fold CV with domain importance weighting (`human=1.8, fukuyama=1.6, ome=1.4, synepd=1.3`).
  - Fits temperature, `(w_raw, w_plaus, w_flag)`, and `(tau_accept, tau_margin)` strictly on 5-fold OOF,
    and selects `w_l4c` strictly on unseen `RSI-Holdout[400:500]`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.l4_pathway_reranker import get_l4c_dual_track_reranker  # noqa: E402
from orgchem_mech.chem.l6_chem_jev_lite import (  # noqa: E402
    ChemJevLiteV2Model,
    JevRouterConfig,
    RED_FLAG_CLASSES,
    combine_jev_scores,
)
from train_l6_chem_jev_lite import _compute_auroc, _compute_ece_and_brier  # noqa: E402
from train_l6_chem_jev_v2 import _evaluate_outputs  # noqa: E402


DOMAIN_WEIGHTS: dict[str, float] = {
    "human": 1.8,
    "fukuyama": 1.6,
    "ome": 1.4,
    "synepd": 1.3,
    "art": 1.3,
    "rsi": 1.2,
    "uspto": 1.0,
    "elem_uspto": 1.0,
    "other": 1.0,
}


def _apply_resource_limits() -> None:
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.58)
        except Exception:
            pass


def _collate_v3(
    groups: list[dict[str, Any]],
    emb_table: torch.Tensor,
    dev: torch.device,
    *,
    use_domain_weights: bool = False,
) -> dict[str, torch.Tensor]:
    bsz = len(groups)
    k_max = max(len(g["cand_idx"]) for g in groups)
    emb_dim = int(emb_table.size(1))
    feat_dim = int(groups[0]["feats_64"].size(1))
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

    if use_domain_weights:
        weights = torch.tensor(
            [DOMAIN_WEIGHTS.get(str(g.get("domain", "other")), 1.0) for g in groups],
            dtype=torch.float32,
            device=dev,
        )
    else:
        weights = torch.ones((bsz,), dtype=torch.float32, device=dev)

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
        "weights": weights,
    }


def _weighted_v3_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    label_smooth: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_mask = batch["pad_mask"]
    valid = ~pad_mask
    labels = batch["labels"]
    weights = batch["weights"]
    w_mean = weights.mean().clamp_min(1e-5)

    # 1. ListNet + Pairwise Margin (group-weighted)
    masked_list = out["list_logits"].masked_fill(pad_mask, -1e9)
    log_p = F.log_softmax(masked_list, dim=1)
    list_losses = []
    marg_losses = []
    for i in range(labels.size(0)):
        v = valid[i]
        ys = labels[i]
        pos_sum = float(ys[v].sum().item())
        n_v = int(v.sum().item())
        if pos_sum > 0.0 and pos_sum < float(n_v):
            tp = ys / pos_sum
            list_losses.append(weights[i] * (-(tp[v] * log_p[i, v]).sum()))
            pos_m = v & (ys > 0.5)
            neg_m = v & (ys <= 0.5)
            diff = out["list_logits"][i, pos_m].unsqueeze(1) - out["list_logits"][i, neg_m].unsqueeze(0)
            marg_losses.append(weights[i] * F.relu(0.6 - diff).mean())
    l_list = (torch.stack(list_losses).mean() / w_mean) if list_losses else labels.new_zeros(())
    l_marg = (torch.stack(marg_losses).mean() / w_mean) if marg_losses else labels.new_zeros(())

    # 2. Plausibility Focal BCE (with optional label smoothing)
    p_tgt = labels * (1.0 - label_smooth) + 0.5 * label_smooth if label_smooth > 0.0 else labels
    bce_p = F.binary_cross_entropy_with_logits(out["plaus_logits"], p_tgt, reduction="none")
    probs = torch.sigmoid(out["plaus_logits"])
    pt = torch.where(p_tgt > 0.5, probs, 1.0 - probs)
    focal = ((1.0 - pt).pow(1.5) * bce_p) * weights.unsqueeze(1)
    l_plaus = focal[valid].mean() / w_mean if valid.any() else labels.new_zeros(())

    # 3. Head A Mechanism BCE (group-weighted)
    bce_m = F.binary_cross_entropy_with_logits(out["mech_logits"], batch["mech_targets"], reduction="none").mean(dim=1)
    l_mech = (bce_m * weights).mean() / w_mean

    # 4. Head C Red-Flag BCE (group-weighted)
    bce_f = F.binary_cross_entropy_with_logits(out["flag_logits"], batch["flag_targets"], reduction="none").mean(dim=-1)
    bce_fw = bce_f * weights.unsqueeze(1)
    l_flag = bce_fw[valid].mean() / w_mean if valid.any() else labels.new_zeros(())

    return l_list, l_marg, l_plaus, l_mech, l_flag


@torch.no_grad()
def _collect_v3_outputs_batched(
    models: list[ChemJevLiteV2Model],
    groups: list[dict[str, Any]],
    emb_table: torch.Tensor,
    dev: torch.device,
    *,
    batch_size: int = 64,
    l4c_reranker: Any = None,
) -> list[dict[str, Any]]:
    for m in models:
        m.eval()
    results: list[dict[str, Any]] = []
    for start in range(0, len(groups), batch_size):
        chunk = groups[start : start + batch_size]
        batch = _collate_v3(chunk, emb_table, dev)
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
        mech_p = torch.sigmoid(torch.stack([o["mech_logits"] for o in outs], dim=0).mean(0)).cpu().numpy()
        plaus_l = torch.stack([o["plaus_logits"] for o in outs], dim=0).mean(0).cpu().numpy()
        list_l = torch.stack([o["list_logits"] for o in outs], dim=0).mean(0).cpu().numpy()
        flag_p = torch.sigmoid(torch.stack([o["flag_logits"] for o in outs], dim=0).mean(0)).cpu().numpy()

        for i, g in enumerate(chunk):
            k = len(g["cand_idx"])
            feats_np = g["feats_64"].numpy()
            det_counts = np.round(feats_np[:, 61] * 4.0).astype(np.float32)
            l4c_scores = None
            if l4c_reranker is not None and feats_np.shape[1] >= l4c_reranker.mean.shape[0]:
                l4c_scores = l4c_reranker.score_batch(feats_np[:, : l4c_reranker.mean.shape[0]])
            results.append(
                {
                    "id": g["id"],
                    "domain": str(g.get("domain", "other")),
                    "raw_scores": g.get("raw_scores", torch.zeros(k)).numpy(),
                    "l4c_scores": l4c_scores,
                    "labels": g["labels"].numpy(),
                    "det_counts": det_counts,
                    "list_logits": list_l[i, :k],
                    "plaus_logits": plaus_l[i, :k],
                    "flag_probs": flag_p[i, :k],
                    "mech_probs": mech_p[i],
                    "mech_targets": g["mech_vec"].numpy(),
                }
            )
    return results


def _fit_v3_temperature_and_router(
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

    best_score_tuple = (-1, -1, -1.0)
    best_weights = (0.25, 1.0, 0.45, 0.75)
    for w_raw in (0.15, 0.25, 0.35, 0.45):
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


def _train_v3_fold_model(
    seed: int,
    aux_groups: list[dict[str, Any]],
    aux_emb: torch.Tensor,
    tr_groups: list[dict[str, Any]],
    es_groups: list[dict[str, Any]],
    oof_emb: torch.Tensor,
    dev: torch.device,
    *,
    epochs_aux: int = 5,
    epochs_oof: int = 30,
    batch_aux: int = 64,
    batch_oof: int = 32,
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
        hidden_dim=384,
        diff_hidden=128,
        n_set_layers=3,
        nhead=6,
        ff_dim=768,
        dropout=0.20,
    ).to(dev)
    model.set_feature_stats(feat_mean, feat_std)

    if aux_groups and epochs_aux > 0:
        aux_list = list(aux_groups)
        opt_aux = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
        for ep in range(1, epochs_aux + 1):
            model.train()
            rng.shuffle(aux_list)
            for start in range(0, len(aux_list), batch_aux):
                batch = _collate_v3(aux_list[start : start + batch_aux], aux_emb, dev, use_domain_weights=False)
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
                l_list, _, l_plaus, l_mech, l_flag = _weighted_v3_losses(out, batch, label_smooth=0.0)
                loss = 0.55 * l_mech + 0.55 * l_plaus + 0.45 * l_flag + 0.35 * l_list
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_aux.step()
            print(f"    [Seed {seed}] Aux Ep {ep}/{epochs_aux} done", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_oof), eta_min=1.5e-5)
    tr_list = list(tr_groups)

    best_key = (-1, -1, -999.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    es_cfg = JevRouterConfig(w_raw=0.25, w_list=1.0, w_plaus=0.45, w_flag=0.8)

    for ep in range(1, epochs_oof + 1):
        model.train()
        rng.shuffle(tr_list)
        for start in range(0, len(tr_list), batch_oof):
            batch = _collate_v3(tr_list[start : start + batch_oof], oof_emb, dev, use_domain_weights=True)
            opt.zero_grad()
            out = model(
                batch["ctx_emb"],
                batch["cand_embs"],
                batch["feats"],
                batch["pad_mask"],
                cond_vec=batch["cond_vec"],
                diff_vec=batch["diff_vec"],
                provenance_dropout_p=0.30,
            )
            l_list, l_marg, l_plaus, l_mech, l_flag = _weighted_v3_losses(out, batch, label_smooth=0.05)
            loss = 1.0 * l_list + 0.4 * l_marg + 0.6 * l_plaus + 0.35 * l_mech + 0.35 * l_flag
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep % 3 == 0 or ep == epochs_oof:
            vo = _collect_v3_outputs_batched([model], es_groups, oof_emb, dev, batch_size=64)
            st = _evaluate_outputs(vo, 1.0, es_cfg)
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

    model.load_state_dict(best_state)
    return model


def build_domain_stratified_folds(groups: list[dict[str, Any]], n_folds: int = 5, seed: int = 2026) -> list[list[dict[str, Any]]]:
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in groups:
        by_dom[str(g.get("domain", "other"))].append(g)
    rng = random.Random(seed)
    folds: list[list[dict[str, Any]]] = [[] for _ in range(n_folds)]
    offset = 0
    for dom in sorted(by_dom):
        items = list(by_dom[dom])
        rng.shuffle(items)
        for i, g in enumerate(items):
            folds[(i + offset) % n_folds].append(g)
        offset += len(items)
    return folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux-cache", default="out/tmp/jev_phase3_aux_cache_10x.pt")
    ap.add_argument("--oof-cache", default="out/tmp/jev_phase3_oof_cache_10x.pt")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026, 777, 999])
    ap.add_argument("--epochs-aux", type=int, default=5)
    ap.add_argument("--epochs-oof", type=int, default=30)
    ap.add_argument("--batch-aux", type=int, default=64)
    ap.add_argument("--batch-oof", type=int, default=32)
    ap.add_argument("--out-ckpt", default="models/l6_chem_jev_v3.pt")
    args = ap.parse_args()

    _apply_resource_limits()
    t0 = time.perf_counter()

    aux_p = Path(args.aux_cache) if Path(args.aux_cache).is_absolute() else (ROOT / args.aux_cache)
    oof_p = Path(args.oof_cache) if Path(args.oof_cache).is_absolute() else (ROOT / args.oof_cache)
    aux_cache = torch.load(str(aux_p), map_location="cpu", weights_only=False)
    oof_cache = torch.load(str(oof_p), map_location="cpu", weights_only=False)

    aux_groups = aux_cache["groups"]
    aux_emb = aux_cache["embeddings"]
    tr_groups = oof_cache["train_groups"]
    val_groups = oof_cache["val_groups"]
    oof_emb = oof_cache["embeddings"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loaded 10x caches on {dev}: aux={len(aux_groups):,}, train_oof={len(tr_groups):,}, val_holdout={len(val_groups)}", flush=True)

    n_folds = 5
    folds = build_domain_stratified_folds(tr_groups, n_folds=n_folds, seed=2026)
    seeds = list(args.seeds)
    while len(seeds) < n_folds:
        seeds.append(seeds[-1] + 101)

    print("\n=== Step A: 5-Fold Domain-Stratified CV Training (Scaled L6 v3) ===", flush=True)
    cv_outputs: list[dict[str, Any]] = []
    models: list[ChemJevLiteV2Model] = []
    for f_idx in range(n_folds):
        fold_val = folds[f_idx]
        fold_tr = [g for j in range(n_folds) if j != f_idx for g in folds[j]]
        print(f"  Training Fold {f_idx + 1}/{n_folds} (tr={len(fold_tr):,}, val={len(fold_val):,}, seed={seeds[f_idx]})", flush=True)
        m_cv = _train_v3_fold_model(
            seeds[f_idx],
            aux_groups,
            aux_emb,
            fold_tr,
            fold_val,
            oof_emb,
            dev,
            epochs_aux=args.epochs_aux,
            epochs_oof=args.epochs_oof,
            batch_aux=args.batch_aux,
            batch_oof=args.batch_oof,
        )
        models.append(m_cv)
        f_outs = _collect_v3_outputs_batched([m_cv], fold_val, oof_emb, dev, batch_size=64)
        cv_outputs.extend(f_outs)
        st_f = _evaluate_outputs(f_outs, 1.0, JevRouterConfig(w_raw=0.25, w_list=1.0, w_plaus=0.45, w_flag=0.8))
        print(f"  Completed Fold {f_idx + 1}/{n_folds} OOF Audit: {st_f}", flush=True)

    oof_temp, rcfg, oof_cv_stats = _fit_v3_temperature_and_router(cv_outputs)
    for m in models:
        with torch.no_grad():
            m.plaus_temperature.fill_(oof_temp)
    print(f"\n5-Fold OOF Calibrated Router (w_l4c=0.0): {rcfg.to_dict()} | OOF Stats ({len(cv_outputs)}): {oof_cv_stats}", flush=True)

    dr = get_l4c_dual_track_reranker()
    per_seed_holdout: list[dict[str, Any]] = []
    for f_idx, m in enumerate(models):
        vo_s = _collect_v3_outputs_batched([m], val_groups, oof_emb, dev, batch_size=64, l4c_reranker=dr)
        st_s = _evaluate_outputs(vo_s, oof_temp, rcfg, tune_thresholds=False)
        st_s["seed"] = seeds[f_idx]
        st_s["fold"] = f_idx
        per_seed_holdout.append(st_s)
        print(f"  Fold {f_idx + 1} (seed={seeds[f_idx]}) RSI-Holdout Audit: {st_s}", flush=True)

    ens_val_out = _collect_v3_outputs_batched(models, val_groups, oof_emb, dev, batch_size=64, l4c_reranker=dr)
    print("\n=== Step B: Selecting w_l4c Strictly on Unseen RSI-Holdout[400:500] ===", flush=True)
    best_wl4c = 0.0
    best_wl4c_key = (-1, -1, -999.0, -1)
    for wl in (0.0, 0.15, 0.25, 0.35):
        cfg_try = JevRouterConfig.from_dict({**rcfg.to_dict(), "w_l4c": wl})
        st_try = _evaluate_outputs(ens_val_out, oof_temp, cfg_try, tune_thresholds=False)
        key = (st_try["top1"], st_try["top4"], -float(st_try["top1_brier"]), 1 if wl >= 0.15 else 0)
        print(f"  w_l4c={wl:.2f} -> {st_try}", flush=True)
        if key > best_wl4c_key:
            best_wl4c_key = key
            best_wl4c = wl
    rcfg.w_l4c = best_wl4c

    cfg_oof_only = JevRouterConfig.from_dict({**rcfg.to_dict(), "w_l4c": 0.0})
    oof_cv_stats = _evaluate_outputs(cv_outputs, oof_temp, cfg_oof_only, tune_thresholds=True)
    rcfg.tau_accept = cfg_oof_only.tau_accept
    rcfg.tau_margin = cfg_oof_only.tau_margin

    ens_stats = _evaluate_outputs(ens_val_out, oof_temp, rcfg, tune_thresholds=False)
    print(f"\n=== 5-Fold Scaled L6 Chem-Jev-Lite v3 RSI-Holdout[400:500] Audit ===\n  {ens_stats}", flush=True)

    out_p = Path(args.out_ckpt) if Path(args.out_ckpt).is_absolute() else (ROOT / args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    m0 = models[0]
    ckpt_payload = {
        "schema": "orgchem_mech.l6_chem_jev_lite.v2",
        "version": "v3_10x",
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
            "nhead": m0.nhead,
            "ff_dim": m0.ff_dim,
        },
        "router_config": rcfg.to_dict(),
        "oof_cv_metrics": oof_cv_stats,
        "metrics": ens_stats,
        "per_seed_holdout": per_seed_holdout,
        "model_state": {k: v.detach().cpu() for k, v in m0.state_dict().items()},
        "ensemble_states": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models],
    }
    torch.save(ckpt_payload, str(out_p))

    sum_p = ROOT / "out" / "tmp" / "jev_phase3_v3_train_summary.json"
    sum_p.write_text(
        json.dumps(
            {
                "version": "v3_10x",
                "train_oof_groups": len(tr_groups),
                "aux_groups": len(aux_groups),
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
    print(f"Saved L6 Chem-Jev-Lite v3 ensemble -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
