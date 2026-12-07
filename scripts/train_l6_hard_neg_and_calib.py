"""Train OOF Hard-Negative L6 Reranker & Per-Family Hierarchical Calibrator (#8 & #9).

Strictly zero-leakage (#15):
  - Excludes ALL canonical reaction keys, substrate keys, and sealed IDs from
    Tier-2 Dev splits (`blind_test_300`, `blind_suite_b/c/d/e`,
    `blind_suite_c_fukuyama_120_with_cond`, `nl_cond_bench`) AND Tier-3
    `data/splits/sealed_vault_v2/*.jsonl`.
  - Collects candidate pools from Tier-1 OOF multi-domain reactions + unsealed
    Fukuyama mechanisms via the current Phase-2 + #13 pipeline (`ORGCHEM_L6_FAMILY_CALIB=off`).
  - Optimizes hard-negative weighted pairwise+listwise ranking loss and
    empirical-Bayes shrunk per-family calibration using 5-fold OOF CV.

Saves:
  - `models/l6_family_calibration.json`
  - `data/rsi_logs/train_l6_hard_neg_calib_audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
import torch

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.elementary_beam_search import run_elementary_beam_search  # noqa: E402
from orgchem_mech.chem.forward_predictor import parse_condition_profile  # noqa: E402
from orgchem_mech.chem.l6_family_calibrator import (  # noqa: E402
    CALIB_FEATURE_NAMES,
    L6FamilyCalibrator,
    extract_l6_calibrator_features,
)
from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return (smi or "").strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _canon_key(smiles_list: list[str]) -> str:
    parts: list[str] = []
    for s in smiles_list:
        for tok in str(s).split("."):
            c = _canon(tok)
            if c:
                parts.append(c)
    return ".".join(sorted(set(parts)))


def _target_set(subs: list[str], prods: list[str]) -> set[str]:
    in_set = {_canon(s) for s in subs if s}
    out = [_canon(s) for s in prods if s]
    changed = [s for s in out if s not in in_set]
    pool = changed if changed else out
    if not pool:
        return set()

    def _h(s: str) -> int:
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 0

    mh = max(_h(s) for s in pool)
    return {s for s in pool if _h(s) >= max(1, mh - 2)}


def _compose_condition_input(row: dict[str, Any]) -> str:
    reags = [str(s).strip() for s in row.get("reagent_smiles", []) if s]
    cond_txt = str(row.get("conditions") or "").strip()
    if not cond_txt:
        return ".".join(reags)
    if not reags:
        return cond_txt
    missing = [r for r in reags if r not in cond_txt and _canon(r) not in cond_txt]
    if not missing:
        return cond_txt
    return f"{'.'.join(missing)}; {cond_txt}"


def _bp_matches(bp: Any, targets: set[str], in_set: set[str]) -> bool:
    pm = _canon(getattr(bp, "major_product_smiles", "") or "")
    if pm in targets:
        return True
    all_p = getattr(bp, "all_product_smiles", "") or ""
    for tok in str(all_p).split("."):
        ct = _canon(tok)
        if ct and ct not in in_set and ct in targets:
            return True
    return False


def _build_forbidden_sets() -> tuple[set[str], set[str], set[str], set[str]]:
    splits_dir = ROOT / "data" / "splits"
    tier2_files = [
        splits_dir / "blind_test_300.jsonl",
        splits_dir / "blind_suite_b_human_150.jsonl",
        splits_dir / "blind_suite_c_fukuyama_120.jsonl",
        splits_dir / "blind_suite_c_fukuyama_120_with_cond.jsonl",
        splits_dir / "blind_suite_d_ome_200.jsonl",
        splits_dir / "blind_suite_e_synepd_150.jsonl",
        splits_dir / "nl_cond_bench.jsonl",
    ]
    tier3_files = sorted((splits_dir / "sealed_vault_v2").glob("*.jsonl"))

    tier2_sub_keys: set[str] = set()
    tier3_sub_keys: set[str] = set()
    forb_fuk_ids: set[str] = set()
    forb_rxn_keys: set[str] = set()

    for is_t3, paths in ((False, tier2_files), (True, tier3_files)):
        for p in paths:
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                rid = str(row.get("id") or "")
                if rid.startswith("BLIND_C_"):
                    forb_fuk_ids.add(rid.replace("BLIND_C_", ""))
                if rid.startswith("VAULT_V3_FUK_"):
                    forb_fuk_ids.add(rid.replace("VAULT_V3_FUK_", ""))
                subs = [str(s) for s in (row.get("substrate_smiles") or []) if s]
                tgts = [str(s) for s in (row.get("answer_product_smiles") or []) if s]
                sk = _canon_key(subs)
                if sk:
                    (tier3_sub_keys if is_t3 else tier2_sub_keys).add(sk)
                    tk = _canon_key(tgts)
                    forb_rxn_keys.add(f"{sk}>>{tk}")
    return tier2_sub_keys, tier3_sub_keys, forb_rxn_keys, forb_fuk_ids


def _load_oof_reactions(
    *,
    per_domain_cap: dict[str, int],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    tier2_sk, tier3_sk, forb_rxn, forb_fuk_ids = _build_forbidden_sets()
    forb_all_sk = tier2_sk | tier3_sk
    audit = {"skipped_tier2_or_tier3_overlap": 0, "tier2_overlap_final": 0, "tier3_overlap_final": 0}

    rows: list[dict[str, Any]] = []
    seen_rxn_keys: set[str] = set()

    # 1. Unsealed Fukuyama mechanisms (high value multi-step with conditions)
    fuk_dir = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms"
    if fuk_dir.exists():
        fuk_candidates: list[dict[str, Any]] = []
        for mdir in sorted(fuk_dir.iterdir()):
            if not mdir.is_dir():
                continue
            if mdir.name in forb_fuk_ids:
                audit["skipped_tier2_or_tier3_overlap"] += 1
                continue
            mp = mdir / "mapped_rxn.json"
            mep = mdir / "mechanism.json"
            if not mp.exists() or not mep.exists():
                continue
            m_obj = json.loads(mp.read_text(encoding="utf-8"))
            mech_obj = json.loads(mep.read_text(encoding="utf-8"))
            steps = m_obj.get("mechanism_rxn") or []
            if not steps:
                continue
            step0_lhs = str(steps[0].get("rxn_smiles") or "").split(">>", 1)[0]
            last_rhs = str(steps[-1].get("rxn_smiles") or "").split(">>")[-1]
            subs = [s.strip() for s in step0_lhs.split(".") if s.strip()]
            prods = [s.strip() for s in last_rhs.split(".") if s.strip()]
            sk = _canon_key(subs)
            tk = _canon_key(prods)
            rk = f"{sk}>>{tk}"
            if not sk or not tk or sk in forb_all_sk or rk in forb_rxn or rk in seen_rxn_keys:
                audit["skipped_tier2_or_tier3_overlap"] += 1
                continue

            cond_parts: list[str] = []
            for rxn in mech_obj.get("reactions") or []:
                for c in rxn.get("conditions") or []:
                    t = str(c.get("text", "")).strip()
                    if t and t not in cond_parts:
                        cond_parts.append(t)
            cond_str = ", ".join(cond_parts)
            seen_rxn_keys.add(rk)
            fuk_candidates.append(
                {
                    "id": f"OOF_FUK_{mdir.name}",
                    "domain": "fukuyama",
                    "substrate_smiles": subs,
                    "reagent_smiles": [],
                    "conditions": cond_str,
                    "answer_product_smiles": prods,
                    "sub_key": sk,
                }
            )
        rows.extend(fuk_candidates[: per_domain_cap.get("fukuyama", 150)])

    # 2. Stratified sample from Tier-1 `jev_10x_oof_pool.jsonl`
    oof_path = ROOT / "data" / "splits" / "jev_10x_oof_pool.jsonl"
    if oof_path.exists():
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for line in oof_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            dom = str(r.get("domain") or "uspto").lower()
            if dom not in per_domain_cap:
                continue
            subs = [str(s) for s in (r.get("substrate_smiles") or []) if s]
            tgts = [str(s) for s in (r.get("answer_product_smiles") or []) if s]
            sk = _canon_key(subs)
            tk = _canon_key(tgts)
            rk = f"{sk}>>{tk}"
            if not sk or not tk or sk in forb_all_sk or rk in forb_rxn or rk in seen_rxn_keys:
                audit["skipped_tier2_or_tier3_overlap"] += 1
                continue
            seen_rxn_keys.add(rk)
            r["sub_key"] = sk
            by_dom[dom].append(r)

        rng = random.Random(seed)
        for dom in ("uspto", "human", "ome", "synepd"):
            cap = per_domain_cap.get(dom, 0)
            pool = by_dom.get(dom, [])
            rng.shuffle(pool)
            rows.extend(pool[:cap])

    # Explicit final zero-leakage assertion
    for r in rows:
        if r["sub_key"] in tier2_sk:
            audit["tier2_overlap_final"] += 1
        if r["sub_key"] in tier3_sk:
            audit["tier3_overlap_final"] += 1
    assert audit["tier2_overlap_final"] == 0, "Tier-2 leakage detected!"
    assert audit["tier3_overlap_final"] == 0, "Tier-3 leakage detected!"
    return rows, audit


def _collect_oof_pool(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from orgchem_mech.chem.l5_macro_transformer import get_l5_macro_predictor
    from orgchem_mech.chem.l6_chem_jev_lite import get_l6_chem_jev_lite

    os.environ["ORGCHEM_L6_FAMILY_CALIB"] = "off"
    l5_bundle = get_l5_macro_predictor()
    l6_bundle = get_l6_chem_jev_lite()
    assert l5_bundle is not None, "L5 Macro Transformer failed to load for OOF collection!"
    assert l6_bundle is not None, "L6 Chem-Jev-Lite failed to load for OOF collection!"
    print(f"Pre-warmed models: L5 device={l5_bundle[2]}, L6 device={l6_bundle[2]}", flush=True)

    groups: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with suppress_rdkit_warnings():
        for i, row in enumerate(rows, start=1):
            if i % 40 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            subs = [str(s).strip() for s in row.get("substrate_smiles", []) if s]
            cond_str = _compose_condition_input(row)
            targets = _target_set(subs, row.get("answer_product_smiles", []))
            if not subs or not targets:
                continue
            in_set = {_canon(s) for s in subs if s}

            cond_prof = parse_condition_profile(cond_str)
            parsed_res = deterministic_condition_parse(cond_str, ".".join(subs))
            parsed_dict = parsed_res.to_dict()
            eff_reag = parsed_res.l5_reagent_smiles or cond_str

            bps = run_elementary_beam_search(
                subs,
                eff_reag,
                beam_width=6,
                max_depth=6,
                max_results=18,
                parsed_cond_json=parsed_dict,
            )
            if len(bps) < 2:
                continue

            base_comb = np.array([float(getattr(bp, "total_score", 0.0)) for bp in bps], dtype=np.float32)
            plaus_probs = np.array([float(getattr(bp, "jev_plausibility", 0.5)) for bp in bps], dtype=np.float32)
            det_counts = np.array([float(len(getattr(bp, "macro_audit_flags", []) or [])) for bp in bps], dtype=np.float32)
            feats = extract_l6_calibrator_features(bps, base_comb, plaus_probs, None, det_counts)

            is_target = [1 if _bp_matches(bp, targets, in_set) else 0 for bp in bps]
            pos_rank = -1
            for r_idx, y in enumerate(is_target):
                if y == 1:
                    pos_rank = r_idx
                    break

            try:
                from orgchem_mech.chem.reaction_family_router import classify_reaction_families

                fw_pairs = classify_reaction_families(subs, eff_reag, parsed_dict)
            except Exception:
                fw_pairs = [(str(getattr(bps[0], "routed_family", "other") or "other"), 1.0)]

            routed_fam = str(getattr(bps[0], "routed_family", "") or (fw_pairs[0][0] if fw_pairs else "other"))
            groups.append(
                {
                    "id": str(row.get("id") or f"oof_{i}"),
                    "domain": str(row.get("domain") or "uspto").lower(),
                    "routed_family": routed_fam,
                    "family_weights": [[str(k), float(v)] for k, v in fw_pairs],
                    "base_comb": [round(float(v), 5) for v in base_comb.tolist()],
                    "plaus_probs": [round(float(v), 5) for v in plaus_probs.tolist()],
                    "features": [[round(float(x), 5) for x in vec] for vec in feats.tolist()],
                    "is_target": is_target,
                    "pos_rank": pos_rank,
                }
            )
            if i % 50 == 0 or i == len(rows):
                el = time.perf_counter() - t0
                hits = sum(1 for g in groups if g["pos_rank"] >= 0)
                print(
                    f"[collect {i}/{len(rows)}] groups={len(groups)} hits={hits} "
                    f"hard_negs={sum(1 for g in groups if g['pos_rank'] >= 1)} ({el:.1f}s)",
                    flush=True,
                )
    return groups


def _compute_group_metrics(scores_list: list[np.ndarray], probs_list: list[np.ndarray], labels_list: list[list[int]]) -> dict[str, float]:
    n = max(1, len(labels_list))
    t1 = 0
    t4 = 0
    pool = 0
    hard_rec = 0
    top1_probs: list[float] = []
    top1_hits: list[float] = []

    for sc, pr, ys in zip(scores_list, probs_list, labels_list):
        order = np.argsort(-sc)
        y_ord = [ys[int(j)] for j in order]
        hit1 = 1.0 if y_ord and y_ord[0] == 1 else 0.0
        hit4 = 1 if any(y == 1 for y in y_ord[:4]) else 0
        hitp = 1 if any(y == 1 for y in ys) else 0
        t1 += int(hit1)
        t4 += hit4
        pool += hitp
        if hit1 > 0.5 and ys[0] == 0:
            hard_rec += 1
        top1_probs.append(float(pr[int(order[0])]))
        top1_hits.append(hit1)

    p_arr = np.asarray(top1_probs, dtype=np.float64)
    y_arr = np.asarray(top1_hits, dtype=np.float64)
    brier = float(np.mean((p_arr - y_arr) ** 2))
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        mask = (p_arr >= lo) & (p_arr < hi if b < 9 else p_arr <= hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_arr[mask])) - float(np.mean(p_arr[mask])))

    return {
        "n": len(labels_list),
        "top1": t1,
        "top1_pct": round(100.0 * t1 / n, 2),
        "top4": t4,
        "top4_pct": round(100.0 * t4 / n, 2),
        "pool": pool,
        "hard_neg_promoted_to_top1": hard_rec,
        "top1_ece": round(ece, 4),
        "top1_brier": round(brier, 4),
    }


def _fit_delta_w(
    groups: list[dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    l2_reg: float,
    alpha_scale: float,
    max_delta: float,
    anchor_w: np.ndarray | None = None,
    l2_anchor: float = 0.0,
    steps: int = 240,
) -> np.ndarray:
    d = len(CALIB_FEATURE_NAMES)
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    if anchor_w is not None:
        w.data.copy_(torch.from_numpy(anchor_w.astype(np.float32)))
        anchor_t = torch.from_numpy(anchor_w.astype(np.float32))
    else:
        anchor_t = torch.zeros(d, dtype=torch.float32)

    valid_g: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    max_k = 0
    for g in groups:
        ys = g["is_target"]
        if not any(ys) or all(ys):
            continue
        x = (np.asarray(g["features"], dtype=np.float32) - mean) / std
        x = np.clip(x, -5.0, 5.0)
        # Never allow ranker delta to globally invert Stage-1 score itself (cols 0, 1)
        x[:, :2] = 0.0
        b = np.asarray(g["base_comb"], dtype=np.float32)
        y = np.asarray(ys, dtype=np.float32)
        pr = int(g["pos_rank"])
        gw = 2.2 if pr >= 4 else (1.6 if pr >= 1 else 1.0)
        valid_g.append((x, b, y, gw))
        if len(y) > max_k:
            max_k = len(y)

    if not valid_g:
        return anchor_t.numpy().astype(np.float32)

    n_g = len(valid_g)
    x_pad = np.zeros((n_g, max_k, d), dtype=np.float32)
    b_pad = np.zeros((n_g, max_k), dtype=np.float32)
    y_pad = np.zeros((n_g, max_k), dtype=np.float32)
    m_pad = np.zeros((n_g, max_k), dtype=bool)
    gw_arr = np.zeros(n_g, dtype=np.float32)
    for idx, (x, b, y, gw) in enumerate(valid_g):
        k_i = len(y)
        x_pad[idx, :k_i] = x
        b_pad[idx, :k_i] = b
        y_pad[idx, :k_i] = y
        m_pad[idx, :k_i] = True
        gw_arr[idx] = gw

    xt = torch.from_numpy(x_pad)
    bt = torch.from_numpy(b_pad)
    yt = torch.from_numpy(y_pad)
    mt = torch.from_numpy(m_pad)
    gwt = torch.from_numpy(gw_arr)
    gw_sum = float(gwt.sum().item())

    pos_mask = (yt > 0.5) & mt
    neg_mask = (yt <= 0.5) & mt
    pos_cnt = pos_mask.sum(dim=1).clamp(min=1.0)
    pair_valid = (pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)).float()
    pair_cnt = pair_valid.sum(dim=(1, 2)).clamp(min=1.0)
    hard_mask = (bt.unsqueeze(1) >= bt.unsqueeze(2) - 1.5).float() * pair_valid
    pair_weight = pair_valid + 1.5 * hard_mask

    opt = torch.optim.AdamW([w], lr=0.04, weight_decay=0.0)
    max_d_safe = max(0.25, float(max_delta))

    for _ in range(steps):
        opt.zero_grad()
        raw_d = float(alpha_scale) * torch.matmul(xt, w)
        delta = float(max_delta) * torch.tanh(raw_d / max_d_safe)
        sc = bt + delta
        sc_masked = sc.masked_fill(~mt, -1e9)
        log_sm = torch.log_softmax(sc_masked, dim=1)
        list_loss = -(log_sm * pos_mask.float()).sum(dim=1) / pos_cnt

        diff = sc.unsqueeze(2) - sc.unsqueeze(1)
        pw = torch.nn.functional.softplus(-diff) * pair_weight
        pair_loss = pw.sum(dim=(1, 2)) / pair_cnt

        grp_loss = (gwt * (0.50 * list_loss + 0.50 * pair_loss)).sum() / max(1.0, gw_sum)
        loss = grp_loss + float(l2_reg) * torch.mean(w ** 2)
        if l2_anchor > 0.0:
            loss = loss + float(l2_anchor) * torch.mean((w - anchor_t) ** 2)
        loss.backward()
        opt.step()

    w_out = w.detach().numpy().astype(np.float32)
    w_out[:2] = 0.0
    return w_out


def _fit_temp_bias(
    scores_list: list[np.ndarray],
    labels_list: list[list[int]],
    plaus_list: list[np.ndarray] | None = None,
    *,
    init_temp: float = 1.0,
    init_bias: float = 0.0,
) -> tuple[float, float]:
    """Fit global or family `(temp, bias)` minimizing Top-1 probability NLL/BCE anchored on Stage-1 plausibility."""
    if len(scores_list) < 5:
        return float(init_temp), float(init_bias)

    m_cnt = len(scores_list)
    max_k = max(len(s) for s in scores_list)
    s_pad = np.full((m_cnt, max_k), -1e9, dtype=np.float32)
    top0_idx = np.zeros(m_cnt, dtype=np.int64)
    logit_p0_arr = np.zeros(m_cnt, dtype=np.float32)
    is_multi = np.zeros(m_cnt, dtype=np.float32)
    y_top1 = np.zeros(m_cnt, dtype=np.float32)

    for i, (s, ys) in enumerate(zip(scores_list, labels_list)):
        k_i = len(s)
        s_pad[i, :k_i] = s
        idx0 = int(np.argmax(s))
        top0_idx[i] = idx0
        if plaus_list is not None and i < len(plaus_list) and idx0 < len(plaus_list[i]):
            p_raw = float(np.clip(plaus_list[i][idx0], 0.01, 0.99))
        else:
            p_raw = 0.5
        logit_p0_arr[i] = float(np.log(p_raw / (1.0 - p_raw)))
        is_multi[i] = 1.0 if k_i >= 2 else 0.0
        y_top1[i] = float(ys[idx0])

    s_t = torch.from_numpy(s_pad)
    top0_t = torch.from_numpy(top0_idx).unsqueeze(1)
    logit_t = torch.from_numpy(logit_p0_arr)
    multi_t = torch.from_numpy(is_multi)
    y_t = torch.from_numpy(y_top1)

    log_t = torch.tensor(float(np.log(max(0.25, init_temp))), dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(float(init_bias), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([log_t, bias], lr=0.04)

    for _ in range(150):
        opt.zero_grad()
        temp = torch.clamp(torch.exp(log_t), 0.35, 3.0)
        cal_sig = torch.sigmoid((logit_t / temp) + bias)
        sm_all = torch.softmax(s_t / torch.clamp(temp, min=0.5), dim=1)
        sm_p = torch.gather(sm_all, 1, top0_t).squeeze(1)
        p_multi = torch.clamp(0.85 * cal_sig + 0.15 * sm_p, 0.01, 0.99)
        p_single = torch.clamp(cal_sig, 0.01, 0.99)
        p_vec = multi_t * p_multi + (1.0 - multi_t) * p_single
        bce = torch.nn.functional.binary_cross_entropy(p_vec, y_t)
        reg = 0.015 * ((log_t ** 2) + (bias ** 2))
        (bce + reg).backward()
        opt.step()

    with torch.no_grad():
        t_out = float(torch.clamp(torch.exp(log_t), 0.35, 3.0).item())
        b_out = float(torch.clamp(bias, -2.5, 2.5).item())
    return round(t_out, 4), round(b_out, 4)


def _apply_score(base_comb: np.ndarray, feats: np.ndarray, mean: np.ndarray, std: np.ndarray, w: np.ndarray, alpha_scale: float, max_delta: float) -> np.ndarray:
    x = np.clip((feats - mean) / std, -5.0, 5.0)
    delta = np.clip(float(alpha_scale) * (x @ w), -float(max_delta), float(max_delta))
    return (base_comb + delta).astype(np.float32)


def _prob_from_scores(sc: np.ndarray, plaus_p: np.ndarray, temp: float, bias: float) -> np.ndarray:
    t = max(0.25, float(temp))
    p_c = np.clip(np.asarray(plaus_p, dtype=np.float32), 0.01, 0.99)
    logit_p = np.log(p_c / (1.0 - p_c))
    cal_sig = 1.0 / (1.0 + np.exp(-np.clip((logit_p / t) + bias, -25.0, 25.0)))
    if len(sc) >= 2:
        xm = sc - float(np.max(sc))
        ex = np.exp(np.clip(xm / max(0.5, t), -40.0, 40.0))
        sm_p = ex / max(1e-12, float(np.sum(ex)))
        return np.clip(0.85 * cal_sig + 0.15 * sm_p, 0.01, 0.99).astype(np.float32)
    return np.clip(cal_sig, 0.01, 0.99).astype(np.float32)


def _build_stratified_folds(groups: list[dict[str, Any]], k: int = 5) -> list[int]:
    buckets: dict[tuple[str, bool], list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        buckets[(g["domain"], g["pos_rank"] >= 0)].append(idx)
    folds = [0] * len(groups)
    rng = random.Random(20261202)
    for _, idxs in sorted(buckets.items()):
        rng.shuffle(idxs)
        for j, idx in enumerate(idxs):
            folds[idx] = j % k
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OOF Hard-Negative L6 & Per-Family Calibrator (#8 & #9)")
    parser.add_argument("--cache", type=str, default="out/tmp/l6_phase3_oof_pool.json")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--shrinkage-lambda", type=float, default=12.0)
    args = parser.parse_args()

    cache_path = ROOT / args.cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rows, leak_audit = _load_oof_reactions(
        per_domain_cap={"fukuyama": 115, "uspto": 80, "human": 75, "ome": 75, "synepd": 75},
        seed=42,
    )
    print(f"Loaded {len(rows)} strictly isolated Tier-1 OOF reactions (audit={leak_audit})", flush=True)

    if args.reuse_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        groups = cached["groups"]
        print(f"Reused {len(groups)} cached OOF groups from {cache_path}", flush=True)
    else:
        groups = _collect_oof_pool(rows)
        l5_nz = sum(1 for g in groups if any(x[3] > 0.0 for x in g["features"]))
        assert l5_nz > len(groups) * 0.5, f"Dead L5 signal in collected OOF pool: {l5_nz}/{len(groups)}"
        cache_path.write_text(json.dumps({"leak_audit": leak_audit, "groups": groups}, ensure_ascii=False), encoding="utf-8")
        print(f"Saved OOF candidate pool ({len(groups)} groups, l5_nonzero={l5_nz}) -> {cache_path}", flush=True)

    hit_groups = sum(1 for g in groups if g["pos_rank"] >= 0)
    print(f"OOF summary: groups={len(groups)}, pool_hits={hit_groups} ({100.0*hit_groups/max(1,len(groups)):.1f}%)", flush=True)
    assert hit_groups >= 180, f"Insufficient OOF hit groups: {hit_groups}"

    folds = _build_stratified_folds(groups, k=5)
    base_scores_all = [np.asarray(g["base_comb"], dtype=np.float32) for g in groups]
    base_probs_all = [np.asarray(g["plaus_probs"], dtype=np.float32) for g in groups]
    labels_all = [g["is_target"] for g in groups]
    base_metrics = _compute_group_metrics(base_scores_all, base_probs_all, labels_all)
    print(f"Baseline OOF: {base_metrics}", flush=True)

    # Grid search global hyperparameters via 5-fold OOF CV
    grid = [
        (l2_reg, alpha_s, max_d)
        for l2_reg in (2.0, 6.0, 15.0)
        for alpha_s in (0.05, 0.12, 0.22, 0.35)
        for max_d in (0.6, 1.2, 1.8)
    ]

    best_cfg: tuple[float, float, float] = (6.0, 0.12, 1.2)
    best_obj = -1e9
    best_global_cv: dict[str, Any] = {}

    for l2_reg, alpha_s, max_d in grid:
        oof_scores: list[np.ndarray] = [np.zeros(1) for _ in groups]
        oof_probs: list[np.ndarray] = [np.zeros(1) for _ in groups]
        for f in range(5):
            tr_idx = [i for i, fi in enumerate(folds) if fi != f]
            va_idx = [i for i, fi in enumerate(folds) if fi == f]
            tr_feats = np.concatenate([np.asarray(groups[i]["features"], dtype=np.float32) for i in tr_idx], axis=0)
            mean = np.mean(tr_feats, axis=0)
            std = np.maximum(np.std(tr_feats, axis=0), 1e-4)

            w = _fit_delta_w(
                [groups[i] for i in tr_idx],
                mean,
                std,
                l2_reg=l2_reg,
                alpha_scale=alpha_s,
                max_delta=max_d,
            )
            tr_sc = [
                _apply_score(
                    np.asarray(groups[i]["base_comb"], dtype=np.float32),
                    np.asarray(groups[i]["features"], dtype=np.float32),
                    mean,
                    std,
                    w,
                    alpha_s,
                    max_d,
                )
                for i in tr_idx
            ]
            tr_pl = [np.asarray(groups[i]["plaus_probs"], dtype=np.float32) for i in tr_idx]
            gt, gb = _fit_temp_bias(tr_sc, [groups[i]["is_target"] for i in tr_idx], tr_pl)
            for i in va_idx:
                sc_i = _apply_score(
                    np.asarray(groups[i]["base_comb"], dtype=np.float32),
                    np.asarray(groups[i]["features"], dtype=np.float32),
                    mean,
                    std,
                    w,
                    alpha_s,
                    max_d,
                )
                oof_scores[i] = sc_i
                oof_probs[i] = _prob_from_scores(sc_i, np.asarray(groups[i]["plaus_probs"], dtype=np.float32), gt, gb)

        m = _compute_group_metrics(oof_scores, oof_probs, labels_all)
        safety_ok = (m["top1"] >= base_metrics["top1"]) and (m["top4"] >= base_metrics["top4"])
        obj = (m["top1"] + 0.5 * m["top4"] - 5.0 * m["top1_ece"]) + (1000.0 if safety_ok else 0.0)
        # Mild preference for conservative alpha_s & stronger regularization on ties
        obj -= 0.05 * alpha_s - 0.002 * l2_reg
        if obj > best_obj:
            best_obj = obj
            best_cfg = (l2_reg, alpha_s, max_d)
            best_global_cv = m

    print(f"Best OOF CV global config (l2, alpha, max_d)={best_cfg} -> {best_global_cv}", flush=True)

    # Evaluate 5-fold OOF CV with Per-Family Hierarchical Calibration (#9)
    l2_opt, alpha_opt, max_d_opt = best_cfg
    lam = float(args.shrinkage_lambda)

    def _fit_bundle(
        train_groups: list[dict[str, Any]],
        use_fam_delta_w: bool,
        use_family_params: bool = True,
    ) -> L6FamilyCalibrator:
        tr_feats = np.concatenate([np.asarray(g["features"], dtype=np.float32) for g in train_groups], axis=0)
        mean = np.mean(tr_feats, axis=0)
        std = np.maximum(np.std(tr_feats, axis=0), 1e-4)

        g_w = _fit_delta_w(
            train_groups,
            mean,
            std,
            l2_reg=l2_opt,
            alpha_scale=alpha_opt,
            max_delta=max_d_opt,
        )
        tr_sc = [
            _apply_score(
                np.asarray(g["base_comb"], dtype=np.float32),
                np.asarray(g["features"], dtype=np.float32),
                mean,
                std,
                g_w,
                alpha_opt,
                max_d_opt,
            )
            for g in train_groups
        ]
        g_t, g_b = _fit_temp_bias(
            tr_sc,
            [g["is_target"] for g in train_groups],
            [np.asarray(g["plaus_probs"], dtype=np.float32) for g in train_groups],
        )

        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in train_groups:
            by_fam[g["routed_family"]].append(g)

        fam_params: dict[str, dict[str, Any]] = {}
        if use_family_params:
            for fam, fgroups in sorted(by_fam.items()):
                n_f = len(fgroups)
                if n_f < 25:
                    continue
                shrink_w = float(n_f) / (float(n_f) + lam)
                if use_fam_delta_w and sum(1 for g in fgroups if g["pos_rank"] >= 0) >= 8:
                    f_w_raw = _fit_delta_w(
                        fgroups,
                        mean,
                        std,
                        l2_reg=l2_opt,
                        alpha_scale=alpha_opt,
                        max_delta=max_d_opt,
                        anchor_w=g_w,
                        l2_anchor=8.0,
                        steps=160,
                    )
                    f_w = shrink_w * f_w_raw + (1.0 - shrink_w) * g_w
                else:
                    f_w = g_w.copy()

                f_sc = [
                    _apply_score(
                        np.asarray(g["base_comb"], dtype=np.float32),
                        np.asarray(g["features"], dtype=np.float32),
                        mean,
                        std,
                        f_w,
                        alpha_opt,
                        max_d_opt,
                    )
                    for g in fgroups
                ]
                f_t_raw, f_b_raw = _fit_temp_bias(
                    f_sc,
                    [g["is_target"] for g in fgroups],
                    [np.asarray(g["plaus_probs"], dtype=np.float32) for g in fgroups],
                    init_temp=g_t,
                    init_bias=g_b,
                )
                f_t = shrink_w * f_t_raw + (1.0 - shrink_w) * g_t
                f_b = shrink_w * f_b_raw + (1.0 - shrink_w) * g_b
                fam_params[fam] = {
                    "n": n_f,
                    "shrink_w": round(shrink_w, 4),
                    "delta_w": [round(float(v), 5) for v in f_w.tolist()],
                    "temp": round(float(f_t), 4),
                    "bias": round(float(f_b), 4),
                }

        return L6FamilyCalibrator(
            feature_mean=[round(float(v), 5) for v in mean.tolist()],
            feature_std=[round(float(v), 5) for v in std.tolist()],
            global_delta_w=[round(float(v), 5) for v in g_w.tolist()],
            global_temp=g_t,
            global_bias=g_b,
            alpha_scale=alpha_opt,
            max_delta=max_d_opt,
            shrinkage_lambda=lam,
            family_params=fam_params,
        )

    cv_results: dict[str, dict[str, Any]] = {}
    for variant_name, use_fw, use_fp in (
        ("global_only", False, False),
        ("hier_cal_only", False, True),
        ("hier_full", True, True),
    ):
        oof_sc: list[np.ndarray] = [np.zeros(1) for _ in groups]
        oof_pr: list[np.ndarray] = [np.zeros(1) for _ in groups]
        for f in range(5):
            tr_g = [groups[i] for i, fi in enumerate(folds) if fi != f]
            va_idx = [i for i, fi in enumerate(folds) if fi == f]
            cal_f = _fit_bundle(tr_g, use_fam_delta_w=use_fw, use_family_params=use_fp)
            for i in va_idx:
                g = groups[i]
                sc_i, pr_i = cal_f.calibrate_group(
                    np.asarray(g["base_comb"], dtype=np.float32),
                    np.asarray(g["features"], dtype=np.float32),
                    family_weights=g["family_weights"],
                )
                oof_sc[i] = sc_i
                oof_pr[i] = pr_i
        cv_results[variant_name] = _compute_group_metrics(oof_sc, oof_pr, labels_all)
        print(f"OOF CV [{variant_name}]: {cv_results[variant_name]}", flush=True)

    # Pick a hierarchical variant ONLY if it matches/beats global ranking AND does not worsen ECE
    global_ref = cv_results["global_only"]
    global_rank_obj = global_ref["top1"] + 0.5 * global_ref["top4"]
    chosen_key = "global_only"
    best_hier_score = -1e9
    for cand_key in ("hier_cal_only", "hier_full"):
        cm = cv_results[cand_key]
        rank_ok = (cm["top1"] >= global_ref["top1"]) and ((cm["top1"] + 0.5 * cm["top4"]) >= global_rank_obj)
        ece_ok = cm["top1_ece"] <= global_ref["top1_ece"] + 1e-4
        if rank_ok and ece_ok:
            score_v = cm["top1"] + 0.5 * cm["top4"] - 5.0 * cm["top1_ece"]
            if score_v > best_hier_score:
                best_hier_score = score_v
                chosen_key = cand_key

    chosen_use_fw = chosen_key == "hier_full"
    chosen_use_fp = chosen_key != "global_only"
    final_cal = _fit_bundle(groups, use_fam_delta_w=chosen_use_fw, use_family_params=chosen_use_fp)
    final_cal.metadata = {
        "chosen_variant": chosen_key,
        "selected_hyperparams": {"l2_reg": l2_opt, "alpha_scale": alpha_opt, "max_delta": max_d_opt, "shrinkage_lambda": lam},
        "oof_groups": len(groups),
        "oof_hits": hit_groups,
        "leak_audit": leak_audit,
        "oof_cv_baseline": base_metrics,
        "oof_cv_global": best_global_cv,
        "oof_cv_hier": cv_results[chosen_key],
    }

    out_model = ROOT / "models" / "l6_family_calibration.json"
    final_cal.save(out_model)

    out_audit = ROOT / "data" / "rsi_logs" / "train_l6_hard_neg_calib_audit.json"
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "leak_audit": leak_audit,
                "domain_counts": dict(Counter(g["domain"] for g in groups)),
                "family_counts": dict(Counter(g["routed_family"] for g in groups)),
                "oof_cv_baseline": base_metrics,
                "oof_cv_global": best_global_cv,
                "oof_cv_variants": cv_results,
                "chosen_variant": chosen_key,
                "feature_weights_global": dict(zip(CALIB_FEATURE_NAMES, final_cal.global_delta_w)),
                "family_params_summary": {
                    k: {"n": v["n"], "shrink_w": v["shrink_w"], "temp": v["temp"], "bias": v["bias"]}
                    for k, v in final_cal.family_params.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved model -> {out_model}")
    print(f"Saved audit -> {out_audit}")


if __name__ == "__main__":
    main()
