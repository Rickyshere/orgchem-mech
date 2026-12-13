"""Train Tier-1 Zero-Leakage CGR-BiBE-ESM Contrastive Arbiter & Bond-Transition Prior.

Strictly obeys 3-Tier Split Isolation (AGENTS.md Rule 3):
  - Excludes ALL canonical substrate keys, reaction keys, and Fukuyama IDs from
    Tier-2 Dev splits (`blind_test_300`, `blind_suite_b/c/d/e`,
    `blind_suite_c_fukuyama_120_with_cond`, `nl_cond_bench`) AND Tier-3
    `data/splits/sealed_vault_v2/*.jsonl`.
  - Stage 1: Mines Tier-1 CGR bond-transition log-odds from `mech_uspto_31k_train`
    (grouped trajectories) and `pmechdb_elem_train`.
  - Stage 2: Collects Tier-1 OOF candidate pools with `ORGCHEM_BIBE_UNFOLD=1` and
    `ORGCHEM_CGR_BIBE_ARBITER=off`, caching raw pools to `out/tmp/cgr_bibe_tier1_oof_cache.json`.
  - Stage 3: Evaluates 5-fold grouped OOF CV with strict kill-switch (`AGENTS.md` Rule 5):
    retains positive weights ONLY if OOF Top-1 improves (`net_top1_gain > 0`) and
    `top1_ece` does not regress (`<= baseline_ece + 0.002`).

Outputs:
  - `models/cgr_bibe_esm_arbiter.json`
  - `data/rsi_logs/train_cgr_bibe_esm_audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.cgr_bidirectional_be import reconstruct_unmapped_cgr  # noqa: E402
from orgchem_mech.chem.elementary_beam_search import run_elementary_beam_search  # noqa: E402
from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse  # noqa: E402
from orgchem_mech.chem.quantum_energetic_span_arbiter import (  # noqa: E402
    ARB_FEATURE_NAMES,
    CGRBiBEESMArbiter,
    bond_transition_signature,
)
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


def _mine_tier1_cgr_priors(
    forb_all_sk: set[str],
    forb_rxn: set[str],
    *,
    max_uspto_traj: int = 1200,
    max_pmech: int = 800,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, int]]:
    import pyarrow.parquet as pq

    sig_counts: Counter[str] = Counter()
    stats = {"traj_mined": 0, "elem_mined": 0, "skipped_leak": 0}
    rng = random.Random(seed)

    uspto_pq = ROOT / "data" / "external" / "open_100k" / "mech_uspto_31k_train.parquet"
    if uspto_pq.exists():
        tbl = pq.read_table(
            str(uspto_pq),
            columns=["rxn_idx", "step_idx_forward", "elem_reac_min", "rxn_prod_min"],
        )
        traj_map: dict[str, tuple[str, str]] = {}
        for i in range(tbl.num_rows):
            sv = tbl["step_idx_forward"][i].as_py()
            if sv is None or int(sv) != 0:
                continue
            ridx = str(tbl["rxn_idx"][i].as_py() or "")
            reac = str(tbl["elem_reac_min"][i].as_py() or "")
            prod = str(tbl["rxn_prod_min"][i].as_py() or "")
            if ridx and reac and prod and ridx not in traj_map:
                traj_map[ridx] = (reac, prod)
        keys = list(traj_map.keys())
        rng.shuffle(keys)
        for ridx in keys[: max_uspto_traj * 2]:
            if stats["traj_mined"] >= max_uspto_traj:
                break
            reac, prod = traj_map[ridx]
            subs = [s.strip() for s in reac.split(".") if s.strip()]
            prods = [s.strip() for s in prod.split(".") if s.strip()]
            sk, tk = _canon_key(subs), _canon_key(prods)
            if not sk or not tk or sk in forb_all_sk or f"{sk}>>{tk}" in forb_rxn:
                stats["skipped_leak"] += 1
                continue
            cands_p = _target_set(subs, prods)
            if not cands_p:
                continue
            cgr = reconstruct_unmapped_cgr(subs, "", max(cands_p, key=len))
            if cgr.broken_bonds or cgr.formed_bonds:
                sig_counts[bond_transition_signature(cgr)] += 1
                stats["traj_mined"] += 1

    pmech_pq = ROOT / "data" / "external" / "open_100k" / "pmechdb_elem_train.parquet"
    if pmech_pq.exists():
        tbl = pq.read_table(str(pmech_pq), columns=["elem_reac_min", "elem_prod_min"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        for i in idxs[: max_pmech * 2]:
            if stats["elem_mined"] >= max_pmech:
                break
            reac = str(tbl["elem_reac_min"][i].as_py() or "")
            prod = str(tbl["elem_prod_min"][i].as_py() or "")
            subs = [s.strip() for s in reac.split(".") if s.strip()]
            prods = [s.strip() for s in prod.split(".") if s.strip()]
            sk, tk = _canon_key(subs), _canon_key(prods)
            if not sk or not tk or sk in forb_all_sk or f"{sk}>>{tk}" in forb_rxn:
                stats["skipped_leak"] += 1
                continue
            cands_p = _target_set(subs, prods)
            if not cands_p:
                continue
            cgr = reconstruct_unmapped_cgr(subs, "", max(cands_p, key=len))
            if cgr.broken_bonds or cgr.formed_bonds:
                sig_counts[bond_transition_signature(cgr)] += 1
                stats["elem_mined"] += 1

    tot = max(1, sum(sig_counts.values()))
    n_sigs = max(1, len(sig_counts))
    base_rate = 1.0 / float(tot + n_sigs)
    logodds: dict[str, float] = {}
    for sig, cnt in sig_counts.items():
        if cnt < 2:
            continue
        p = float(cnt + 1) / float(tot + n_sigs)
        val = math.log(p / base_rate)
        logodds[sig] = round(max(-1.5, min(1.5, val - 1.0)), 4)

    return logodds, stats


def _load_oof_reactions(
    per_domain_cap: dict[str, int],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    tier2_sk, tier3_sk, forb_rxn, forb_fuk_ids = _build_forbidden_sets()
    forb_all_sk = tier2_sk | tier3_sk
    audit = {"skipped_tier2_or_tier3_overlap": 0, "tier2_overlap_final": 0, "tier3_overlap_final": 0}
    rows: list[dict[str, Any]] = []
    seen_rxn: set[str] = set()

    fuk_dir = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms"
    if fuk_dir.exists() and per_domain_cap.get("fukuyama", 0) > 0:
        fuk_cands: list[dict[str, Any]] = []
        for mdir in sorted(fuk_dir.iterdir()):
            if not mdir.is_dir() or mdir.name in forb_fuk_ids:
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
            subs = [s.strip() for s in str(steps[0].get("rxn_smiles") or "").split(">>", 1)[0].split(".") if s.strip()]
            prods = [s.strip() for s in str(steps[-1].get("rxn_smiles") or "").split(">>")[-1].split(".") if s.strip()]
            sk, tk = _canon_key(subs), _canon_key(prods)
            rk = f"{sk}>>{tk}"
            if not sk or not tk or sk in forb_all_sk or rk in forb_rxn or rk in seen_rxn:
                audit["skipped_tier2_or_tier3_overlap"] += 1
                continue
            cond_parts: list[str] = []
            for rxn in mech_obj.get("reactions") or []:
                for c in rxn.get("conditions") or []:
                    t = str(c.get("text", "")).strip()
                    if t and t not in cond_parts:
                        cond_parts.append(t)
            seen_rxn.add(rk)
            fuk_cands.append(
                {
                    "id": f"OOF_FUK_{mdir.name}",
                    "domain": "fukuyama",
                    "substrate_smiles": subs,
                    "reagent_smiles": [],
                    "conditions": ", ".join(cond_parts),
                    "answer_product_smiles": prods,
                    "sub_key": sk,
                }
            )
        rows.extend(fuk_cands[: per_domain_cap["fukuyama"]])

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
            sk, tk = _canon_key(subs), _canon_key(tgts)
            rk = f"{sk}>>{tk}"
            if not sk or not tk or sk in forb_all_sk or rk in forb_rxn or rk in seen_rxn:
                audit["skipped_tier2_or_tier3_overlap"] += 1
                continue
            seen_rxn.add(rk)
            r["sub_key"] = sk
            by_dom[dom].append(r)

        rng = random.Random(seed)
        for dom in ("uspto", "human", "ome", "synepd"):
            pool = by_dom.get(dom, [])
            rng.shuffle(pool)
            rows.extend(pool[: per_domain_cap.get(dom, 0)])

    for r in rows:
        if r["sub_key"] in tier2_sk:
            audit["tier2_overlap_final"] += 1
        if r["sub_key"] in tier3_sk:
            audit["tier3_overlap_final"] += 1
    assert audit["tier2_overlap_final"] == 0, "Tier-2 leakage detected!"
    assert audit["tier3_overlap_final"] == 0, "Tier-3 leakage detected!"
    return rows, audit


def _collect_oof_groups(
    rows: list[dict[str, Any]],
    cgr_logodds: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import torch
    from orgchem_mech.chem.l5_macro_transformer import get_l5_macro_predictor
    from orgchem_mech.chem.l6_chem_jev_lite import get_l6_chem_jev_lite

    os.environ["ORGCHEM_BIBE_UNFOLD"] = "1"
    os.environ["ORGCHEM_CGR_BIBE_ARBITER"] = "off"
    assert get_l5_macro_predictor() is not None
    assert get_l6_chem_jev_lite() is not None

    feat_extractor = CGRBiBEESMArbiter(enabled=False, cgr_bond_logodds=cgr_logodds)
    groups: list[dict[str, Any]] = []
    unfold_stats = {"n_total": 0, "n_pool_hit": 0, "n_unfolded_gold": 0, "n_macro_gold": 0, "n_top1_unfolded": 0}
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

            unfold_stats["n_total"] += 1
            if not bool(getattr(bps[0], "is_macro_only", False)):
                unfold_stats["n_top1_unfolded"] += 1

            is_target = [1 if _bp_matches(bp, targets, in_set) else 0 for bp in bps]
            for bp, y in zip(bps, is_target):
                if y == 1:
                    unfold_stats["n_pool_hit"] += 1
                    if bool(getattr(bp, "is_macro_only", False)):
                        unfold_stats["n_macro_gold"] += 1
                    else:
                        unfold_stats["n_unfolded_gold"] += 1
                    break

            base_comb = np.array([float(getattr(bp, "total_score", 0.0)) for bp in bps], dtype=np.float32)
            plaus_probs = np.array(
                [float(getattr(bp, "calibrated_prob", 0.0) or getattr(bp, "jev_plausibility", 0.5)) for bp in bps],
                dtype=np.float32,
            )
            top_idx, feat_mat, raw_f_list = feat_extractor.extract_contrastive_features(
                bps,
                base_comb,
                subs,
                reagent_smiles_str=eff_reag,
                parsed_cond_json=parsed_dict,
                top_k_arbitrate=6,
            )
            groups.append(
                {
                    "id": str(row.get("id") or f"oof_{i}"),
                    "domain": str(row.get("domain") or "uspto").lower(),
                    "base_comb_top": [float(base_comb[k]) for k in top_idx],
                    "plaus_probs_top": [float(plaus_probs[k]) for k in top_idx],
                    "is_target_top": [int(is_target[k]) for k in top_idx],
                    "iso_viol_top": [float(raw_f_list[k].get("isomer_least_motion_violation", 0.0)) for k in top_idx],
                    "feats_top": [[round(float(x), 5) for x in row_v] for row_v in feat_mat.tolist()],
                    "has_pool_hit": int(any(is_target)),
                    "top4_hit_base": int(any(is_target[:4])),
                }
            )
            if i % 50 == 0 or i == len(rows):
                print(
                    f"  [OOF {i}/{len(rows)}] groups={len(groups)} unfolded_gold={unfold_stats['n_unfolded_gold']}/{max(1, unfold_stats['n_pool_hit'])} elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    return groups, unfold_stats


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(probs))
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (float(cnt) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return float(ece)


def _fit_pairwise_weights(
    train_groups: list[dict[str, Any]],
    *,
    l2_reg: float = 0.35,
    lr: float = 0.05,
    steps: int = 280,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = [np.asarray(g["feats_top"], dtype=np.float32) for g in train_groups if g["feats_top"]]
    x_cat = np.concatenate(xs, axis=0)
    mean = np.mean(x_cat, axis=0)
    std = np.maximum(np.std(x_cat, axis=0), 1e-4)

    w = np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float64)
    pairs: list[tuple[np.ndarray, float]] = []
    for g in train_groups:
        ys = g["is_target_top"]
        if not (any(ys) and any(y == 0 for y in ys)):
            continue
        f_mat = np.clip((np.asarray(g["feats_top"], dtype=np.float64) - mean) / std, -4.5, 4.5)
        f_mat[:, 0] = 0.0  # Residual arbiter must never re-learn s1_gap_to_best
        s1 = np.asarray(g["base_comb_top"], dtype=np.float64)
        best_s1 = float(np.max(s1))
        for i, yi in enumerate(ys):
            if yi != 1:
                continue
            for j, yj in enumerate(ys):
                if yj != 0:
                    continue
                if best_s1 - s1[i] <= 2.5 and best_s1 - s1[j] <= 2.5:
                    pairs.append((f_mat[i] - f_mat[j], 1.0))

    if not pairs:
        return mean.astype(np.float32), std.astype(np.float32), w.astype(np.float32)

    diffs = np.asarray([p[0] for p in pairs], dtype=np.float64)
    wts = np.asarray([p[1] for p in pairs], dtype=np.float64)
    wts /= max(1e-6, float(np.sum(wts)))

    m_v = np.zeros_like(w)
    v_v = np.zeros_like(w)
    for t in range(1, steps + 1):
        logits = np.clip(diffs @ w, -20.0, 20.0)
        sig = 1.0 / (1.0 + np.exp(logits))
        grad = -np.sum((wts * sig)[:, None] * diffs, axis=0) + l2_reg * w
        grad[0] = 0.0
        m_v = 0.9 * m_v + 0.1 * grad
        v_v = 0.999 * v_v + 0.001 * (grad * grad)
        m_hat = m_v / (1.0 - 0.9 ** t)
        v_hat = v_v / (1.0 - 0.999 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        w[0] = 0.0

    return mean.astype(np.float32), std.astype(np.float32), w.astype(np.float32)


def _eval_fold_predictions(
    groups: list[dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    weights: np.ndarray,
    *,
    alpha_scale: float,
    margin_gate: float,
    hard_cc_penalty: float,
    max_delta: float = 1.50,
) -> dict[str, Any]:
    n = len(groups)
    base_top1 = 0
    new_top1 = 0
    top4_hits = 0
    promoted_ids: list[str] = []
    demoted_ids: list[str] = []
    base_probs: list[float] = []
    base_labels: list[float] = []
    new_probs: list[float] = []
    new_labels: list[float] = []

    for g in groups:
        s1 = np.asarray(g["base_comb_top"], dtype=np.float64)
        ys = g["is_target_top"]
        pp = np.asarray(g["plaus_probs_top"], dtype=np.float64)
        iso_v = np.asarray(g["iso_viol_top"], dtype=np.float64)
        f_mat = np.clip((np.asarray(g["feats_top"], dtype=np.float64) - mean) / std, -4.5, 4.5)

        b_idx = int(np.argmax(s1))
        b_hit = int(ys[b_idx] == 1)
        base_top1 += b_hit
        top4_hits += int(g["top4_hit_base"])
        base_probs.append(float(pp[b_idx]))
        base_labels.append(float(b_hit))

        best_s1 = float(np.max(s1))
        raw_delta = alpha_scale * (f_mat @ weights)
        new_s = s1.copy()
        for k in range(len(s1)):
            gap = best_s1 - s1[k]
            iso_pen = -hard_cc_penalty * float(iso_v[k])
            d = float(np.clip(raw_delta[k] + iso_pen, -max_delta, max_delta))
            if gap <= margin_gate or iso_pen < 0.0:
                new_s[k] = s1[k] + d

        n_idx = int(np.argmax(new_s))
        n_hit = int(ys[n_idx] == 1)
        new_top1 += n_hit
        if b_hit == 0 and n_hit == 1:
            promoted_ids.append(str(g["id"]))
        elif b_hit == 1 and n_hit == 0:
            demoted_ids.append(str(g["id"]))
        new_probs.append(float(pp[n_idx]))
        new_labels.append(float(n_hit))

    b_ece = _compute_ece(np.asarray(base_probs), np.asarray(base_labels))
    n_ece = _compute_ece(np.asarray(new_probs), np.asarray(new_labels))
    return {
        "n": n,
        "base_top1": base_top1,
        "base_top1_pct": round(100.0 * base_top1 / max(1, n), 2),
        "new_top1": new_top1,
        "new_top1_pct": round(100.0 * new_top1 / max(1, n), 2),
        "net_top1_gain": new_top1 - base_top1,
        "top4_pct": round(100.0 * top4_hits / max(1, n), 2),
        "promoted": len(promoted_ids),
        "demoted": len(demoted_ids),
        "promoted_ids": promoted_ids,
        "demoted_ids": demoted_ids,
        "base_ece": round(b_ece, 4),
        "new_ece": round(n_ece, 4),
        "base_probs": base_probs,
        "base_labels": base_labels,
        "new_probs": new_probs,
        "new_labels": new_labels,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tier-1 zero-leakage CGR-BiBE-ESM arbiter.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--uspto", type=int, default=120)
    ap.add_argument("--human", type=int, default=90)
    ap.add_argument("--ome", type=int, default=90)
    ap.add_argument("--synepd", type=int, default=80)
    ap.add_argument("--fukuyama", type=int, default=40)
    ap.add_argument("--use-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tier2_sk, tier3_sk, forb_rxn, _fuk = _build_forbidden_sets()
    forb_all_sk = tier2_sk | tier3_sk

    cache_path = ROOT / "out" / "tmp" / "cgr_bibe_tier1_oof_cache.json"
    if args.use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cgr_logodds = cached["cgr_logodds"]
        mine_stats = cached["mine_stats"]
        leak_audit = cached["leak_audit"]
        unfold_stats = cached["unfold_stats"]
        groups = cached["groups"]
        print(f"Loaded cached Tier-1 OOF pools ({len(groups)} groups) from {cache_path}", flush=True)
    else:
        print("=== Stage 1: Mining Tier-1 Trajectory CGR Bond-Transition Priors ===", flush=True)
        cgr_logodds, mine_stats = _mine_tier1_cgr_priors(forb_all_sk, forb_rxn, seed=args.seed)
        print(f"Mined CGR priors: {len(cgr_logodds)} signatures | {mine_stats}", flush=True)

        print("=== Stage 2: Collecting Tier-1 OOF Candidate Pools (BiBE Unfolding Active) ===", flush=True)
        rows, leak_audit = _load_oof_reactions(
            {
                "uspto": args.uspto,
                "human": args.human,
                "ome": args.ome,
                "synepd": args.synepd,
                "fukuyama": args.fukuyama,
            },
            seed=args.seed,
        )
        print(f"Loaded {len(rows)} strictly non-leaking Tier-1 OOF reactions | audit={leak_audit}", flush=True)
        groups, unfold_stats = _collect_oof_groups(rows, cgr_logodds)
        print(f"Collected {len(groups)} groups | unfold_stats={unfold_stats}", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "cgr_logodds": cgr_logodds,
                    "mine_stats": mine_stats,
                    "leak_audit": leak_audit,
                    "unfold_stats": unfold_stats,
                    "groups": groups,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print("=== Stage 3: 5-Fold OOF CV & Kill-Switch Selection ===", flush=True)
    rng = random.Random(args.seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    folds = [shuffled[k::5] for k in range(5)]

    variant_configs = [
        ("iso_least_motion_0.9", 0.0, 0.90, 1.5, 0.25),
        ("iso_least_motion_1.35", 0.0, 1.35, 1.5, 0.25),
        ("ranknet_a0.40_cc0.90", 0.40, 0.90, 1.5, 0.25),
        ("ranknet_a0.60_cc0.00", 0.60, 0.00, 1.5, 0.25),
        ("ranknet_a0.60_cc0.90", 0.60, 0.90, 1.5, 0.25),
        ("ranknet_a0.60_cc1.15", 0.60, 1.15, 1.6, 0.25),
    ]

    cv_results: dict[str, Any] = {}
    for vname, alpha, cc_pen, mgate, l2_reg in variant_configs:
        tot_base = tot_new = tot_n = 0
        prom_ids: list[str] = []
        dem_ids: list[str] = []
        all_bp, all_bl, all_np, all_nl = [], [], [], []
        for f_i in range(5):
            val_g = folds[f_i]
            tr_g = [g for k in range(5) if k != f_i for g in folds[k]]
            mean, std, w = _fit_pairwise_weights(tr_g, l2_reg=l2_reg) if alpha > 0 else (
                np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float32),
                np.ones(len(ARB_FEATURE_NAMES), dtype=np.float32),
                np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float32),
            )
            res_f = _eval_fold_predictions(
                val_g, mean, std, w, alpha_scale=alpha, margin_gate=mgate, hard_cc_penalty=cc_pen
            )
            tot_n += res_f["n"]
            tot_base += res_f["base_top1"]
            tot_new += res_f["new_top1"]
            prom_ids.extend(res_f["promoted_ids"])
            dem_ids.extend(res_f["demoted_ids"])
            all_bp.extend(res_f["base_probs"])
            all_bl.extend(res_f["base_labels"])
            all_np.extend(res_f["new_probs"])
            all_nl.extend(res_f["new_labels"])

        b_ece = round(_compute_ece(np.asarray(all_bp), np.asarray(all_bl)), 4)
        n_ece = round(_compute_ece(np.asarray(all_np), np.asarray(all_nl)), 4)
        cv_results[vname] = {
            "n": tot_n,
            "base_top1": tot_base,
            "base_top1_pct": round(100.0 * tot_base / max(1, tot_n), 2),
            "new_top1": tot_new,
            "new_top1_pct": round(100.0 * tot_new / max(1, tot_n), 2),
            "net_top1_gain": tot_new - tot_base,
            "promoted": len(prom_ids),
            "demoted": len(dem_ids),
            "promoted_ids": prom_ids[:10],
            "demoted_ids": dem_ids[:10],
            "base_ece": b_ece,
            "new_ece": n_ece,
            "alpha_scale": alpha,
            "hard_cc_penalty": cc_pen,
            "margin_gate": mgate,
            "l2_reg": l2_reg,
        }
        print(f"  {vname:24s}: gain={tot_new - tot_base:+d} ({len(prom_ids)}+, {len(dem_ids)}-) top1={cv_results[vname]['new_top1_pct']}% ece={b_ece}->{n_ece}", flush=True)

    eligible = [
        (vname, cfg)
        for vname, cfg in cv_results.items()
        if cfg["net_top1_gain"] > 0 and cfg["new_ece"] <= cfg["base_ece"] + 0.002
    ]
    if eligible:
        eligible.sort(
            key=lambda kv: (kv[1]["net_top1_gain"], -kv[1]["new_ece"], kv[1]["promoted"]),
            reverse=True,
        )
        chosen_name, chosen_cfg = eligible[0]
        enabled = True
        if chosen_cfg["alpha_scale"] > 0:
            final_mean, final_std, final_w = _fit_pairwise_weights(groups, l2_reg=chosen_cfg["l2_reg"])
        else:
            final_mean = np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float32)
            final_std = np.ones(len(ARB_FEATURE_NAMES), dtype=np.float32)
            final_w = np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float32)
    else:
        chosen_name = "kill_switch_disabled"
        chosen_cfg = {"alpha_scale": 0.0, "hard_cc_penalty": 0.0, "margin_gate": 0.0}
        enabled = False
        final_mean = np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float32)
        final_std = np.ones(len(ARB_FEATURE_NAMES), dtype=np.float32)
        final_w = np.zeros(len(ARB_FEATURE_NAMES), dtype=np.float32)

    arb = CGRBiBEESMArbiter(
        enabled=enabled,
        feature_mean=[round(float(x), 5) for x in final_mean],
        feature_std=[round(float(x), 5) for x in final_std],
        weights=[round(float(x), 5) for x in final_w],
        alpha_scale=float(chosen_cfg["alpha_scale"]),
        margin_gate=float(chosen_cfg["margin_gate"]),
        hard_cc_penalty=float(chosen_cfg["hard_cc_penalty"]),
        cgr_bond_logodds=cgr_logodds,
        metadata={
            "chosen_variant": chosen_name,
            "oof_n_groups": len(groups),
            "leak_audit": leak_audit,
            "mine_stats": mine_stats,
            "unfold_stats": unfold_stats,
        },
    )
    model_out = ROOT / "models" / "cgr_bibe_esm_arbiter.json"
    arb.save(model_out)

    audit_out = ROOT / "data" / "rsi_logs" / "train_cgr_bibe_esm_audit.json"
    audit_payload = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "leak_audit": leak_audit,
        "mine_stats": mine_stats,
        "n_cgr_signatures": len(cgr_logodds),
        "unfold_stats": unfold_stats,
        "oof_cv_variants": cv_results,
        "chosen_variant": chosen_name,
        "enabled": enabled,
        "feature_weights": {k: round(float(v), 5) for k, v in zip(ARB_FEATURE_NAMES, final_w)},
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Chosen={chosen_name} (enabled={enabled}) | Saved -> {model_out} & {audit_out}", flush=True)


if __name__ == "__main__":
    main()
