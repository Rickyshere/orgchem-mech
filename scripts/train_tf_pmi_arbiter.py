"""Train the Close-Margin TF-PMI + Charged-Regime Arbitrator strictly on Tier-1 OOF.

Invariants:
  - Strictly excludes ALL Tier-2 dev/blind substrates and ALL Tier-3
    `data/splits/sealed_vault_v2/*.jsonl` substrates (asserts 0 overlap).
  - Evaluates 5-fold grouped OOF CV on top of the full production L6 stack
    (`score_and_route_with_chem_jev` with `ORGCHEM_TF_PMI_ARBITER=off`).
  - Applies exact close-margin gating (`s1[0] - s1[1] <= margin_gate`) so OOF CV
    matches inference-time latency and behavior 1:1.
  - Enforces strict kill-switch (`AGENTS.md` Rule 5): enables `models/tf_pmi_arbiter.json`
    ONLY if `net_top1_gain > 0` and `new_ece <= base_ece + 0.002`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from rdkit import Chem

os.environ.setdefault("ORGCHEM_TF_PMI_ARBITER", "off")

from orgchem_mech.chem.elementary_beam_search import BeamSearchPathway
from orgchem_mech.chem.l5_macro_transformer import get_l5_macro_predictor
from orgchem_mech.chem.l6_chem_jev_lite import score_and_route_with_chem_jev
from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse
from orgchem_mech.chem.polar_elementary_engine import ElementaryPolarCandidate
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings
from orgchem_mech.chem.tf_pmi_arbiter import TF_PMI_FEATURE_NAMES, TFPMIArbiter, extract_tf_pmi_features

ROOT = Path(__file__).resolve().parents[1]


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _canon_key(smiles_list: list[str]) -> str:
    return ".".join(sorted(_canon(s) for s in smiles_list if s and _canon(s)))


def _build_forbidden_keys() -> tuple[set[str], set[str]]:
    splits = ROOT / "data" / "splits"
    t2_files = [
        splits / "blind_test_300.jsonl",
        splits / "blind_suite_b_human_150.jsonl",
        splits / "blind_suite_c_fukuyama_120.jsonl",
        splits / "blind_suite_c_fukuyama_120_with_cond.jsonl",
        splits / "blind_suite_d_ome_200.jsonl",
        splits / "blind_suite_e_synepd_150.jsonl",
        splits / "nl_cond_bench.jsonl",
    ]
    t3_files = sorted((splits / "sealed_vault_v2").glob("*.jsonl"))

    def _collect(files: list[Path]) -> set[str]:
        keys: set[str] = set()
        for fp in files:
            if not fp.exists():
                continue
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                subs = row.get("substrate_smiles") or row.get("reactants_smiles") or []
                if isinstance(subs, str):
                    subs = [s for s in subs.split(".") if s]
                k = _canon_key(subs)
                if k:
                    keys.add(k)
        return keys

    return _collect(t2_files), _collect(t3_files)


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
        if cnt > 0:
            ece += (float(cnt) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return float(ece)


def _cand_to_bp(c: dict[str, Any]) -> BeamSearchPathway:
    st_types = c.get("step_types") or []
    steps = [
        ElementaryPolarCandidate(
            step_type=str(st),
            name_zh=str(st),
            name_en=str(st),
            reactant_smiles=str(c.get("reactant_smiles") or ""),
            major_product_smiles=str(c.get("major_product_smiles") or ""),
            all_product_smiles=str(c.get("all_product_smiles") or ""),
            score=float(c.get("bu_raw_score") or c.get("total_score") or 0.0),
            rationale_zh=str(c.get("rationale_zh") or ""),
        )
        for st in st_types
    ]
    return BeamSearchPathway(
        pathway_id=str(c.get("pathway_id") or ""),
        reactant_smiles=str(c.get("reactant_smiles") or ""),
        major_product_smiles=str(c.get("major_product_smiles") or ""),
        all_product_smiles=str(c.get("all_product_smiles") or ""),
        total_score=float(c.get("total_score") or 0.0),
        depth=int(c.get("depth") or max(1, len(steps))),
        steps=steps,
        is_closed_shell_neutral=bool(c.get("is_closed_shell_neutral", True)),
        aromaticity_gain=int(c.get("aromaticity_gain") or 0),
        charge_neutralized=int(c.get("charge_neutralized") or 0),
        rationale_zh=str(c.get("rationale_zh") or ""),
        bu_raw_score=float(c.get("bu_raw_score") or 0.0),
        bu_rank=int(c.get("bu_rank") if c.get("bu_rank") is not None else -1),
        l5_prob=float(c.get("l5_prob") or 0.0),
        l5_max_prob=float(c.get("l5_max_prob") or 0.0),
        l5_vote_frac=float(c.get("l5_vote_frac") or 0.0),
        l5_rank=int(c.get("l5_rank") if c.get("l5_rank") is not None else -1),
        is_consensus=bool(c.get("is_consensus", False)),
        is_astar_unfolded=bool(c.get("is_astar_unfolded", False)),
        is_macro_only=bool(c.get("is_macro_only", False)),
    )


def _fit_pairwise_weights(
    train_groups: list[dict[str, Any]],
    *,
    margin_gate: float,
    l2_reg: float = 0.50,
    lr: float = 0.05,
    steps: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = [np.asarray(g["comp_feats"], dtype=np.float32) for g in train_groups if g.get("comp_feats")]
    if not xs:
        d = len(TF_PMI_FEATURE_NAMES)
        return np.zeros(d, dtype=np.float32), np.ones(d, dtype=np.float32), np.zeros(d, dtype=np.float32)

    x_cat = np.concatenate(xs, axis=0)
    mean = np.mean(x_cat, axis=0)
    std = np.maximum(np.std(x_cat, axis=0), 1e-4)

    w = np.zeros(len(TF_PMI_FEATURE_NAMES), dtype=np.float64)
    pairs: list[np.ndarray] = []
    for g in train_groups:
        if not g.get("comp_feats"):
            continue
        c_idx = g["comp_indices"]
        ys = [g["labels"][idx] for idx in c_idx]
        if not (any(y > 0.5 for y in ys) and any(y < 0.5 for y in ys)):
            continue
        s1 = [g["base_comb"][idx] for idx in c_idx]
        best_s1 = max(s1)
        if best_s1 - s1[1] > margin_gate:
            continue
        f_mat = np.clip((np.asarray(g["comp_feats"], dtype=np.float64) - mean) / std, -4.5, 4.5)
        for i, yi in enumerate(ys):
            if yi < 0.5:
                continue
            for j, yj in enumerate(ys):
                if yj >= 0.5:
                    continue
                if best_s1 - s1[i] <= margin_gate and best_s1 - s1[j] <= margin_gate:
                    pairs.append(f_mat[i] - f_mat[j])

    if not pairs:
        return mean.astype(np.float32), std.astype(np.float32), w.astype(np.float32)

    diffs = np.asarray(pairs, dtype=np.float64)
    wt = 1.0 / max(1.0, float(len(diffs)))
    m_v = np.zeros_like(w)
    v_v = np.zeros_like(w)
    for t in range(1, steps + 1):
        logits = np.clip(diffs @ w, -20.0, 20.0)
        sig = 1.0 / (1.0 + np.exp(logits))
        grad = -np.sum((wt * sig)[:, None] * diffs, axis=0) + l2_reg * w
        m_v = 0.9 * m_v + 0.1 * grad
        v_v = 0.999 * v_v + 0.001 * (grad * grad)
        m_hat = m_v / (1.0 - 0.9**t)
        v_hat = v_v / (1.0 - 0.999**t)
        w -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return mean.astype(np.float32), std.astype(np.float32), w.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train zero-leakage close-margin TF-PMI + Charged-Regime arbiter.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-margin-gate", type=float, default=2.2)
    ap.add_argument("--top-k-arbitrate", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.environ["ORGCHEM_TF_PMI_ARBITER"] = "off"

    with suppress_rdkit_warnings():
        t2_sk, t3_sk = _build_forbidden_keys()
        quotas = {"uspto": 220, "ome": 160, "elem_uspto": 150, "synepd": 150, "human": 140, "fukuyama": 94}
        buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
        skipped_t2 = 0
        skipped_t3 = 0

        raw_path = ROOT / "out" / "tmp" / "jev_phase3_oof_raw_10x.jsonl"
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                dom = str(r.get("domain") or "other").lower()
                if dom not in quotas or len(r.get("candidates") or []) < 2:
                    continue
                subs = [str(s).strip() for s in (r.get("subs") or []) if s]
                sk = _canon_key(subs)
                if sk in t3_sk:
                    skipped_t3 += 1
                    continue
                if sk in t2_sk:
                    skipped_t2 += 1
                    continue
                buckets[dom].append(r)

        rng = random.Random(args.seed)
        selected: list[dict[str, Any]] = []
        for dom, q in quotas.items():
            items = buckets[dom]
            rng.shuffle(items)
            selected.extend(items[:q])
        rng.shuffle(selected)

        final_t2 = sum(1 for r in selected if _canon_key(r.get("subs") or []) in t2_sk)
        final_t3 = sum(1 for r in selected if _canon_key(r.get("subs") or []) in t3_sk)
        assert final_t2 == 0 and final_t3 == 0, f"Leakage! t2={final_t2}, t3={final_t3}"
        leak_audit = {
            "skipped_t2": skipped_t2,
            "skipped_t3": skipped_t3,
            "final_t2": final_t2,
            "final_t3": final_t3,
        }
        print(f"Loaded {len(selected)} Tier-1 OOF groups | leak_audit={leak_audit}", flush=True)

        assert get_l5_macro_predictor() is not None, "L5 Macro Transformer required."

        groups: list[dict[str, Any]] = []
        n_triggered = 0
        t_tf_total = 0.0
        for idx, r in enumerate(selected, start=1):
            subs = [str(s).strip() for s in (r.get("subs") or []) if s]
            reags = [str(s).strip() for s in (r.get("reags") or []) if s]
            init_frags = [str(s).strip() for s in (r.get("init_frags") or (subs + reags)) if s]
            reag_str = ".".join(reags)
            parsed_dict = deterministic_condition_parse(reag_str, ".".join(subs)).to_dict() if reag_str else None
            cands_raw = r["candidates"]
            bps = [_cand_to_bp(c) for c in cands_raw]
            v6_scores = [tuple(map(float, vs)) for vs in (r.get("v6_scores") or [(0.5, 0.5)] * len(bps))]
            lbl_by_key = {
                (str(c.get("pathway_id") or ""), _canon(str(c.get("major_product_smiles") or ""))): (
                    1.0 if float(y) > 0.5 else 0.0
                )
                for c, y in zip(cands_raw, r["labels"])
            }

            routed = score_and_route_with_chem_jev(
                bps,
                subs,
                init_frags,
                reagent_smiles_str=reag_str,
                v6_scores=v6_scores,
                parsed_cond_json=parsed_dict,
            )
            if routed is None or len(routed) < 2:
                continue

            base_comb = [float(bp.total_score) for bp in routed]
            cal_probs = [float(getattr(bp, "calibrated_prob", getattr(bp, "jev_plausibility", 0.5))) for bp in routed]
            labels = [
                float(lbl_by_key.get((str(bp.pathway_id), _canon(bp.major_product_smiles)), 0.0))
                for bp in routed
            ]

            best_s1 = base_comb[0]
            comp_indices = [
                k_i
                for k_i in range(min(args.top_k_arbitrate, len(routed)))
                if best_s1 - base_comb[k_i] <= args.max_margin_gate
            ]
            comp_feats: list[list[float]] = []
            if len(comp_indices) >= 2 and (base_comb[0] - base_comb[1] <= args.max_margin_gate):
                n_triggered += 1
                t_s = time.perf_counter()
                f_np = extract_tf_pmi_features(
                    routed,
                    comp_indices,
                    subs,
                    init_frags,
                    reagent_smiles_str=reag_str,
                )
                t_tf_total += time.perf_counter() - t_s
                if f_np is not None:
                    comp_feats = f_np.tolist()

            groups.append(
                {
                    "id": str(r["id"]),
                    "domain": str(r.get("domain") or "other").lower(),
                    "base_comb": base_comb,
                    "cal_probs": cal_probs,
                    "labels": labels,
                    "comp_indices": comp_indices if comp_feats else [],
                    "comp_feats": comp_feats,
                }
            )
            if idx % 200 == 0:
                print(
                    f"  Processed {idx}/{len(selected)} | triggered={n_triggered}/{idx} ({t_tf_total:.1f}s TF GPU)",
                    flush=True,
                )

        print(
            f"Collected {len(groups)} groups | triggered={n_triggered}/{len(groups)} | mean TF GPU latency={1000.0 * t_tf_total / max(1, len(groups)):.2f} ms/rxn",
            flush=True,
        )

        folds = [groups[f::5] for f in range(5)]
        variants = [
            ("tf_pmi_mg1.5_a0.5", 1.5, 0.5, 0.5),
            ("tf_pmi_mg1.8_a0.6", 1.8, 0.6, 0.5),
            ("tf_pmi_mg2.0_a0.6", 2.0, 0.6, 0.5),
            ("tf_pmi_mg2.0_a0.8", 2.0, 0.8, 0.5),
            ("tf_pmi_mg2.2_a0.6", 2.2, 0.6, 0.5),
        ]

        cv_results: dict[str, Any] = {}
        for vname, mgate, alpha, l2_reg in variants:
            base_t1 = new_t1 = tot = prom = dem = 0
            bp_all, np_all, bl_all, nl_all = [], [], [], []
            for f_i in range(5):
                val_g = folds[f_i]
                tr_g = [g for k_i in range(5) if k_i != f_i for g in folds[k_i]]
                mean, std, w = _fit_pairwise_weights(tr_g, margin_gate=mgate, l2_reg=l2_reg)
                for g in val_g:
                    s1 = np.asarray(g["base_comb"], dtype=np.float64)
                    ys = g["labels"]
                    pp = np.asarray(g["cal_probs"], dtype=np.float64)
                    b_i = int(np.argmax(s1))
                    b_hit = int(ys[b_i] > 0.5)
                    base_t1 += b_hit
                    tot += 1

                    new_s = s1.copy()
                    if g["comp_feats"] and (s1[0] - s1[1] <= mgate):
                        c_idx = [idx for idx in g["comp_indices"] if s1[0] - s1[idx] <= mgate]
                        if len(c_idx) >= 2:
                            f_mat = np.asarray(g["comp_feats"][: len(c_idx)], dtype=np.float64)
                            x_std = np.clip((f_mat - mean) / std, -4.5, 4.5)
                            delta = alpha * (x_std @ w)
                            for r_i, idx in enumerate(c_idx):
                                new_s[idx] = s1[idx] + float(np.clip(delta[r_i], -1.50, 1.50))

                    n_i = int(np.argmax(new_s))
                    n_hit = int(ys[n_i] > 0.5)
                    new_t1 += n_hit
                    if b_hit == 0 and n_hit == 1:
                        prom += 1
                    elif b_hit == 1 and n_hit == 0:
                        dem += 1
                    bp_all.append(float(pp[b_i]))
                    bl_all.append(float(b_hit))
                    np_all.append(float(pp[n_i]))
                    nl_all.append(float(n_hit))

            b_ece = round(_compute_ece(np.asarray(bp_all), np.asarray(bl_all)), 4)
            n_ece = round(_compute_ece(np.asarray(np_all), np.asarray(nl_all)), 4)
            cv_results[vname] = {
                "n": tot,
                "base_top1": base_t1,
                "new_top1": new_t1,
                "net_top1_gain": new_t1 - base_t1,
                "promoted": prom,
                "demoted": dem,
                "base_top1_pct": round(100.0 * base_t1 / max(1, tot), 2),
                "new_top1_pct": round(100.0 * new_t1 / max(1, tot), 2),
                "base_ece": b_ece,
                "new_ece": n_ece,
                "margin_gate": mgate,
                "alpha_scale": alpha,
                "l2_reg": l2_reg,
            }
            print(
                f"  {vname:20s}: gain={new_t1 - base_t1:+d} ({prom}+, {dem}-) | top1={cv_results[vname]['new_top1_pct']}% | ece={b_ece}->{n_ece}",
                flush=True,
            )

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
            f_mean, f_std, f_w = _fit_pairwise_weights(
                groups, margin_gate=chosen_cfg["margin_gate"], l2_reg=chosen_cfg["l2_reg"]
            )
        else:
            chosen_name = "kill_switch_disabled"
            chosen_cfg = {"margin_gate": 1.8, "alpha_scale": 0.0}
            enabled = False
            d = len(TF_PMI_FEATURE_NAMES)
            f_mean = np.zeros(d, dtype=np.float32)
            f_std = np.ones(d, dtype=np.float32)
            f_w = np.zeros(d, dtype=np.float32)

        arb = TFPMIArbiter(
            enabled=enabled,
            feature_mean=[round(float(x), 5) for x in f_mean],
            feature_std=[round(float(x), 5) for x in f_std],
            weights=[round(float(x), 5) for x in f_w],
            alpha_scale=float(chosen_cfg["alpha_scale"]),
            max_delta=1.50,
            margin_gate=float(chosen_cfg["margin_gate"]),
            top_k_arbitrate=int(args.top_k_arbitrate),
            metadata={
                "chosen_variant": chosen_name,
                "oof_n_groups": len(groups),
                "triggered_groups": n_triggered,
                "mean_tf_gpu_ms_per_rxn": round(1000.0 * t_tf_total / max(1, len(groups)), 2),
                "leak_audit": leak_audit,
            },
        )
        model_out = ROOT / "models" / "tf_pmi_arbiter.json"
        arb.save(model_out)

        audit_out = ROOT / "data" / "rsi_logs" / "train_tf_pmi_arbiter_audit.json"
        audit_out.write_text(
            json.dumps(
                {
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "leak_audit": leak_audit,
                    "n_groups": len(groups),
                    "triggered_groups": n_triggered,
                    "mean_tf_gpu_ms_per_rxn": round(1000.0 * t_tf_total / max(1, len(groups)), 2),
                    "oof_cv_variants": cv_results,
                    "chosen_variant": chosen_name,
                    "enabled": enabled,
                    "feature_weights": {k: round(float(v), 5) for k, v in zip(TF_PMI_FEATURE_NAMES, f_w)},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Chosen={chosen_name} (enabled={enabled}) | Saved -> {model_out} & {audit_out}", flush=True)


if __name__ == "__main__":
    main()
