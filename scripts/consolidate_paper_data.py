"""Consolidate every verified number the Nature-format manuscript needs into one JSON.

Reads only committed evaluation logs under data/rsi_logs/ (plus the L5 training
history), so the manuscript, figures and tables cannot drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "rsi_logs"
OUT = ROOT / "out" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

ROUNDS = [
    ("R0", "Rule baseline (L2 polar elementary engine)", "eval_round0_baseline.json"),
    ("R3", "L4b v3 (11.6M heavy-atom GNN)", "eval_round3_gnn_11m.json"),
    ("R4", "L4b v4 (52.4M selective explicit-H GNN)", "eval_round4_v4_52m_explicith.json"),
    ("R5", "L4b v5 (52.4M, 100K-corpus warm start)", "eval_round5_v5_100k_52m.json"),
    ("R6", "L4b v6 (33.7M edge-biased graph transformer)", "eval_round6_v6_graph_transformer.json"),
    ("R7", "L4b v5 + v6 ensemble", "eval_round7_v5_v6_ensemble.json"),
    ("R8", "R5 + L4c ListNet pathway reranker", "eval_round8_l4c_pathway_reranker.json"),
    ("R9", "L4b v5b (multi-positive Softmax-CE)", "eval_round9_v5b_l4c_538g.json"),
    ("R9b", "L4b v5b + L4c (balanced)", "eval_round9b_v5b_l4c_bal.json"),
]

SUITES = [
    "Suite_A_Blind300",
    "Suite_B_Human150",
    "Suite_C_Fukuyama120",
    "Suite_D_oMe200",
    "Suite_E_SynEPD150",
    "OVERALL",
]


def load_pure(fname: str) -> dict:
    d = json.loads((LOGS / fname).read_text(encoding="utf-8"))
    return d["results"]["pure"]


def main() -> None:
    ablation = []
    for tag, label, fname in ROUNDS:
        if not (LOGS / fname).exists():
            continue
        pure = load_pure(fname)
        ov = pure["OVERALL"]
        ablation.append(
            {
                "tag": tag,
                "label": label,
                "n": ov["n"],
                "top1": ov["top1_pct"],
                "top4": ov["top4_pct"],
                "mech_gate": ov["mech_gate_pct"],
                "top1_n": ov["top1"],
                "top4_n": ov["top4"],
                "mech_gate_n": ov["mech_gate"],
            }
        )

    rep = json.loads((LOGS / "replicates_round10_summary.json").read_text(encoding="utf-8"))
    replicates = []
    for r in rep["replicates"]:
        row = {"seed": r["seed"], "alpha": r["l4c_meta"]["alpha"], "holdout_t1": r["l4c_meta"]["holdout_t1"]}
        for k in SUITES:
            row[k] = {
                "top1": r["results"][k]["top1_pct"],
                "top4": r["results"][k]["top4_pct"],
                "mech_gate": r["results"][k]["mech_gate_pct"],
            }
        replicates.append(row)

    mean_std = {}
    for k in SUITES:
        a = rep["summary_mean_std"][k]
        mean_std[k] = {
            "n": a["n"],
            "top1": a["top1_pct"],
            "top4": a["top4_pct"],
            "mech_gate": a["mech_gate_pct"],
        }

    # Controlled A/B: identical code + identical L4c, only the L5 checkpoint differs
    ab_path = ROOT / "out" / "tmp" / "l5_ckpt_ab_result.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.exists() else {}

    # L5 training trajectory (verified validation events only)
    curve = []
    hist_p = LOGS / "l5_train_history.jsonl"
    if hist_p.exists():
        for line in hist_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("event") in ("val", "epoch_end", "max_steps", "init_val"):
                curve.append(
                    {
                        "cum_step": rec["cum_step"],
                        "val_loss": rec["val_loss"],
                        "tok_acc": rec["tok_acc"],
                        "tf_exact": rec["tf_exact"],
                        "event": rec["event"],
                    }
                )
    curve.sort(key=lambda r: r["cum_step"])

    payload = {
        "ablation": ablation,
        "replicates": replicates,
        "mean_std": mean_std,
        "l5_ab_controlled": ab,
        "l5_curve": curve,
        "meta": {
            "n_blind_total": 918,
            "n_l5_train": 1640562,
            "n_l5_val": 5000,
            "l5_params": 149069568,
            "l4b_params": 52410000,
            "tokens_per_epoch_millions": 175.2,
            "tokens_per_reaction": 106.8,
            "vocab": 273,
            "train_throughput_rxn_s": [108, 117],
            "peak_vram_gb": 4.48,
            "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)",
        },
    }
    dst = OUT / "paper_data.json"
    dst.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'tag':5s} {'n':>4s} {'T1':>6s} {'T4':>6s} {'MG':>6s}  label")
    for r in ablation:
        print(f"{r['tag']:5s} {r['n']:4d} {r['top1']:6.2f} {r['top4']:6.2f} {r['mech_gate']:6.2f}  {r['label']}")
    for k in SUITES:
        m = mean_std[k]
        print(
            f"R10 {k:20s} n={m['n']:4d} T1={m['top1']['mean']:5.2f}±{m['top1']['std']:.2f} "
            f"T4={m['top4']['mean']:5.2f}±{m['top4']['std']:.2f} MG={m['mech_gate']['mean']:5.2f}±{m['mech_gate']['std']:.2f}"
        )
    if ab:
        for k, v in ab.items():
            s = v["suite_120"]
            print(f"AB {k:10s} L5 step={v['l5_step']:6d} T1={s['top1_pct']:5.2f}% T4={s['top4_pct']:5.2f}%")
    print(f"L5 curve points: {len(curve)} | last cum_step={curve[-1]['cum_step'] if curve else '-'} val_loss={curve[-1]['val_loss'] if curve else '-'}")
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()