"""Aggregate 3-seed R11-full blind-suite replicates (`mean ± std`) and evaluate `fukuyama_solvable`."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _agg_metric(vals: list[float]) -> dict[str, float]:
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "mean": round(statistics.mean(vals), 2),
        "std": round(sd, 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def aggregate_seeds(seeds: list[int], out_path: Path) -> dict:
    logs_dir = ROOT / "data" / "rsi_logs"
    models_dir = ROOT / "models"

    replicates: list[dict] = []
    for seed in seeds:
        ev_p = logs_dir / f"eval_round11_full_seed{seed}.json"
        if not ev_p.exists():
            raise SystemExit(f"Missing replicate evaluation file: {ev_p}")
        ev_data = json.loads(ev_p.read_text(encoding="utf-8"))
        pure_res = ev_data.get("results", {}).get("pure", {})

        meta: dict = {"seed": seed}
        m_p = models_dir / f"l4c_dual_track_seed{seed}.json"
        if m_p.exists():
            md = json.loads(m_p.read_text(encoding="utf-8"))
            meta.update(
                {
                    "raw_weight": md.get("raw_weight"),
                    "alpha": md.get("blend_alpha"),
                    "holdout_t1": md.get("holdout_dual_top1"),
                    "holdout_t4": md.get("holdout_dual_top4"),
                }
            )
        replicates.append({"seed": seed, "l4c_meta": meta, "results": pure_res})

    suite_names = list(replicates[0]["results"].keys())
    summary_mean_std: dict = {}
    for sname in suite_names:
        entry: dict = {"n": replicates[0]["results"][sname]["n"]}
        for metric in ("top1_pct", "top4_pct", "mech_gate_pct", "joint_pct"):
            vals = [float(rep["results"][sname][metric]) for rep in replicates]
            entry[metric] = _agg_metric(vals)
        summary_mean_std[sname] = entry

    payload = {
        "seeds": seeds,
        "replicates": replicates,
        "summary_mean_std": summary_mean_std,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved 3-seed R11-full summary -> {out_path}", flush=True)
    print(json.dumps(summary_mean_std, indent=2, ensure_ascii=False), flush=True)
    return payload


def eval_fukuyama_solvable(out_path: Path, tta_views: int = 4) -> dict:
    os.environ["ORGCHEM_L5_TTA_VIEWS"] = str(tta_views)
    import eval_multi_blind_suites as embs
    from orgchem_mech.chem.l4_pathway_reranker import reload_l4c_dual_track_reranker
    from orgchem_mech.chem.l5_macro_transformer import reload_l5_macro_predictor

    reload_l5_macro_predictor()
    reload_l4c_dual_track_reranker()
    fuk_path = ROOT / "data" / "splits" / "blind_suite_c_fukuyama_solvable.jsonl"
    res = embs.eval_suite(fuk_path, beam_search_only=True)
    payload = {
        "tag": "round11_fukuyama_solvable",
        "suite": str(fuk_path.name),
        "tta_views": tta_views,
        "result": res,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Fukuyama-solvable eval -> {out_path}", flush=True)
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    ap.add_argument("--summary-out", default="data/rsi_logs/replicates_round11_full_summary.json")
    ap.add_argument("--eval-fukuyama", action="store_true")
    ap.add_argument("--fukuyama-out", default="data/rsi_logs/eval_round11_fukuyama_solvable.json")
    ap.add_argument("--tta-views", type=int, default=4)
    ap.add_argument("--fukuyama-only", action="store_true")
    args = ap.parse_args()

    if not args.fukuyama_only:
        aggregate_seeds(args.seeds, ROOT / args.summary_out)
    if args.eval_fukuyama or args.fukuyama_only:
        eval_fukuyama_solvable(ROOT / args.fukuyama_out, tta_views=args.tta_views)


if __name__ == "__main__":
    main()
