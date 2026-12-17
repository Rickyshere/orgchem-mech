"""Component profiling and 3-round interleaved benchmark for full Top-4 recursive search."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import random
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem import macro_conservation_audit as mca  # noqa: E402
from orgchem_mech.chem import mechanism_chain_validator as mcv  # noqa: E402
from orgchem_mech.chem import polar_edit_decoder as dec  # noqa: E402
from orgchem_mech.chem import polar_edit_graph as peg  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from scripts import eval_polar_steps as ev  # noqa: E402
from scripts.compare_polar_steps import calibration  # noqa: E402
from scripts.train_polar_steps import LOGS, PROTOCOL as P, SPLIT, TRAIN, digest, load_split  # noqa: E402


def _process_peak_rss_mib() -> float | None:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 3)
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 3)
    try:
        import resource  # type: ignore

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)
    except Exception:
        return None


def assert_zero_diff(
    row_id: str,
    seed: int,
    round_idx: int,
    base_out: tuple[Any, list[tuple[float, list[Any]]], Counter],
    opt_out: tuple[Any, list[tuple[float, list[Any]]], Counter],
) -> None:
    """Strictly verify zero semantic or numeric difference between baseline and optimized fast C."""
    base_root, base_snaps, base_counts = base_out
    opt_root, opt_snaps, opt_counts = opt_out
    if base_root != opt_root:
        raise AssertionError(f"Root proposal mismatch on {row_id} seed={seed} round={round_idx}")
    base_rounds = [records for _, records in base_snaps]
    opt_rounds = [records for _, records in opt_snaps]
    if base_rounds != opt_rounds:
        raise AssertionError(
            f"Expansion snapshot mismatch on {row_id} seed={seed} round={round_idx}: "
            f"{base_rounds} != {opt_rounds}"
        )
    if base_counts != opt_counts:
        raise AssertionError(
            f"Gate/decoder counter mismatch on {row_id} seed={seed} round={round_idx}: "
            f"{dict(base_counts)} != {dict(opt_counts)}"
        )


def profile_components(
    model: torch.nn.Module,
    rows: list[dict[str, Any]],
    *,
    dedup_intra: bool,
) -> dict[str, Any]:
    """Measure per-component time (graph build, inference, decode/materialize, audit)."""
    timers = Counter()
    calls = Counter()

    orig_mg_ev, orig_mg_dec, orig_mg_peg = ev.make_graph, dec.make_graph, peg.make_graph
    orig_pred, orig_stop = ev.predict, ev.stop_scores
    orig_paths_dec = dec.paths
    orig_mat_dec, orig_mat_peg = dec.materialize, peg.materialize
    orig_audit_dec, orig_audit_mcv = dec.audit_predicted_pathway, mcv.audit_predicted_pathway
    orig_macro_mca = mca.audit_macro_conservation
    orig_step_mcv = mcv.audit_reaction_step

    def wrap(fn, key):
        def wrapper(*a, **kw):
            t0 = time.perf_counter()
            res = fn(*a, **kw)
            timers[key] += (time.perf_counter() - t0) * 1000.0
            calls[key] += 1
            return res

        return wrapper

    ev.make_graph = dec.make_graph = peg.make_graph = wrap(orig_mg_ev, "make_graph")
    ev.predict = wrap(orig_pred, "predict")
    ev.stop_scores = wrap(orig_stop, "stop_scores")
    dec.paths = wrap(lambda *a, **kw: list(orig_paths_dec(*a, **kw)), "paths")
    dec.materialize = peg.materialize = wrap(orig_mat_dec, "materialize")
    wrapped_audit = wrap(orig_audit_dec, "audit_total")
    dec.audit_predicted_pathway = mcv.audit_predicted_pathway = wrapped_audit
    dec._ORIG_AUDIT = wrapped_audit
    mca.audit_macro_conservation = wrap(orig_macro_mca, "audit_macro")
    mcv.audit_reaction_step = wrap(orig_step_mcv, "audit_step")

    perf = Counter()
    try:
        t0 = time.perf_counter()
        for r in rows:
            ev.recursive(
                model,
                r["states"][0],
                Counter(),
                fast=True,
                top_one=False,
                dedup_intra=dedup_intra,
                perf_counts=perf,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        ev.make_graph, dec.make_graph, peg.make_graph = orig_mg_ev, orig_mg_dec, orig_mg_peg
        ev.predict, ev.stop_scores = orig_pred, orig_stop
        dec.paths = orig_paths_dec
        dec.materialize, peg.materialize = orig_mat_dec, orig_mat_peg
        dec.audit_predicted_pathway, mcv.audit_predicted_pathway = orig_audit_dec, orig_audit_mcv
        dec._ORIG_AUDIT = orig_audit_dec
        mca.audit_macro_conservation = orig_macro_mca
        mcv.audit_reaction_step = orig_step_mcv

    components = {
        "make_graph_ms": round(timers["make_graph"], 2),
        "model_inference_ms": round(timers["predict"] + timers["stop_scores"], 2),
        "predict_ms": round(timers["predict"], 2),
        "stop_scores_ms": round(timers["stop_scores"], 2),
        "decode_paths_ms": round(timers["paths"], 2),
        "materialize_ms": round(timers["materialize"], 2),
        "audit_total_ms": round(timers["audit_total"], 2),
        "audit_macro_sub_ms": round(timers["audit_macro"], 2),
        "audit_step_sub_ms": round(timers["audit_step"], 2),
    }
    return {
        "n": len(rows),
        "dedup_intra": dedup_intra,
        "total_ms": round(total_ms, 2),
        "mean_ms": round(total_ms / max(1, len(rows)), 2),
        "components_ms": components,
        "calls": dict(calls),
        "perf_counts": dict(perf),
    }


def _summarize_arm_round(records: list[dict[str, Any]], perf_counts: Counter) -> dict[str, Any]:
    ms = [r["ms"] for r in records]
    top1 = sum(r["rank"] == 1 for r in records)
    top4 = sum(r["rank"] > 0 for r in records)
    empty = sum(r["n"] == 0 for r in records)
    timed_top1 = sum(r["timed_rank"] == 1 for r in records)
    cal = calibration(records)
    return {
        "n": len(records),
        "top1": top1,
        "top4": top4,
        "empty": empty,
        "timed_top1_200ms_last_completed": timed_top1,
        "ece": cal["ece"],
        "brier": cal["brier"],
        "mean_ms": float(np.mean(ms)),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "perf_counts": dict(perf_counts),
    }


def _measure_peak_heap_mib(model: torch.nn.Module, rows: list[dict[str, Any]], *, dedup_intra: bool) -> float:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        for r in rows:
            ev.recursive(model, r["states"][0], Counter(), fast=True, top_one=False, dedup_intra=dedup_intra)
        _, peak_bytes = tracemalloc.get_traced_memory()
        return round(peak_bytes / (1024 * 1024), 3)
    finally:
        tracemalloc.stop()


def run_interleaved_benchmark(
    *,
    seeds: list[int],
    rounds: int,
    cohort_name: str = P["primary"],
    max_rows: int = 0,
) -> dict[str, Any]:
    """Run interleaved multi-round speed & zero-diff checks on the same thread and process."""
    if rounds < 3:
        raise ValueError("Task 3 requires at least 3 interleaved rounds")
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.*")
    with suppress_rdkit_warnings():
        return _run_interleaved_benchmark_inner(
            seeds=seeds, rounds=rounds, cohort_name=cohort_name, max_rows=max_rows
        )


def _run_interleaved_benchmark_inner(
    *,
    seeds: list[int],
    rounds: int,
    cohort_name: str,
    max_rows: int,
) -> dict[str, Any]:

    groups = load_split()
    manifest = json.loads(TRAIN.read_text(encoding="utf-8"))
    rows = groups[cohort_name]
    if max_rows > 0:
        rows = rows[:max_rows]
    dev_warmup = groups["dev"][:4]

    # Component breakdown on seed[0]
    first_model = ev.restore("BC", seeds[0], manifest)
    for w in dev_warmup:
        ev.recursive(first_model, w["states"][0], Counter(), fast=True, dedup_intra=False)
        ev.recursive(first_model, w["states"][0], Counter(), fast=True, dedup_intra=True)

    profile = {
        "seed": seeds[0],
        "cohort": cohort_name,
        "n": len(rows),
        "fast_base": profile_components(first_model, rows, dedup_intra=False),
        "fast_opt": profile_components(first_model, rows, dedup_intra=True),
    }
    (LOGS / "polar_speed_profile.json").write_text(
        json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8"
    )

    per_seed_report: dict[str, Any] = {}
    for seed in seeds:
        model = ev.restore("BC", seed, manifest)
        for w in dev_warmup:
            ev.recursive(model, w["states"][0], Counter(), fast=True, dedup_intra=False)
            ev.recursive(model, w["states"][0], Counter(), fast=True, dedup_intra=True)

        round_summaries: list[dict[str, Any]] = []
        for r_idx in range(1, rounds + 1):
            base_recs: list[dict[str, Any]] = []
            opt_recs: list[dict[str, Any]] = []
            perf_opt = Counter()

            for row_i, row in enumerate(rows):
                smiles = row["states"][0]
                states = row["states"]
                order = ["fast_base", "fast_opt"]
                random.Random(f"{seed}:{r_idx}:{row_i}").shuffle(order)

                outputs: dict[str, Any] = {}
                res_records: dict[str, dict[str, Any]] = {}
                for arm in order:
                    cnt = Counter()
                    t0 = time.perf_counter()
                    root, _, snaps = ev.recursive(
                        model,
                        smiles,
                        cnt,
                        fast=True,
                        top_one=False,
                        dedup_intra=(arm == "fast_opt"),
                        perf_counts=perf_opt if arm == "fast_opt" else None,
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                    _, cands = snaps[-1]
                    timed = next((v for t, v in reversed(snaps) if t <= P["time_ms"]), [])
                    rec = ev.result(cands, ms, states)
                    rec["timed_rank"] = ev.result(timed, 0, states)["rank"]
                    outputs[arm] = (root, snaps, cnt)
                    res_records[arm] = rec

                assert_zero_diff(row["id"], seed, r_idx, outputs["fast_base"], outputs["fast_opt"])
                for field in ("rank", "conf", "exact_path", "depth", "n", "intermediates", "products", "top_path"):
                    if res_records["fast_base"][field] != res_records["fast_opt"][field]:
                        raise AssertionError(f"Result field mismatch {field} on {row['id']}")
                base_recs.append(res_records["fast_base"])
                opt_recs.append(res_records["fast_opt"])

            base_sum = _summarize_arm_round(base_recs, Counter())
            opt_sum = _summarize_arm_round(opt_recs, perf_opt)
            for metric in ("top1", "top4", "empty", "ece", "brier"):
                if base_sum[metric] != opt_sum[metric]:
                    raise AssertionError(f"Aggregate metric mismatch on {metric} seed={seed} round={r_idx}")
            round_summaries.append({"round": r_idx, "fast_base": base_sum, "fast_opt": opt_sum})

        base_p95s = [rs["fast_base"]["p95_ms"] for rs in round_summaries]
        opt_p95s = [rs["fast_opt"]["p95_ms"] for rs in round_summaries]
        base_p50s = [rs["fast_base"]["p50_ms"] for rs in round_summaries]
        opt_p50s = [rs["fast_opt"]["p50_ms"] for rs in round_summaries]
        med_base_p95 = float(np.median(base_p95s))
        med_opt_p95 = float(np.median(opt_p95s))
        med_base_p50 = float(np.median(base_p50s))
        med_opt_p50 = float(np.median(opt_p50s))
        p95_reduction_pct = 100.0 * (1.0 - med_opt_p95 / med_base_p95)
        p50_reduction_pct = 100.0 * (1.0 - med_opt_p50 / med_base_p50)

        per_seed_report[str(seed)] = {
            "seed": seed,
            "rounds": round_summaries,
            "median_fast_base_p95_ms": round(med_base_p95, 3),
            "median_fast_opt_p95_ms": round(med_opt_p95, 3),
            "median_p95_reduction_pct": round(p95_reduction_pct, 2),
            "median_fast_base_p50_ms": round(med_base_p50, 3),
            "median_fast_opt_p50_ms": round(med_opt_p50, 3),
            "median_p50_reduction_pct": round(p50_reduction_pct, 2),
            "passes_20pct_p95_target": bool(p95_reduction_pct >= 20.0),
            "peak_heap_mib_separate_pass": {
                "fast_base": _measure_peak_heap_mib(model, rows, dedup_intra=False),
                "fast_opt": _measure_peak_heap_mib(model, rows, dedup_intra=True),
            },
            "invariant_metrics": {
                "top1": round_summaries[0]["fast_opt"]["top1"],
                "top4": round_summaries[0]["fast_opt"]["top4"],
                "empty": round_summaries[0]["fast_opt"]["empty"],
                "ece": round_summaries[0]["fast_opt"]["ece"],
                "brier": round_summaries[0]["fast_opt"]["brier"],
            },
        }

    report = {
        "schema": "orgchem_mech.polar_speed_benchmark.v1",
        "split_sha256": digest(SPLIT),
        "training_sha256": digest(TRAIN),
        "cohort": cohort_name,
        "n": len(rows),
        "seeds": seeds,
        "rounds": rounds,
        "threads": 1,
        "device": "cpu",
        "historical_reference_fast_c_p95_mean_ms": 1074.0,
        "process_peak_rss_mib": _process_peak_rss_mib(),
        "zero_diff_verified": True,
        "all_seeds_pass_20pct_p95_target": all(
            v["passes_20pct_p95_target"] for v in per_seed_report.values()
        ),
        "per_seed": per_seed_report,
    }
    (LOGS / "polar_speed_benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=P["seeds"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()
    report = run_interleaved_benchmark(seeds=args.seeds, rounds=args.rounds, max_rows=args.max_rows)
    for s, info in report["per_seed"].items():
        print(
            f"seed={s} base_med_p95={info['median_fast_base_p95_ms']:.1f}ms -> "
            f"opt_med_p95={info['median_fast_opt_p95_ms']:.1f}ms "
            f"(-{info['median_p95_reduction_pct']:.2f}%), "
            f"top1={info['invariant_metrics']['top1']}/{report['n']}, "
            f"top4={info['invariant_metrics']['top4']}/{report['n']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
