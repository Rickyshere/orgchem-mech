"""Train L4c on the expanded pool (RSI-Explore 117 + distilled 468 groups).

The training protocol is deliberately identical to
`run_parallel_replicates._train_l4c_with_seed` (same model, ListNet loss, 90
epochs, RSI-Holdout alpha selection), so an A/B against the archived 117-group
replicates changes only the training set.

Distilled groups were produced by `scripts/distill_l4c_groups.py`.  That file
stores candidate SMILES, beam scores and labels, but not the full
`BeamSearchPathway` objects needed by the 36-feature featurizer.  We therefore
re-run the exact same beam search and, crucially, **align the stored labels to
the newly returned candidates by canonical SMILES** instead of slicing
`ys[:len(bps)]`.  Any group whose candidate multiset changed is skipped and
counted, so a candidate can never receive another candidate's label.

Usage:
  python scripts/train_l4c_expanded.py --seed 42
  python scripts/train_l4c_expanded.py --seed 137 --out models/l4c_expanded_137.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import pickle
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    run_elementary_beam_search,
)
from orgchem_mech.chem.l4_pathway_reranker import extract_pathway_group_features  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402

from run_parallel_replicates import (  # noqa: E402
    _collect_explore_and_holdout,
    _train_l4c_with_seed,
)
from train_l4c_pathway_reranker import _canon, _matches, _target_set  # noqa: E402


def _empty_stats() -> dict[str, int]:
    return {
        "rows": 0,
        "used": 0,
        "skip_no_targets": 0,
        "skip_lt2_candidates": 0,
        "skip_candidate_mismatch": 0,
        "skip_ambiguous_duplicates": 0,
        "skip_no_contrast": 0,
        "label_recompute_differences": 0,
    }


def _align_labels(
    stored_candidates: list[str],
    stored_labels: list[float],
    new_candidates: list[str],
) -> list[float] | None:
    """Return stored labels re-ordered to `new_candidates`, or None if impossible.

    Matching is by canonical SMILES.  Groups whose candidate multiset changed are
    rejected rather than silently truncated.  If the same canonical candidate
    carries both a positive and a negative stored label the assignment is
    ambiguous and the group is rejected.
    """
    if len(stored_candidates) != len(new_candidates):
        return None
    if Counter(stored_candidates) != Counter(new_candidates):
        return None

    by_candidate: dict[str, list[float]] = defaultdict(list)
    for cand, label in zip(stored_candidates, stored_labels):
        by_candidate[cand].append(float(label))
    if any(len(set(labels)) > 1 for labels in by_candidate.values()):
        return None

    aligned: list[float] = []
    for cand in new_candidates:
        bucket = by_candidate.get(cand)
        if not bucket:
            return None
        aligned.append(bucket.pop())
    if any(by_candidate.values()):
        return None
    return aligned


def load_distilled(
    path: Path,
    *,
    beam_width: int = 6,
    max_elapsed_ms: float = 650.0,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, int]]:
    """Convert stored distilled groups into feature/label arrays.

    The beam search is re-run because the featurizer needs live pathway objects.
    Labels are aligned candidate-by-candidate to the new search result.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = _empty_stats()
    stats["rows"] = len(rows)
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    with suppress_rdkit_warnings():
        for row in rows:
            subs = [s for s in row.get("substrate_smiles", []) if s]
            reags = row.get("reagent_smiles", [""])[0] if row.get("reagent_smiles") else ""
            targets = _target_set(subs, row.get("answer_product_smiles", []))
            if not subs or not targets:
                stats["skip_no_targets"] += 1
                continue

            bps = run_elementary_beam_search(
                subs,
                reags,
                beam_width=beam_width,
                max_depth=6,
                max_results=10,
                max_elapsed_ms=max_elapsed_ms,
                use_l4c_pathway_reranker=False,
                use_l5_macro=False,
            )
            if len(bps) < 2:
                stats["skip_lt2_candidates"] += 1
                continue

            stored_candidates = [_canon(c) for c in row.get("_candidates", [])]
            stored_labels = [float(y) for y in row.get("_labels", [])]
            new_candidates = [_canon(bp.major_product_smiles) for bp in bps]
            aligned = _align_labels(stored_candidates, stored_labels, new_candidates)
            in_set = {_canon(s) for s in subs if s}
            recomputed = np.array(
                [1.0 if _matches(bp, targets, in_set) else 0.0 for bp in bps],
                dtype=np.float32,
            )
            if aligned is None:
                stats["skip_candidate_mismatch"] += 1
                ys = recomputed
            else:
                ys = np.array(aligned, dtype=np.float32)
                if not np.array_equal(ys, recomputed):
                    stats["label_recompute_differences"] += 1

            if ys.sum() == 0 or ys.sum() == len(ys):
                stats["skip_no_contrast"] += 1
                continue

            init_frags = [_canon(s) for s in subs]
            for rf in _extract_initial_reagent_frags(reags):
                if rf not in init_frags:
                    init_frags.append(rf)
            xs = extract_pathway_group_features(bps, init_frags, v6_scores=None)
            raw = np.array([float(bp.total_score) for bp in bps], dtype=np.float32)
            groups.append((xs, ys, raw))
            stats["used"] += 1

    return groups, stats


def _cache_meta(path: Path, beam_width: int, max_elapsed_ms: float) -> dict:
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "mtime_ns": st.st_mtime_ns,
        "size": st.st_size,
        "beam_width": beam_width,
        "max_elapsed_ms": max_elapsed_ms,
    }


def build_or_load_groups(
    *,
    distill_path: Path,
    cache_path: Path,
    rebuild: bool,
    beam_width: int,
    max_elapsed_ms: float,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, np.ndarray]], dict]:
    meta = _cache_meta(distill_path, beam_width, max_elapsed_ms)
    if cache_path.exists() and not rebuild:
        try:
            with cache_path.open("rb") as handle:
                cached = pickle.load(handle)
            if cached.get("meta") == meta:
                print(f"Loaded cached groups from {cache_path}", flush=True)
                return cached["train_groups"], cached["val_groups"], cached["stats"]
            print("Cache metadata changed; rebuilding groups.", flush=True)
        except Exception as exc:
            print(f"Cache unreadable ({exc}); rebuilding groups.", flush=True)

    t0 = time.perf_counter()
    print(f"Distilling groups for featurization from {distill_path.name} ...", flush=True)
    distill_groups, distill_stats = load_distilled(
        distill_path, beam_width=beam_width, max_elapsed_ms=max_elapsed_ms
    )
    print(
        f"  distilled: {len(distill_groups)} usable / {distill_stats['rows']} rows "
        f"({time.perf_counter()-t0:.1f}s) | {distill_stats}",
        flush=True,
    )

    print("Collecting RSI-Explore / RSI-Holdout groups (baseline protocol 6/550) ...", flush=True)
    rsi_train, rsi_val = _collect_explore_and_holdout()
    print(
        f"  RSI: {len(rsi_train)} train groups + {len(rsi_val)} holdout groups "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    train_groups = list(distill_groups) + list(rsi_train)
    stats = {"distill": distill_stats, "rsi_train_groups": len(rsi_train), "rsi_holdout_groups": len(rsi_val)}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(
            {"meta": meta, "train_groups": train_groups, "val_groups": rsi_val, "stats": stats},
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Cached groups -> {cache_path}", flush=True)
    return train_groups, rsi_val, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="output JSON; defaults to models/l4c_pathway_reranker_expanded_seed<seed>.json")
    ap.add_argument("--distill-pool", default="data/splits/l4c_distill_pool.jsonl")
    ap.add_argument("--distill-beam-width", type=int, default=6)
    ap.add_argument("--distill-max-elapsed-ms", type=float, default=650.0)
    ap.add_argument("--groups-cache", default="out/tmp/l4c_expanded_groups.pkl")
    ap.add_argument("--rebuild-groups", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    distill_path = ROOT / args.distill_pool
    if not distill_path.exists():
        raise SystemExit(f"Distilled pool not found: {distill_path}")

    train_groups, val_groups, stats = build_or_load_groups(
        distill_path=distill_path,
        cache_path=ROOT / args.groups_cache,
        rebuild=args.rebuild_groups,
        beam_width=args.distill_beam_width,
        max_elapsed_ms=args.distill_max_elapsed_ms,
    )
    print(
        f"Training groups: {len(train_groups)} "
        f"(distilled {stats['distill']['used']} + RSI {stats['rsi_train_groups']}) | "
        f"holdout {len(val_groups)}",
        flush=True,
    )

    out_path = Path(args.out) if args.out else ROOT / "models" / f"l4c_pathway_reranker_expanded_seed{args.seed}.json"
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = _train_l4c_with_seed(args.seed, train_groups, val_groups, out_path)

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["train_set"] = "distilled_uspto_plus_rsi_explore"
    payload["distill_groups"] = stats["distill"]["used"]
    payload["rsi_groups"] = stats["rsi_train_groups"]
    payload["holdout_groups"] = len(val_groups)
    payload["protocol"] = "beam6/550_rsi; distill6/650; 90_epochs; alpha_0.5-1.5"
    payload["distill_stats"] = stats["distill"]
    out_path.write_text(json.dumps(payload), encoding="utf-8")

    print(
        f"\nSaved expanded L4c seed={args.seed} -> {out_path}\n"
        f"  train_groups={len(train_groups)} (distilled={stats['distill']['used']}, "
        f"rsi={stats['rsi_train_groups']}) | alpha={meta['alpha']} | "
        f"Holdout Top-1={meta['holdout_t1']} Top-4={meta['holdout_t4']} | "
        f"{time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
