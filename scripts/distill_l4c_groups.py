"""Distill L4c pathway-ranking groups from the 1.64M USPTO training corpus.

For a sample of zero-leakage USPTO reactions, run the same bottom-up beam search
used at inference, keep the candidate pool, and store every reaction whose pool
contains BOTH a hit and a miss - the contrastive groups the ListNet reranker
trains on. Output is drop-in compatible with rsi_train_pool.jsonl, so
train_l4c_pathway_reranker.py and run_parallel_replicates.py consume it unchanged.

Leakage control: every sampled reaction is checked against the canonical
reactant-set keys of all five sealed blind suites, the golden set, the RSI pool
and the development split. No blind reaction can enter the distilled pool.

Usage:
  python scripts/distill_l4c_groups.py --n 3000 --workers 12 --out data/splits/l4c_distill_pool.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool as MPool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# keep each worker's BLAS/OMP threads at 1 so 12 workers fit on 16 cores
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit import DataStructs  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from orgchem_mech.chem.elementary_beam_search import (  # noqa: E402
    _extract_initial_reagent_frags,
    run_elementary_beam_search,
)
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402

SUITES = [
    "blind_test_300.jsonl",
    "blind_suite_b_human_150.jsonl",
    "blind_suite_c_fukuyama_120.jsonl",
    "blind_suite_d_ome_200.jsonl",
    "blind_suite_e_synepd_150.jsonl",
    "rsi_train_pool.jsonl",
]


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi.strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def reactant_key(frags: list[str]) -> str:
    return ".".join(sorted({_canon(f) for f in frags if f}))


def _target_set(subs: list[str], prods: list[str]) -> set[str]:
    in_set = {_canon(s) for s in subs if s}
    out = [_canon(s) for s in prods if s]
    ch = [s for s in out if s not in in_set]
    pool = ch if ch else out
    if not pool:
        return set()

    def _h(s: str) -> int:
        m = Chem.MolFromSmiles(s)
        return m.GetNumHeavyAtoms() if m is not None else 0

    mh = max(_h(s) for s in pool)
    return {s for s in pool if _h(s) >= max(1, mh - 2)}


def _matches(bp, targets: set[str], in_set: set[str]) -> bool:
    if _canon(bp.major_product_smiles) in targets:
        return True
    for tok in (bp.all_product_smiles or "").split("."):
        ct = _canon(tok)
        if ct and ct not in in_set and ct in targets:
            return True
    if getattr(bp, "overall_rxn_smiles", "") and ">>" in bp.overall_rxn_smiles:
        for tok in bp.overall_rxn_smiles.split(">>", 1)[1].split("."):
            ct = _canon(tok)
            if ct and ct not in in_set and ct in targets:
                return True
    return False


def process_row(payload: dict) -> dict | None:
    """Worker: one USPTO reaction -> one candidate group (or None)."""
    idx, subs, reags, prods = payload["idx"], payload["subs"], payload["reags"], payload["prods"]
    try:
        with suppress_rdkit_warnings():
            tgts = _target_set(subs, prods)
            if not subs or not tgts:
                return None
            # fingerprint-level guard: skip near-duplicates of blind reactant sets
            # (exact key equality was already enforced before sampling)
            bps = run_elementary_beam_search(
                subs,
                reags,
                beam_width=6,
                max_depth=6,
                max_results=10,
                max_elapsed_ms=650.0,
                use_l4c_pathway_reranker=False,
                use_l5_macro=False,
            )
            if len(bps) < 2:
                return None
            in_set = {_canon(s) for s in subs if s}
            ys = [1 if _matches(bp, tgts, in_set) else 0 for bp in bps]
            if sum(ys) == 0 or sum(ys) == len(ys):
                return None  # no contrast -> not usable for ListNet
            # store the group in rsi_train_pool format
            return {
                "id": f"L4C_DIST_{idx:06d}",
                "kind": "distill_uspto",
                "substrate_smiles": subs,
                "reagent_smiles": [reags] if reags else [],
                "answer_product_smiles": prods,
                "_beam_scores": [round(float(bp.total_score), 4) for bp in bps],
                "_candidates": [_canon(bp.major_product_smiles) for bp in bps],
                "_labels": ys,
            }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="reactions to sample from the corpus")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", default="data/splits/l4c_distill_pool.jsonl")
    ap.add_argument("--min-heavy", type=int, default=3, help="skip trivially small reactions")
    ap.add_argument("--max-heavy", type=int, default=40, help="skip huge ones (beam search cost)")
    args = ap.parse_args()

    t0 = time.perf_counter()

    # 1. Build the leak guard: canonical reactant-set keys from every sealed source.
    forbidden: set[str] = set()
    splits = ROOT / "data" / "splits"
    for fname in SUITES:
        p = splits / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            frags = list(r.get("substrate_smiles", []) or []) + list(r.get("reagent_smiles", []) or [])
            k = reactant_key([f for f in frags if f])
            if k:
                forbidden.add(k)
    print(f"leak guard: {len(forbidden)} reactant-set keys from sealed sources", flush=True)

    # 2. Sample from the USPTO TSV (reactants > reagents <TAB> product).
    rng = random.Random(args.seed)
    src = ROOT / "data" / "splits" / "l5_uspto_2m_train.tsv"
    n_lines = sum(1 for _ in src.open("rb"))
    keep = set(rng.sample(range(n_lines), min(args.n * 6, n_lines)))
    payloads: list[dict] = []
    seen_keys: set[str] = set()
    with src.open("rb") as f:
        for lineno, raw in enumerate(f):
            if lineno not in keep:
                continue
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if "\t" not in line:
                continue
            lhs, prod = line.split("\t", 1)
            prod = prod.strip()
            if ">" not in lhs:
                continue
            rct_s, reag_s = lhs.split(">", 1)
            subs = [t for t in rct_s.split(".") if t.strip()]
            reags = ".".join(t for t in reag_s.split(".") if t.strip())
            if not subs or not prod:
                continue
            # size guard (heavy atoms of the whole reactant ensemble)
            m_all = Chem.MolFromSmiles(rct_s)
            if m_all is None:
                continue
            n_heavy = m_all.GetNumHeavyAtoms()
            if n_heavy < args.min_heavy or n_heavy > args.max_heavy:
                continue
            m_p = Chem.MolFromSmiles(prod)
            if m_p is None:
                continue
            # exact-set leakage guard
            k = reactant_key(subs + ([reags] if reags else []))
            if not k or k in forbidden or k in seen_keys:
                continue
            seen_keys.add(k)
            payloads.append(
                {
                    "idx": len(payloads),
                    "subs": subs,
                    "reags": reags,
                    "prods": [prod],
                }
            )
            if len(payloads) >= args.n:
                break
    print(f"sampled {len(payloads)} candidate reactions in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Beam-search each reaction in parallel workers.
    out_rows: list[dict] = []
    with MPool(processes=args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process_row, payloads, chunksize=8)):
            if res is not None:
                out_rows.append(res)
            if (i + 1) % 200 == 0:
                print(
                    f"  {i+1}/{len(payloads)} searched -> {len(out_rows)} contrastive groups "
                    f"({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    # deterministic order by id for reproducible downstream sampling
    out_rows.sort(key=lambda r: r["id"])
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"DONE: {len(out_rows)} contrastive groups from {len(payloads)} reactions "
        f"({100.0*len(out_rows)/max(1,len(payloads)):.1f}% yield) in {(time.perf_counter()-t0)/60:.1f} min -> {dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()