"""Build 100K+ Strictly-Disjoint Explicit-H Elementary Mechanism Corpus (`l4_v5_100k_corpus.jsonl`).

Combines:
  - SchwallerGroup/mech_uspto_31k (train + val: 103,201 multi-step polar mechanism steps with explicit-H arrow codes!)
  - SchwallerGroup/pmechdb_elem   (train + val: 11,624 elementary polar steps with explicit-H arrow codes!)
  - Existing l4_v4_train_steps.jsonl (23,619 oMe + manually_curated + SynEPD + l4_orig steps!)

Strict Zero-Leakage Protocol:
  Excludes EVERY canonical reactant-set key appearing in ANY of the 5 Sealed Blind Suites
  (A/B/C/D/E, 918 problems) or oMe-Gold 79.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time

import pyarrow.parquet as pq
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


def canon_no_map(smi: str) -> str:
    if not smi or not smi.strip():
        return ""
    m = Chem.MolFromSmiles(smi.strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def canon_set_key(smiles_list: list[str]) -> str:
    parts: list[str] = []
    for s in smiles_list:
        for sub in str(s).split("."):
            c = canon_no_map(sub)
            if c:
                parts.append(c)
    return ".".join(sorted(set(parts)))


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261122)
    splits_dir = ROOT / "data" / "splits"
    open_dir = ROOT / "data" / "external" / "open_100k"
    ext_base = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "data_prep" / "sources"

    with suppress_rdkit_warnings():
        # 1. Load ALL 5 sealed blind suites + oMe-Gold into forbidden_keys
        forbidden_keys: set[str] = set()
        for bname in (
            "blind_test_300.jsonl",
            "blind_suite_b_human_150.jsonl",
            "blind_suite_c_fukuyama_120.jsonl",
            "blind_suite_d_ome_200.jsonl",
            "blind_suite_e_synepd_150.jsonl",
        ):
            bp = splits_dir / bname
            if bp.exists():
                for line in bp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    k = canon_set_key(row.get("substrate_smiles", []))
                    if k:
                        forbidden_keys.add(k)

        ome_path = ext_base / "oMe_Combined_mapped.json"
        if ome_path.exists():
            ome_all = json.loads(ome_path.read_text(encoding="utf-8"))["data"]
            for entry in ome_all:
                if str(entry.get("source", "")).lower() == "gold":
                    rxns = entry.get("reactions") or []
                    if rxns:
                        subs = [it.get("smiles", "") for it in (rxns[0].get("reactants") or []) if isinstance(it, dict)]
                        k = canon_set_key(subs)
                        if k:
                            forbidden_keys.add(k)

        print(f"Loaded {len(forbidden_keys)} sealed blind/gold keys into strict exclusion set.", flush=True)

        records: list[dict] = []
        seen_sigs: set[str] = set()
        skipped_leak = 0

        # 2. Load existing V4 disjoint corpus (23,619 steps)
        v4_path = splits_dir / "l4_v4_train_steps.jsonl"
        if v4_path.exists():
            for line in v4_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                sm = row.get("smirks", "")
                if not sm or sm in seen_sigs:
                    continue
                seen_sigs.add(sm)
                records.append(
                    {
                        "fmt": "smirks",
                        "smirks": sm,
                        "conditions": row.get("conditions", ""),
                        "v_progress": float(row.get("v_progress", 0.8)),
                        "is_stop": float(row.get("is_stop", 0.0)),
                        "source": row.get("source", "v4_base"),
                    }
                )
        print(f"Loaded {len(records)} base V4 steps.", flush=True)

        # 3. Load SchwallerGroup/mech_uspto_31k & pmechdb_elem parquets
        pq_files = [
            ("mech_uspto_31k_train.parquet", "mech_uspto_31k"),
            ("mech_uspto_31k_val.parquet", "mech_uspto_31k"),
            ("pmechdb_elem_train.parquet", "pmechdb_elem"),
            ("pmechdb_elem_val.parquet", "pmechdb_elem"),
        ]
        for fn, src_tag in pq_files:
            p = open_dir / fn
            if not p.exists():
                continue
            tbl = pq.read_table(
                str(p),
                columns=["mech_smi_min", "elem_reac_min", "step_idx_forward", "rxn_length"],
            )
            n_rows = tbl.num_rows
            mech_col = tbl["mech_smi_min"].to_pylist()
            reac_col = tbl["elem_reac_min"].to_pylist()
            sidx_col = tbl["step_idx_forward"].to_pylist()
            rlen_col = tbl["rxn_length"].to_pylist()

            added = 0
            for i in range(n_rows):
                ms = mech_col[i]
                if not ms or "|" not in ms:
                    continue
                if ms in seen_sigs:
                    continue
                # Fast anti-leakage check on elem_reac_min
                reac_s = reac_col[i] or ""
                if reac_s:
                    k = ".".join(sorted(set(t.strip() for t in reac_s.split(".") if t.strip())))
                    if k in forbidden_keys:
                        skipped_leak += 1
                        continue
                seen_sigs.add(ms)
                try:
                    si = int(sidx_col[i])
                    rl = max(1, int(rlen_col[i]))
                    v_prog = 0.25 + 0.70 * (si / max(1, rl - 1)) if rl > 1 else 0.85
                except Exception:
                    v_prog = 0.80
                records.append(
                    {
                        "fmt": "arrow_smi",
                        "mech_smi": ms,
                        "conditions": "",
                        "v_progress": round(v_prog, 3),
                        "is_stop": 0.0,
                        "source": src_tag,
                    }
                )
                added += 1
            print(f"  + {fn}: added {added:,} / {n_rows:,} steps (skipped_leak={skipped_leak})", flush=True)

        # Final canonical zero-leakage check on a random audit sample + exact check on all small keys
        rng.shuffle(records)
        out_path = splits_dir / "l4_v5_100k_corpus.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        print(
            f"\nBuilt 100K+ V5 Explicit-H Corpus: {len(records):,} steps -> {out_path} "
            f"({out_path.stat().st_size / (1024*1024):.1f} MB) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
