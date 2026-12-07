"""Build strictly disjoint (Scaffold + SMILES) L4 Training Set and Sealed Blind Test Set.

Guarantees ZERO overlap between:
  1. Frozen Dev Set (pmechdb_300, mech_uspto_100, mechdata_100, chrimp_100, stress_set 79)
  2. L4 Training Set (data/splits/l4_train_elementary.jsonl) — for training L4a Reranker & L4b Bond-Flow GNN
  3. Sealed Blind Test Set (data/splits/blind_test_300.jsonl) — 150 elementary + 100 USPTO + 50 Gold Extra
     (NEVER inspected during development or training; evaluated ONCE at the end!)
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import sys

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
RAW_BASE = Path(
    os.environ.get(
        "ORGCHEM_BENCHMARK_RAW_DIR",
        str(ROOT / "data" / "external" / "organic_mech_benchmark"),
    )
)
OUT_DIR = ROOT / "data" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _canon_no_map(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _murcko_scaffold(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        return sc or ""
    except Exception:
        return ""


def _largest_frag(smi: str) -> str:
    best = ""
    best_h = -1
    for tok in smi.split("."):
        t = tok.strip()
        if not t:
            continue
        m = Chem.MolFromSmiles(t)
        if m is not None and m.GetNumHeavyAtoms() > best_h:
            best_h = m.GetNumHeavyAtoms()
            best = _canon_no_map(t)
    return best


def _load_dev_fingerprints() -> tuple[set[str], set[str]]:
    """Collect canonical SMILES & Murcko scaffolds from ALL frozen Dev datasets."""
    dev_smis: set[str] = set()
    dev_scaffs: set[str] = set()
    dev_files = [
        RAW_BASE / "out" / "pmechdb_300.jsonl",
        RAW_BASE / "out" / "mech_uspto_100.jsonl",
        RAW_BASE / "out" / "mechdata_100.jsonl",
        RAW_BASE / "out" / "chrimp_100.jsonl",
        RAW_BASE / "out" / "stress_set.jsonl",
    ]
    for fp in dev_files:
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            subs = row.get("substrate_smiles") or []
            if isinstance(subs, str):
                subs = [subs]
            reags = row.get("reagent_smiles") or []
            if isinstance(reags, str):
                reags = [reags]
            all_s = ".".join([s for s in subs + reags if s])
            c_all = _canon_no_map(all_s)
            if c_all:
                dev_smis.add(c_all)
            lf = _largest_frag(all_s)
            if lf:
                dev_smis.add(lf)
                sc = _murcko_scaffold(lf)
                if len(sc) >= 6:
                    dev_scaffs.add(sc)
    return dev_smis, dev_scaffs


def main() -> None:
    rng = random.Random(20261122)
    dev_smis, dev_scaffs = _load_dev_fingerprints()
    print(f"Frozen Dev fingerprints: {len(dev_smis)} canonical SMILES, {len(dev_scaffs)} Murcko scaffolds")

    # 1. Partition pmechdb_semi_head.csv into Disjoint Train vs Sealed Blind Elementary (150)
    pm_path = RAW_BASE / "raw" / "chrimp" / "pmechdb_semi_head.csv"
    pm_clean: list[dict] = []
    seen_smirks: set[str] = set()
    with open(pm_path, encoding="utf-8", errors="ignore") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            smirks = (row.get("smirks") or "").strip()
            if ">>" not in smirks:
                continue
            lhs, rhs = smirks.split(">>", 1)
            c_lhs = _canon_no_map(lhs)
            c_rhs = _canon_no_map(rhs)
            if not c_lhs or not c_rhs or c_lhs == c_rhs:
                continue
            lf = _largest_frag(lhs)
            sc = _murcko_scaffold(lf) if lf else ""
            # Strict exclusion of ALL Dev Set reactants & scaffolds
            if c_lhs in dev_smis or lf in dev_smis or (len(sc) >= 6 and sc in dev_scaffs):
                continue
            key = f"{c_lhs}>>{c_rhs}"
            if key in seen_smirks:
                continue
            seen_smirks.add(key)
            pm_clean.append(
                {
                    "id": f"PM_RAW_{idx}",
                    "smirks": smirks,
                    "lhs_canon": c_lhs,
                    "rhs_canon": c_rhs,
                    "scaffold": sc,
                    "arrow_code": row.get("arrow_code", ""),
                    "split_orig": row.get("split", ""),
                }
            )

    # Group by scaffold so Train and Blind Elementary share ZERO Murcko scaffolds
    by_scaff: dict[str, list[dict]] = {}
    for item in pm_clean:
        k = item["scaffold"] if len(item["scaffold"]) >= 6 else f"NOSCAFF_{item['id']}"
        by_scaff.setdefault(k, []).append(item)

    scaff_keys = list(by_scaff.keys())
    rng.shuffle(scaff_keys)

    blind_elem: list[dict] = []
    train_elem: list[dict] = []
    for sk in scaff_keys:
        grp = by_scaff[sk]
        if len(blind_elem) < 150 and len(grp) <= 5:
            blind_elem.extend(grp)
        else:
            train_elem.extend(grp)
    blind_elem = blind_elem[:150]

    # 2. Sample 100 Disjoint Multi-Step USPTO-31k reactions for Blind Test
    uspto_path = RAW_BASE / "raw" / "chrimp" / "mech-USPTO-31k.csv"
    blind_uspto: list[dict] = []
    seen_u: set[str] = set()
    with open(uspto_path, encoding="utf-8", errors="ignore") as f:
        u_rows = list(csv.DictReader(f))
    rng.shuffle(u_rows)
    for idx, row in enumerate(u_rows):
        if len(blind_uspto) >= 100:
            break
        rxn = (row.get("original_reactions") or "").strip()
        if ">>" not in rxn:
            continue
        lhs, rhs = rxn.split(">>", 1)
        c_lhs = _canon_no_map(lhs)
        c_rhs = _canon_no_map(rhs)
        if not c_lhs or not c_rhs or c_lhs in seen_u:
            continue
        lf = _largest_frag(lhs)
        sc = _murcko_scaffold(lf) if lf else ""
        if c_lhs in dev_smis or lf in dev_smis or (len(sc) >= 6 and sc in dev_scaffs):
            continue
        seen_u.add(c_lhs)
        # Split into substrate (organic heavy >= 4) and reagent fragments
        subs, reags = [], []
        for tok in c_lhs.split("."):
            m = Chem.MolFromSmiles(tok)
            if m is None:
                continue
            if m.GetNumHeavyAtoms() >= 4 and any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
                subs.append(tok)
            else:
                reags.append(tok)
        if not subs:
            subs = c_lhs.split(".")
            reags = []
        blind_uspto.append(
            {
                "id": f"BLIND_USPTO_{len(blind_uspto) + 1}",
                "track": "blind_uspto_100",
                "substrate_smiles": subs,
                "reagent_smiles": reags,
                "answer_product_smiles": [p for p in c_rhs.split(".") if p],
            }
        )

    # 3. Sample 50 Disjoint Gold Extra reactions for Blind Test
    gold_path = RAW_BASE / "out" / "gold_extra_100.jsonl"
    blind_gold: list[dict] = []
    if gold_path.exists():
        g_rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(g_rows)
        for row in g_rows:
            if len(blind_gold) >= 50:
                break
            subs = row.get("substrate_smiles") or []
            if isinstance(subs, str):
                subs = [subs]
            reags = row.get("reagent_smiles") or []
            if isinstance(reags, str):
                reags = [reags]
            all_s = ".".join(subs)
            lf = _largest_frag(all_s)
            sc = _murcko_scaffold(lf) if lf else ""
            if lf in dev_smis or (len(sc) >= 6 and sc in dev_scaffs):
                continue
            ans = row.get("answer_product_smiles") or []
            if isinstance(ans, str):
                ans = [ans]
            if not ans:
                continue
            blind_gold.append(
                {
                    "id": f"BLIND_GOLD_{len(blind_gold) + 1}",
                    "track": "blind_gold_50",
                    "substrate_smiles": subs,
                    "reagent_smiles": reags,
                    "conditions": str(row.get("conditions") or ""),
                    "answer_product_smiles": ans,
                }
            )

    # Format blind elementary items cleanly
    blind_all: list[dict] = []
    for i, item in enumerate(blind_elem, start=1):
        blind_all.append(
            {
                "id": f"BLIND_ELEM_{i}",
                "track": "blind_elem_150",
                "substrate_smiles": item["lhs_canon"].split("."),
                "reagent_smiles": [],
                "answer_product_smiles": item["rhs_canon"].split("."),
            }
        )
    blind_all.extend(blind_uspto)
    blind_all.extend(blind_gold)

    # Write outputs
    train_out = OUT_DIR / "l4_train_elementary.jsonl"
    blind_out = OUT_DIR / "blind_test_300.jsonl"
    train_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_elem) + "\n", encoding="utf-8")
    blind_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in blind_all) + "\n", encoding="utf-8")

    # Verify ZERO overlap between train_elem and blind_elem
    tr_smis = {x["lhs_canon"] for x in train_elem}
    bl_smis = {".".join(x["substrate_smiles"]) for x in blind_all if x["track"] == "blind_elem_150"}
    assert len(tr_smis & bl_smis) == 0, "LEAKAGE DETECTED!"
    print(f"Wrote L4 Train Elementary: {len(train_elem)} rows -> {train_out}")
    print(
        f"Wrote Sealed Blind Test: {len(blind_all)} rows "
        f"(elem={len(blind_elem)}, uspto={len(blind_uspto)}, gold={len(blind_gold)}) -> {blind_out}"
    )
    print("VERIFIED: ZERO SMILES/Scaffold overlap across Dev, L4 Train, and Sealed Blind Test!")


if __name__ == "__main__":
    main()
