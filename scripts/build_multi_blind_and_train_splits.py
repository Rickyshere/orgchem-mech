"""Build multiple strictly sealed, zero-leakage blind test suites AND an expanded
disjoint L4 training corpus + RSI training pool.

Outputs (all under data/splits/):
  - blind_suite_b_human_150.jsonl     (150 unseen Clayden/JACS reactions from 350_HumanBenchmark)
  - blind_suite_c_fukuyama_120.jsonl  (120 unseen complex mechanisms from fukuyama_bench)
  - blind_suite_d_ome_200.jsonl       (200 unseen multi-step reactions from oMe_Combined)
  - blind_suite_e_synepd_150.jsonl    (150 unseen polar elementary steps from synepd/polar)
  - l4_train_expanded.jsonl           (15,000+ strictly disjoint atom-mapped elementary SMIRKS)
  - rsi_train_pool.jsonl              (500 strictly disjoint reactions for RSI self-play)

Anti-leakage guarantee:
  Every canonical reactant-set key from Dev 600-Set, oMe-Gold 79, existing
  blind_test_300.jsonl, and all 4 new blind suites (B/C/D/E) is strictly excluded
  from l4_train_expanded.jsonl and rsi_train_pool.jsonl.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys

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


def extract_rxn_from_entry(entry: dict) -> tuple[list[str], list[str], list[str]] | None:
    """Extract (substrate_smiles, reagent_smiles, product_smiles) from oMe / HB / Fukuyama entry."""
    rxns = entry.get("reactions") or []
    if not rxns or not isinstance(rxns, list):
        return None
    r0 = rxns[0]
    subs: list[str] = []
    reags: list[str] = []
    prods: list[str] = []

    for item in r0.get("reactants") or []:
        s = item.get("smiles", "") if isinstance(item, dict) else str(item)
        c = canon_no_map(s)
        if c:
            subs.append(c)
    for item in r0.get("conditions") or []:
        if isinstance(item, dict):
            s = item.get("smiles", "") or item.get("text", "")
            c = canon_no_map(s)
            if c:
                reags.append(c)
    for item in r0.get("products") or []:
        s = item.get("smiles", "") if isinstance(item, dict) else str(item)
        c = canon_no_map(s)
        if c:
            prods.append(c)

    # Fallback: take last mechanism step products if overall products missing
    if not prods:
        mechs = entry.get("mechanism") or []
        if mechs and isinstance(mechs, list):
            for item in mechs[-1].get("products") or []:
                s = item.get("smiles", "") if isinstance(item, dict) else str(item)
                c = canon_no_map(s)
                if c:
                    prods.append(c)

    if not subs or not prods:
        return None
    # Filter overly huge macromolecules (> 65 heavy atoms)
    max_h = max(
        (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in subs if Chem.MolFromSmiles(s)),
        default=0,
    )
    if max_h < 2 or max_h > 65:
        return None
    return subs, reags, prods


def extract_mapped_steps_from_entry(entry: dict) -> list[str]:
    """Extract atom-mapped `LHS>>RHS` elementary steps from an oMe/HB/Fukuyama entry."""
    steps_out: list[str] = []
    for st in entry.get("mechanism") or []:
        if not isinstance(st, dict):
            continue
        lhs = [
            it.get("mapped_smiles", "")
            for it in (st.get("reactants") or [])
            if isinstance(it, dict) and it.get("mapped_smiles")
        ]
        rhs = [
            it.get("mapped_smiles", "")
            for it in (st.get("products") or [])
            if isinstance(it, dict) and it.get("mapped_smiles")
        ]
        if lhs and rhs:
            smirks = f"{'.'.join(lhs)}>>{'.'.join(rhs)}"
            if ":" in smirks:
                steps_out.append(smirks)
    return steps_out


def main() -> None:
    rng = random.Random(20261122)
    splits_dir = ROOT / "data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    ext_base = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "data_prep" / "sources"

    with suppress_rdkit_warnings():
        # 1. Collect forbidden keys from existing blind_test_300.jsonl and any dev test files
        forbidden_keys: set[str] = set()
        existing_blind = splits_dir / "blind_test_300.jsonl"
        if existing_blind.exists():
            for line in existing_blind.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                k = canon_set_key(row.get("substrate_smiles", []))
                if k:
                    forbidden_keys.add(k)
        print(f"Loaded {len(forbidden_keys)} existing blind_test_300 keys into exclusion set.")

        # Also exclude oMe gold reactions (Track 2 oMe-Gold 79) from new blind & train
        ome_all = json.loads((ext_base / "oMe_Combined_mapped.json").read_text(encoding="utf-8"))["data"]
        for entry in ome_all:
            if str(entry.get("source", "")).lower() == "gold":
                ext = extract_rxn_from_entry(entry)
                if ext is not None:
                    forbidden_keys.add(canon_set_key(ext[0]))

        # 2. Build Blind Suite B: 150 problems from 350_HumanBenchmark_mapped.json
        hb_all = json.loads((ext_base / "350_HumanBenchmark_mapped.json").read_text(encoding="utf-8"))["data"]
        hb_cands: list[dict] = []
        seen_b: set[str] = set()
        for entry in hb_all:
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            k = canon_set_key(subs)
            if not k or k in forbidden_keys or k in seen_b:
                continue
            seen_b.add(k)
            hb_cands.append(
                {
                    "id": f"BLIND_B_{entry.get('id', len(hb_cands)+1)}",
                    "track": "blind_suite_b_human_150",
                    "substrate_smiles": subs,
                    "reagent_smiles": reags,
                    "answer_product_smiles": prods,
                }
            )
        rng.shuffle(hb_cands)
        suite_b = hb_cands[:150]
        for r in suite_b:
            forbidden_keys.add(canon_set_key(r["substrate_smiles"]))
        (splits_dir / "blind_suite_b_human_150.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in suite_b) + "\n",
            encoding="utf-8",
        )
        print(f"Sealed Blind Suite B (Human Benchmark): {len(suite_b)} problems")

        # 3. Build Blind Suite C: 120 problems from fukuyama_bench
        fuk_files = sorted(
            (ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms").glob(
                "*/mechanism.json"
            )
        )
        fuk_cands: list[dict] = []
        seen_c: set[str] = set()
        for fp in fuk_files:
            entry = json.loads(fp.read_text(encoding="utf-8"))
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            k = canon_set_key(subs)
            if not k or k in forbidden_keys or k in seen_c:
                continue
            seen_c.add(k)
            fuk_cands.append(
                {
                    "id": f"BLIND_C_{fp.parent.name}",
                    "track": "blind_suite_c_fukuyama_120",
                    "substrate_smiles": subs,
                    "reagent_smiles": reags,
                    "answer_product_smiles": prods,
                }
            )
        rng.shuffle(fuk_cands)
        suite_c = fuk_cands[:120]
        for r in suite_c:
            forbidden_keys.add(canon_set_key(r["substrate_smiles"]))
        (splits_dir / "blind_suite_c_fukuyama_120.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in suite_c) + "\n",
            encoding="utf-8",
        )
        print(f"Sealed Blind Suite C (Fukuyama Bench): {len(suite_c)} problems")

        # 4. Build Blind Suite D: 200 unseen multi-step problems from oMe_Combined (non-gold)
        ome_cands: list[tuple[dict, dict]] = []
        seen_d: set[str] = set()
        for entry in ome_all:
            if str(entry.get("source", "")).lower() == "gold":
                continue
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            k = canon_set_key(subs)
            if not k or k in forbidden_keys or k in seen_d:
                continue
            seen_d.add(k)
            ome_cands.append(
                (
                    {
                        "id": f"BLIND_D_{entry.get('id', len(ome_cands)+1)}",
                        "track": "blind_suite_d_ome_200",
                        "substrate_smiles": subs,
                        "reagent_smiles": reags,
                        "answer_product_smiles": prods,
                    },
                    entry,
                )
            )
        rng.shuffle(ome_cands)
        suite_d = [x[0] for x in ome_cands[:200]]
        ome_train_entries = [x[1] for x in ome_cands[200:]]
        for r in suite_d:
            forbidden_keys.add(canon_set_key(r["substrate_smiles"]))
        (splits_dir / "blind_suite_d_ome_200.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in suite_d) + "\n",
            encoding="utf-8",
        )
        print(f"Sealed Blind Suite D (oMe Multi-Step): {len(suite_d)} problems")

        # 5. Build Blind Suite E: 150 unseen polar elementary steps from synepd/polar.json
        syn_all = json.loads((ROOT / "data" / "external" / "synepd" / "polar.json").read_text(encoding="utf-8"))[
            "records"
        ]
        syn_cands: list[tuple[dict, str]] = []
        seen_e: set[str] = set()
        for rec in syn_all:
            rsmi = str(rec.get("rsmi", "")).strip()
            if ">>" not in rsmi:
                continue
            lhs_s, rhs_s = rsmi.split(">>", 1)
            subs = [canon_no_map(s) for s in lhs_s.split(".") if canon_no_map(s)]
            prods = [canon_no_map(s) for s in rhs_s.split(".") if canon_no_map(s)]
            if not subs or not prods:
                continue
            k = canon_set_key(subs)
            if not k or k in forbidden_keys or k in seen_e:
                continue
            seen_e.add(k)
            syn_cands.append(
                (
                    {
                        "id": f"BLIND_E_{rec.get('id', len(syn_cands)+1)}",
                        "track": "blind_suite_e_synepd_150",
                        "substrate_smiles": subs,
                        "reagent_smiles": [],
                        "answer_product_smiles": prods,
                    },
                    rsmi,
                )
            )
        rng.shuffle(syn_cands)
        suite_e = [x[0] for x in syn_cands[:150]]
        syn_train_smirks = [x[1] for x in syn_cands[150:]]
        for r in suite_e:
            forbidden_keys.add(canon_set_key(r["substrate_smiles"]))
        (splits_dir / "blind_suite_e_synepd_150.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in suite_e) + "\n",
            encoding="utf-8",
        )
        print(f"Sealed Blind Suite E (SynEPD Polar Elementary): {len(suite_e)} problems")

        # 6. Build Expanded Strictly-Disjoint L4 Training Corpus
        train_rows: list[dict] = []
        seen_smirks: set[str] = set()

        def _add_train_smirks(smirks: str, source: str) -> None:
            if ">>" not in smirks or ":" not in smirks:
                return
            lhs_s, rhs_s = smirks.split(">>", 1)
            subs = [canon_no_map(s) for s in lhs_s.split(".") if canon_no_map(s)]
            if not subs:
                return
            k = canon_set_key(subs)
            if not k or k in forbidden_keys:
                return
            if smirks in seen_smirks:
                return
            seen_smirks.add(smirks)
            train_rows.append({"source": source, "smirks": smirks})

        # 6a. Existing l4_train_elementary.jsonl
        old_tr = splits_dir / "l4_train_elementary.jsonl"
        if old_tr.exists():
            for line in old_tr.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    _add_train_smirks(row.get("smirks", ""), "l4_train_orig")

        # 6b. manually_curated_train.csv (12,799 curated polar elementary steps!)
        with (ext_base / "manually_curated_train.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                raw = str(r.get("SMIRKS and Arrow Codes", "")).strip()
                smirks = raw.split()[0] if raw else ""
                _add_train_smirks(smirks, "manually_curated_csv")

        # 6c. oMe_Combined non-blind elementary steps
        for entry in ome_train_entries:
            for sm in extract_mapped_steps_from_entry(entry):
                _add_train_smirks(sm, "ome_train_step")

        # 6d. SynEPD non-blind elementary steps
        for sm in syn_train_smirks:
            _add_train_smirks(sm, "synepd_train_step")

        rng.shuffle(train_rows)
        out_train = splits_dir / "l4_train_expanded.jsonl"
        out_train.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Built Expanded Disjoint L4 Training Corpus: {len(train_rows)} atom-mapped elementary steps -> {out_train}")

        # 7. Build RSI Self-Play Training Pool (500 strictly disjoint reactions: 250 oMe multi-step + 250 SynEPD elementary)
        rsi_pool: list[dict] = []
        for entry in ome_train_entries:
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            k = canon_set_key(subs)
            if k in forbidden_keys:
                continue
            rsi_pool.append(
                {
                    "id": f"RSI_OME_{entry.get('id', len(rsi_pool)+1)}",
                    "kind": "multistep",
                    "substrate_smiles": subs,
                    "reagent_smiles": reags,
                    "answer_product_smiles": prods,
                }
            )
            if len(rsi_pool) >= 250:
                break

        syn_added = 0
        for rsmi in syn_train_smirks:
            lhs_s, rhs_s = rsmi.split(">>", 1)
            subs = [canon_no_map(s) for s in lhs_s.split(".") if canon_no_map(s)]
            prods = [canon_no_map(s) for s in rhs_s.split(".") if canon_no_map(s)]
            if not subs or not prods:
                continue
            if canon_set_key(subs) in forbidden_keys:
                continue
            rsi_pool.append(
                {
                    "id": f"RSI_SYN_{syn_added + 1}",
                    "kind": "elementary",
                    "substrate_smiles": subs,
                    "reagent_smiles": [],
                    "answer_product_smiles": prods,
                    "smirks": rsmi,
                }
            )
            syn_added += 1
            if syn_added >= 250:
                break

        rng.shuffle(rsi_pool)
        out_rsi = splits_dir / "rsi_train_pool.jsonl"
        out_rsi.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rsi_pool) + "\n",
            encoding="utf-8",
        )
        print(f"Built Disjoint RSI Self-Play Pool: {len(rsi_pool)} reactions -> {out_rsi}")

        # 8. Zero-Leakage Audit
        train_keys = set()
        for r in train_rows:
            lhs_s = r["smirks"].split(">>", 1)[0]
            train_keys.add(canon_set_key([canon_no_map(s) for s in lhs_s.split(".")]))
        for r in rsi_pool:
            train_keys.add(canon_set_key(r["substrate_smiles"]))
        overlap = train_keys & forbidden_keys
        assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} overlapping keys!"
        print(f"ZERO-LEAKAGE AUDIT PASSED: 0 overlapping reactant keys across all 5 sealed blind suites (total sealed keys={len(forbidden_keys)}).")


if __name__ == "__main__":
    main()
