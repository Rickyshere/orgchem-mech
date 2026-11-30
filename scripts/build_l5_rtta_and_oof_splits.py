"""Build strictly zero-leakage multi-domain L5 fine-tuning TSV and Out-of-Fold (OOF)
Dual-Track reranker pool.

Outputs under `data/splits/`:
  - `l4c_dual_oof_pool.jsonl`: ~1,200 unseen reactions (300 oMe + 50 HumanBenchmark
    + 250 SynEPD + 600 USPTO) strictly disjoint from all 5 Sealed Blind Suites,
    oMe-Gold 79, RSI-Explore/Holdout, USPTO-Val-500, AND Phase 2 L5 training!
  - `l5_finetune_multidomain.tsv`: Zero-leakage training corpus combining USPTO-2M,
    disjoint oMe, HumanBenchmark, SynEPD, ART, RSI-Explore[:400], and
    `l4_v5_100k_corpus` elementary steps (excluding ALL forbidden & OOF keys).
  - `l5_val_uspto500.tsv`: First 500 unseen reactions from `l5_uspto_2m_val.tsv`.
  - `l5_val_rsi_holdout.tsv`: 100 unseen reactions from `rsi_train_pool.jsonl[400:500]`.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_multi_blind_and_train_splits import extract_rxn_from_entry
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


def fast_set_key(smi: str) -> str:
    return ".".join(sorted({t.strip() for t in smi.split(".") if t.strip()}))


def _register_keys(target_set: set[str], subs: list[str], reags: list[str] | None = None) -> None:
    k_sub = canon_set_key(subs)
    if k_sub:
        target_set.add(k_sub)
    if reags:
        k_both = canon_set_key(list(subs) + list(reags))
        if k_both:
            target_set.add(k_both)


def _is_forbidden(forbidden: set[str], subs: list[str], reags: list[str] | None = None) -> bool:
    k_sub = canon_set_key(subs)
    if not k_sub or k_sub in forbidden:
        return True
    if reags:
        k_both = canon_set_key(list(subs) + list(reags))
        if k_both in forbidden:
            return True
    return False


def _largest_canon_product(prods: list[str], subs: list[str]) -> str:
    in_set = {canon_no_map(s) for s in subs if canon_no_map(s)}
    cand = [canon_no_map(p) for p in prods if canon_no_map(p)]
    changed = [p for p in cand if p not in in_set]
    pool = changed if changed else cand
    if not pool:
        return ""
    return max(
        pool,
        key=lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0,
    )


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261128)
    splits_dir = ROOT / "data" / "splits"
    ext_base = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "data_prep" / "sources"

    with suppress_rdkit_warnings():
        # ------------------------------------------------------------------
        # 1. Build unified strict forbidden key set (sealed + holdouts)
        # ------------------------------------------------------------------
        sealed_forbidden: set[str] = set()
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
                    if line.strip():
                        row = json.loads(line)
                        _register_keys(sealed_forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))

        ome_all = json.loads((ext_base / "oMe_Combined_mapped.json").read_text(encoding="utf-8"))["data"]
        for entry in ome_all:
            if str(entry.get("source", "")).lower() == "gold":
                ext = extract_rxn_from_entry(entry)
                if ext is not None:
                    _register_keys(sealed_forbidden, ext[0], ext[1])

        rsi_rows = [
            json.loads(l)
            for l in (splits_dir / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        rsi_explore_rows = rsi_rows[:400]
        rsi_holdout_rows = rsi_rows[400:500]
        for row in rsi_holdout_rows:
            _register_keys(sealed_forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))

        uspto_val_lines = [
            l for l in (splits_dir / "l5_uspto_2m_val.tsv").read_text(encoding="utf-8").splitlines() if "\t" in l
        ]
        uspto_val500 = uspto_val_lines[:500]
        for line in uspto_val500:
            src, _ = line.split("\t", 1)
            rct, reag = (src.split(">", 1) + [""])[:2]
            _register_keys(
                sealed_forbidden,
                [s for s in rct.split(".") if s],
                [s for s in reag.split(".") if s] if reag else [],
            )

        print(f"Base sealed/holdout forbidden keys: {len(sealed_forbidden):,}", flush=True)

        # Also protect RSI-Explore[:400] from entering the OOF pool so OOF is 100% disjoint from L5 training
        oof_forbidden = set(sealed_forbidden)
        for row in rsi_explore_rows:
            _register_keys(oof_forbidden, row.get("substrate_smiles", []), row.get("reagent_smiles", []))

        # ------------------------------------------------------------------
        # 2. Carve out OOF Dual-Track Reranker Pool (~1,200 unseen reactions)
        # ------------------------------------------------------------------
        oof_rows: list[dict] = []
        oof_keys: set[str] = set()

        def _try_add_oof(rid: str, kind: str, subs: list[str], reags: list[str], prods: list[str]) -> bool:
            subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
            reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
            prods_c = [canon_no_map(s) for s in prods if canon_no_map(s)]
            if not subs_c or not prods_c:
                return False
            if _is_forbidden(oof_forbidden, subs_c, reags_c):
                return False
            k = canon_set_key(subs_c)
            if k in oof_keys:
                return False
            oof_keys.add(k)
            _register_keys(oof_forbidden, subs_c, reags_c)
            oof_rows.append(
                {
                    "id": rid,
                    "kind": kind,
                    "substrate_smiles": subs_c,
                    "reagent_smiles": reags_c,
                    "answer_product_smiles": prods_c,
                }
            )
            return True

        # 2a. Remaining oMe_Combined (non-gold, non-blind, non-RSI) -> 300 OOF + rest for L5
        ome_pool: list[tuple[str, list[str], list[str], list[str]]] = []
        for entry in ome_all:
            if str(entry.get("source", "")).lower() == "gold":
                continue
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            if not _is_forbidden(oof_forbidden, subs, reags):
                ome_pool.append((f"OOF_OME_{entry.get('id', len(ome_pool)+1)}", subs, reags, prods))
        rng.shuffle(ome_pool)
        n_oof_ome = 0
        ome_l5_entries: list[tuple[list[str], list[str], list[str]]] = []
        for rid, subs, reags, prods in ome_pool:
            if n_oof_ome < 300 and _try_add_oof(rid, "multistep_ome", subs, reags, prods):
                n_oof_ome += 1
            else:
                ome_l5_entries.append((subs, reags, prods))

        # 2b. Remaining 350_HumanBenchmark -> 50 OOF + rest for L5
        hb_all = json.loads((ext_base / "350_HumanBenchmark_mapped.json").read_text(encoding="utf-8"))["data"]
        hb_pool: list[tuple[str, list[str], list[str], list[str]]] = []
        for entry in hb_all:
            ext = extract_rxn_from_entry(entry)
            if ext is None:
                continue
            subs, reags, prods = ext
            if not _is_forbidden(oof_forbidden, subs, reags):
                hb_pool.append((f"OOF_HB_{entry.get('id', len(hb_pool)+1)}", subs, reags, prods))
        rng.shuffle(hb_pool)
        n_oof_hb = 0
        hb_l5_entries: list[tuple[list[str], list[str], list[str]]] = []
        for rid, subs, reags, prods in hb_pool:
            if n_oof_hb < 50 and _try_add_oof(rid, "multistep_hb", subs, reags, prods):
                n_oof_hb += 1
            else:
                hb_l5_entries.append((subs, reags, prods))

        # 2c. Remaining SynEPD polar -> 250 OOF + rest for L5
        syn_all = json.loads((ROOT / "data" / "external" / "synepd" / "polar.json").read_text(encoding="utf-8"))["records"]
        syn_pool: list[tuple[str, list[str], list[str]]] = []
        for rec in syn_all:
            rsmi = str(rec.get("rsmi", "")).strip()
            if ">>" not in rsmi:
                continue
            lhs_s, rhs_s = rsmi.split(">>", 1)
            subs = [canon_no_map(s) for s in lhs_s.split(".") if canon_no_map(s)]
            prods = [canon_no_map(s) for s in rhs_s.split(".") if canon_no_map(s)]
            if subs and prods and not _is_forbidden(oof_forbidden, subs, []):
                syn_pool.append((f"OOF_SYN_{rec.get('id', len(syn_pool)+1)}", subs, prods))
        rng.shuffle(syn_pool)
        n_oof_syn = 0
        syn_l5_entries: list[tuple[list[str], list[str]]] = []
        for rid, subs, prods in syn_pool:
            if n_oof_syn < 250 and _try_add_oof(rid, "elementary_synepd", subs, [], prods):
                n_oof_syn += 1
            else:
                syn_l5_entries.append((subs, prods))

        # 2d. 600 unseen USPTO reactions from l5_uspto_2m_val.tsv[500:1100]
        n_oof_uspto = 0
        for idx, line in enumerate(uspto_val_lines[500:1300]):
            if n_oof_uspto >= 600:
                break
            src, tgt = line.split("\t", 1)
            rct, reag = (src.split(">", 1) + [""])[:2]
            subs = [s for s in rct.split(".") if s]
            reags = [s for s in reag.split(".") if s] if reag else []
            if _try_add_oof(f"OOF_USPTO_{idx+500}", "macro_uspto", subs, reags, [tgt.strip()]):
                n_oof_uspto += 1

        rng.shuffle(oof_rows)
        oof_path = splits_dir / "l4c_dual_oof_pool.jsonl"
        oof_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in oof_rows) + "\n",
            encoding="utf-8",
        )
        print(
            f"Built OOF Dual-Track Pool: {len(oof_rows)} reactions "
            f"(oMe={n_oof_ome}, HB={n_oof_hb}, SynEPD={n_oof_syn}, USPTO={n_oof_uspto}) -> {oof_path}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 3. Build Phase 2 L5 Multi-Domain Fine-Tuning Corpus + Val TSVs
        # ------------------------------------------------------------------
        l5_forbidden = set(sealed_forbidden)
        for r in oof_rows:
            _register_keys(l5_forbidden, r["substrate_smiles"], r["reagent_smiles"])

        # Write two validation TSVs (USPTO-500 and RSI-Holdout-100)
        val_uspto_path = splits_dir / "l5_val_uspto500.tsv"
        val_uspto_path.write_text("\n".join(uspto_val500) + "\n", encoding="utf-8")

        val_rsi_lines: list[str] = []
        for r in rsi_holdout_rows:
            subs = [canon_no_map(s) for s in r.get("substrate_smiles", []) if canon_no_map(s)]
            reags = [canon_no_map(s) for s in r.get("reagent_smiles", []) if canon_no_map(s)]
            prd = _largest_canon_product(r.get("answer_product_smiles", []), subs)
            if subs and prd:
                rct_s = ".".join(sorted(subs))
                reag_s = ".".join(sorted(reags))
                src = f"{rct_s}>{reag_s}" if reag_s else rct_s
                val_rsi_lines.append(f"{src}\t{prd}")
        val_rsi_path = splits_dir / "l5_val_rsi_holdout.tsv"
        val_rsi_path.write_text("\n".join(val_rsi_lines) + "\n", encoding="utf-8")
        print(f"Built Val TSVs: USPTO={len(uspto_val500)}, RSI-Holdout={len(val_rsi_lines)}", flush=True)

        # Collect domain reactions (strictly checked against l5_forbidden)
        domain_pairs: list[tuple[str, str, int]] = []  # (src, tgt, weight)

        def _add_domain(subs: list[str], reags: list[str], prods: list[str], weight: int) -> int:
            subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
            reags_c = [canon_no_map(s) for s in reags if canon_no_map(s)]
            prd = _largest_canon_product(prods, subs_c)
            if not subs_c or not prd:
                return 0
            if _is_forbidden(l5_forbidden, subs_c, reags_c):
                return 0
            rct_s = ".".join(sorted(subs_c))
            reag_s = ".".join(sorted(reags_c))
            src = f"{rct_s}>{reag_s}" if reag_s else rct_s
            if len(src) > 220 or len(prd) > 160:
                return 0
            domain_pairs.append((src, prd, weight))
            return 1

        cnt_ome = sum(_add_domain(s, rg, p, 15) for s, rg, p in ome_l5_entries)
        cnt_hb = sum(_add_domain(s, rg, p, 20) for s, rg, p in hb_l5_entries)
        cnt_syn = sum(_add_domain(s, [], p, 10) for s, p in syn_l5_entries)
        cnt_rsi = sum(
            _add_domain(r.get("substrate_smiles", []), r.get("reagent_smiles", []), r.get("answer_product_smiles", []), 12)
            for r in rsi_explore_rows
        )

        # ART Grossman multi-step reactions (overall s0 -> s_last)
        cnt_art = 0
        art_path = ext_base / "art_augmented_reactions.json"
        if art_path.exists():
            art_rxns = json.loads(art_path.read_text(encoding="utf-8")).get("reactions", [])
            for r in art_rxns:
                steps = r.get("steps") or []
                if not steps:
                    continue
                s0 = [t for t in str(steps[0].get("reactants", "")).split(".") if t.strip()]
                sl = [t for t in str(steps[-1].get("products", "")).split(".") if t.strip()]
                # Move bare catalytic [H+] / [OH-] to reagent side if present
                subs_clean = [t for t in s0 if t not in ("[H+]", "[OH-]", "O")]
                if not subs_clean:
                    subs_clean = s0
                conds = [c.get("text", "") for c in (r.get("conditions") or []) if isinstance(c, dict)]
                reag_smis = [t for t in s0 if t in ("[H+]", "[OH-]")]
                cnt_art += _add_domain(subs_clean, reag_smis, sl, 6)

        # Disjoint elementary steps from l4_v5_100k_corpus.jsonl (1x)
        cnt_v5 = 0
        seen_elem: set[tuple[str, str]] = set()
        v5_path = splits_dir / "l4_v5_100k_corpus.jsonl"
        if v5_path.exists():
            for line in v5_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("fmt") == "arrow_smi":
                    # Only smirks rows have clean RHS target SMILES without arrow-replay overhead
                    continue
                sm = row.get("smirks", "")
                if ">>" not in sm:
                    continue
                lhs, rhs = sm.split(">>", 1)
                subs = [canon_no_map(t) for t in lhs.split(".") if canon_no_map(t)]
                prods = [canon_no_map(t) for t in rhs.split(".") if canon_no_map(t)]
                prd = _largest_canon_product(prods, subs)
                if not subs or not prd or _is_forbidden(l5_forbidden, subs, []):
                    continue
                rct_s = ".".join(sorted(subs))
                if len(rct_s) > 220 or len(prd) > 160 or (rct_s, prd) in seen_elem:
                    continue
                seen_elem.add((rct_s, prd))
                domain_pairs.append((rct_s, prd, 1))
                cnt_v5 += 1

        print(
            f"Domain additions (unique): oMe={cnt_ome} (x15), HB={cnt_hb} (x20), "
            f"SynEPD={cnt_syn} (x10), RSI-Explore={cnt_rsi} (x12), ART={cnt_art} (x6), L4-elem={cnt_v5} (x1)",
            flush=True,
        )

        # Stream USPTO-2M train TSV and filter against l5_forbidden
        train_out = splits_dir / "l5_finetune_multidomain.tsv"
        uspto_src = splits_dir / "l5_uspto_2m_train.tsv"
        all_lines: list[str] = []
        leak_skips = 0
        uspto_kept = 0
        with uspto_src.open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" not in line:
                    continue
                src, tgt = line.rstrip("\r\n").split("\t", 1)
                rct, reag = (src.split(">", 1) + [""])[:2]
                k1 = fast_set_key(rct)
                k2 = fast_set_key(f"{rct}.{reag}") if reag else ""
                if k1 in l5_forbidden or (k2 and k2 in l5_forbidden):
                    leak_skips += 1
                    continue
                all_lines.append(f"{src}\t{tgt}")
                uspto_kept += 1

        for src, tgt, w in domain_pairs:
            line = f"{src}\t{tgt}"
            for _ in range(w):
                all_lines.append(line)

        rng.shuffle(all_lines)
        with train_out.open("w", encoding="utf-8", newline="\n") as f:
            for ln in all_lines:
                f.write(ln + "\n")

        # 4. Hard zero-leakage audit
        train_keys: set[str] = set()
        for ln in all_lines:
            src = ln.split("\t", 1)[0]
            rct, reag = (src.split(">", 1) + [""])[:2]
            train_keys.add(fast_set_key(rct))
            if reag:
                train_keys.add(fast_set_key(f"{rct}.{reag}"))
        oof_check_keys = set()
        for r in oof_rows:
            _register_keys(oof_check_keys, r["substrate_smiles"], r["reagent_smiles"])

        assert len(train_keys & sealed_forbidden) == 0, "LEAKAGE into sealed/holdout!"
        assert len(train_keys & oof_check_keys) == 0, "LEAKAGE into OOF pool!"

        print(
            f"\nZERO-LEAKAGE AUDIT PASSED in {time.perf_counter()-t0:.1f}s:\n"
            f"  USPTO kept={uspto_kept:,} (leak_skips={leak_skips}) + weighted domain={len(all_lines)-uspto_kept:,}\n"
            f"  Total lines -> {train_out}: {len(all_lines):,} ({train_out.stat().st_size/(1024*1024):.1f} MB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
