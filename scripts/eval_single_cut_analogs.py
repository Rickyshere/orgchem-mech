"""Single-cut reaction analogy experiment on the audited Tier-1 pool and Tier-2 dev.

Index reactions S-R + partners -> P-R by (S, partners, conditions). For a query
S-R' with identical partners and conditions, propose P-R'. Only a single bond
outside rings is cut. Competing regioisomers of an exemplar are excluded when
the same R can be detached at several inequivalent sites. Products are target
hypotheses only. No reaction steps or mechanism confidence are inferred here.
The fragmentation approach is adapted from Hussain & Rea (doi:10.1021/ci900450m).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

from rdkit import Chem

from analyze_errors_by_family import (
    DEV918_SUITES, SUITE_MAP, _cand_matches, _canon, _compose_condition_input, _target_set,
)
from audit_split_isolation import _canon_key_list, run_audit
from orgchem_mech.chem.elementary_beam_search import BeamSearchPathway, unfold_macro_pathway_to_elementary_chain
from orgchem_mech.chem.forward_predictor import _beam_pathway_to_candidate, predict_substrate_reaction_pathways
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/splits"
REFERENCE = SPLITS / "jev_10x_oof_pool.jsonl"
N_FOLDS = 5


@lru_cache(maxsize=32000)
def _canonical(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def _substrates(row: dict) -> tuple[str, ...]:
    parts = [_canonical(s) for sub in row["substrate_smiles"] for s in sub.split(".")]
    return tuple(sorted(parts)) if all(parts) else ()


@lru_cache(maxsize=32000)
def _cuts(smi: str) -> dict[str, str]:
    """Map each detachable group to its unique complementary core (symmetry OK)."""
    mol = Chem.MolFromSmiles(smi)
    sides = defaultdict(set)
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(1, 1)])
        left, right = Chem.MolToSmiles(cut).split(".")
        sides[left].add(right)
        sides[right].add(left)
    return {group: next(iter(cores)) for group, cores in sides.items() if len(cores) == 1}


@lru_cache(maxsize=32000)
def _size(smi: str) -> int:
    return Chem.MolFromSmiles(smi).GetNumHeavyAtoms()


def _inputs(subs, conditions):
    for i, reactant in enumerate(subs):
        if i and reactant == subs[i - 1]:
            continue
        partners = subs[:i] + subs[i + 1:]
        for group, core in _cuts(reactant).items():
            # Count only real atoms; RDKit's heavy-atom count excludes '*'.
            sizable_core = _size(core) >= max(3, _size(reactant) / 2)
            yield (core, partners, conditions), group, sizable_core


def _fold(subs):
    key = _canon_key_list(list(subs))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % N_FOLDS


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reference_coverage(reference_rows, dev_batches):
    """Input-only ceilings: could any reference even match the condition or core?"""
    conditions = {_compose_condition_input(row) for row in reference_rows}
    groups = defaultdict(set)
    for row in reference_rows:
        for key, group, sizable in _inputs(_substrates(row), ""):
            if sizable:
                groups[key].add(group)
    result = {}
    for suite, rows in dev_batches.items():
        structural = sum(
            any(sizable and any(other != group for other in groups.get(key, ()))
                for key, group, sizable in _inputs(_substrates(row), ""))
            for row in rows
        )
        result[suite] = dict(exact_condition_seen=sum(_compose_condition_input(r) in conditions for r in rows),
                             sizable_shared_core_and_exact_partners_ignoring_condition=structural)
    return result


class AnalogIndex:
    def __init__(self):
        self.by_core = defaultdict(set)
        self.stats = Counter()

    def add(self, row, subs, fold):
        products = {_canonical(p) for raw in row["answer_product_smiles"] for p in raw.split(".")}
        changed = products.difference(subs, {""})
        if not subs or not changed:
            self.stats["invalid_or_no_changed_product"] += 1
            return
        sizes = {p: _size(p) for p in changed}
        largest = [p for p, n in sizes.items() if n == max(sizes.values())]
        if len(largest) != 1:
            self.stats["tied_major_product"] += 1
            return
        product_cuts = _cuts(largest[0])
        used = False
        for key, group, sizable in _inputs(subs, _compose_condition_input(row)):
            new_core = product_cuts.get(group)
            if new_core and new_core != key[0]:
                self.by_core[key].add((group, new_core, fold, subs, sizable))
                used = True
        self.stats["indexed" if used else "no_shared_cut"] += 1

    def propose(self, subs, conditions, excluded_fold=None):
        products = defaultdict(set)
        for key, group, sizable in _inputs(subs, conditions):
            for old_group, new_core, fold, reference, ref_sizable in self.by_core.get(key, ()):
                if fold == excluded_fold or group == old_group:
                    continue
                fragments = Chem.MolFromSmiles(new_core + "." + group)
                if fragments is None:
                    self.stats["invalid_fragment_pair"] += 1
                    continue
                params = Chem.MolzipParams()
                params.label = Chem.MolzipLabel.Isotope
                product = Chem.molzip(fragments, params)
                # A new attachment can create invalid valence or aromaticity.
                if Chem.SanitizeMol(product, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                    self.stats["invalid_attachment"] += 1
                    continue
                smi = Chem.MolToSmiles(product)
                if smi not in subs:
                    support = products[smi]
                    if sizable and ref_sizable:
                        support.add(reference)
        return products


def _condition_ablation(index, rows):
    """Optimistic target recall with the condition field removed on both sides.

    Keep exact partners and the sizable shared core on both substrates. This
    diagnostic pool never enters beam search or the paired accuracy estimates.
    """
    unconditioned = AnalogIndex()
    for (core, partners, _), records in index.by_core.items():
        unconditioned.by_core[core, partners, ""].update(r for r in records if r[4])
    counts = Counter(n=0, proposed=0, pool_hit=0, unique=0, unique_correct=0)
    for row in rows:
        counts["n"] += 1
        products = {p for p, refs in unconditioned.propose(_substrates(row), "").items() if refs}
        if products:
            targets = _target_set(row)
            hit = any(_canon(p) in targets for p in products)
            counts["proposed"] += 1
            counts["pool_hit"] += hit
            counts["unique"] += len(products) == 1
            counts["unique_correct"] += hit and len(products) == 1
    return dict(counts)


def _unfold_target(row, product, conditions, budget_ms):
    subs = [frag for s in row["substrate_smiles"] for frag in s.split(".") if frag]
    steps = unfold_macro_pathway_to_elementary_chain(
        subs, conditions.l5_reagent_smiles or conditions.raw_conditions, product,
        parsed_cond_json=conditions.parsed_json, max_elapsed_ms=budget_ms,
    )
    if not steps:
        return None, "no_chain"
    if product not in {_canonical(f) for f in steps[-1].all_product_smiles.split(".")}:
        return None, "terminal_mismatch"
    path = BeamSearchPathway(
        pathway_id="single_cut_unfolded", reactant_smiles=".".join(subs),
        major_product_smiles=product, all_product_smiles=steps[-1].all_product_smiles,
        total_score=0.0, depth=len(steps), steps=steps, is_astar_unfolded=True,
    )
    candidate = _beam_pathway_to_candidate(path, conditions)
    audit = audit_predicted_pathway(candidate)
    if audit.step_count != len(steps) or not audit.passed_strict_gate or audit.charge_conserved_ratio != 1.0:
        return None, "gate_rejected"
    return candidate, "verified"


def _paired_case(row, product, unfold_ms=0.0):
    # Both arms share the actual candidates from a single wall-clock-limited
    # beam run. The analog arm may promote an existing audited elementary path.
    started = time.perf_counter()
    _, conditions, cands = predict_substrate_reaction_pathways(
        ".".join(row["substrate_smiles"]), _compose_condition_input(row),
        beam_search_only=True, max_verified=8,
    )
    beam_s = time.perf_counter() - started
    start = time.perf_counter()
    choice = 0
    status = "absent"
    for i, cand in enumerate(cands):
        if _canonical(cand.major_product_smiles) != product:
            continue
        if i == 0:
            status = "already_first"
            break
        if not cand.pathway_id.startswith(("l2_beam_", "l5_unfolded_")):
            status = "no_elementary_chain"
            continue
        audit = audit_predicted_pathway(cand)
        if audit.step_count and audit.passed_strict_gate and audit.charge_conserved_ratio == 1.0:
            choice, status = i, "promoted"
            break
        status = "gate_rejected"
    ranked = cands[choice:choice + 1] + cands[:choice] + cands[choice + 1:]
    unfold_status = "not_attempted"
    if unfold_ms > 0 and status not in ("already_first", "promoted"):
        candidate, unfold_status = _unfold_target(row, product, conditions, unfold_ms)
        if candidate is not None:
            ranked = [candidate] + [p for p in cands if _canonical(p.major_product_smiles) != product][:7]
    select_ms = 1000 * (time.perf_counter() - start)
    targets = _target_set(row)
    in_set = {_canon(s) for s in row["substrate_smiles"]}

    def score(paths):
        if not paths:
            return dict(top1=False, top4=False, pool=False, gate=False, prob=0.0)
        first = paths[0]
        report = audit_predicted_pathway(first)
        hits = [_cand_matches(p, targets, in_set) for p in paths]
        prob = first.calibrated_prob or first.jev_plausibility or report.mech_plausibility_score or 0.0
        return dict(top1=hits[0], top4=any(hits[:4]), pool=any(hits),
                    gate=report.passed_strict_gate, prob=prob)

    base = score(cands)
    changed = choice != 0 or unfold_status == "verified"
    return dict(id=row["id"], status=status, unfold=unfold_status, base=base,
                analog=score(ranked) if changed else base, beam_s=round(beam_s, 3), select_ms=round(select_ms, 3))


def _summarize_pairs(records):
    import numpy as np
    from train_l6_chem_jev_lite import _compute_ece_and_brier

    result = {"n": len(records), "status": dict(Counter(r["status"] for r in records))}
    result["unfold"] = dict(Counter(r["unfold"] for r in records))
    for arm in ("base", "analog"):
        values = [r[arm] for r in records]
        ece, brier = _compute_ece_and_brier(
            np.array([v["prob"] for v in values]), np.array([int(v["top1"]) for v in values])
        )
        result[arm] = {key: sum(v[key] for v in values) for key in ("top1", "top4", "pool", "gate")}
        result[arm].update(top1_ece=ece if values else None, brier=brier if values else None)
    result["won"] = sum(r["analog"]["top1"] and not r["base"]["top1"] for r in records)
    result["lost"] = sum(r["base"]["top1"] and not r["analog"]["top1"] for r in records)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true", help="Additionally run the current beam on corroborated inputs")
    parser.add_argument("--oof-per-fold", type=int, default=10, help="Paired cases per fold, selected by hashed ID")
    parser.add_argument("--unfold-ms", type=float, default=0.0, help="Targeted unfolding budget after a missing chain")
    args = parser.parse_args()
    if args.oof_per_fold < 1 or not 0 <= args.unfold_ms < float("inf"):
        parser.error("Use a positive OOF sample size and a finite nonnegative unfolding budget")
    os.environ["ORGCHEM_LLM_COND_PARSER"] = "deterministic"
    status, audit = run_audit()
    overlap = audit["tier1_vs_tier2_sub_key_overlaps"]["jev_10x_oof_pool"]
    if status or overlap or not audit["tier1_summary"]["jev_10x_oof_pool"]["exists"]:
        raise RuntimeError("Reference split failed isolation audit")
    rows = _read(REFERENCE)
    inputs = [_substrates(row) for row in rows]
    folds = [_fold(subs) for subs in inputs]
    index = AnalogIndex()
    started = time.perf_counter()
    for row, subs, fold in zip(rows, inputs, folds):
        index.add(row, subs, fold)
    print(f"Built {len(index.by_core)} keys: {index.stats}", flush=True)
    build_s = time.perf_counter() - started
    summaries = {}
    batches = {"tier1_oof": rows}
    triggered = []
    # Quantify the complementary coverage of target-only hypotheses against
    # the published Dev-918 pool. This union is an upper bound before ranking.
    baseline_path = ROOT / "data/rsi_logs/error_analysis_phase3_dev918_det.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not baseline["beam_search_only"] or baseline["cond_mode"] != "deterministic":
        raise ValueError("Historical pool and analog benchmark inputs differ")
    archived = {(r["suite"], r["id"]): r for r in baseline["samples"]}

    def evaluate(name, batch, substrates, excluded_folds):
        counts = Counter(n=0, proposed=0, unique=0, unique_correct=0, pool_hit=0,
                         corroborated=0, corroborated_correct=0)
        query_s = 0.0
        extra_hits = baseline_hits = 0
        for i, (row, subs, fold) in enumerate(zip(batch, substrates, excluded_folds)):
            counts["n"] += 1
            start = time.perf_counter()
            products = index.propose(subs, _compose_condition_input(row), fold)
            query_s += time.perf_counter() - start
            targets = _target_set(row)
            hit = any(_canon(p) in targets for p in products)
            if name != "tier1_oof":
                previous = archived[name, row["id"]]
                if targets != set(previous["targets"]) or previous["conditions"] != _compose_condition_input(row):
                    raise ValueError(f"Historical sample definition differs for {row['id']}")
                baseline_hits += previous["hit_pool"]
                extra_hits += hit and not previous["hit_pool"]
            if not products:
                continue
            counts["proposed"] += 1
            counts["pool_hit"] += hit
            if len(products) == 1:
                counts["unique"] += 1
                counts["unique_correct"] += hit
                product, support = next(iter(products.items()))
                if len(support) >= 2:
                    counts["corroborated"] += 1
                    counts["corroborated_correct"] += hit
                    triggered.append((name, i, product))
        summaries[name] = {**counts, "query_s": round(query_s, 3)}
        if name != "tier1_oof":
            summaries[name].update(archived_pool_hits=baseline_hits, additional_target_hits=extra_hits)
        print(name, summaries[name], flush=True)

    evaluate("tier1_oof", rows, inputs, folds)
    for suite in DEV918_SUITES:
        batch = _read(SPLITS / SUITE_MAP[suite])
        batches[suite] = batch
        evaluate(suite, batch, list(map(_substrates, batch)), [None] * len(batch))
    results = dict(
        reference=REFERENCE.name, reference_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        archived_pool_baseline=baseline_path.name,
        dev_input_coverage=_reference_coverage(rows, {s: batches[s] for s in DEV918_SUITES}),
        fukuyama_condition_ablation=dict(
            match_conditions=False, require_sizable_core=True, exact_partners=True,
            **_condition_ablation(index, batches["fukuyama120_with_cond"]),
        ),
        tier3_leaks=audit["total_tier3_leak_count"], folds=N_FOLDS,
        benchmark=dict(paired=args.paired, oof_per_fold=args.oof_per_fold, beam_search_only=True,
                       max_verified=8, cond_mode="deterministic", dev_suites=DEV918_SUITES, unfold_ms=args.unfold_ms),
        build_s=round(build_s, 3), keys=len(index.by_core), reference_outcomes=index.stats, suites=summaries,
    )
    if args.paired:
        oof = [t for t in triggered if t[0] == "tier1_oof"]
        selected = []
        for fold in range(N_FOLDS):
            eligible = [t for t in oof if folds[t[1]] == fold]
            eligible.sort(key=lambda t: hashlib.sha256(rows[t[1]]["id"].encode()).digest())
            selected.extend(eligible[:args.oof_per_fold])
        selected.extend(t for t in triggered if t[0] != "tier1_oof")
        cases = []
        for name, i, product in selected:
            case = _paired_case(batches[name][i], product, args.unfold_ms)
            case.update(suite=name, fold=folds[i] if name == "tier1_oof" else None)
            cases.append(case)
            if len(cases) % 10 == 0:
                print(f"Paired {len(cases)}/{len(selected)}", flush=True)
        results["paired"] = {
            "tier1_oof": _summarize_pairs([c for c in cases if c["suite"] == "tier1_oof"]),
            "tier2_dev": _summarize_pairs([c for c in cases if c["suite"] != "tier1_oof"]),
        }
        results["cases"] = cases
    out = ROOT / "data/rsi_logs" / ("single_cut_analogs_paired.json" if args.paired else "single_cut_analogs.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
