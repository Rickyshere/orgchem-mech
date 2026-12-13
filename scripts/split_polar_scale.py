"""Freeze a single scaffold/family challenge, nested training order and aggregate isolation proof."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.build_polar_scale import CORPUS, WORK, digest, encode, signature
from scripts.polar_edit_data import group_folds, load_examples
from orgchem_mech.chem.polar_edit_graph import materialize
from scripts.audit_split_isolation import _load_split_stats, run_audit

DEV = ('blind_test_300', 'blind_suite_b_human_150', 'blind_suite_c_fukuyama_120',
       'blind_suite_c_fukuyama_120_with_cond', 'blind_suite_d_ome_200', 'blind_suite_e_synepd_150', 'nl_cond_bench')


def key(smiles):
    return '.'.join(sorted(set(smiles.split('.'))))


def annotations(e):
    edits = [(int(e.graph.pairs[0, i]), int(e.graph.pairs[1, i]), 1 if e.bond_y[i] == 2 else -1)
             for i in np.flatnonzero(e.bond_y)]
    charges = [(int(i), 1 if e.charge_y[i] == 2 else -1) for i in np.flatnonzero(e.charge_y)]
    return edits, charges


def freeze_core(examples, family_fold, scaffold_fold):
    _, family_test = list(group_folds(examples, 'family', 5))[family_fold]
    _, scaffold_test = list(group_folds(examples, 'scaffold', 5))[scaffold_fold]
    reserved = []
    for i in sorted(set(family_test) | set(scaffold_test)):
        e = examples[i]
        reserved.append({'id': e.key, 'family': bool(i in family_test), 'scaffold': bool(i in scaffold_test),
                         'labelled': not e.excluded})
    families = {f for i in family_test for f in examples[i].families}
    scaffolds = {examples[i].scaffold for i in scaffold_test}
    signatures = {signature(examples[i].graph, annotations(examples[i])[0]) for i in family_test if not examples[i].excluded}
    return reserved, families, scaffolds, signatures


def filter_auxiliary(rows, excluded, scaffolds, signatures):
    rejected = Counter()
    # Remove all steps of a known trajectory when a state equals a protected substrate.
    banned = {group for r in rows if key(r['reactant_smiles']) in excluded or key(r['product']) in excluded
              for group in r['trajectory']}
    by_input = defaultdict(list)
    for r in rows:
        if banned.intersection(r['trajectory']):
            rejected['state_or_trajectory'] += 1
        elif r['scaffold'] in scaffolds:
            rejected['scaffold'] += 1
        elif r['signature'] in signatures:
            rejected['edit_signature'] += 1
        else:
            by_input[key(r['reactant_smiles'])].append(r)
    accepted = []
    for group in by_input.values():
        if len({r['product'] for r in group}) > 1:
            rejected['conflicting_products'] += len(group)
            continue
        accepted.append(group[0])
        rejected['duplicate'] += len(group) - 1
    return accepted, rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family-fold', type=int, choices=range(5), default=1)
    parser.add_argument('--scaffold-fold', type=int, choices=range(5), default=3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    packed = json.loads((WORK/'packed.json').read_text(encoding='utf8'))
    if any(digest(path) != packed[k] for path, k in ((CORPUS,'source'),(WORK/'index.jsonl','index'),(WORK/'graphs.bin','binary'))):
        raise ValueError('Stale or corrupt graph cache')
    examples, source = load_examples()
    reserved, families, scaffolds, signatures = freeze_core(examples, args.family_fold, args.scaffold_fold)
    test_ids = {r['id'] for r in reserved}
    protected = {key(e.graph.smiles) for e in examples}
    dev = set()
    for name in DEV:
        dev.update(_load_split_stats(ROOT / f'data/splits/{name}.jsonl')['sub_keys'])
    if dev & protected:
        raise ValueError('Overlapping Tier-1 and Tier-2 inputs')
    train, reasons = [], Counter()
    multiplicity = Counter(key(e.graph.smiles) for e in examples)
    held_products = {key(e.products) for e in examples if e.key in test_ids}
    with (WORK/'core.bin').open('wb') as binary:
        for e in examples:
            if e.key in test_ids:
                reasons['holdout'] += 1
                continue
            if multiplicity[key(e.graph.smiles)] > 1 or key(e.graph.smiles) in held_products:
                reasons['duplicate_or_reverse'] += 1
                continue
            if e.excluded:
                reasons[e.excluded] += 1
                continue
            edits, charges = annotations(e)
            sig = signature(e.graph, edits)
            if sig in signatures:
                reasons['edit_signature'] += 1
                continue
            if materialize(e.graph, edits, charges, counts=Counter()) != e.products:
                reasons['replay'] += 1
                continue
            if e.scaffold in scaffolds or families.intersection(e.families):
                raise ValueError('Leaked SynEPD group')
            train.append(dict(id=e.key, source='syn_core', reactant_smiles=e.graph.smiles, product=e.products,
                              scaffold=e.scaffold, signature=sig, offset=binary.tell(), n=len(e.graph.nodes), missing=e.graph.charge_missing))
            binary.write(encode(e.graph, edits, charges))
    protected.update(key(e.products) for e in examples if e.key in test_ids)
    with (WORK/'index.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(line) for line in f]
    auxiliary, rejected = filter_auxiliary(rows, protected | dev, scaffolds, signatures)
    rng = random.Random(args.seed)
    rng.shuffle(train)
    rng.shuffle(auxiliary)
    train_file = WORK/'train.jsonl'
    combined = train + auxiliary
    if (len({key(r['reactant_smiles']) for r in combined}) != len(combined) or
            any(r['signature'] in signatures or r['scaffold'] in scaffolds for r in combined)):
        raise ValueError('Holdout collision')
    with (WORK/'candidates.jsonl').open('w', encoding='utf8') as f:
        for r in combined:
            f.write(json.dumps(r, separators=(',',':')) + '\n')
    stats = {'args': vars(args), 'core_train': len(train), 'core_rejected': dict(reasons),
             'auxiliary_train': len(auxiliary), 'auxiliary_rejected': dict(rejected),
             'sources': dict(Counter(r['source'] for r in combined)), 'held_out': len(reserved),
             'scaffold': sum(r['scaffold'] for r in reserved), 'family': sum(r['family'] for r in reserved),
             'both': sum(r['scaffold'] and r['family'] for r in reserved),
             'missing_partial_charges': sum(r['missing'] for r in combined), 'nodes': sum(r['n'] for r in combined),
             'scaffolds_excluded': len(scaffolds), 'families_excluded': len(families), 'signatures_excluded': len(signatures)}
    status, audit = run_audit(polar_scale=True, prepare_polar=True)
    if status or not audit['tier3_zero_leakage_ok']:
        raise ValueError('Isolation audit failed. No training manifest issued.')
    with train_file.open(encoding='utf8') as f:
        final = [json.loads(line) for line in f]
    sources = Counter(r['source'] for r in final)
    stats.update(training_exclusions=audit['training_exclusions'], core_train=sources['syn_core'],
                 auxiliary_train=len(final)-sources['syn_core'], sources=dict(sources),
                 missing_partial_charges=sum(r['missing'] for r in final), nodes=sum(r['n'] for r in final))
    print(stats, flush=True)
    frozen = {'stats': stats, 'holdout': reserved, 'source': source, 'packed': packed,
              'files': {f:digest(WORK/f) for f in ('train.jsonl','core.bin','graphs.bin')},
              'audit_sha256': digest(ROOT/'data/rsi_logs/audit_polar_scale.json')}
    (ROOT/'data/rsi_logs/polar_scale_split.json').write_text(json.dumps(frozen,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
