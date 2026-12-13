"""Summarize paired out-of-fold errors by held-out groups and quantify overlap on the other axis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.polar_edit_data import family_groups, load_examples, group_folds


def grouped_results(groups, differences, seed, draws):
    by_group = defaultdict(list)
    for i, key in enumerate(groups):
        by_group[key].append(i)
    counts = np.array([len(group) for group in by_group.values()])
    gains = np.array([differences[group].sum() for group in by_group.values()])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(counts), size=(draws, len(counts)))
    sampled = gains[indices].sum(1) / counts[indices].sum(1)
    return {'groups': len(counts), 'wins': int((gains > 0).sum()), 'ties': int((gains == 0).sum()),
            'losses': int((gains < 0).sum()), 'micro_delta': float(gains.sum() / counts.sum()),
            'macro_delta': float((gains / counts).mean()),
            'group_bootstrap_95': np.quantile(sampled, [.025, .975]).tolist()}


def analyze(report, examples, split, seed, draws):
    details = report['results'][split]
    labels = np.array(report['training']['splits'][split]['fold'])
    n = len(examples)
    raw_groups = [e.scaffold for e in examples] if split == 'scaffold' else family_groups(examples)
    y = []
    for model in ('0', '3'):
        rows = details[model]['rows']
        if [r['id'] for r in rows] != [e.key for e in examples]:
            raise ValueError('Input order mismatch')
        y.append(np.array([int(r['full'] == 1) for r in rows]))
    diff = y[1] - y[0]
    folds = []
    double = []
    for k, (tr, val) in enumerate(group_folds(examples, split, report['training']['arguments']['folds'])):
        if not np.array_equal(np.flatnonzero(labels == k), val):
            raise ValueError('Holdout assignments changed')
        train = [examples[i] for i in tr if not examples[i].excluded]
        families = {f for e in train for f in e.families}
        scaffolds = {e.scaffold for e in train}
        both = [int(i) for i in val if not families.intersection(examples[i].families) and examples[i].scaffold not in scaffolds]
        double.extend(both)
        folds.append({'fold': k, 'n': len(val), 'both_unseen': len(both), 'full_top1': [int(v[val].sum()) for v in y]})
    if len(labels) != n:
        raise ValueError('Invalid fold assignment length')
    return {'folds': folds, 'double_holdout_subset': {'n': len(double), 'full_top1': [int(v[double].sum()) for v in y]},
            'paired': grouped_results(raw_groups, diff, seed, draws)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--draws', type=int, default=5000)
    parser.add_argument('--input', default='data/rsi_logs/polar_edits.json')
    parser.add_argument('--output', default='data/rsi_logs/polar_groups.json')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    examples, stats = load_examples()
    report = json.loads((ROOT / args.input).read_text(encoding='utf-8'))
    if report['training']['data'] != stats:
        raise ValueError('Training data changed')
    result = {'arguments': vars(args), 'metric': 'full_top1', 'model_sha256': report['training']['model_sha256']}
    coverage = Counter()
    for e in examples:
        targets = Counter(p for t in e.targets for p in t.split('.'))
        full = Counter(e.products.split('.'))
        if not targets <= full:
            raise ValueError(f'Target stoichiometry mismatch for {e.key}')
        coverage['complete' if targets == full else 'partial'] += 1
    result['target_multiset_coverage'] = dict(coverage)
    for split in ('scaffold', 'family'):
        result[split] = analyze(report, examples, split, args.seed, args.draws)
    print(result)
    (ROOT / args.output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
