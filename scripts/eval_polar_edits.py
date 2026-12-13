"""Evaluate only cross-fitted predictions, including abstentions and unrepresentable reactions."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.polar_edit_data import group_folds, load_examples
from orgchem_mech.chem.polar_edit_decoder import decode, materialize
from orgchem_mech.chem.polar_edit_model import EditScores, SCHEMA


def reference(e):
    edits = tuple((int(e.graph.pairs[0, i]), int(e.graph.pairs[1, i]), 1 if e.bond_y[i] == 2 else -1)
                  for i in np.flatnonzero(e.bond_y))
    charges = tuple((int(i), 1 if e.charge_y[i] == 2 else -1) for i in np.flatnonzero(e.charge_y))
    return edits, charges


def raw_edit(e, score):
    # Independent, length-matched edit selection with the same trained logits.
    n = int(np.argmax(score.lengths)) + 1
    idx = np.argsort(-score.bonds.max(axis=1), kind='stable')[:n]
    return tuple(sorted((int(e.graph.pairs[0, i]), int(e.graph.pairs[1, i]),
                         1 if score.bonds[i, 1] > score.bonds[i, 0] else -1) for i in idx))


def measure(e, score, width, counts, *, keep_top=False):
    raw = raw_edit(e, score)
    start = time.perf_counter()
    props = decode(e.graph, score, width=width, counts=counts)
    seconds = time.perf_counter() - start
    row = {'id': e.key, 'n': len(props), 'ms': round(seconds * 1000, 4),
           'target': next((i for i, p in enumerate(props, 1) if p.major in e.targets), 0),
           'full': next((i for i, p in enumerate(props, 1) if p.product == e.products), 0)}
    if props and keep_top:
        row['proposal'] = {'product': props[0].product, 'major': props[0].major, 'flags': list(props[0].macro_flags)}
    if props:
        # Relative probability among the returned candidates only, including singleton pools.
        row['confidence'] = float(1 / np.exp([p.score - props[0].score for p in props]).sum())
    if not e.excluded:
        reference_edits, charges = reference(e)
        row['raw_exact'] = int(raw == reference_edits)
        row['raw_first'] = int(max(raw, key=lambda item: max(score.bonds[_pair_id(item, e)])) in reference_edits)
        row['raw_recall'] = len(set(raw) & set(reference_edits)) / len(reference_edits)
        row['exact'] = next((i for i, p in enumerate(props, 1) if p.edits == reference_edits), 0)
        row['joint'] = next((i for i, p in enumerate(props, 1) if p.edits == reference_edits and p.charges == charges), 0)
    return row


def _pair_id(item, e):
    i, j, _ = item
    return i * (2 * len(e.graph.nodes) - i - 1) // 2 + j - i - 1


def summarize(rows):
    available = [r for r in rows if r['n']]
    supported = [r for r in rows if 'raw_exact' in r]
    result = {'total': len(rows), 'covered': len(available), 'supported': len(supported),
              'mean_decode_ms': float(np.mean([r['ms'] for r in rows])),
              'raw_first_correct': sum(r['raw_first'] for r in supported),
              'raw_exact': sum(r['raw_exact'] for r in supported),
              'raw_recall': float(np.mean([r['raw_recall'] for r in supported])) if supported else None}
    for metric in ('target', 'full', 'exact', 'joint'):
        for k in (1, 4):
            result[f'{metric}_top{k}'] = sum(0 < r.get(metric, 0) <= k for r in rows)
    probs = np.array([r['confidence'] for r in available])
    correct = np.array([int(r['full'] == 1) for r in available])
    bins = np.minimum((10 * probs).astype(int), 9)
    result['top1_ece'] = float(sum(abs((probs - correct)[bins == b].sum()) for b in range(10)) / len(probs)) if len(probs) else None
    result['brier'] = float(np.mean((probs - correct)**2)) if len(probs) else None
    return result


def compare(before, after, folds):
    if [r['id'] for r in before] != [r['id'] for r in after]:
        raise ValueError('Unpaired ID sequence')
    result = {}
    for metric in ('target', 'full', 'exact', 'joint'):
        diff = np.array([int(b.get(metric) == 1) - int(a.get(metric) == 1) for a, b in zip(before, after, strict=True)])
        result[metric] = {'gains': int(sum(diff > 0)), 'losses': int(sum(diff < 0)),
                          'fold_deltas': [int(diff[folds == k].sum()) for k in sorted(set(folds))]}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--oof', default='out/tmp/polar_edits')
    parser.add_argument('--report', default='data/rsi_logs/polar_edits.json')
    parser.add_argument('--control-report', help='Reference graph results when evaluating --conservation training')
    parser.add_argument('--width', type=int, default=16)
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    folder = ROOT / args.oof
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    examples, stats = load_examples()
    if manifest['schema'] != SCHEMA or manifest['data'] != stats or manifest['ids'] != [e.key for e in examples]:
        raise ValueError('Training corpus or order changed')
    replay = Counter()
    for e in examples:
        if not e.excluded:
            answer = materialize(e.graph, *reference(e), counts=replay)
            replay['exact' if answer == e.products else 'mismatch'] += 1
    print('Replay', replay, flush=True)
    report = {'eval_args': vars(args), 'training': manifest, 'replay': dict(replay), 'results': {}}
    conserved = manifest['arguments'].get('conservation', False)
    if conserved != bool(args.control_report):
        parser.error('--control-report is required only for conservation comparisons')
    if conserved:
        control = json.loads((ROOT / args.control_report).read_text(encoding='utf-8'))
        baseline = control['training']
        if (control['eval_args']['width'] != args.width or baseline['data'] != stats
                or baseline['arguments'].get('conservation') or control['replay'] != report['replay']
                or any(baseline['arguments'][k] != manifest['arguments'][k] for k in ('folds', 'seed', 'epochs', 'batch'))):
            raise ValueError('Incompatible control experiment')
    for split, meta in manifest['splits'].items():
        folds = np.asarray(meta['fold'])
        for fold, (_, val) in enumerate(group_folds(examples, split, manifest['arguments']['folds'])):
            if not np.array_equal(np.flatnonzero(folds == fold), val):
                raise ValueError('Holdout split mismatch')
        outcome = report['results'][split] = {}
        if conserved and baseline['splits'][split]['fold'] != meta['fold']:
            raise ValueError('Control fold mismatch')
        for layers in ((3,) if conserved else (0, 3)):
            file = folder / f'{split}_{layers}.npz'
            if hashlib.sha256(file.read_bytes()).hexdigest() != meta[file.name]:
                raise ValueError('Corrupt OOF logits')
            with np.load(file, allow_pickle=False) as bundle:
                bonds = np.split(bundle['bonds'], np.cumsum([len(e.graph.edges) for e in examples[:-1]]))
                charges = np.split(bundle['charges'], np.cumsum([len(e.graph.nodes) for e in examples[:-1]]))
                sizes = bundle['lengths']
            counts = Counter()
            rows = [measure(e, EditScores(b, c, n), args.width, counts)
                    for e, b, c, n in zip(examples, bonds, charges, sizes, strict=True)]
            summary = summarize(rows)
            print(split, layers, summary, counts, flush=True)
            outcome[str(layers)] = {'summary': summary, 'decoder': dict(counts), 'rows': rows}
        before = control['results'][split]['3'] if conserved else outcome['0']
        outcome['paired'] = compare(before['rows'], outcome['3']['rows'], folds)
    dest = ROOT / args.report
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
