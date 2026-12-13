"""Paired L5 test under equivalent SMILES traversals, with fixed roles and stereochemistry."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_l5_view_fusion import _metrics, _mcnemar_and_bootstrap, l5


def _alternate(text):
    if not text:
        return ''
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise ValueError('Invalid validation input')
    order = list(reversed(range(mol.GetNumAtoms())))
    return Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False, isomericSmiles=True)


def _views(groups, normalize):
    return l5._build_tta_input_views(*groups, tta_views=4, include_merged_reagent_view=True,
                                     canonicalize_inputs=normalize)


def evaluate(path, bundle, stride):
    rows = [line.split('\t') for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    cases = []
    decode_seconds = 0.0
    n_decodes = 0
    for idx in range(0, len(rows), stride):
        source, target = rows[idx]
        left, _, right = source.partition('>')
        groups = left, right
        alternate = _alternate(left), _alternate(right)
        canonical = _views(groups, True)
        if canonical != _views(alternate, True):
            raise AssertionError(f'Equivalent molecules created different views at {path.name} row {idx}')
        cache = {}
        case = {'index': idx, 'changed_text': groups != alternate, 'same_views': _views(groups, False) == _views(alternate, False)}
        top1 = []
        for name, views in [('original', _views(groups, False)), ('alternate', _views(alternate, False)), ('normalized', canonical)]:
            key = tuple(views)
            if key not in cache:
                start = time.perf_counter()
                decoded = l5._beam_decode_batch(*bundle, views, beam_size=8, max_new_tokens=112,
                                                length_penalty=0.6, canonical_isomeric=True)
                cache[key] = l5._aggregate_product_views(decoded, beam_size=8)
                decode_seconds += time.perf_counter() - start
                n_decodes += 1
            preds = cache[key]
            case[name] = _metrics(preds, target, source.replace('>', '.').strip('.'))
            top1.append(preds[0]['smiles'] if preds else None)
        case['same_top1'] = top1[0] == top1[1]
        cases.append(case)
        if len(cases) % 20 == 0:
            print(path.name, len(cases), round(decode_seconds, 1), flush=True)
    if not cases:
        raise ValueError('Empty validation split')
    metrics = {}
    for key in cases[0]['original']:
        original = [c['original'][key] for c in cases]
        alternate = [c['alternate'][key] for c in cases]
        normalized = [c['normalized'][key] for c in cases]
        both = [int(x and y) for x, y in zip(original, alternate, strict=True)]
        metrics[key] = {'original': sum(original), 'alternate': sum(alternate), 'normalized': sum(normalized),
                        'correct_on_both_before': sum(both), 'paired_original': _mcnemar_and_bootstrap(original, normalized),
                        'paired_alternate': _mcnemar_and_bootstrap(alternate, normalized)}
    print(path.name, {k: [v['original'], v['alternate'], v['normalized']] for k, v in metrics.items()}, flush=True)
    return {'n': len(cases), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'metrics': metrics,
            'changed_text_n': sum(c['changed_text'] for c in cases), 'same_top1_before': sum(c['same_top1'] for c in cases),
            'same_views_before': sum(c['same_views'] for c in cases), 'same_views_after': len(cases),
            'decode_seconds': decode_seconds, 'unique_decodes': n_decodes, 'cases': cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stride', type=int, default=5, help='Select every nth validation row starting at offset 0')
    ap.add_argument('--out', default='data/rsi_logs/l5_invariance.json')
    args = ap.parse_args()
    if args.stride < 1:
        ap.error('stride must be positive')
    RDLogger.DisableLog('rdApp.*')
    bundle = l5.get_l5_macro_predictor()
    if bundle is None:
        raise RuntimeError('L5 weights or vocabulary unavailable')
    ckpt = Path(os.environ.get('ORGCHEM_L5_MODEL') or ROOT / 'models/l5_macro_transformer_149m.pt').expanduser()
    with ckpt.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    report = {'arguments': vars(args), 'device': str(bundle[2]), 'model': ckpt.name, 'model_sha256': digest,
              'length_penalty': 0.6, 'max_new_tokens': 112, 'include_merged_reagent_view': True,
              'canonical_isomeric': True, 'view_seed': 20261128, 'beam': 8, 'views': 4,
              'alternate': 'reverse RDKit atom indices within each role; noncanonical isomeric SMILES',
              'normalized': 'canonical isomeric SMILES per role; reuse identical input views within each row',
              'splits': {}}
    for name in ('l5_val_rsi_holdout.tsv', 'l5_val_uspto500.tsv'):
        report['splits'][name] = evaluate(ROOT / 'data/splits' / name, bundle, args.stride)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
