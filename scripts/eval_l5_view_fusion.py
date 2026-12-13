"""Paired frozen-L5 product ranking evaluation on two non-vault validation sets."""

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
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from orgchem_mech.chem import l5_macro_transformer as l5
from scripts.eval_nl_cond_pipeline import _mcnemar_and_bootstrap
from scripts.eval_uspto_benchmark import _heavy_atom_conserved


def _canon(smiles, stereo):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'Invalid structure in validation data: {smiles}')
    return Chem.MolToSmiles(mol, isomericSmiles=stereo)


def _metrics(predictions, target, source):
    iso = [p['smiles'] for p in predictions]
    flat = list(dict.fromkeys(_canon(s, False) for s in iso))
    result = {'produced': int(bool(iso)), 'atom_conserved': int(bool(iso) and _heavy_atom_conserved(source, iso[0]))}
    for key, products, stereo in [('iso', iso, True), ('2d', flat, False)]:
        expected = _canon(target, stereo)
        for k in (1, 4):
            result[f'top{k}_{key}'] = int(expected in products[:k])
    return result


def _rank_fusion(decoded, beam):
    """Experimental voting, kept outside the inference path."""
    scores = {}
    for view in decoded:
        for rank, (smi, _) in enumerate(view, start=1):
            scores[smi] = scores.get(smi, 0.0) + 1.0 / rank
    pool = l5._aggregate_product_views(decoded, beam_size=len(scores))
    return sorted(pool, key=lambda item: scores[item['smiles']], reverse=True)[:beam]


def evaluate(path, bundle, args):
    rows = [line.split('\t') for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No validation inputs')
    cases = []
    elapsed = {'decode': 0.0, 'mean': 0.0, 'reciprocal_rank': 0.0}
    for idx, (source, target) in enumerate(rows):
        reactants, _, reagents = source.partition('>')
        views = l5._build_tta_input_views(reactants, reagents, tta_views=args.views, include_merged_reagent_view=True,
                                          canonicalize_inputs=False)
        start = time.perf_counter()
        decoded = l5._beam_decode_batch(*bundle, views, beam_size=args.beam, max_new_tokens=112,
                                        length_penalty=0.6, canonical_isomeric=True)
        elapsed['decode'] += time.perf_counter() - start
        case = {'index': idx, 'n_views': len(views)}
        for name in ('mean', 'reciprocal_rank'):
            start = time.perf_counter()
            predictions = (_rank_fusion(decoded, args.beam) if name == 'reciprocal_rank'
                           else l5._aggregate_product_views(decoded, beam_size=args.beam))
            elapsed[name] += time.perf_counter() - start
            case[name] = _metrics(predictions, target, source.replace('>', '.').strip('.'))
        cases.append(case)
        if (idx + 1) % 50 == 0:
            print(path.name, idx + 1, round(elapsed['decode'], 1), flush=True)
    metrics = {}
    for key in cases[0]['mean']:
        old = [c['mean'][key] for c in cases]
        new = [c['reciprocal_rank'][key] for c in cases]
        metrics[key] = {'mean': sum(old), 'reciprocal_rank': sum(new), **_mcnemar_and_bootstrap(old, new)}
    print(path.name, {k: (v['mean'], v['reciprocal_rank']) for k, v in metrics.items()}, flush=True)
    return {'n': len(rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'metrics': metrics,
            'seconds': elapsed, 'cases': cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--views', type=int, default=4)
    ap.add_argument('--beam', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='data/rsi_logs/l5_view_fusion.json')
    args = ap.parse_args()
    if args.views < 1 or args.beam < 1 or args.limit < 0:
        ap.error('views and beam must be positive, limit must be nonnegative')
    RDLogger.DisableLog('rdApp.*')
    bundle = l5.get_l5_macro_predictor()
    if bundle is None:
        raise RuntimeError('L5 weights or vocabulary unavailable')
    ckpt = Path(os.environ.get('ORGCHEM_L5_MODEL') or ROOT / 'models/l5_macro_transformer_149m.pt').expanduser()
    with ckpt.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    report = {'arguments': vars(args), 'device': str(bundle[2]), 'model': ckpt.name, 'model_sha256': digest,
              'length_penalty': 0.6, 'max_new_tokens': 112, 'include_merged_reagent_view': True,
              'canonical_isomeric': True, 'canonicalize_inputs': False, 'view_seed': 20261128, 'splits': {}}
    for name in ('l5_val_rsi_holdout.tsv', 'l5_val_uspto500.tsv'):
        report['splits'][name] = evaluate(ROOT / 'data/splits' / name, bundle, args)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
