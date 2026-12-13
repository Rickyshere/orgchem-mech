"""Evaluate frozen scale-study checkpoints on the identical SynEPD holdout, with no answer reranking."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.train_polar_scale import SPLIT, LOGS, digest
from scripts.polar_edit_data import load_examples
from scripts.eval_polar_edits import measure, summarize
from scripts.split_polar_scale import freeze_core
from orgchem_mech.chem.polar_edit_model import load_policy, score_graphs


def validation(frozen):
    examples, source = load_examples()
    if source != frozen['source']:
        raise ValueError('SynEPD data changed')
    args = frozen['stats']['args']
    expected, *_ = freeze_core(examples, args['family_fold'], args['scaffold_fold'])
    if expected != frozen['holdout']:
        raise ValueError('Holdout changed')
    by_id = {e.key:e for e in examples}
    return [by_id[r['id']] for r in expected]


def groups(holdout):
    return {name: [i for i,r in enumerate(holdout) if include(r)] for name,include in [
        ('all',lambda r: True), ('family',lambda r: r['family']), ('scaffold',lambda r: r['scaffold']),
        ('both',lambda r: r['family'] and r['scaffold']),
        ('both_labelled',lambda r: r['family'] and r['scaffold'] and r['labelled'])]}


def evaluate(tag, examples, frozen, args):
    folder = ROOT/args.models
    meta = json.loads((folder/f'{tag}.json').read_text(encoding='utf8'))
    path = folder/f'{tag}.pt'
    if meta['tag'] != tag or meta['split_sha256'] != digest(SPLIT) or meta['model_sha256'] != digest(path):
        raise ValueError('Checkpoint mismatch')
    model = load_policy(path)
    score_graphs(model, [examples[0].graph])
    start = time.perf_counter()
    scores = []
    for i in range(0,len(examples),args.batch):
        scores.extend(score_graphs(model, [e.graph for e in examples[i:i+args.batch]]))
    infer = time.perf_counter()-start
    counts = Counter()
    rows = [measure(e,score,args.width,counts,keep_top=True) for e,score in zip(examples,scores,strict=True)]
    summary = {name:summarize([rows[i] for i in idx]) for name,idx in groups(frozen['holdout']).items()}
    print(tag, {k:(v['full_top1'],v['full_top4'],round(v['top1_ece'],4) if v['top1_ece'] is not None else None) for k,v in summary.items()}, flush=True)
    return {'training':meta, 'evaluation':vars(args), 'inference_ms':1000*infer/len(rows),
            'decoder':dict(counts), 'results':summary, 'rows':rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models',default='models/polar_scale')
    p.add_argument('--tags',nargs='+',required=True)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--threads',type=int,default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    RDLogger.DisableLog('rdApp.*')
    frozen=json.loads(SPLIT.read_text(encoding='utf8'))
    examples=validation(frozen)
    folder=LOGS/'polar_scale'
    folder.mkdir(parents=True,exist_ok=True)
    for tag in args.tags:
        report=evaluate(tag,examples,frozen,args)
        (folder/f'{tag}.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    main()
