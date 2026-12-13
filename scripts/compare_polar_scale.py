"""Paired comparison and separately audited unfolding of the fixed study targets."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.eval_polar_scale import groups, validation, SPLIT, LOGS, digest
from scripts.eval_polar_edits import summarize
from orgchem_mech.chem.polar_edit_decoder import Proposal
from orgchem_mech.chem.polar_edit_unfold import unfold_polar_proposal


def compare_runs(reports, frozen):
    order = [r['id'] for r in frozen['holdout']]
    if not order or len(set(order)) != len(order):
        raise ValueError('Invalid holdout')
    result = {}
    baseline = next(iter(reports.values()))
    for tag, report in reports.items():
        rows = report['rows']
        if [r['id'] for r in rows] != order:
            raise ValueError('Non-paired validation data')
        if report['training']['split_sha256'] != baseline['training']['split_sha256'] or report['evaluation']['width'] != baseline['evaluation']['width']:
            raise ValueError('Incompatible evaluation')
        metrics = {}
        for name, ids in groups(frozen['holdout']).items():
            metrics[name] = summarize([rows[i] for i in ids])
            if metrics[name] != report['results'][name]:
                raise ValueError('Invalid summarized metrics')
            changes = Counter(int(rows[i]['full']==1)-int(baseline['rows'][i]['full']==1) for i in ids)
            metrics[name].update(wins=changes[1],losses=changes[-1])
        train = report['training']
        result[tag] = {**metrics, 'training_s':train['seconds'], 'peak_mib':train['peak_allocated_mib'],
                       'parameters':train['parameters'], 'inference_ms':report['inference_ms'],
                       'model_sha256':train['model_sha256'], 'sources':train['sources']}
    return result


def unfold(reports, frozen, budget):
    examples = validation(frozen)
    indices = groups(frozen['holdout'])['both']
    # Avoid repeating the same time-limited search on identical predictions from different policies.
    cache = {}
    totals = Counter()
    results = {k:Counter() for k in reports}
    start = time.perf_counter()
    for i in indices:
        e = examples[i]
        for tag, report in reports.items():
            prediction = report['rows'][i].get('proposal')
            if not prediction:
                results[tag]['abstain'] += 1
                continue
            key = (e.key, prediction['major'], prediction['product'])
            if key not in cache:
                candidate = Proposal(prediction['product'],prediction['major'],(),(),0.,tuple(prediction['flags']))
                chain = unfold_polar_proposal(e.graph.smiles,candidate,budget_ms=budget,counts=totals)
                cache[key] = len(chain.steps_raw) if chain else 0
            steps = cache[key]
            correct = prediction['product']==e.products
            results[tag]['full_top1'] += int(correct)
            results[tag]['unfolded'] += int(steps>0)
            results[tag]['multi_step'] += int(steps>1)
            results[tag]['full_and_unfolded'] += int(steps>0 and correct)
            results[tag]['full_and_multi_step'] += int(steps>1 and correct)
    return {'total':len(indices), 'seconds':time.perf_counter()-start, 'unique_searches':len(cache),
            'search':dict(totals), 'results':results, 'ORGCHEM_BIBE_UNFOLD':os.getenv('ORGCHEM_BIBE_UNFOLD','1')}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',required=True,help='First tag is the reference for paired counts')
    p.add_argument('--budget-ms',type=float,default=110.)
    p.add_argument('--output',default='data/rsi_logs/polar_scale_summary.json')
    args=p.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    frozen=json.loads(SPLIT.read_text(encoding='utf8'))
    reports={tag:json.loads((LOGS/'polar_scale'/f'{tag}.json').read_text(encoding='utf8')) for tag in args.tags}
    if len(reports)!=len(args.tags) or any(r['training']['split_sha256']!=digest(SPLIT) for r in reports.values()):
        raise ValueError('Stale or duplicate reports')
    results=compare_runs(reports,frozen)
    for tag,s in results.items():
        print(tag,[s[k]['full_top1'] for k in ('all','scaffold','family','both')],s['all']['top1_ece'],flush=True)
    search=unfold(reports,frozen,args.budget_ms)
    print(search,flush=True)
    summary={'arguments':vars(args),'split_sha256':digest(SPLIT),'models':results,'both_unfold':search}
    (ROOT/args.output).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
