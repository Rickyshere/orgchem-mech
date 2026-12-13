"""Secondary control. Match optimizer updates per epoch using smaller net-edit minibatches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
import warnings

from rdkit import RDLogger
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from scripts.train_polar_steps import PROTOCOL as P, SPLIT, TRAIN, LOGS, digest, load_split, examples, pack, fit
from scripts.eval_polar_steps import one_step, one_records, result
from collections import Counter


def main():
    torch.set_num_threads(1)
    RDLogger.DisableLog('rdApp.*')
    previous=json.loads(TRAIN.read_text(encoding='utf8'))
    if previous['split']!=digest(SPLIT):
        raise ValueError('Changed experiment')
    groups=load_split()
    device=previous['device']
    if device=='cuda' and not torch.cuda.is_available():
        warnings.warn('CUDA unavailable. Falling back to CPU.',RuntimeWarning)
        device='cpu'
    bc=next(r for r in previous['runs'] if r['tag'].startswith('BC_'))
    batches=bc['updates']//bc['epochs']
    rows=list(examples(groups['train'],'A'))
    random.Random(P['seed']).shuffle(rows)
    train=[pack(rows[i::batches],device) for i in range(batches)]
    dev=[pack(list(examples(groups['dev'],'A')),device)]
    report={'split':digest(SPLIT),'device':device,'batches_per_epoch':batches,'batch_sizes':sorted({len(t[3]) for t in train}),
            'lr':previous['arguments']['lr'],'runs':[]}
    for seed in P['seeds']:
        report['runs'].append(fit('A_budget',seed,train,dev,argparse.Namespace(lr=report['lr']),device))
    from scripts.train_polar_steps import MODELS, PolarEditNet
    for run in report['runs']:
        model=PolarEditNet().eval()
        ckpt=torch.load(MODELS/(run['tag']+'.pt'),map_location='cpu',weights_only=True)
        model.load_state_dict(ckpt['weights'])
        records=[]
        for r in groups[P['primary']]:
            start=time.perf_counter()
            proposals=one_step(model,r['states'][0],Counter())
            m=result(one_records(proposals),1000*(time.perf_counter()-start),r['states'])
            records.append({'id':r['id'],'rank':m['rank'],'conf':m['conf'],'ms':m['ms']})
        run['records']=records
        run['top1']=sum(r['rank']==1 for r in records)
        run['top4']=sum(r['rank']>0 for r in records)
        print(run['tag'],run['top1'],run['top4'],flush=True)
    (LOGS/'polar_steps_budget.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
