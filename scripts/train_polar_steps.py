"""Matched-trajectory experiment with separate net-edit and one-transition training objectives."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
import warnings

import numpy as np
from rdkit import RDLogger
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from scripts.split_polar_steps import SPLIT, PROTOCOL, LOGS, digest, load_split
from orgchem_mech.chem.polar_edit_model import PolarEditNet, make_graph, pack_graphs
from orgchem_mech.chem.polar_step_model import PolarStepNet, grouped_log_softmax

MODELS=ROOT/'models/polar_steps'
TRAIN=LOGS/'polar_steps_training.json'


def pair_id(i,j,n):
    return i*(2*n-i-1)//2+j-i-1


def labels(graph, label):
    n, p = len(graph.nodes), len(graph.edges)
    b, q = np.zeros(p,np.int64), np.zeros(n,np.int64)
    if label is None:
        return b-100,q-100,-100,[]
    for i,j,v in label['b']:
        b[pair_id(i,j,n)] = 1 if v<0 else 2
    for i,v in label['q']:
        q[i] = 1 if v<0 else 2
    pointers = [(a, pair_id(min(a,b),max(a,b),n), int(a>b)) for a,b in label.get('pairs',[])]
    return b,q,len(label['b'])-1,pointers


def examples(rows, mode):
    for row in rows:
        if mode=='A':
            yield row['states'][0],row['net']
        else:
            yield from zip(row['states'],[*row['steps'],None],strict=True)


def pack(samples, device):
    graphs=[make_graph(s) for s,_ in samples]
    inputs=pack_graphs(graphs,device)
    yb,yq,length,sources,sinks,weights=[],[],[],[],[],[]
    edge=node=0
    for g,(_,lab) in zip(graphs,samples,strict=True):
        b,q,l,pointers=labels(g,lab)
        yb.append(b)
        yq.append(q)
        length.append(l)
        for src,k,rev in pointers:
            sources.append(node+src)
            sinks.append(edge+k+rev*len(inputs[2]))
            weights.append(1/len(pointers))
        node+=len(q)
        edge+=len(b)
    def indices(x):
        return torch.as_tensor(x,device=device,dtype=torch.long)
    return (inputs,indices(np.concatenate(yb)),indices(np.concatenate(yq)),indices(length),
            indices(sources),indices(sinks),torch.tensor(weights,device=device,dtype=torch.float32))


def loss_for(model, batch, *, supervise_stop=True):
    inputs,b,q,length,donors,sinks,weights=batch
    predictions=model(*inputs)
    loss=sum(F.cross_entropy(logits,targets,reduction='sum')
             for logits,targets in zip(predictions[:3],(b,q,length),strict=True))
    if len(predictions)>3:
        stop,source,conditional=predictions[3:]
        u,v,_,_,assignment,n=inputs[2:]
        source_logp=grouped_log_softmax(source,assignment,n)
        sink_logp=grouped_log_softmax(conditional,torch.cat((u,v)),len(source))
        loss=loss-0.5*((source_logp[donors]+sink_logp[sinks])*weights).sum()
        if supervise_stop:
            loss=loss+2*F.binary_cross_entropy_with_logits(stop,(length==-100).float(),reduction='sum')
    return loss / len(length)


def fit(mode,seed,train,dev,args,device):
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=random.Random(seed)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    model=(PolarStepNet() if mode=='BC' else PolarEditNet()).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,PROTOCOL['epochs'],eta_min=.0002)
    order=list(train)
    losses=[]
    best,epoch_best=float('inf'),0
    for epoch in range(1,PROTOCOL['epochs']+1):
        model.train()
        rng.shuffle(order)
        total=torch.zeros((),device=device)
        for batch in order:
            optimizer.zero_grad(set_to_none=True)
            loss=loss_for(model,batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            total+=loss.detach()*len(batch[3])
        scheduler.step()
        model.eval()
        with torch.no_grad():
            score=float(sum(loss_for(model,t)*len(t[3]) for t in dev)/sum(len(t[3]) for t in dev))
        if not np.isfinite(score):
            raise ValueError('Nonfinite development objective')
        losses.append([float(total)/sum(len(t[3]) for t in train),score])
        if score<best:
            best,epoch_best=score,epoch
            state=copy.deepcopy(model.state_dict())
        if epoch-epoch_best>=PROTOCOL['patience']:
            break
    tag=f'{mode}_{seed}'
    target=MODELS/(tag+'.pt')
    torch.save({'mode':mode,'seed':seed,'split':digest(SPLIT),'weights':{k:v.cpu() for k,v in state.items()}},target)
    report=dict(tag=tag,params=sum(p.numel() for p in model.parameters()),n=sum(len(t[3]) for t in train),
                epochs=len(losses),best_epoch=epoch_best,updates=len(losses)*len(order),history=losses,
                seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
                model_hash=digest(target))
    print({k:v for k,v in report.items() if k not in ('history','model_hash')},flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--lr',type=float,default=.0025)
    args=p.parse_args()
    if args.batch<1 or args.lr<=0:
        p.error('Invalid batch size or learning rate')
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    device=args.device
    if device=='cuda' and not torch.cuda.is_available():
        warnings.warn('CUDA unavailable. Training on CPU.',RuntimeWarning)
        device='cpu'
    cohorts=load_split()
    MODELS.mkdir(exist_ok=True,parents=True)
    report={'arguments':vars(args),'device':device,'split':digest(SPLIT),'runs':[]}
    def cache(rows,mode):
        items=list(examples(rows,mode))
        random.Random(PROTOCOL['seed']).shuffle(items)
        return [pack(items[i:i+args.batch],device) for i in range(0,len(items),args.batch)]
    for mode in ('A','BC'):
        start=time.perf_counter()
        train=cache(cohorts['train'],mode)
        dev=cache(cohorts['dev'],mode)
        report[mode+'_cache_s']=time.perf_counter()-start
        print('ready',mode,len(train),len(dev),device,flush=True)
        for seed in PROTOCOL['seeds']:
            report['runs'].append(fit(mode,seed,train,dev,args,device))
            TRAIN.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
        del train,dev


if __name__=='__main__':
    main()
