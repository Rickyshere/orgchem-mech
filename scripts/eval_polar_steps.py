"""Blind forward search. Reference states are used only after search and in teacher-forced diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import RDLogger
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from scripts.train_polar_steps import TRAIN, MODELS, SPLIT, LOGS, PROTOCOL as P, digest, load_split, labels
from orgchem_mech.chem.polar_edit_model import EditScores, PolarEditNet, make_graph, pack_graphs
from orgchem_mech.chem.polar_step_model import PolarStepNet
from orgchem_mech.chem.polar_edit_decoder import decode


def restore(mode,seed,manifest):
    path=MODELS/f'{mode}_{seed}.pt'
    expected=next(x for x in manifest['runs'] if x['tag']==path.stem)
    if digest(path)!=expected['model_hash'] or manifest['split']!=digest(SPLIT):
        raise ValueError('Unmatched model or split')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if (checkpoint['mode'],checkpoint['seed'],checkpoint['split'])!=(mode,seed,manifest['split']):
        raise ValueError('Wrong checkpoint')
    model=PolarEditNet() if mode=='A' else PolarStepNet()
    model.load_state_dict(checkpoint['weights'])
    return model.eval()


@torch.inference_mode()
def predict(model,g):
    out=model(*pack_graphs([g],'cpu'))
    def odds(x):
        return (x[:,1:]-x[:,:1]).numpy()
    scores=EditScores(odds(out[0]),odds(out[1]),out[2][0].log_softmax(0).numpy())
    return scores,out


@torch.inference_mode()
def stop_scores(model,graphs,*,conditional=None,initial=None):
    if not graphs:
        return []
    x,_,_,_,src,dst,batch,n=pack_graphs(graphs,'cpu')
    _,pooled=model.encode(x,src,dst,batch,n)
    logits=model.stop(pooled) if conditional is None else conditional(initial,pooled)
    return logits.flatten().sigmoid().clamp(1e-7,1-1e-7).tolist()


def probabilities(logits):
    if not logits:
        return []
    x=np.array(logits,dtype=float)
    p=np.exp(x-x.max())
    return (p/p.sum()).tolist()


def one_step(model,smiles,counters,*,compute_plausibility=True,mol_cache=None,perf_counts=None,graph=None,first_scorer=None):
    graph=make_graph(smiles) if graph is None else graph
    scores,out=predict(model,graph)
    first_pos_edges=None
    if first_scorer is not None:
        scored=first_scorer(graph,scores,out)
        if isinstance(scored,tuple):
            scores,first_pos_edges=scored
        else:
            scores=scored
    extra_kw={'pos_edges':first_pos_edges} if first_pos_edges is not None else {}
    if decode is _ORIG_DECODE and (mol_cache is not None or perf_counts is not None):
        return decode(graph,scores,width=P['width'],limit=P['beam'],counts=counters,
                      compute_plausibility=compute_plausibility,mol_cache=mol_cache,
                      perf_counts=perf_counts,**extra_kw)
    return decode(graph,scores,width=P['width'],limit=P['beam'],counts=counters,
                  compute_plausibility=compute_plausibility,**extra_kw)


_ORIG_ONE_STEP=one_step
_ORIG_DECODE=decode


def ranked(records):
    best={}
    for path,weight in records:
        if path[-1] not in best or best[path[-1]][1]<weight:
            best[path[-1]]=(path,weight)
    return sorted(best.values(),key=lambda x:-x[1])[:P['outputs']]


def one_records(proposals):
    return [((p.product,),float(p.score)) for p in proposals[:P['outputs']]]


@torch.inference_mode()
def recursive(model,smiles,counters,*,first_model=None,conditional=None,fast=False,top_one=False,
              dedup_intra=True,perf_counts=None,first_scorer=None):
    """Best-first beam with explicit STOP branches and no target or reference depth."""
    start=time.perf_counter()
    def elapsed():
        return (time.perf_counter()-start)*1000
    policy=model if first_model is None else first_model
    dedup=bool(fast and dedup_intra)
    mol_cache={} if dedup else None
    decoded_cache={} if dedup else None
    root_graph=None
    if fast:
        if (dedup or first_scorer is not None) and one_step is _ORIG_ONE_STEP:
            root_graph=make_graph(smiles)
            root=one_step(policy,smiles,counters,compute_plausibility=False,mol_cache=mol_cache,
                          perf_counts=perf_counts,graph=root_graph,first_scorer=first_scorer)
        else:
            root=one_step(policy,smiles,counters,compute_plausibility=False)
    else:
        if first_scorer is not None and one_step is _ORIG_ONE_STEP:
            root=one_step(policy,smiles,counters,first_scorer=first_scorer)
        else:
            root=one_step(policy,smiles,counters)
    first_ms=elapsed()
    stop_kwargs={}
    if conditional is not None:
        init_g=root_graph if root_graph is not None else make_graph(smiles)
        x,_,_,_,src,dst,batch,n=pack_graphs([init_g],'cpu')
        stop_kwargs=dict(conditional=conditional,initial=model.encode(x,src,dst,batch,n)[1])
    graphs={}
    finished,live,snapshots=[],[],[]
    path=()
    prefix=0.
    props=root
    # Every input is known to be a reaction. Require one change before STOP.
    for expanded in range(1,P['max_expanded']+1):
        children=[]
        for p,prob in zip(props,probabilities([p.score for p in props]),strict=True):
            if p.product==smiles or p.product in path:
                counters['cycle']+=1
                continue
            if prob==0:
                counters['underflow']+=1
                continue
            try:
                if fast and p.product in graphs:
                    graph=graphs[p.product]
                    counters['graph_cache_hits']+=1
                else:
                    graph=make_graph(p.product)
                    if fast:
                        graphs[p.product]=graph
            except ValueError as error:
                counters['unencodable:'+str(error)]+=1
                continue
            children.append((path+(p.product,),prefix+math.log(prob),graph))
        stop=stop_scores(model,[child[2] for child in children],**stop_kwargs)
        for (new_path,weight,g),prob in zip(children,stop,strict=True):
            finished.append((new_path,weight+math.log(prob)))
            if len(new_path)<P['depth']:
                live.append((new_path,weight+math.log1p(-prob),g))
        finished=ranked(finished)
        snapshots.append((elapsed(),finished[:1] if top_one else finished))
        # A prefix score bounds all its completions. Never promote an unfinished state.
        live.sort(key=lambda x:-x[1])
        live=live[:P['beam']]
        if top_one and finished and live and live[0][1]<=finished[0][1]:
            counters['top_one_bound']+=1
            break
        if not live or (len(finished)==P['outputs'] and live[0][1]<=finished[-1][1]):
            break
        if expanded==P['max_expanded']:
            counters['expansion_limit']+=1
            break
        path,prefix,g=live.pop(0)
        if dedup and g.smiles in decoded_cache:
            props,delta_counts=decoded_cache[g.smiles]
            counters.update(delta_counts)
            if perf_counts is not None:
                perf_counts['expansion_cache_hits']+=1
        else:
            scores,_=predict(model,g)
            before_counts=Counter(counters) if dedup else None
            if decode is _ORIG_DECODE and mol_cache is not None:
                props=decode(g,scores,width=P['width'],limit=P['beam'],counts=counters,
                             compute_plausibility=not fast,mol_cache=mol_cache,perf_counts=perf_counts)
            else:
                props=decode(g,scores,width=P['width'],limit=P['beam'],counts=counters,
                             compute_plausibility=not fast)
            if dedup:
                decoded_cache[g.smiles]=(props,counters-before_counts)
    if dedup and perf_counts is not None:
        perf_counts['mol_cache_entries']+=len(mol_cache)
    return root,first_ms,snapshots


def result(candidates,ms,states):
    target=states[-1]
    rank=next((k for k,(path,_) in enumerate(candidates,1) if path[-1]==target),0)
    top=candidates[0][0] if candidates else ()
    confidence=probabilities([score for _,score in candidates])
    return dict(rank=rank,conf=confidence[0] if confidence else None,ms=round(ms,4),
                exact_path=top==tuple(states[1:]),depth=len(top),n=len(candidates),
                intermediates=len(set(top[:-1])&set(states[1:-1])),
                products=[p[-1] for p,_ in candidates],top_path=list(top))


def label_match(proposal,lab):
    return (proposal is not None and sorted(proposal.edits)==sorted(map(tuple,lab['b']))
            and sorted(proposal.charges)==sorted(map(tuple,lab['q'])))


def teacher(model,row,first):
    tally=Counter()
    for t,state in enumerate(row['states']):
        g=make_graph(state)
        scores,out=predict(model,g)
        terminal=t==len(row['steps'])
        stop=out[3].item()>=0
        tally[['tn','fp','fn','tp'][int(terminal)*2+int(stop)]]+=1
        if terminal:
            continue
        ref=row['steps'][t]
        u,v=g.pairs
        sources=np.r_[u,v]
        targets=np.r_[v,u]
        donor=int(out[4].argmax())
        tally['source']+=int(donor in {i for i,j in ref['pairs']})
        for i,j in ref['pairs']:
            ix=np.flatnonzero(sources==i)
            pred=targets[ix[int(out[5].numpy()[ix].argmax())]]
            tally['sink']+=int(pred==j)
            tally['arrows']+=1
        props=first if t==0 else decode(g,scores,width=P['width'],limit=1)
        hit=bool(props and props[0].product==row['states'][t+1])
        tally['steps']+=1
        tally['correct']+=int(hit)
        tally['joint']+=int(label_match(props[0] if props else None,ref))
        if t==0:
            tally['first']+=int(hit)
    return dict(tally)


def evaluate(a,bc,row,group):
    initial=row['states'][0]
    ca,cc=Counter(),Counter()
    start=time.perf_counter()
    net=one_step(a,initial,ca)
    a_ms=(time.perf_counter()-start)*1000
    first,b_ms,snapshots=recursive(bc,initial,cc)
    # No gold inputs above this line. Snapshot truncation uses fully completed expansions only.
    states=row['states']
    c_ms,paths=snapshots[-1]
    items={'A':result(one_records(net),a_ms,states),'B':result(one_records(first),b_ms,states),
           'C':result(paths,c_ms,states)}
    items['A']['joint']=label_match(net[0] if net else None,row['net'])
    items['C']['expansions']=len(snapshots)
    for name in 'ABC':
        y=items[name]
        y['over_budget']=y['ms']>P['time_ms']
        if name=='C':
            limited=next((records for ms,records in reversed(snapshots) if ms<=P['time_ms']),[])
            y['timed_rank']=result(limited,0,states)['rank']
        else:
            y['timed_rank']=0 if y['over_budget'] else y['rank']
    return dict(id=row['id'],group=group,steps=len(row['steps']),ref=row['states'][-1],
                signature=row['signature'],scaffold=row['scaffold'],metrics=items,
                teacher=teacher(bc,row,first),decoder={'A':ca,'C':cc})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=P['seeds'],choices=P['seeds'])
    args=p.parse_args()
    torch.set_num_threads(1)
    RDLogger.DisableLog('rdApp.*')
    manifest=json.loads(TRAIN.read_text(encoding='utf8'))
    groups=load_split()
    for seed in args.seeds:
        a,bc=[restore(m,seed,manifest) for m in ('A','BC')]
        for m in (a,bc):
            predict(m,make_graph(groups['dev'][0]['states'][0]))
        start=time.perf_counter()
        records=[]
        for name in P['groups']:
            for row in groups[name]:
                records.append(evaluate(a,bc,row,name))
            print(seed,name,len(records),'rows',round(time.perf_counter()-start,2),'s',flush=True)
        report={'seed':seed,'split':digest(SPLIT),'models':{r['tag']:r['model_hash'] for r in manifest['runs']
                if r['tag'].endswith('_'+str(seed))},'seconds':time.perf_counter()-start,'device':'cpu','threads':1,
                'args':vars(args),'records':records}
        (LOGS/f'polar_steps_{seed}.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
