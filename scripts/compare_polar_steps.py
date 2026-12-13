"""Paired A/B/C analysis, clustered uncertainty, and independent endpoint validation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from scripts.train_polar_steps import MODELS, TRAIN, SPLIT, LOGS, PROTOCOL as P, digest, load_split
from orgchem_mech.chem.polar_edit_decoder import Proposal


def load_results(groups):
    manifest=json.loads(TRAIN.read_text(encoding='utf8'))
    if manifest['split']!=digest(SPLIT) or len(manifest['runs'])!=6:
        raise ValueError('Training incomplete or stale')
    hashes={r['tag']:r['model_hash'] for r in manifest['runs']}
    if any(digest(MODELS/(k+'.pt'))!=v for k,v in hashes.items()):
        raise ValueError('Invalid checkpoint')
    expected=[(name,r['id'],r['states'][-1],r['signature'],r['scaffold']) for name in P['groups'] for r in groups[name]]
    records=[]
    for seed in P['seeds']:
        x=json.loads((LOGS/f'polar_steps_{seed}.json').read_text(encoding='utf8'))
        if (x['split']!=manifest['split'] or seed!=x['seed'] or
                x['models']!={f'{m}_{seed}':hashes[f'{m}_{seed}'] for m in ('A','BC')}):
            raise ValueError('Mismatched experiment')
        rows=x['records']
        if [(r['group'],r['id'],r['ref'],r['signature'],r['scaffold']) for r in rows]!=expected:
            raise ValueError('Unpaired predictions')
        for r in rows:
            r['seed']=seed
            for metrics in r['metrics'].values():
                products=metrics['products']
                if (len(products)!=len(set(products)) or len(products)>P['outputs'] or
                        metrics['rank']!=(products.index(r['ref'])+1 if r['ref'] in products else 0)):
                    raise ValueError('Corrupt output ranks')
        records.extend(rows)
    return records


def calibration(metrics):
    available=[r for r in metrics if r['conf'] is not None]
    if not available:
        return {'ece':None,'brier':None}
    probs=np.array([r['conf'] for r in available])
    bins=np.minimum((10*probs).astype(int),9)
    err=probs-np.array([r['rank']==1 for r in available])
    return {'ece':float(sum(abs(err[bins==i].sum()) for i in range(10))/len(err)),
            'brier':float((err**2).mean())}


def ratio(n,d):
    return n/d if d else None


def summarize(rows):
    teacher=Counter()
    for r in rows:
        teacher.update(r['teacher'])
    result={'n':len(rows),'teacher':dict(teacher),
            'source_top1':ratio(teacher['source'],teacher['steps']),
            'conditional_sink_top1':ratio(teacher['sink'],teacher['arrows']),
            'stop_precision':ratio(teacher['tp'],teacher['tp']+teacher['fp']),
            'stop_recall':ratio(teacher['tp'],teacher['tp']+teacher['fn'])}
    for method in 'ABC':
        metrics=[r['metrics'][method] for r in rows]
        top1=sum(r['rank']==1 for r in metrics)
        top4=sum(r['rank']>0 for r in metrics)
        macro=Counter(r['signature'] for r in rows)
        ms=[r['ms'] for r in metrics]
        result[method]=dict(top1=top1,top4=top4,ranking=ratio(top1,top4),
            signature_macro=sum((r['metrics'][method]['rank']==1)/macro[r['signature']] for r in rows)/len(macro),
            covered=sum(bool(r['n']) for r in metrics),mean_ms=float(np.mean(ms)),p95_ms=float(np.percentile(ms,95)),
            timed_top1=sum(r['timed_rank']==1 for r in metrics),over_budget=sum(r['over_budget'] for r in metrics),
            exact_path=sum(r['exact_path'] for r in metrics),
            intermediate_recall=ratio(sum(r['intermediates'] for r in metrics),sum(r['steps']-1 for r in rows)),
            **calibration(metrics))
    result['A']['joint']=sum(r['metrics']['A']['joint'] for r in rows)
    result['C']['early']=sum(r['metrics']['C']['depth']<r['steps'] for r in rows)
    result['C']['late']=sum(r['metrics']['C']['depth']>r['steps'] for r in rows)
    result['C']['expansions']=sum(r['metrics']['C']['expansions'] for r in rows)
    for other in 'AB':
        diff=Counter(int(r['metrics']['C']['rank']==1)-int(r['metrics'][other]['rank']==1) for r in rows)
        result['C_vs_'+other]=dict(wins=diff[1],losses=diff[-1],delta_pp=100*(diff[1]-diff[-1])/len(rows))
    return result


def cluster_ci(rows,other='A',field='rank',method='C'):
    # Average paired effects per trajectory before resampling. Independent crossed resampling
    # of whole scaffolds and whole signatures retains both within-group dependencies.
    grouped={}
    for row in rows:
        grouped.setdefault(row['id'],[]).append(row)
    sets=list(grouped.values())
    if any([r['seed'] for r in group]!=P['seeds'] for group in sets):
        raise ValueError('Missing or unpaired repeat')
    delta=np.array([np.mean([int(r['metrics'][method][field]==1)-int(r['metrics'][other][field]==1) for r in group]) for group in sets])
    rng=np.random.default_rng(P['seed'])
    w=np.ones((P['bootstrap_draws'],len(sets)),dtype=np.int32)
    sizes={}
    for name in ('signature','scaffold'):
        labels,ids=np.unique([g[0][name] for g in sets],return_inverse=True)
        sizes[name]=len(labels)
        w*=rng.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=len(w))[:,ids].astype(np.int32)
    w=w[w.sum(1)>0]
    dist=(w@delta)*100/w.sum(1)
    return dict(delta_pp=float(100*delta.mean()),interval_pp=np.percentile(dist,[2.5,97.5]).tolist(),
                groups=sizes,draws=len(dist),n=len(sets))


def verify_endpoints(rows,starts,budget,*,methods='ABC'):
    from orgchem_mech.chem.polar_edit_unfold import unfold_polar_proposal
    start=time.perf_counter()
    counters=Counter()
    cache={}
    for r in rows:
        lhs=starts[r['id']]
        for method in methods:
            m=r['metrics'][method]
            if not m['products']:
                continue
            product=m['products'][0]
            k=(lhs,product)
            if k in cache:
                continue
            changed=Counter(product.split('.'))-Counter(lhs.split('.'))
            major=max(changed,key=lambda s:(Chem.MolFromSmiles(s).GetNumHeavyAtoms(),s))
            proposal=Proposal(product,major,(),(),0.,())
            chain=unfold_polar_proposal(lhs,proposal,budget_ms=budget,counts=counters)
            cache[k]=len(chain.steps_raw) if chain else 0
    counts={}
    for seed in P['seeds']:
        counts[seed]={}
        for method in methods:
            subset=[r for r in rows if r['seed']==seed]
            depths=[cache[(starts[r['id']],r['metrics'][method]['products'][0])] if r['metrics'][method]['products'] else 0 for r in subset]
            hits=[r['metrics'][method]['rank']==1 for r in subset]
            counts[seed][method]=dict(unfolded=sum(d>0 for d in depths),correct_verified=sum(d>0 and h for d,h in zip(depths,hits)),
                                      correct_multi=sum(d>1 and h for d,h in zip(depths,hits)))
    return dict(budget_ms=budget,unique=len(cache),counters=counters,by_seed=counts,seconds=time.perf_counter()-start)


def decision(per_seed,ci):
    values=[s['C_vs_A']['delta_pp'] for s in per_seed.values()]
    tests={'min_gain':ci['delta_pp']>=P['threshold_pp'], 'consistent':sum(v>0 for v in values)>=2,
           'uncertainty':ci['interval_pp'][0]>0}
    for metric,limit in [('ece',P['max_ece_delta']),('brier',P['max_brier_delta'])]:
        tests[metric]=all(s[m][metric] is not None for s in per_seed.values() for m in 'AC') and bool(
            np.mean([s['C'][metric]-s['A'][metric] for s in per_seed.values()])<=limit)
    tests['cost']=all(s['C']['p95_ms']<=s['A']['p95_ms']*P['max_p95_ratio'] for s in per_seed.values())
    return {'criteria':tests,'pass':all(tests.values()),'proxy_only':True}


def composition(groups, rows):
    """Post-hoc diagnostic only. Distinguish novel net patterns from novel local operations."""
    from scripts.build_polar_scale import signature, make_graph
    def local(r):
        return tuple(signature(make_graph(s),lab['b']) for s,lab in zip(r['states'][:-1],r['steps'],strict=True))
    sequences={local(r) for r in groups['train']}
    known={x for seq in sequences for x in seq}
    subsets={'same_order':set(),'new_order_known_parts':set(),'unknown_part':set()}
    for r in groups[P['primary']]:
        sequence=local(r)
        name=('same_order' if sequence in sequences else
              'new_order_known_parts' if set(sequence)<=known else 'unknown_part')
        subsets[name].add(r['id'])
    result={}
    for name,ids in subsets.items():
        result[name]={'n':len(ids),'by_seed':{}}
        for seed in P['seeds']:
            matching=[r for r in rows if r['seed']==seed and r['id'] in ids]
            result[name]['by_seed'][seed]={m:sum(r['metrics'][m]['rank']==1 for r in matching) for m in 'ABC'}
    return {'training_sequences':len(sequences),'local_patterns':len(known),'cohorts':result}


def compare_budget(primary):
    data=json.loads((LOGS/'polar_steps_budget.json').read_text(encoding='utf8'))
    if data['split']!=digest(SPLIT):
        raise ValueError('Changed secondary control')
    paired=[]
    summary={}
    for seed in P['seeds']:
        run=next(r for r in data['runs'] if r['tag']==f'A_budget_{seed}')
        if digest(MODELS/(run['tag']+'.pt'))!=run['model_hash']:
            raise ValueError('Control checkpoint mismatch')
        subset=[r for r in primary if r['seed']==seed]
        for r,b in zip(subset,run['records'],strict=True):
            if r['id']!=b['id']:
                raise ValueError('Mismatched control row')
            paired.append({**r,'metrics':{**r['metrics'],'A_budget':b}})
        summary[seed]={'top1':run['top1'],'top4':run['top4'],'updates':run['updates'],**calibration(run['records'])}
    return {'by_seed':summary,'C_vs_A_budget':cluster_ci(paired,'A_budget')}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--unfold-ms',type=float,default=110.)
    args=parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(1)
    groups=load_split()
    rows=load_results(groups)
    results={}
    for name in ['all',*P['groups'],'both_multistep','both_single']:
        subset=[r for r in rows if name=='all' or r['group']==name or
                (name.startswith('both_') and r['group']=='both' and (r['steps']>1)==(name=='both_multistep'))]
        per_seed={seed:summarize([r for r in subset if r['seed']==seed]) for seed in P['seeds']}
        results[name]={'by_seed':per_seed,'C_vs_A':cluster_ci(subset),'C_vs_B':cluster_ci(subset,'B'),
                       'timed_C_vs_A':cluster_ci(subset,field='timed_rank')}
        print(name,[[s[m]['top1'] for m in 'ABC'] for s in per_seed.values()],results[name]['C_vs_A'],flush=True)
    primary=results[P['primary']]
    criteria=decision(primary['by_seed'],primary['C_vs_A'])
    starts={r['id']:r['states'][0] for r in groups[P['primary']]}
    counts={}
    for m in 'AC':
        c=Counter()
        for r in rows:
            c.update(r['decoder'][m])
        counts[m]=c
    primary_rows=[r for r in rows if r['id'] in starts]
    control=compare_budget(primary_rows)
    diagnostic=composition(groups,primary_rows)
    unfolded=verify_endpoints(primary_rows,starts,args.unfold_ms)
    summary={'split':digest(SPLIT),'training':digest(TRAIN),'protocol':P,'groups':results,'decision':criteria,'budget_control':control,
             'decoder':counts,'primary_unfold':unfolded,'composition':diagnostic,
             'predictions':{s:digest(LOGS/f'polar_steps_{s}.json') for s in P['seeds']}}
    (LOGS/'polar_steps_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print(criteria,unfolded)


if __name__=='__main__':
    main()
