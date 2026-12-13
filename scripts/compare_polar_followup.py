"""Audit paired follow-up predictions and aggregate counts without pooling repeats as new cases."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_polar_followup import (P, PLAN, MANIFEST, LOGS, SPLIT, digest, load_split,
                                        models, position, stop_diagnostic)
from scripts.compare_polar_steps import calibration, cluster_ci, load_results, decision, verify_endpoints

ARMS = ['A', 'original', 'C', 'T', 'F', 'S']
SUMMARY = LOGS / 'polar_followup_summary.json'


def check(row, ref, previous):
    states = ref['states']
    if set(row['metrics']) != set(ARMS) or row['id'] != ref['id']:
        raise ValueError('Missing or mismatched case')
    for arm, m in row['metrics'].items():
        products, path = m['products'], m['top_path']
        if (len(set(products)) != len(products) or len(products) != m['n'] or
                m['rank'] != position(products, states[-1]) or not m['is_macro_only'] or
                m['depth'] != len(path) or m['exact_path'] != (path == states[1:]) or
                len(set([states[0], *path])) != len(path)+1 or products[:1] != path[-1:]):
            raise ValueError('Bad output, rank or path')
        if arm in ('A', 'C', 'original', 'T'):
            old = previous['metrics']['A' if arm == 'A' else 'C']
            if (path != old['top_path'] or products != (old['products'][:1] if arm == 'T' else old['products'])
                    or (arm != 'T' and m['conf'] != old['conf'])):
                raise ValueError('P0 replay mismatch')
    if (row['first']['C']['state'] == 1) != bool(previous['teacher']['first']):
        raise ValueError('First transition mismatch')
    if any(len(row['stop'][a]) != len(states)-1 for a in ('C', 'S')):
        raise ValueError('Missing STOP label')


def alternating_reference(ref):
    """Can a single alternating path/cycle express these exact reference edits, before pruning?"""
    adjacency = defaultdict(list)
    for i,j,sign in ref['b']:
        adjacency[i].append((j,sign))
        adjacency[j].append((i,sign))
    if not adjacency:
        return False
    stack = [next(iter(adjacency))]
    visited = set()
    while stack:
        i = stack.pop()
        visited.add(i)
        stack.extend(j for j,_ in adjacency[i] if j not in visited)
    ends = {i for i,edges in adjacency.items() if len(edges)==1}
    return (len(visited)==len(adjacency) and len(ends) in (0,2) and ends=={i for i,_ in ref['q']}
            and all(len(edges)==1 or (len(edges)==2 and sum(s for _,s in edges)==0)
                    for edges in adjacency.values()))


def stop_counts(scores):
    tp = sum(x[-1] >= .5 for x in scores)
    fp = sum(v >= .5 for x in scores for v in x[:-1])
    return dict(tp=tp, fp=fp, fn=len(scores)-tp, tn=sum(len(x)-1 for x in scores)-fp,
                single_tp=sum(len(x)==1 and x[0]>=.5 for x in scores))


def coverage(records):
    result = {}
    for k in PLAN['ranks']:
        result[k] = dict(source=sum(r['source'] <= k for r in records),
                         all_sources=sum(r['all_sources'] <= k for r in records),
                         sinks=sum(v <= k for r in records for v in r['sinks']),
                         all_edges=sum(all(0 < v <= k for v in r['edges']) for r in records),
                         state=sum(0 < r['state'] <= k for r in records),
                         available=sum(r['available'] >= k for r in records))
    misses = Counter()
    for r in records:
        if 0 < r['state'] <= P['beam']:
            misses['in_beam'] += 1
        elif not all(0 < v <= P['width'] for v in r['edges']):
            misses['missing_edge'] += 1
        elif not r['raw_edit']:
            misses['missing_action'] += 1
        else:
            misses['after_action'] += 1
    return dict(n=len(records), arrows=sum(len(r['sinks']) for r in records), at=result, stages=misses)


def summarize(rows, arm):
    metrics = [r['metrics'][arm] for r in rows]
    counts = Counter()
    for m in metrics:
        counts.update(m['counters'])
    latency = [m['ms'] for m in metrics]
    hits = [r for r in rows if r['metrics'][arm]['rank'] == 1]
    first_ok = [r for r in rows if r['metrics'][arm]['top_path'][:1] == r['states'][1:2]]
    freq = Counter(r['signature'] for r in rows)
    value = dict(top1=len(hits), top4=None if arm == 'T' else sum(m['rank'] > 0 for m in metrics),
                 exact=sum(m['exact_path'] for m in metrics), first_on_path=len(first_ok),
                 single=sum(len(r['states']) == 2 for r in hits), multi=sum(len(r['states']) > 2 for r in hits),
                 macro=sum(1/freq[r['signature']] for r in hits)/len(freq),
                 empty=sum(not m['n'] for m in metrics), timed=sum(m['timed_rank'] == 1 for m in metrics),
                 over_budget=sum(t > P['time_ms'] for t in latency), counters=counts,
                 expansions=sum(m['expansions'] for m in metrics), mean_ms=float(np.mean(latency)),
                 p95_ms=float(np.percentile(latency, 95)), **calibration(metrics))
    if arm in ('C','F'):
        value['first'] = coverage([r['first'][arm] for r in rows])
        value['first_single'] = coverage([r['first'][arm] for r in rows if len(r['states']) == 2])
    if arm in ('C','S'):
        scores = [r['stop'][arm] for r in rows]
        value['stop'] = stop_counts(scores)
        value['stop']['correct_prefix_short'] = sum(bool(m['top_path']) and m['depth'] < len(r['states'])-1
            and m['top_path'] == r['states'][1:m['depth']+1] for m,r in zip(metrics,rows,strict=True))
    return value


def main():
    torch.set_num_threads(1)
    RDLogger.DisableLog('rdApp.*')
    groups = load_split()
    refs = groups[PLAN['group']]
    prior = {(r['seed'], r['id']):r for r in load_results(groups)}
    paired, per_seed, hashes, dev = [], {}, {}, {}
    for seed in PLAN['seeds']:
        _, bc, _, stop = models(seed)
        scores = [stop_diagnostic(bc,stop,r['states']) for r in groups['dev']]
        dev[seed] = {a:stop_counts([v[a] for v in scores]) for a in ('C','S')}
        path = LOGS / f'polar_followup_{seed}.json'
        hashes[seed] = digest(path)
        run = json.loads(path.read_text(encoding='utf8'))
        if (run['seed'], run['parent'], run['split'], run['group']) != (seed, digest(MANIFEST), digest(SPLIT), PLAN['group']):
            raise ValueError('Stale evaluation')
        rows = run['rows']
        for r, ref in zip(rows, refs, strict=True):
            check(r, ref, prior[seed, ref['id']])
            r.update(seed=seed, states=ref['states'], scaffold=ref['scaffold'], signature=ref['signature'])
        paired.extend(rows)
        per_seed[seed] = {a:summarize(rows, a) for a in ARMS}
    ci, adoption = {}, {}
    for arm, other in [('F','C'), ('S','C'), ('C','A'), ('F','A'), ('S','A')]:
        key = arm+'_vs_'+other
        ci[key] = cluster_ci(paired, other=other, method=arm)
        contrasts = {}
        for seed, record in per_seed.items():
            delta = 100*(record[arm]['top1']-record[other]['top1'])/len(refs)
            contrasts[seed] = dict(A=record[other], C=record[arm], C_vs_A=dict(delta_pp=delta))
        adoption[key] = decision(contrasts, ci[key])
    result = dict(n=len(refs), single=sum(len(r['steps'])==1 for r in refs), split=digest(SPLIT),
                  training=digest(MANIFEST), reports=hashes, per_seed=per_seed, ci=ci, criteria=adoption,
                  dev_stop=dev, non_alternating_first={k:Counter('single' if len(r['steps'])==1 else 'multi'
                      for r in groups[k] if not alternating_reference(r['steps'][0])) for k in ('train','dev',PLAN['group'])})
    for arm in ARMS:
        print(arm, {k:[round(record[arm][k],4) if record[arm][k] is not None else None for record in per_seed.values()]
                   for k in ('top1','top4','single','multi','timed','exact','macro','ece','brier','mean_ms','p95_ms','empty')}, flush=True)
    print(ci, flush=True)
    starts = {r['id']:r['states'][0] for r in refs}
    result['independent'] = verify_endpoints(paired, starts, 110, methods='ACFS')
    SUMMARY.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    print(result['independent'])


if __name__ == '__main__':
    main()
