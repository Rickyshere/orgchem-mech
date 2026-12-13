"""Paired blind runs, followed by first-transition and teacher-forced diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
from heapq import nlargest
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_polar_steps as ev
from scripts.train_polar_followup import (P, PLAN, TRAIN, MANIFEST, LOGS, SPLIT, MODELS,
                                         digest, load_split, ConditionalStop)
from orgchem_mech.chem.polar_edit_decoder import paths, decode
from orgchem_mech.chem.polar_step_model import PolarStepNet


def models(seed):
    original = json.loads(TRAIN.read_text(encoding='utf8'))
    report = json.loads(MANIFEST.read_text(encoding='utf8'))
    if report['plan'] != PLAN or report['parent'] != digest(TRAIN) or report['split'] != digest(SPLIT):
        raise ValueError('Stale experiment')
    a, bc = [ev.restore(m, seed, original) for m in ('A', 'BC')]
    first, stop = PolarStepNet(), ConditionalStop()
    for arm, model in [('F', first), ('S', stop)]:
        record, = [r for r in report['runs'] if (r['seed'], r['arm']) == (seed, arm)]
        path = MODELS / f'followup_{arm}_{seed}.pt'
        if record['file'] != path.name or digest(path) != record['sha256']:
            raise ValueError('Checkpoint mismatch')
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        model.eval()
    return a, bc, first, stop


def blind(networks, smiles, order):
    a, bc, first, stop = networks
    output = {}
    for arm in order:
        counts = Counter()
        if arm == 'A':
            start = time.perf_counter()
            root = ev.one_step(a, smiles, counts, compute_plausibility=False)
            snapshots = [((time.perf_counter()-start)*1000, ev.one_records(root))]
        else:
            root, _, snapshots = ev.recursive(bc, smiles, counts, fast=arm != 'original',
                first_model=first if arm == 'F' else None, conditional=stop if arm == 'S' else None,
                top_one=arm == 'T')
        output[arm] = root, snapshots, counts
    if 'original' in output:
        for arm in ('original', 'T', 'S'):
            if output[arm][0] != output['C'][0]:
                raise ValueError('Unintended change in root candidates')
        if ([v for _, v in output['original'][1]] != [v for _, v in output['C'][1]] or
                output['original'][2] != output['C'][2] - Counter(graph_cache_hits=output['C'][2]['graph_cache_hits'])):
            raise ValueError('Fast path changed an expansion or gate counter')
        if output['T'][1][-1][1] != output['C'][1][-1][1][:1]:
            raise ValueError('Prefix bound changed top one')
    return output


def position(items, target):
    return next((rank for rank, item in enumerate(items, 1) if item == target), 0)


def first_diagnostic(model, row, root):
    g = ev.make_graph(row['states'][0])
    scores, out = ev.predict(model, g)
    width = P['width']
    proposals = decode(g, scores, width=width, limit=max(PLAN['ranks']), compute_plausibility=False)
    if proposals[:P['beam']] != root or any(not p.is_macro_only for p in proposals):
        raise ValueError('Diagnostic changed prefix or proposal status')
    ref = row['steps'][0]
    u, v = g.pairs
    sources, targets = np.r_[u,v], np.r_[v,u]
    donors = np.argsort(-out[4].numpy(), kind='stable')
    sink_scores = out[5].numpy()
    donor_ranks, sink_ranks = [], []
    for i, j in ref['pairs']:
        indices = np.flatnonzero(sources == i)
        order = indices[np.argsort(-sink_scores[indices], kind='stable')]
        donor_ranks.append(position(donors, i))
        sink_ranks.append(position(targets[order], j))
    if not all(donor_ranks + sink_ranks) or not donor_ranks:
        raise ValueError('Unreachable pointer label')
    edge_ranks = []
    for i, j, sign in ref['b']:
        indices = np.flatnonzero(g.orders > 0 if sign < 0 else g.orders < 3)
        order = indices[np.argsort(-scores.bonds[indices, int(sign > 0)], kind='stable')]
        edge_ranks.append(position(zip(u[order], v[order]), (i, j)))
    actions = nlargest(6*width, paths(g, scores, width))
    edit_rank = position(((list(e), list(q)) for _,e,q in actions),
                         (sorted(map(tuple,ref['b'])), sorted(map(tuple,ref['q']))))
    return dict(source=min(donor_ranks), all_sources=max(donor_ranks), sinks=sink_ranks,
                edges=edge_ranks, raw_edit=edit_rank, available=len(proposals),
                state=position((p.product for p in proposals), row['states'][1]))


@torch.inference_mode()
def stop_diagnostic(bc, stop, states):
    g = [ev.make_graph(s) for s in states]
    x, _, _, _, src, dst, batch, n = ev.pack_graphs(g, 'cpu')
    h = bc.encode(x, src, dst, batch, n)[1]
    return dict(C=bc.stop(h[1:]).flatten().sigmoid().tolist(), S=stop(h[:1],h[1:]).sigmoid().tolist())


def evaluate(networks, row, order):
    out = blind(networks, row['states'][0], order)
    states = row['states']
    metrics = {}
    for arm, (_, snapshots, counts) in out.items():
        ms, candidates = snapshots[-1]
        timed = next((v for t,v in reversed(snapshots) if t <= P['time_ms']), [])
        m = ev.result(candidates, ms, states)
        m.update(timed_rank=ev.result(timed, 0, states)['rank'], counters=counts,
                 expansions=len(snapshots), is_macro_only=True)
        if arm == 'T':
            m['conf'] = None  # One retained proposal does not provide a confidence estimate.
        metrics[arm] = m
    _, bc, first, stop = networks
    diagnostics = {arm:first_diagnostic(m, row, out[arm][0]) for arm,m in [('C',bc),('F',first)]}
    return dict(id=row['id'], metrics=metrics, first=diagnostics, stop=stop_diagnostic(bc,stop,states))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=PLAN['seeds'], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    RDLogger.DisableLog('rdApp.*')
    groups = load_split()
    nets = models(args.seed)
    rng = random.Random(args.seed)
    arms = ['A', 'original', 'C', 'T', 'F', 'S']
    blind(nets, groups['dev'][0]['states'][0], arms)
    rows = []
    start = time.perf_counter()
    for row in groups[PLAN['group']]:
        rng.shuffle(arms)
        rows.append(evaluate(nets, row, arms))
        if len(rows)%16 == 0:
            print(args.seed, len(rows), round(time.perf_counter()-start, 1), flush=True)
    report = dict(seed=args.seed, args=vars(args), parent=digest(MANIFEST), split=digest(SPLIT),
                  device='cpu', threads=1, group=PLAN['group'], seconds=time.perf_counter()-start,
                  arms=dict(A='net fast', original='C full', C='C fast', T='C fast top one',
                            F='fast first fine-tune', S='fast conditional stop'), rows=rows)
    (LOGS/f'polar_followup_{args.seed}.json').write_text(
        json.dumps(report, separators=(',',':'), allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
