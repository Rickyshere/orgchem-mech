"""Independent interventions on the first action and STOP, with fixed BC checkpoints."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_polar_steps import (P, TRAIN, SPLIT, MODELS, LOGS, digest, load_split,
                                      restore, make_graph, pack_graphs)
from scripts.train_polar_steps import pack, loss_for
from orgchem_mech.chem.polar_step_model import ConditionalStop

MANIFEST = LOGS / 'polar_followup_training.json'
PLAN = dict(batch=48, first_lr=.00025, first_epochs=8, stop_lr=.003, stop_epochs=30,
            patience=5, ranks=[1, 4, 8, 16], seeds=P['seeds'], group=P['primary'],
            arms=['C', 'F', 'S'], device='cuda', selection='minimum dev loss per intervention')


def batches(items):
    n = PLAN['batch']
    return [items[i:i+n] for i in range(0, len(items), n)]


def first_batches(rows, device):
    samples = [(r['states'][0], r['steps'][0]) for r in rows]
    random.Random(P['seed']).shuffle(samples)
    return [pack(b, device) for b in batches(samples)]


@torch.no_grad()
def state_features(rows, encoders, device):
    # One pass through the graph builder for all frozen encoders. No cross-trajectory labels.
    states, pairs, targets = [], [], []
    for row in rows:
        start = len(states)
        states.extend(row['states'])
        for i in range(start+1, len(states)):
            pairs.append((start, i))
            targets.append(float(i == len(states)-1))
    features = [[] for _ in encoders]
    for b in batches(states):
        x, _, _, _, src, dst, group, n = pack_graphs([make_graph(s) for s in b], device)
        for model, output in zip(encoders, features, strict=True):
            output.append(model.encode(x, src, dst, group, n)[1])
    ids = torch.tensor(pairs, device=device)
    y = torch.tensor(targets, device=device)
    return [(torch.cat(h)[ids], y) for h in features]


def first_loss(model, batch):
    return loss_for(model, batch, supervise_stop=False), len(batch[3])


def stop_loss(model, batch):
    h, y = batch
    return F.binary_cross_entropy_with_logits(model(h[:, 0], h[:, 1]), y), len(y)


def fit(arm, seed, model, train, dev, device):
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rng = random.Random(seed)
    key, objective = ('first', first_loss) if arm == 'F' else ('stop', stop_loss)
    opt = torch.optim.AdamW(model.parameters(), lr=PLAN[key+'_lr'], weight_decay=.001)

    @torch.no_grad()
    def validate():
        model.eval()
        scores = [objective(model, batch) for batch in dev]
        value = float(sum(loss*n for loss, n in scores) / sum(n for _, n in scores))
        if not torch.isfinite(torch.tensor(value)):
            raise ValueError('Nonfinite validation objective')
        return value

    history = [validate()]
    best = 0
    weights = copy.deepcopy(model.state_dict())
    for epoch in range(1, PLAN[key+'_epochs']+1):
        model.train()
        if arm == 'F':
            order = list(train)
            rng.shuffle(order)
        else:
            h, y = train
            indices = torch.randperm(len(y), device=device)
            order = [(h[i], y[i]) for i in batches(indices)]
        for batch in order:
            opt.zero_grad(set_to_none=True)
            loss, _ = objective(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
        history.append(validate())
        if history[-1] < history[best]:
            best = epoch
            weights = copy.deepcopy(model.state_dict())
        if epoch-best >= PLAN['patience']:
            break
    path = MODELS / f'followup_{arm}_{seed}.pt'
    torch.save({k: v.cpu() for k, v in weights.items()}, path)
    return dict(arm=arm, seed=seed, file=path.name, sha256=digest(path), best=best,
                dev_loss=history, seconds=time.perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,
                params=sum(p.numel() for p in model.parameters() if p.requires_grad))


def main():
    device = PLAN['device']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required by the frozen training plan')
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    groups = load_split()
    original = json.loads(TRAIN.read_text(encoding='utf8'))
    frozen = [restore('BC', s, original).to(device).requires_grad_(False) for s in PLAN['seeds']]
    report = dict(plan=PLAN, parent=digest(TRAIN), split=digest(SPLIT), gpu=torch.cuda.get_device_name(),
                  n={k: [len(groups[k]), sum(len(r['steps']) for r in groups[k])] for k in ('train', 'dev')}, runs=[])
    start = time.perf_counter()
    train, dev = [first_batches(groups[k], device) for k in ('train', 'dev')]
    train_s, dev_s = [state_features(groups[k], frozen, device) for k in ('train', 'dev')]
    report['prepare_seconds'] = time.perf_counter()-start
    for i, seed in enumerate(PLAN['seeds']):
        first = copy.deepcopy(frozen[i]).requires_grad_(True)
        first.stop.requires_grad_(False)
        torch.manual_seed(seed)
        report['runs'].append(fit('F', seed, first, train, dev, device))
        report['runs'].append(fit('S', seed, ConditionalStop().to(device), train_s[i], [dev_s[i]], device))
        print(seed, [(r['arm'], r['best'], min(r['dev_loss'])) for r in report['runs'][-2:]], flush=True)
    MANIFEST.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
