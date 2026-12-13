"""Nested, audited pretraining and SynEPD fine-tuning with bounded graph batches."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
import time
import warnings

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.build_polar_scale import WORK, digest
from orgchem_mech.chem.polar_edit_model import NODE_DIM, PolarEditNet, SCHEMA

LOGS = ROOT / 'data/rsi_logs'
SPLIT = LOGS / 'polar_scale_split.json'


def read_pool():
    frozen = json.loads(SPLIT.read_text(encoding='utf8'))
    audit = LOGS/'audit_polar_scale.json'
    if digest(audit) != frozen['audit_sha256']:
        raise ValueError('Aggregate audit changed')
    report = json.loads(audit.read_text(encoding='utf8'))
    if not report['tier3_zero_leakage_ok'] or report['tier1_vs_tier2_sub_key_overlaps']['polar_scale']:
        raise ValueError('Unclean training pool')
    for name, expected in frozen['files'].items():
        if digest(WORK/name) != expected:
            raise ValueError('Changed training data: ' + name)
    with (WORK/'train.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(s) for s in f]
    core = frozen['stats']['core_train']
    if (not core or len(rows) != report['tier1_summary']['polar_scale']['n_rows'] or
            any((r['source']=='syn_core') != (i < core) for i,r in enumerate(rows))):
        raise ValueError('Inconsistent nested order')
    return rows, core


def feature_lut(device):
    order = torch.eye(5, device=device)
    distance = torch.eye(7, device=device)
    distance[6,5] = 1
    i = torch.arange(35, device=device)
    return torch.cat((order[i%5],distance[i//5]), dim=1)


@lru_cache(maxsize=192)
def pairs(n):
    return np.stack(np.triu_indices(n,1)).astype(np.int32)


def batches(rows, max_size, pair_budget, seed):
    # Group similar sizes within shuffled windows, never pad quadratic tensors.
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    for start in range(0, len(rows), 8 * max_size):
        block = sorted(rows[start:start+8*max_size], key=lambda r: r['n'])
        pending, cost = [], 0
        for row in block:
            p = row['n']*(row['n']-1)//2
            if pending and (len(pending) >= max_size or cost + p > pair_budget):
                yield pending
                pending, cost = [], 0
            pending.append(row)
            cost += p
        if pending:
            yield pending


def pack(rows, files, device):
    xs, qs, codes, indices, sizes, assignment = [], [], [], [], [], []
    offset = 0
    for i,row in enumerate(rows):
        buf = files[row['source']=='syn_core']
        pos, n = row['offset'], row['n']
        xs.append(np.frombuffer(buf, np.float32, count=n*NODE_DIM, offset=pos).reshape(n,NODE_DIM))
        pos += n*NODE_DIM*4
        qs.append(buf[pos:pos+n])
        code = buf[pos+n:pos+n+n*(n-1)//2]
        codes.append(code)
        indices.append(pairs(n)+offset)
        sizes.append(np.count_nonzero(code>=35)-1)
        assignment.append(np.full(n,i,dtype=np.int32))
        offset += n
    u,v = np.concatenate(indices, axis=1)
    encoded = np.concatenate(codes)
    linked = encoded%5 != 0
    a,b = u[linked],v[linked]
    buffers = (np.concatenate(xs),encoded,u,v,np.r_[a,b],np.r_[b,a],np.concatenate(assignment),
               np.concatenate(qs), np.array(sizes,dtype=np.int64))
    return tuple(torch.as_tensor(t, device=device) for t in buffers)


def unpack(batch, lut):
    x,codes,u,v,src,dst,idx,charge,count = batch
    graph = (x,lut[(codes%35).long()],u,v,src,dst,idx,len(count))
    return graph,(codes//35).long(),charge.long(),count


def signature_weights(rows):
    """Per-example inverse square-root weighting, normalized over the entire training stage."""
    frequency = Counter(r['signature'] for r in rows)
    scale = len(rows) / sum(n**0.5 for n in frequency.values())
    return {key:scale / n**0.5 for key,n in frequency.items()}


def supervised_loss(logits, targets, inputs, weights=None):
    b, q, n = logits
    yb, yq, yn = targets
    if weights is None:
        return (F.cross_entropy(b,yb,reduction='sum') + F.cross_entropy(q,yq,reduction='sum')
                + F.cross_entropy(n,yn,reduction='sum')) / len(yn)
    batch = inputs[6]
    wb = weights[batch[inputs[2].long()].long()]
    wq = weights[batch.long()]
    return ((F.cross_entropy(b,yb,reduction='none') * wb).sum()
            + (F.cross_entropy(q,yq,reduction='none') * wq).sum()
            + (F.cross_entropy(n,yn,reduction='none') * weights).sum()) / len(yn)


def fit_stage(model, rows, files, args, device, epochs, lr, budget, *, balance=False):
    if not rows:
        return {'n':0}
    t = time.perf_counter()
    rng = random.Random(args.seed)
    groups = list(batches(rows, args.batch, budget, args.seed))
    # Keep small stages resident. Larger stages stream one batch from the memory map.
    resident = len(rows) <= 10000
    weight_map = signature_weights(rows) if balance else None
    def assemble(group):
        weights = (torch.tensor([weight_map[r['signature']] for r in group], device=device)
                   if balance else None)
        return pack(group, files, device), weights
    cache = [assemble(group) for group in groups] if resident else groups
    table = feature_lut(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr*0.08)
    losses = []
    model.train()
    for epoch in range(epochs):
        rng.shuffle(cache)
        total = torch.zeros((),device=device)
        for item in cache:
            batch, weights = item if resident else assemble(item)
            inputs, bond, q, length = unpack(batch, table)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.bf16):
                loss = supervised_loss(model(*inputs), (bond,q,length), inputs, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()*len(length)
        scheduler.step()
        losses.append(round(total.item()/len(rows),6))
        if len(rows) >= 5000:
            print('epoch',epoch+1,'n',len(rows),'loss',losses[-1], 'elapsed', round(time.perf_counter()-t,1),flush=True)
    return {'n':len(rows), 'batches':len(groups), 'loss':losses, 'seconds':round(time.perf_counter()-t,3), 'lr':lr}


def train_one(rows, core, files, size, hidden, args, device):
    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = PolarEditNet(hidden=hidden).to(device)
    # Bound pair activations as hidden width grows. Keep the same budget for width comparisons.
    budget = args.pair_budget
    lr = 0.0025 * (64/hidden)**0.5
    extra = rows[core:size]
    pre = fit_stage(model, extra, files, args, device, args.pre_epochs, lr, budget, balance=args.balance)
    post = fit_stage(model, rows[:min(size,core)], files, args, device, args.epochs, lr, budget)
    tag = f'n{size}_h{hidden}_s{args.seed}' + ('_balanced' if args.balance else '')
    output = ROOT/args.out
    output.mkdir(parents=True,exist_ok=True)
    target = output/f'{tag}.pt'
    metadata = {'tag':tag, 'train_size':size, 'hidden':hidden, 'parameters':sum(p.numel() for p in model.parameters()),
                'arguments':vars(args), 'device':device, 'sources':dict(Counter(r['source'] for r in rows[:size])),
                'split_sha256':digest(SPLIT), 'pretrain':pre,'fine_tune':post,
                'peak_allocated_mib':round(torch.cuda.max_memory_allocated()/2**20,2) if device=='cuda' else None,
                'seconds':round(time.perf_counter()-start,3)}
    model.cpu().eval()
    torch.save({'schema':SCHEMA,'config':model.config,'weights':model.state_dict(),'split_sha256':metadata['split_sha256']},target)
    metadata['model_sha256'] = digest(target)
    (output/f'{tag}.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf8')
    print('completed',tag,metadata['parameters'],'parameters',metadata['seconds'],'s',metadata['peak_allocated_mib'],'MiB',flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sizes',nargs='+',default=['500','core','1500','5000','10000','25000','all'])
    p.add_argument('--hidden',type=int,choices=[64,192,384],default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--pre-epochs',type=int,default=5)
    p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--pair-budget',type=int,default=80000)
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--balance',action='store_true',help='Balance auxiliary pretraining by signed edit signature')
    p.add_argument('--out',default='models/polar_scale')
    args=p.parse_args()
    if min(args.epochs,args.pre_epochs,args.batch,args.pair_budget)<1:
        p.error('Training arguments must be positive')
    torch.set_num_threads(2)
    device=args.device
    if device=='cuda' and not torch.cuda.is_available():
        warnings.warn('CUDA unavailable. Training on CPU.',RuntimeWarning)
        device='cpu'
    if args.bf16 and device=='cuda' and not torch.cuda.is_bf16_supported():
        p.error('BF16 is not available on this device')
    rows,core=read_pool()
    files=[np.memmap(WORK/f,mode='r',dtype=np.uint8) for f in ('graphs.bin','core.bin')]
    sizes=[core if s=='core' else len(rows) if s=='all' else int(s) for s in args.sizes]
    if min(sizes)<1 or max(sizes)>len(rows) or len(sizes)!=len(set(sizes)):
        p.error('Rungs must be unique and within the audited training pool')
    print('training',sizes,device,'hidden',args.hidden,'core',core,flush=True)
    for size in sizes:
        train_one(rows,core,files,size,args.hidden,args,device)


if __name__=='__main__':
    main()
