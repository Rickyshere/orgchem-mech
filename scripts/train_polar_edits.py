"""Train only on audited, mapped Tier-1 reactions. Export cross-fitted scores and an opt-in policy."""
from __future__ import annotations

import argparse
import hashlib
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.polar_edit_data import load_examples, group_folds
from orgchem_mech.chem.polar_edit_model import PolarEditNet, SCHEMA, pack_graphs, score_graphs


def conservation_loss(bond_logits, charge_logits, graphs):
    """Penalize net expected charge drift per graph and edits outside the bond-order range."""
    _, pair, _, _, _, _, batch, n = graphs
    q = charge_logits.softmax(1)
    drift = q.new_zeros(n).index_add_(0, batch, q[:, 2] - q[:, 1])
    p = bond_logits.softmax(1)
    forbidden = (pair[:, 0] * p[:, 1] + pair[:, 4] * p[:, 2]).sum()
    return (drift.square().sum() + forbidden) / n


def fit(train, layers, args, device):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = PolarEditNet(layers=layers).to(device)
    rows = [e for e in train if not e.excluded]
    rng.shuffle(rows)
    batches = []
    for i in range(0, len(rows), args.batch):
        group = rows[i:i + args.batch]
        graphs = pack_graphs([e.graph for e in group], device)
        bond_y = torch.as_tensor(np.concatenate([e.bond_y for e in group]), device=device)
        charge_y = torch.as_tensor(np.concatenate([e.charge_y for e in group]), device=device)
        size_y = torch.tensor([int(np.count_nonzero(e.bond_y)) - 1 for e in group], device=device)
        batches.append((graphs, bond_y, charge_y, size_y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0002)
    for _ in range(args.epochs):
        rng.shuffle(batches)
        for graphs, bond_y, charge_y, size_y in batches:
            optimizer.zero_grad(set_to_none=True)
            bond, charge, count = model(*graphs)
            # The unweighted joint likelihood keeps log odds meaningful at decoding time.
            loss = (F.cross_entropy(bond, bond_y, reduction='sum') + F.cross_entropy(charge, charge_y, reduction='sum')
                    + F.cross_entropy(count, size_y, reduction='sum')) / len(size_y)
            if args.conservation:
                loss = loss + conservation_loss(bond, charge, graphs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--conservation', action='store_true', help='Run the additional graph-policy loss ablation')
    parser.add_argument('--out')
    parser.add_argument('--model')
    args = parser.parse_args()
    stem = 'polar_edits_conserved' if args.conservation else 'polar_edits'
    args.out = args.out or f'out/tmp/{stem}'
    args.model = args.model or f'models/{stem}.pt'
    if args.epochs < 1 or args.folds < 2 or args.batch < 1:
        parser.error('Invalid training parameters')
    torch.set_num_threads(4)
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        warnings.warn('CUDA unavailable. Training polar edit model on CPU.', RuntimeWarning)
        device = 'cpu'
    RDLogger.DisableLog('rdApp.*')
    out = ROOT / args.out
    out.mkdir(exist_ok=True, parents=True)
    examples, stats = load_examples()
    print(stats, flush=True)
    report = {'arguments': vars(args), 'schema': SCHEMA, 'device': device, 'data': stats,
              'ids': [e.key for e in examples], 'splits': {}}
    for split in ('family', 'scaffold'):
        assignments = np.full(len(examples), -1, dtype=int)
        splits = list(group_folds(examples, split, args.folds))
        for fold, (_, test) in enumerate(splits):
            assignments[test] = fold
        if (assignments < 0).any():
            raise ValueError('Incomplete cross-validation')
        report['splits'][split] = {'fold': assignments.tolist(), 'fold_stats': []}
        for layers in ((3,) if args.conservation else (0, 3)):
            scores = [None] * len(examples)
            for fold, (tr, va) in enumerate(splits):
                start = time.perf_counter()
                training = [examples[i] for i in tr]
                model = fit(training, layers, args, device)
                for i in range(0, len(va), args.batch):
                    idx = va[i:i + args.batch]
                    pred = score_graphs(model, [examples[j].graph for j in idx])
                    for j, score in zip(idx, pred, strict=True):
                        scores[j] = score
                stat = {'fold': fold, 'layers': layers, 'train': sum(not e.excluded for e in training),
                        'held_out': len(va), 'seconds': round(time.perf_counter() - start, 3)}
                report['splits'][split]['fold_stats'].append(stat)
                print(split, stat, flush=True)
            path = out / f'{split}_{layers}.npz'
            np.savez_compressed(path, bonds=np.concatenate([s.bonds for s in scores]),
                                charges=np.concatenate([s.charges for s in scores]),
                                lengths=np.stack([s.lengths for s in scores]))
            report['splits'][split][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # This full-data model is never used for validation.
    model = fit(examples, 3, args, device).cpu()
    target = ROOT / args.model
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'schema': SCHEMA, 'weights': model.state_dict(), 'config': model.config,
                'pool_sha256': stats['pool_sha256']}, target)
    report['model_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    report['params'] = sum(p.numel() for p in model.parameters())
    report['peak_gpu_mb'] = round(torch.cuda.max_memory_allocated() / 2**20, 2) if device == 'cuda' else None
    (out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Saved:', target, report['params'], 'parameters', flush=True)


if __name__ == '__main__':
    main()
