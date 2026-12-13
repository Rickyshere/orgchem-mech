"""Measure standalone graph target accuracy and independent elementary unfolding on Tier-2 E."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from rdkit import Chem, RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from orgchem_mech.chem.polar_edit_model import canonical, load_policy
from orgchem_mech.chem.polar_edit_decoder import propose_polar_edits
from orgchem_mech.chem.polar_edit_unfold import unfold_polar_proposal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/polar_edits.pt')
    parser.add_argument('--report', default='data/rsi_logs/polar_unfold.json')
    parser.add_argument('--budget-ms', type=float, default=110.)
    args = parser.parse_args()
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    source = ROOT / 'data/splits/blind_suite_e_synepd_150.jsonl'
    model = str(ROOT / args.model)
    load_policy(model)
    records, decoder, search = [], Counter(), Counter()
    for line in source.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row.get('conditions') or row.get('reagent_smiles'):
            raise ValueError('Expected substrate-only Suite E')
        source_smi = '.'.join(row['substrate_smiles'])
        start = time.perf_counter()
        props = propose_polar_edits(source_smi, model, counts=decoder)
        middle = time.perf_counter()
        chain = unfold_polar_proposal(source_smi, props[0], budget_ms=args.budget_ms, counts=search) if props else None
        end = time.perf_counter()
        targets = {canonical(Chem.MolFromSmiles(p)) for p in row['answer_product_smiles']}
        rank = next((i for i, p in enumerate(props, 1) if p.major in targets), 0)
        records.append({'id': row['id'], 'rank': rank, 'count': len(props), 'steps': len(chain.steps_raw) if chain else 0,
                        'propose_s': middle - start, 'unfold_s': end - middle})
    summary = {'n': len(records), 'covered': sum(bool(r['count']) for r in records),
               'top1': sum(r['rank'] == 1 for r in records), 'top4': sum(r['rank'] > 0 for r in records),
               'correct_unfolded': sum(r['rank'] == 1 and r['steps'] > 0 for r in records),
               'propose_s': sum(r['propose_s'] for r in records), 'unfold_s': sum(r['unfold_s'] for r in records)}
    print(summary, decoder, search)
    out = {'args': vars(args), 'model_sha256': hashlib.sha256(Path(model).read_bytes()).hexdigest(),
           'suite_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'torch_threads': 2,
           'ORGCHEM_BIBE_UNFOLD': os.environ.get('ORGCHEM_BIBE_UNFOLD', '1'),
           'summary': summary, 'decoder': dict(decoder), 'search': dict(search), 'rows': records}
    (ROOT / args.report).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
