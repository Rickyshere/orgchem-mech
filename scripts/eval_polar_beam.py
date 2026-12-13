"""Paired comparison of the default beam and opt-in graph proposals on Tier-2 Suite E."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway
from orgchem_mech.chem.polar_edit_model import canonical, load_policy

SUITE = ROOT / 'data/splits/blind_suite_e_synepd_150.jsonl'


def predict(row, policy):
    start = time.perf_counter()
    _, _, candidates = predict_substrate_reaction_pathways(
        '.'.join(row['substrate_smiles']), '', beam_search_only=True, polar_edit_model=policy,
        use_llm_condition_parser=False, run_visual_gate=False, max_verified=8)
    seconds = time.perf_counter() - start
    targets = {canonical(Chem.MolFromSmiles(p)) for p in row['answer_product_smiles']}
    checked = []
    for c in candidates[:4]:
        passed = audit_predicted_pathway(c).passed_strict_gate
        checked.append({'path': c.pathway_id, 'macro': c.is_macro_only, 'gate': passed,
                        'hit': canonical(Chem.MolFromSmiles(c.major_product_smiles)) in targets,
                        'probability': float(c.calibrated_prob)})
    return {'seconds': seconds, 'candidates': checked}


def summarize(rows):
    top = [r['candidates'][0] for r in rows if r['candidates']]
    p = np.array([c['probability'] for c in top])
    y = np.array([int(c['hit']) for c in top])
    bins = np.minimum((10 * p).astype(int), 9)
    return {'n': len(rows), 'covered': len(top), 'top1': int(y.sum()),
            'top4': sum(any(c['hit'] for c in r['candidates']) for r in rows),
            'top1_gate': sum(c['gate'] for c in top), 'top1_macro': sum(c['macro'] for c in top),
            'top1_correct_chain': sum(c['gate'] and c['hit'] and not c['macro'] for c in top),
            'top4_has_new': sum(any(c['path'].startswith('polar_edit_macro') for c in r['candidates']) for r in rows),
            'top1_zero_probability': int(sum(p == 0)),
            'top1_ece': float(sum(abs((p-y)[bins == i].sum()) for i in range(10)) / len(top)) if top else None,
            'brier': float(np.mean((p-y)**2)) if top else None,
            'seconds': sum(r['seconds'] for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/polar_edits.pt')
    parser.add_argument('--report', default='data/rsi_logs/polar_beam.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    rows = [json.loads(s) for s in SUITE.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not rows or any(r.get('conditions') or r.get('reagent_smiles') for r in rows):
        raise ValueError('Expected substrate-only Suite E')
    model = str(ROOT / args.model)
    load_policy(model)
    modes = {'default': None, 'augmented': model}
    # Warm up lazy checkpoints and alternate branch order to limit timing bias.
    for policy in modes.values():
        predict(rows[0], policy)
    records = []
    for i, row in enumerate(rows):
        result = {'id': row['id']}
        for mode in list(modes)[::(-1 if i % 2 else 1)]:
            result[mode] = predict(row, modes[mode])
        records.append(result)
        if len(records) % 25 == 0:
            print(len(records), 'paired rows', flush=True)
    summary = {k: summarize([r[k] for r in records]) for k in modes}
    for k in (1, 4):
        delta = [int(any(c['hit'] for c in r['augmented']['candidates'][:k])) -
                 int(any(c['hit'] for c in r['default']['candidates'][:k])) for r in records]
        summary[f'paired_top{k}'] = {'wins': delta.count(1), 'losses': delta.count(-1)}
    print(summary)
    report = {'args': vars(args), 'suite_sha256': hashlib.sha256(SUITE.read_bytes()).hexdigest(),
              'model_sha256': hashlib.sha256(Path(model).read_bytes()).hexdigest(),
              'beam_search_only': True, 'visual_gate': False, 'use_llm_condition_parser': False,
              'torch_threads': 2, 'max_verified': 8, 'summary': summary, 'rows': records}
    (ROOT / args.report).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
