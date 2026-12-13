"""Fit an optional reagent recognizer on Tier-1 only, evaluate by normalized-text group."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from orgchem_mech.chem.condition_recovery import ReagentRecovery, features
from orgchem_mech.chem.condition_text import normalize_condition_text
from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse
from scripts.eval_condition_transfer import disjoint_examples
from scripts.eval_nl_cond_pipeline import _active_set, _canon, _compute_intrinsic_metrics, _mcnemar_and_bootstrap


def train(rows):
    vectorizer = CountVectorizer(analyzer=features, min_df=3, binary=True)
    x = vectorizer.fit_transform(r['raw_conditions'] for r in rows)
    targets = [{_canon(s) for s in r['target_json']['active_reagent_smiles']} for r in rows]
    counts = Counter(s for group in targets for s in group)
    fragments = sorted(s for s, n in counts.items() if 25 <= n <= len(rows) - 25)
    weights, bias = [], []
    for frag in fragments:
        model = LogisticRegression(solver='liblinear', random_state=42, max_iter=300)
        model.fit(x, [int(frag in group) for group in targets])
        weights.append(model.coef_[0])
        bias.append(model.intercept_[0])
    return ReagentRecovery(vectorizer.vocabulary_, fragments, np.array(weights), np.array(bias))


def compare(rows, models):
    examples = [dict(r, expected_json=r['target_json']) for r in rows]
    raw = [r['raw_conditions'] for r in rows]
    start = time.perf_counter()
    det = [deterministic_condition_parse(t) for t in raw]
    parse_s = time.perf_counter() - start
    start = time.perf_counter()
    recovered = [m.complete(p) for m, p in zip(models, det, strict=True)]
    extra_s = time.perf_counter() - start
    def evaluate(pred):
        metrics = _compute_intrinsic_metrics(examples, {r['id']: p.to_dict() for r, p in zip(rows, pred, strict=True)})
        hits = [int(_active_set(p.to_dict()) == _active_set(r['target_json']))
                for r, p in zip(rows, pred, strict=True)]
        return metrics, hits
    base, old = evaluate(det)
    candidate, new = evaluate(recovered)
    added, correct = 0, 0
    for row, a, b in zip(rows, det, recovered, strict=True):
        extra = set(map(_canon, b.active_reagent_smiles)) - set(map(_canon, a.active_reagent_smiles))
        added += len(extra)
        correct += len(extra.intersection(map(_canon, row['target_json']['active_reagent_smiles'])))
    return {'n': len(rows), 'deterministic': base, 'recovered': candidate,
            'added_fragments': added, 'correct_additions': correct,
            'changed_rows': sum(p is not q for p, q in zip(det, recovered, strict=True)),
            'exact_paired': _mcnemar_and_bootstrap(old, new), 'parse_s': parse_s, 'completion_s': extra_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default='models/condition_recovery.json')
    ap.add_argument('--report', default='data/rsi_logs/condition_recovery.json')
    ap.add_argument('--changed-bench', default='out/tmp/condition_recovery_changed.jsonl')
    args = ap.parse_args()
    files = {}
    def read(name):
        data = (ROOT / 'data/splits' / name).read_bytes()
        files[name] = hashlib.sha256(data).hexdigest()
        return [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    rows = read('llm_cond_sft_train.jsonl')
    groups = [normalize_condition_text(r['raw_conditions']) for r in rows]
    reagent_groups = ['.'.join(sorted(_active_set(row['target_json']))) for row in rows]

    def cross_validate(group_keys):
        models = [None] * len(rows)
        for tr, va in GroupKFold(5).split(rows, groups=group_keys):
            model = train([rows[i] for i in tr])
            for i in va:
                models[i] = model
        return compare(rows, models)

    report = {'arguments': vars(args), 'sha256': files, 'min_label_support': 25, 'min_df': 3, 'threshold': 0.8,
              'group_by': 'normalized condition text', 'unique_train_groups': len(set(groups)),
              'five_fold_oof': cross_validate(groups), 'unique_active_sets': len(set(reagent_groups)),
              'five_fold_by_active_set': cross_validate(reagent_groups)}
    print(report['five_fold_oof'], flush=True)
    path = ROOT / args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    model = train(rows)
    model.save(path)
    model = ReagentRecovery.load(path)
    report['model_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    report['n_fragments'] = len(model.fragments)
    bench = read('nl_cond_bench.jsonl')
    # Select the ablation subset by input changes only, before comparing predictions.
    changed = []
    for row in bench:
        before = deterministic_condition_parse(row['conditions'], '.'.join(row['substrate_smiles']))
        if before.to_dict() != model.complete(before).to_dict():
            changed.append(row)
    changed_path = ROOT / args.changed_bench
    changed_path.parent.mkdir(parents=True, exist_ok=True)
    changed_path.write_text(''.join(json.dumps(r) + '\n' for r in changed), encoding='utf-8')
    report['changed_bench_n'] = len(changed)
    validation = disjoint_examples(rows + bench, read('llm_cond_sft_val.jsonl'))
    unlabeled = sum(not r.get('expected_json') for r in bench)
    development = disjoint_examples(rows, [dict(r, target_json=r['expected_json'], raw_conditions=r['conditions'])
                                           for r in bench if r.get('expected_json')])
    known_sets = set(reagent_groups)
    unseen = [r for r in validation if '.'.join(sorted(_active_set(r['target_json']))) not in known_sets]
    report['unseen_active_sets_validation'] = compare(unseen, [model] * len(unseen)) if unseen else {'n': 0}
    report['nl_unlabeled'] = unlabeled
    for name, examples in [('validation', validation), ('nl_development', development)]:
        report[name] = compare(examples, [model] * len(examples))
        print(name, report[name], flush=True)
    report_path = ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
