"""Condition-only transfer test. Excludes shared substrates and normalized text."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.eval_nl_cond_pipeline import _canon, _compute_intrinsic_metrics
from orgchem_mech.chem import llm_condition_parser as parser
from orgchem_mech.chem.condition_text import normalize_condition_text


def _substrate(row):
    subs = row['substrate_smiles']
    return _canon('.'.join(subs) if isinstance(subs, list) else subs)


def _text(row):
    return normalize_condition_text(row.get('raw_conditions', row.get('conditions', '')))


def disjoint_examples(reference, validation):
    substrates = {_substrate(row) for row in reference}
    conditions = {_text(row) for row in reference}
    return [r for r in validation if _substrate(r) not in substrates and _text(r) not in conditions]


def _without_aliases(raw):
    return ' '.join(raw.translate(parser._SUBSCRIPT_MAP).lower().split())


def _metrics(rows):
    predicted = {r['id']: parser.deterministic_condition_parse(r['raw_conditions'], r['substrate_smiles']).to_dict()
                 for r in rows}
    return _compute_intrinsic_metrics([dict(r, expected_json=r['target_json']) for r in rows], predicted)


def main():
    def read(name):
        return [json.loads(line) for line in (ROOT / 'data/splits' / name).read_text(encoding='utf-8').splitlines()
                if line.strip()]

    reference = read('llm_cond_sft_train.jsonl') + read('nl_cond_bench.jsonl')
    validation = read('llm_cond_sft_val.jsonl')
    rows = disjoint_examples(reference, validation)
    if not rows:
        raise ValueError('No disjoint validation records')
    with patch.object(parser, 'normalize_condition_text', _without_aliases):
        without = _metrics(rows)
    report = {
        'dataset': 'llm_cond_sft_val.jsonl',
        'excluded_against': ['llm_cond_sft_train.jsonl', 'nl_cond_bench.jsonl'],
        'exclude_if': 'same canonical 2D substrate set or same normalized condition text',
        'validation_n': len(validation), 'excluded_n': len(validation) - len(rows),
        'distinct_texts': len({_text(r) for r in rows}),
        'without_text_normalization_except_case_spacing_and_subscripts': without,
        'shared_normalizer': _metrics(rows),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    (ROOT / 'data/rsi_logs/condition_transfer.json').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
