"""Optional completion of missing reagent fragments from trained character n-grams.

The model sees only condition text. It cannot select products, pathways or templates.
Training needs scikit-learn. Inference uses the exported JSON, RDKit and NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np
from rdkit import Chem

from .condition_text import normalize_condition_text
from .llm_condition_parser import (
    ConditionParseResult,
    _build_l5_reagent_smiles,
    _extract_spectator_ions,
    deterministic_condition_parse,
)


def features(text: str) -> set[str]:
    text = ' ' + normalize_condition_text(text) + ' '
    return {text[i:i + n] for n in (2, 3, 4, 5) for i in range(len(text) - n + 1)}


@dataclass
class ReagentRecovery:
    vocabulary: dict[str, int]
    fragments: list[str]
    weights: np.ndarray
    intercepts: np.ndarray
    threshold: float = 0.8

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            'schema': 'orgchem_mech.condition_recovery.v1', 'vocabulary': self.vocabulary,
            'fragments': self.fragments, 'weights': self.weights.round(6).tolist(),
            'intercepts': self.intercepts.round(6).tolist(), 'threshold': self.threshold,
        }, ensure_ascii=False, allow_nan=False, sort_keys=True), encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> ReagentRecovery:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.pop('schema') != 'orgchem_mech.condition_recovery.v1':
            raise ValueError('Unknown reagent recovery model')
        for name in ('weights', 'intercepts'):
            data[name] = np.asarray(data[name], dtype=np.float64)
        model = cls(**data)
        n, k = len(model.fragments), len(model.vocabulary)
        if (not 0.0 < model.threshold < 1.0 or not n or not k
                or model.weights.shape != (n, k) or model.intercepts.shape != (n,)
                or sorted(model.vocabulary.values()) != list(range(k))
                or not np.isfinite(model.weights).all() or not np.isfinite(model.intercepts).all()):
            raise ValueError('Invalid reagent recovery model dimensions, weights or threshold')
        if len(set(model.fragments)) != n or any(not s or Chem.MolFromSmiles(s) is None for s in model.fragments):
            raise ValueError('Invalid or duplicate reagent recovery fragment')
        return model

    def complete(self, parsed: ConditionParseResult) -> ConditionParseResult:
        text = parsed.raw_conditions.strip()
        if parsed.source != 'deterministic' or not text:
            return parsed
        # An isolated, unseen abbreviation may share most letters with a different
        # chemical. The training labels also lack scope annotations for negations.
        if re.search(r'\b(?:no|not|without|absence|free)\b|不加|不含|不使用|未加|未添|无(?!水)', text, re.I):
            return parsed
        terms = features(text)
        if re.fullmatch(r'[a-zA-Z0-9+.-]{1,10}', text) and not terms.issubset(self.vocabulary):
            return parsed
        indices = sorted(self.vocabulary[f] for f in terms if f in self.vocabulary)
        if not indices:
            return parsed
        logits = self.intercepts + self.weights[:, indices].sum(axis=1)
        observed = set(parsed.active_reagent_smiles + parsed.catalyst_smiles + parsed.workup_smiles + parsed.solvent_smiles)
        additions = [s for s, logit in zip(self.fragments, logits, strict=True)
                     if s not in observed and logit >= np.log(self.threshold / (1.0 - self.threshold))]
        if not additions:
            return parsed
        # Never introduce an unbalanced ion on its own. Retain reagent roles and
        # stoichiometry already supplied by the deterministic parser.
        if sum(Chem.GetFormalCharge(Chem.MolFromSmiles(s)) for s in additions) != 0:
            return parsed
        active = parsed.active_reagent_smiles + additions
        roles = (active, parsed.catalyst_smiles, parsed.workup_smiles)
        return replace(parsed, active_reagent_smiles=active, source='deterministic_with_recovery',
                       spectator_ions=_extract_spectator_ions(list(roles)), l5_reagent_smiles=_build_l5_reagent_smiles(*roles))

    def parse(self, raw_conditions: str, substrate_smiles: str = '') -> ConditionParseResult:
        return self.complete(deterministic_condition_parse(raw_conditions, substrate_smiles))
