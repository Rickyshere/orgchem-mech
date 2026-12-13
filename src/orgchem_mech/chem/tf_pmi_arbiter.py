"""Close-Margin Teacher-Forced L5 PMI & Charged-Input Elementary Conservation Arbiter.

Combines:
  1. Teacher-forced L5 conditional log-likelihood & Pointwise Mutual Information
     (PMI = log P_L5(P_k | R, C) - alpha * log P_L5(P_k | "")) to cancel out
     sequence-length and unconditional product-frequency priors.
  2. Causal reagent attribution (Delta_reag = log P_L5(P_k | R, C) - log P_L5(P_k | R))
     and canonical/merged view disagreement.
  3. Charged-input elementary conservation features correcting over-neutralization bias
     when elementary ionic reactions have depth-1 charged products in the pool.

Gated strictly to close-margin competitive candidates (`s1[top0] - s1[top1] <= margin_gate`),
incurring 0 ms GPU overhead on clear-margin predictions and never promoting invalid
(`elec_ok=False`) pathways.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from .l5_macro_transformer import get_unconditional_prior_tf_l5, score_candidates_tf_l5
from .rdkit_utils import suppress_rdkit_warnings


TF_PMI_FEATURE_NAMES: tuple[str, ...] = (
    "tf_mean_lp_rel",
    "tf_sum_lp_rel",
    "tf_pmi_mean_06_rel",
    "tf_pmi_mean_10_rel",
    "tf_pmi_sum_06_rel",
    "tf_reag_gain_rel",
    "tf_view_gap",
    "tf_mean_unseen_only",
    "charged_d1_keep_q",
    "charged_over_neut_pen",
)

_DEFAULT_TF_PMI_PATH = Path(__file__).resolve().parents[3] / "models" / "tf_pmi_arbiter.json"
_TF_PMI_CACHE: "TFPMIArbiter | None" = None
_TF_PMI_LOADED = False


def _canon_no_map(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _has_charge(smi: str) -> bool:
    m = Chem.MolFromSmiles(smi) if smi else None
    return bool(m and any(a.GetFormalCharge() != 0 for a in m.GetAtoms()))


def extract_tf_pmi_features(
    pathways: list[Any],
    comp_indices: list[int],
    init_sub_frags: list[str],
    init_all_frags: list[str],
    reagent_smiles_str: str = "",
) -> np.ndarray | None:
    """Compute `[len(comp_indices), 10]` TF-PMI + Charged-Regime features for competitive candidates."""
    if len(comp_indices) < 2:
        return None

    with suppress_rdkit_warnings():
        sub_canon = ".".join(sorted(c for c in (_canon_no_map(s) for s in init_sub_frags) if c))
        reag_frags = [c for c in (_canon_no_map(s) for s in str(reagent_smiles_str or "").split(".")) if c]
        reag_canon = ".".join(sorted(reag_frags))
        cand_smis = [_canon_no_map(str(getattr(pathways[i], "major_product_smiles", "") or "")) for i in comp_indices]
        if not sub_canon or any(not s for s in cand_smis):
            return None

        prior_res = get_unconditional_prior_tf_l5(cand_smis)
        if prior_res is None:
            return None

        has_reag = bool(reag_canon)
        src_rc = f"{sub_canon}>{reag_canon}" if has_reag else sub_canon
        src_mg = f"{sub_canon}.{reag_canon}" if has_reag else sub_canon

        all_srcs: list[str] = []
        all_tgts: list[str] = []
        for cs in cand_smis:
            all_srcs.append(src_rc)
            all_tgts.append(cs)
        if has_reag:
            for cs in cand_smis:
                all_srcs.append(src_mg)
                all_tgts.append(cs)
            for cs in cand_smis:
                all_srcs.append(sub_canon)
                all_tgts.append(cs)

        tf_res = score_candidates_tf_l5(all_srcs, all_tgts, batch_size=64)
        if tf_res is None:
            return None
        m_all, s_all = tf_res
        k = len(comp_indices)
        c_rc_m = np.asarray(m_all[:k], dtype=np.float64)
        c_rc_s = np.asarray(s_all[:k], dtype=np.float64)
        if has_reag:
            c_mg_m = np.asarray(m_all[k : 2 * k], dtype=np.float64)
            c_mg_s = np.asarray(s_all[k : 2 * k], dtype=np.float64)
            c_nr_m = np.asarray(m_all[2 * k : 3 * k], dtype=np.float64)
        else:
            c_mg_m = c_rc_m
            c_mg_s = c_rc_s
            c_nr_m = c_rc_m

        p_m = np.asarray([pr[0] for pr in prior_res], dtype=np.float64)
        p_s = np.asarray([pr[1] for pr in prior_res], dtype=np.float64)

        tf_m = 0.5 * (c_rc_m + c_mg_m) if has_reag else c_rc_m
        tf_s = 0.5 * (c_rc_s + c_mg_s) if has_reag else c_rc_s
        pmi_m06 = tf_m - 0.6 * p_m
        pmi_m10 = tf_m - 1.0 * p_m
        pmi_s06 = tf_s - 0.6 * p_s
        reag_gain = (c_rc_m - c_nr_m) if has_reag else np.zeros(k, dtype=np.float64)
        view_gap = np.abs(c_rc_m - c_mg_m) if has_reag else np.zeros(k, dtype=np.float64)

        def _rel(arr: np.ndarray) -> np.ndarray:
            return arr - float(np.mean(arr))

        tf_m_rel = _rel(tf_m)
        tf_s_rel = _rel(tf_s)
        pmi_m06_rel = _rel(pmi_m06)
        pmi_m10_rel = _rel(pmi_m10)
        pmi_s06_rel = _rel(pmi_s06)
        rg_rel = _rel(reag_gain)

        is_charged_in = any(_has_charge(s) for s in (init_all_frags or init_sub_frags))
        has_charged_d1 = is_charged_in and any(
            (not bool(getattr(pathways[idx], "is_closed_shell_neutral", True)))
            and int(getattr(pathways[idx], "depth", 1)) == 1
            for idx in comp_indices
        )

        feats = np.zeros((k, len(TF_PMI_FEATURE_NAMES)), dtype=np.float32)
        for j, idx in enumerate(comp_indices):
            bp = pathways[idx]
            is_neut = bool(getattr(bp, "is_closed_shell_neutral", True))
            depth = int(getattr(bp, "depth", 1))
            l5_p = float(getattr(bp, "l5_prob", 0.0) or 0.0)
            unseen_only = float(tf_m_rel[j]) if l5_p <= 0.0 else 0.0
            ch_keep = 1.0 if (is_charged_in and (not is_neut) and depth == 1) else 0.0
            ch_over = 1.0 if (has_charged_d1 and is_neut) else 0.0
            feats[j] = [
                float(tf_m_rel[j]),
                float(tf_s_rel[j]),
                float(pmi_m06_rel[j]),
                float(pmi_m10_rel[j]),
                float(pmi_s06_rel[j]),
                float(rg_rel[j]),
                float(view_gap[j]),
                float(unseen_only),
                float(ch_keep),
                float(ch_over),
            ]
        return feats


@dataclass
class TFPMIArbiter:
    """Close-margin OOF-calibrated TF-PMI + Charged-Regime contrastive Top-K arbitrator."""

    schema: str = "orgchem_mech.tf_pmi_arbiter.v1"
    enabled: bool = False
    feature_names: tuple[str, ...] = TF_PMI_FEATURE_NAMES
    feature_mean: list[float] = field(default_factory=lambda: [0.0] * len(TF_PMI_FEATURE_NAMES))
    feature_std: list[float] = field(default_factory=lambda: [1.0] * len(TF_PMI_FEATURE_NAMES))
    weights: list[float] = field(default_factory=lambda: [0.0] * len(TF_PMI_FEATURE_NAMES))
    alpha_scale: float = 0.60
    max_delta: float = 1.50
    margin_gate: float = 1.80
    top_k_arbitrate: int = 6
    metadata: dict[str, Any] = field(default_factory=dict)

    def score_pool(
        self,
        pathways: list[Any],
        base_comb: np.ndarray,
        init_sub_frags: list[str],
        init_all_frags: list[str],
        reagent_smiles_str: str = "",
        elec_ok: list[bool] | None = None,
    ) -> np.ndarray:
        comb = np.asarray(base_comb, dtype=np.float32).copy()
        if not self.enabled or len(comb) < 2:
            return comb

        valid_mask = [bool(elec_ok[i]) for i in range(len(comb))] if elec_ok is not None else [True] * len(comb)
        valid_indices = [i for i, ok in enumerate(valid_mask) if ok]
        if len(valid_indices) < 2:
            return comb

        valid_sorted = sorted(valid_indices, key=lambda i: float(comb[i]), reverse=True)
        best_s1 = float(comb[valid_sorted[0]])
        second_s1 = float(comb[valid_sorted[1]])
        if best_s1 - second_s1 > float(self.margin_gate):
            return comb

        comp_indices = [
            idx
            for idx in valid_sorted[: max(2, int(self.top_k_arbitrate))]
            if best_s1 - float(comb[idx]) <= float(self.margin_gate)
        ]
        if len(comp_indices) < 2:
            return comb

        feats = extract_tf_pmi_features(
            pathways,
            comp_indices,
            init_sub_frags,
            init_all_frags,
            reagent_smiles_str=reagent_smiles_str,
        )
        if feats is None:
            return comb

        w = np.asarray(self.weights, dtype=np.float32)
        mean = np.asarray(self.feature_mean, dtype=np.float32)
        std = np.maximum(np.asarray(self.feature_std, dtype=np.float32), 1e-4)
        if len(w) != feats.shape[1] or len(mean) != feats.shape[1]:
            return comb

        x_std = np.clip((feats - mean) / std, -4.5, 4.5)
        raw_delta = float(self.alpha_scale) * (x_std @ w)
        for row_i, idx in enumerate(comp_indices):
            if not valid_mask[idx]:
                continue
            delta = float(np.clip(float(raw_delta[row_i]), -float(self.max_delta), float(self.max_delta)))
            comb[idx] = float(comb[idx]) + delta
        return comb

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "enabled": bool(self.enabled),
            "feature_names": list(self.feature_names),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "weights": [float(v) for v in self.weights],
            "alpha_scale": float(self.alpha_scale),
            "max_delta": float(self.max_delta),
            "margin_gate": float(self.margin_gate),
            "top_k_arbitrate": int(self.top_k_arbitrate),
            "metadata": dict(self.metadata),
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TFPMIArbiter":
        return cls(
            schema=str(data.get("schema", "orgchem_mech.tf_pmi_arbiter.v1")),
            enabled=bool(data.get("enabled", False)),
            feature_names=tuple(data.get("feature_names") or TF_PMI_FEATURE_NAMES),
            feature_mean=[float(v) for v in (data.get("feature_mean") or [0.0] * len(TF_PMI_FEATURE_NAMES))],
            feature_std=[float(v) for v in (data.get("feature_std") or [1.0] * len(TF_PMI_FEATURE_NAMES))],
            weights=[float(v) for v in (data.get("weights") or [0.0] * len(TF_PMI_FEATURE_NAMES))],
            alpha_scale=float(data.get("alpha_scale", 0.60)),
            max_delta=float(data.get("max_delta", 1.50)),
            margin_gate=float(data.get("margin_gate", 1.80)),
            top_k_arbitrate=int(data.get("top_k_arbitrate", 6)),
            metadata=dict(data.get("metadata") or {}),
        )


def reload_tf_pmi_arbiter() -> TFPMIArbiter | None:
    global _TF_PMI_CACHE, _TF_PMI_LOADED
    _TF_PMI_CACHE = None
    _TF_PMI_LOADED = False
    return get_tf_pmi_arbiter()


def get_tf_pmi_arbiter() -> TFPMIArbiter | None:
    global _TF_PMI_CACHE, _TF_PMI_LOADED
    override = os.environ.get("ORGCHEM_TF_PMI_ARBITER", "").strip()
    if override.lower() in ("off", "none", "disable", "0"):
        return None
    if _TF_PMI_LOADED and not override:
        return _TF_PMI_CACHE
    path = Path(override).expanduser() if override else _DEFAULT_TF_PMI_PATH
    if not path.is_absolute():
        path = Path.cwd() / path
    if not override:
        _TF_PMI_LOADED = True
    if not path.exists():
        if not override:
            _TF_PMI_CACHE = None
        return None
    try:
        arb = TFPMIArbiter.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if not arb.enabled and not override:
            _TF_PMI_CACHE = None
            return None
        if not override:
            _TF_PMI_CACHE = arb
        return arb
    except Exception:
        if not override:
            _TF_PMI_CACHE = None
        return None
