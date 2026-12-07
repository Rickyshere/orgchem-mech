"""OOF Hard-Negative Reranker & Per-Family Hierarchical Calibrator (#8 & #9).

Applies lightweight, regularized residual scoring and empirical-Bayes family
calibration on top of L6 Chem-Jev-Lite (+ L6b) scores, strictly trained on
Tier-1 OOF candidate pools with 0 overlap against Tier-2 Dev-918 and Tier-3
`sealed_vault_v2`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


CALIB_FEATURE_NAMES: tuple[str, ...] = (
    "base_l6_z",
    "base_l6_gap_to_best",
    "plaus_prob",
    "l5_prob",
    "l5_vote_frac",
    "is_consensus",
    "is_astar_unfolded",
    "is_macro_only",
    "is_fuk_rc",
    "is_tpl_supp",
    "bu_rank_inv",
    "mech_rxn_prob",
    "mech_rc_cons",
    "mech_data_prior",
    "mech_composite",
    "det_flag_pen",
)

_DEFAULT_CALIB_PATH = Path(__file__).resolve().parents[3] / "models" / "l6_family_calibration.json"


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _softmax_arr(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    xm = x - float(np.max(x))
    ex = np.exp(np.clip(xm, -40.0, 40.0))
    den = float(np.sum(ex))
    if den <= 1e-12:
        return np.full_like(x, 1.0 / len(x), dtype=np.float32)
    return (ex / den).astype(np.float32)


def extract_l6_calibrator_features(
    pathways: list[Any],
    base_comb: np.ndarray,
    plaus_probs: np.ndarray,
    mech_reports: list[Any] | None,
    det_counts: np.ndarray | list[float],
) -> np.ndarray:
    """Build `[K, 16]` feature matrix matching `CALIB_FEATURE_NAMES`."""
    k = len(pathways)
    feats = np.zeros((k, len(CALIB_FEATURE_NAMES)), dtype=np.float32)
    if k == 0:
        return feats

    comb_arr = np.asarray(base_comb, dtype=np.float32)
    best_c = float(np.max(comb_arr))
    mean_c = float(np.mean(comb_arr))
    std_c = float(np.std(comb_arr))
    if std_c < 1e-4:
        std_c = 1.0

    for i, bp in enumerate(pathways):
        pid = str(getattr(bp, "pathway_id", "") or "").lower()
        bu_rank = int(getattr(bp, "bu_rank", -1) if getattr(bp, "bu_rank", -1) is not None else -1)
        bu_rank_inv = (1.0 / float(bu_rank + 1)) if bu_rank >= 0 else 0.0

        mr = mech_reports[i] if (mech_reports is not None and i < len(mech_reports)) else None
        if mr is not None:
            rxn_p = float(getattr(mr, "reaction_probability_score", 0.5))
            rc_c = float(getattr(mr, "rc_consistency_score", 0.5))
            dp_s = float(getattr(mr, "data_prior_score", 0.5))
            comp_m = float(getattr(mr, "composite_plausibility", 0.5))
        else:
            bd = getattr(bp, "mech_plausibility_breakdown", None) or {}
            comp_m = float(getattr(bp, "mech_plausibility_score", 0.5) or 0.5)
            rxn_p = float(bd.get("reaction_probability_score", 0.5))
            rc_c = float(bd.get("rc_consistency_score", 0.5))
            dp_s = float(bd.get("data_prior_score", 0.5))

        feats[i, 0] = (float(comb_arr[i]) - mean_c) / std_c
        feats[i, 1] = float(comb_arr[i]) - best_c
        feats[i, 2] = float(plaus_probs[i]) if i < len(plaus_probs) else 0.5
        feats[i, 3] = float(getattr(bp, "l5_prob", 0.0) or 0.0)
        feats[i, 4] = float(getattr(bp, "l5_vote_frac", 0.0) or 0.0)
        feats[i, 5] = 1.0 if bool(getattr(bp, "is_consensus", False)) else 0.0
        feats[i, 6] = 1.0 if bool(getattr(bp, "is_astar_unfolded", False)) else 0.0
        feats[i, 7] = 1.0 if bool(getattr(bp, "is_macro_only", False)) else 0.0
        feats[i, 8] = 1.0 if pid.startswith("fuk_rc_") else 0.0
        feats[i, 9] = 1.0 if pid.startswith("tpl_supp_") else 0.0
        feats[i, 10] = bu_rank_inv
        feats[i, 11] = rxn_p
        feats[i, 12] = rc_c
        feats[i, 13] = dp_s
        feats[i, 14] = comp_m
        feats[i, 15] = min(3.0, float(det_counts[i]) if i < len(det_counts) else 0.0)
    return feats


@dataclass
class L6FamilyCalibrator:
    """Global + empirical-Bayes shrunk per-family L6 reranker & probability calibrator."""

    schema: str = "orgchem_mech.l6_family_calibrator.v1"
    feature_names: tuple[str, ...] = CALIB_FEATURE_NAMES
    feature_mean: list[float] = field(default_factory=lambda: [0.0] * len(CALIB_FEATURE_NAMES))
    feature_std: list[float] = field(default_factory=lambda: [1.0] * len(CALIB_FEATURE_NAMES))
    global_delta_w: list[float] = field(default_factory=lambda: [0.0] * len(CALIB_FEATURE_NAMES))
    global_temp: float = 1.0
    global_bias: float = 0.0
    alpha_scale: float = 0.35
    max_delta: float = 1.8
    shrinkage_lambda: float = 12.0
    family_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def effective_params_for_families(
        self,
        family_weights: list[tuple[str, float]] | dict[str, float] | None,
    ) -> tuple[np.ndarray, float, float]:
        """Softly blend global and shrunk per-family `(delta_w, temp, bias)` parameters."""
        g_w = np.asarray(self.global_delta_w, dtype=np.float32)
        g_t = float(self.global_temp)
        g_b = float(self.global_bias)

        if not family_weights or not self.family_params:
            return g_w, g_t, g_b

        items = (
            list(family_weights.items())
            if isinstance(family_weights, dict)
            else list(family_weights)
        )
        tot_known_w = 0.0
        w_acc = np.zeros_like(g_w, dtype=np.float32)
        t_acc = 0.0
        b_acc = 0.0

        for fam, fw in items:
            wt = max(0.0, float(fw))
            if wt <= 1e-6:
                continue
            fp = self.family_params.get(str(fam))
            if fp is None:
                continue
            f_w = np.asarray(fp.get("delta_w", self.global_delta_w), dtype=np.float32)
            if f_w.shape != g_w.shape:
                f_w = g_w
            f_t = float(fp.get("temp", g_t))
            f_b = float(fp.get("bias", g_b))
            w_acc += wt * f_w
            t_acc += wt * f_t
            b_acc += wt * f_b
            tot_known_w += wt

        if tot_known_w <= 1e-6:
            return g_w, g_t, g_b

        if tot_known_w >= 1.0:
            return (w_acc / tot_known_w).astype(np.float32), t_acc / tot_known_w, b_acc / tot_known_w

        rem = 1.0 - tot_known_w
        eff_w = (w_acc + rem * g_w).astype(np.float32)
        eff_t = t_acc + rem * g_t
        eff_b = b_acc + rem * g_b
        return eff_w, float(eff_t), float(eff_b)

    def calibrate_group(
        self,
        base_comb: np.ndarray,
        feats_calib: np.ndarray,
        *,
        family_weights: list[tuple[str, float]] | dict[str, float] | None = None,
        elec_ok: list[bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute calibrated L6 combined scores and per-candidate Top-1 probabilities."""
        base = np.asarray(base_comb, dtype=np.float32)
        k = len(base)
        if k == 0:
            return base, np.zeros(0, dtype=np.float32)

        w_eff, temp_eff, bias_eff = self.effective_params_for_families(family_weights)
        mean = np.asarray(self.feature_mean, dtype=np.float32)
        std = np.maximum(np.asarray(self.feature_std, dtype=np.float32), 1e-4)

        x = np.asarray(feats_calib, dtype=np.float32)
        if x.shape == (k, len(w_eff)) and len(mean) == len(w_eff):
            x_std = np.clip((x - mean) / std, -5.0, 5.0)
            raw_delta = float(self.alpha_scale) * (x_std @ w_eff)
            delta = np.clip(raw_delta, -float(self.max_delta), float(self.max_delta))
        else:
            delta = np.zeros(k, dtype=np.float32)

        new_comb = (base + delta).astype(np.float32)

        if elec_ok is not None and any(elec_ok):
            min_valid = float(np.min([new_comb[i] for i, ok in enumerate(elec_ok) if ok]))
            for i, ok in enumerate(elec_ok):
                if not ok:
                    new_comb[i] = min(float(new_comb[i]) - 8.0, min_valid - 8.0)

        t_safe = max(0.25, float(temp_eff))
        if x.shape == (k, len(w_eff)):
            p_plaus = np.clip(x[:, 2], 0.01, 0.99)
            logit_p = np.log(p_plaus / (1.0 - p_plaus))
            cal_sig = _sigmoid_arr((logit_p / t_safe) + float(bias_eff))
            if k >= 2:
                sm_p = _softmax_arr(new_comb / max(0.5, t_safe))
                cal_probs = np.clip(0.85 * cal_sig + 0.15 * sm_p, 0.01, 0.99).astype(np.float32)
            else:
                cal_probs = np.clip(cal_sig, 0.01, 0.99).astype(np.float32)
        elif k >= 2:
            med = float(np.median(new_comb))
            sig_p = _sigmoid_arr(((new_comb - med) / t_safe) + float(bias_eff))
            sm_p = _softmax_arr(new_comb / t_safe)
            cal_probs = np.clip(0.55 * sm_p + 0.45 * sig_p, 0.01, 0.99).astype(np.float32)
        else:
            cal_probs = np.clip(_sigmoid_arr(np.array([float(bias_eff) + 1.0], dtype=np.float32)), 0.01, 0.99)

        return new_comb, cal_probs

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "feature_names": list(self.feature_names),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "global_delta_w": [float(v) for v in self.global_delta_w],
            "global_temp": float(self.global_temp),
            "global_bias": float(self.global_bias),
            "alpha_scale": float(self.alpha_scale),
            "max_delta": float(self.max_delta),
            "shrinkage_lambda": float(self.shrinkage_lambda),
            "family_params": self.family_params,
            "metadata": self.metadata,
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "L6FamilyCalibrator":
        return cls(
            schema=str(data.get("schema", "orgchem_mech.l6_family_calibrator.v1")),
            feature_names=tuple(data.get("feature_names") or CALIB_FEATURE_NAMES),
            feature_mean=[float(v) for v in (data.get("feature_mean") or [0.0] * len(CALIB_FEATURE_NAMES))],
            feature_std=[float(v) for v in (data.get("feature_std") or [1.0] * len(CALIB_FEATURE_NAMES))],
            global_delta_w=[float(v) for v in (data.get("global_delta_w") or [0.0] * len(CALIB_FEATURE_NAMES))],
            global_temp=float(data.get("global_temp", 1.0)),
            global_bias=float(data.get("global_bias", 0.0)),
            alpha_scale=float(data.get("alpha_scale", 0.35)),
            max_delta=float(data.get("max_delta", 1.8)),
            shrinkage_lambda=float(data.get("shrinkage_lambda", 12.0)),
            family_params=dict(data.get("family_params") or {}),
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def load(cls, path: Path | str) -> "L6FamilyCalibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


_CALIB_CACHE: L6FamilyCalibrator | None = None
_CALIB_LOADED = False


def reload_l6_family_calibrator() -> L6FamilyCalibrator | None:
    global _CALIB_CACHE, _CALIB_LOADED
    _CALIB_CACHE = None
    _CALIB_LOADED = False
    return get_l6_family_calibrator()


def get_l6_family_calibrator() -> L6FamilyCalibrator | None:
    global _CALIB_CACHE, _CALIB_LOADED
    override = os.environ.get("ORGCHEM_L6_FAMILY_CALIB", "").strip()
    if override.lower() in ("off", "none", "disable"):
        return None
    if _CALIB_LOADED and not override:
        return _CALIB_CACHE
    path = Path(override).expanduser() if override else _DEFAULT_CALIB_PATH
    if not path.is_absolute():
        path = Path.cwd() / path
    if not override:
        _CALIB_LOADED = True
    if not path.exists():
        if not override:
            _CALIB_CACHE = None
        return None
    try:
        cal = L6FamilyCalibrator.load(path)
        if not override:
            _CALIB_CACHE = cal
        return cal
    except Exception:
        if not override:
            _CALIB_CACHE = None
        return None
