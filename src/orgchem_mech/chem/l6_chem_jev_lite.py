"""L6: Chem-Jev-Lite — Physics-Aware, Mechanism-Factored System-1 Decision Model.

Sits post-fusion on top of L2 Beam Search + L5 149M Macro Transformer + Macro
Conservation Audit (`macro_conservation_audit.py`), re-using the frozen L5 9-layer
Encoder representations (zero duplicate backbone memory) together with 64-dim
physical-organic, orbital/trajectory, and deterministic conservation features.

Outputs 3 orthogonal heads in a single batched forward pass (~3-5 ms GPU):
  - Head A (Product-Blind): 12-class mechanism family prior P(mech | R, C)
  - Head B1 / B2: Temperature-calibrated plausibility P(valid | R, C, mech, Cand_k)
                  + group-contextual Set-Transformer listwise score
  - Head C: 6-class chemical red-flag diagnostic multi-label predictions

Routes candidates via calibrated 3-way Jev decisions:
  - ACCEPT: high plausibility, clear score margin, zero severe red flags
  - DEMOTE: low plausibility or severe conservation/mechanistic red flag
  - ESCALATE: uncertain / competing / conflicting signal flagged for System-2 review
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F

from .l4_pathway_reranker import extract_dual_track_v3_features
from .rdkit_utils import suppress_rdkit_warnings


MECHANISM_FAMILIES: tuple[str, ...] = (
    "proton_transfer_acid_base",
    "nucleophilic_addition",
    "nucleophilic_substitution",
    "acyl_substitution_condensation",
    "elimination_dehydration",
    "aromatic_substitution_or_coupling",
    "cyclization_or_pericyclic",
    "ring_opening_or_cleavage",
    "rearrangement_isomerization",
    "redox_hydrogenation_oxidation",
    "deprotection_or_hydrolysis",
    "no_reaction_or_inert",
)

RED_FLAG_CLASSES: tuple[str, ...] = (
    "ATOM_OR_CHARGE_VIOLATION",
    "SCAFFOLD_OR_RING_HALLUCINATION",
    "MECHANISM_OR_CONDITION_MISMATCH",
    "REGIO_OR_CHEMOSELECTIVITY_ERROR",
    "PREMATURE_STOP_OR_OVER_DISSOCIATION",
    "UNSTABLE_OR_STRAINED_ARTIFACT",
)

MECH_TO_IDX = {name: i for i, name in enumerate(MECHANISM_FAMILIES)}
FLAG_TO_IDX = {name: i for i, name in enumerate(RED_FLAG_CLASSES)}

# Provenance feature indices inside the 64-dim feature vector (`36..48`)
PROVENANCE_FEAT_SLICE = slice(36, 49)

_SMARTS_ACYL = Chem.MolFromSmarts("[CX3](=O)[Cl,Br,I,O,N,S]")
_SMARTS_CARBONYL_OR_IMINE = Chem.MolFromSmarts("[CX3]=[OX1,NX2]")
_SMARTS_NITRILE_CUM_LIST = tuple(
    p
    for p in (
        Chem.MolFromSmarts("[CX2]#[NX1]"),
        Chem.MolFromSmarts("[NX2]=[CX2]=[OX1,SX1]"),
    )
    if p is not None
)
_SMARTS_HALIDE_C = Chem.MolFromSmarts("[CX4][Cl,Br,I]")
_SMARTS_ARYL_REACT = Chem.MolFromSmarts("[c][Cl,Br,I,B]")
_SMARTS_PROTECTING_LIST = tuple(
    p
    for p in (
        Chem.MolFromSmarts("[Si](C)(C)C"),
        Chem.MolFromSmarts("OC(C)(C)C"),
        Chem.MolFromSmarts("OCc1ccccc1"),
        Chem.MolFromSmarts("C(c1ccccc1)(c1ccccc1)c1ccccc1"),
    )
    if p is not None
)


def _has_any_smarts(mol: Chem.Mol, patterns: tuple[Chem.Mol, ...]) -> bool:
    return any(mol.HasSubstructMatch(p) for p in patterns)


def _canon_no_map(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return (smi or "").strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def format_l5_context_smiles(sub_frags: list[str], reagent_smiles_str: str = "") -> str:
    """Format reaction context string identically to L5 Macro Transformer input."""
    clean_subs = sorted(_canon_no_map(s) for s in sub_frags if s and _canon_no_map(s))
    rct_smi = ".".join(clean_subs)
    reag_clean = (reagent_smiles_str or "").strip()
    return f"{rct_smi}>{reag_clean}" if reag_clean else rct_smi


def infer_mechanism_family_labels(
    subs: list[str],
    reags: list[str],
    prod_smi: str,
    ome_step_types: list[str] | None = None,
) -> list[float]:
    """Infer 12-dim multi-label mechanism family vector from `(subs, reags, prod)` + optional oMe types."""
    vec = [0.0] * len(MECHANISM_FAMILIES)
    with suppress_rdkit_warnings():
        sub_mols = [Chem.MolFromSmiles(s) for s in subs if s]
        sub_mols = [m for m in sub_mols if m is not None]
        reag_mols = [Chem.MolFromSmiles(r) for r in reags if r]
        reag_mols = [m for m in reag_mols if m is not None]
        all_rct = sub_mols + reag_mols
        prod_m = Chem.MolFromSmiles(prod_smi) if prod_smi else None

        sub_canons = {_canon_no_map(s) for s in subs if s}
        p_canon = _canon_no_map(prod_smi)

        # 1. Explicit oMe mechanism step types when available
        if ome_step_types:
            for st in ome_step_types:
                t = (st or "").strip().lower()
                if t == "proton_transfer":
                    vec[MECH_TO_IDX["proton_transfer_acid_base"]] = 1.0
                elif t == "addition":
                    vec[MECH_TO_IDX["nucleophilic_addition"]] = 1.0
                elif t == "substitution":
                    if any(m.HasSubstructMatch(_SMARTS_ACYL) for m in sub_mols):
                        vec[MECH_TO_IDX["acyl_substitution_condensation"]] = 1.0
                    elif any(m.HasSubstructMatch(_SMARTS_ARYL_REACT) for m in sub_mols):
                        vec[MECH_TO_IDX["aromatic_substitution_or_coupling"]] = 1.0
                    else:
                        vec[MECH_TO_IDX["nucleophilic_substitution"]] = 1.0
                elif t == "elimination":
                    vec[MECH_TO_IDX["elimination_dehydration"]] = 1.0
                elif t in ("pericyclic", "cyclization"):
                    vec[MECH_TO_IDX["cyclization_or_pericyclic"]] = 1.0
                elif t == "rearrangement":
                    vec[MECH_TO_IDX["rearrangement_isomerization"]] = 1.0
                elif t == "cleavage":
                    vec[MECH_TO_IDX["ring_opening_or_cleavage"]] = 1.0
                elif t in ("electron_transfer", "radical"):
                    vec[MECH_TO_IDX["redox_hydrogenation_oxidation"]] = 1.0
                elif t == "aromatization":
                    vec[MECH_TO_IDX["aromatic_substitution_or_coupling"]] = 1.0

        # 2. Structural & bond-delta cues (general across all datasets)
        if prod_m is None or not sub_mols:
            if sum(vec) == 0.0:
                vec[MECH_TO_IDX["nucleophilic_substitution"]] = 1.0
            return vec

        if p_canon and p_canon in sub_canons and not ome_step_types:
            vec[MECH_TO_IDX["no_reaction_or_inert"]] = 1.0
            return vec

        max_sub_h = max(m.GetNumHeavyAtoms() for m in sub_mols)
        max_sub_rings = max(m.GetRingInfo().NumRings() for m in sub_mols)
        sum_sub_rings = sum(m.GetRingInfo().NumRings() for m in sub_mols)
        p_h = prod_m.GetNumHeavyAtoms()
        p_rings = prod_m.GetRingInfo().NumRings()

        def _heavy_sig(m: Chem.Mol) -> tuple[tuple[int, int], ...]:
            es: list[tuple[int, int]] = []
            for b in m.GetBonds():
                z1, z2 = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
                if z1 == 1 or z2 == 1:
                    continue
                es.append((min(z1, z2) * 100 + max(z1, z2), int(round(b.GetBondTypeAsDouble() * 2))))
            es.sort()
            return tuple(es)

        p_sig = _heavy_sig(prod_m)
        if any(_heavy_sig(m) == p_sig for m in sub_mols) and p_canon not in sub_canons:
            vec[MECH_TO_IDX["proton_transfer_acid_base"]] = 1.0

        if p_rings > max_sub_rings and p_rings > sum_sub_rings - max(0, len(sub_mols) - 1):
            vec[MECH_TO_IDX["cyclization_or_pericyclic"]] = 1.0
        elif p_rings < max_sub_rings:
            vec[MECH_TO_IDX["ring_opening_or_cleavage"]] = 1.0

        # Redox reagent cues
        reag_txt = " ".join(reags).lower()
        has_redox_reag = any(
            k in reag_txt
            for k in ("[h][h]", "[bh4-]", "[alh4-]", "oo", "brbr", "clcl", "[cr", "[mn", "o=[s](=o)([o-])", "pd", "pt")
        ) or any(_canon_no_map(Chem.MolToSmiles(m)) in ("[H][H]", "[BH4-]", "[AlH4-]", "BrBr", "ClCl") for m in all_rct)
        if has_redox_reag:
            vec[MECH_TO_IDX["redox_hydrogenation_oxidation"]] = 1.0

        # Aryl coupling vs acyl vs nucleophilic addition/substitution
        if any(m.HasSubstructMatch(_SMARTS_ARYL_REACT) for m in sub_mols) and (
            any(a.GetAtomicNum() in (29, 46, 28) for m in all_rct for a in m.GetAtoms())
            or prod_m.GetNumHeavyAtoms() >= max_sub_h
        ):
            if not any(m.HasSubstructMatch(_SMARTS_HALIDE_C) for m in sub_mols):
                vec[MECH_TO_IDX["aromatic_substitution_or_coupling"]] = 1.0

        if any(m.HasSubstructMatch(_SMARTS_ACYL) for m in sub_mols):
            if p_h != max_sub_h:
                vec[MECH_TO_IDX["acyl_substitution_condensation"]] = 1.0

        if any(
            (_SMARTS_CARBONYL_OR_IMINE is not None and m.HasSubstructMatch(_SMARTS_CARBONYL_OR_IMINE))
            or _has_any_smarts(m, _SMARTS_NITRILE_CUM_LIST)
            for m in sub_mols
        ):
            if len(sub_mols) >= 2 and p_h >= max_sub_h:
                vec[MECH_TO_IDX["nucleophilic_addition"]] = 1.0

        if any(_SMARTS_HALIDE_C is not None and m.HasSubstructMatch(_SMARTS_HALIDE_C) for m in sub_mols):
            # Check if unsaturation increased -> elimination vs substitution
            rct_unsat = sum(
                1 for m in sub_mols for b in m.GetBonds() if not b.GetIsAromatic() and b.GetBondTypeAsDouble() >= 1.9
            )
            p_unsat = sum(
                1 for b in prod_m.GetBonds() if not b.GetIsAromatic() and b.GetBondTypeAsDouble() >= 1.9
            )
            if p_unsat > rct_unsat and p_h <= max_sub_h:
                vec[MECH_TO_IDX["elimination_dehydration"]] = 1.0
            else:
                vec[MECH_TO_IDX["nucleophilic_substitution"]] = 1.0

        # Protecting group / hydrolysis drop
        if max_sub_h - p_h >= 6 and any(_has_any_smarts(m, _SMARTS_PROTECTING_LIST) for m in sub_mols):
            vec[MECH_TO_IDX["deprotection_or_hydrolysis"]] = 1.0

        # Single-substrate rearrangement
        if len(sub_mols) == 1 and p_h == max_sub_h and p_canon not in sub_canons:
            vec[MECH_TO_IDX["rearrangement_isomerization"]] = 1.0

        if sum(vec) == 0.0:
            vec[MECH_TO_IDX["nucleophilic_substitution"]] = 1.0
    return vec


class ChemJevLiteModel(nn.Module):
    """Mechanism-factored, physics-aware Set-Transformer System-1 decision model (~2.5M params)."""

    def __init__(
        self,
        emb_dim: int = 1536,
        feat_dim: int = 64,
        hidden_dim: int = 256,
        n_mech: int = len(MECHANISM_FAMILIES),
        n_flags: int = len(RED_FLAG_CLASSES),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.n_mech = n_mech
        self.n_flags = n_flags

        self.ctx_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cand_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Product-Blind Head A (receives ONLY z_ctx)
        self.head_a_mech = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_mech),
        )
        self.mech_emb_proj = nn.Sequential(
            nn.Linear(n_mech, 64),
            nn.GELU(),
        )

        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        fuse_in = hidden_dim * 4 + 128 + 64
        self.pair_fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=512,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)

        self.head_b1_plaus = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.head_b2_list = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.head_c_redflags = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, n_flags),
        )

        self.register_buffer("feat_mean", torch.zeros(feat_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(feat_dim, dtype=torch.float32))
        self.register_buffer("plaus_temperature", torch.ones(1, dtype=torch.float32))

    def set_feature_stats(self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32)
        s = torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-5)
        self.feat_mean.copy_(m)
        self.feat_std.copy_(s)

    def forward(
        self,
        ctx_emb: torch.Tensor,
        cand_embs: torch.Tensor,
        feats: torch.Tensor,
        cand_pad_mask: torch.Tensor | None = None,
        *,
        provenance_dropout_p: float = 0.0,
        force_mask_provenance: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on batched candidate groups.

        Args:
            ctx_emb: `[B, 1536]` reaction context embeddings
            cand_embs: `[B, K, 1536]` candidate product embeddings
            feats: `[B, K, 64]` raw (unnormalized) physical + conservation features
            cand_pad_mask: `[B, K]` bool mask (`True` = padded slot)
        """
        bsz, k_len, _ = cand_embs.shape
        z_ctx = self.ctx_proj(ctx_emb)  # [B, H]
        mech_logits = self.head_a_mech(z_ctx)  # [B, 12] (strictly product-blind)
        mech_probs = torch.sigmoid(mech_logits)
        z_mech = self.mech_emb_proj(mech_probs.detach())  # [B, 64]

        z_cand = self.cand_proj(cand_embs)  # [B, K, H]
        z_ctx_exp = z_ctx.unsqueeze(1).expand(bsz, k_len, self.hidden_dim)
        z_mech_exp = z_mech.unsqueeze(1).expand(bsz, k_len, 64)

        norm_feats = (feats - self.feat_mean) / self.feat_std.clamp_min(1e-5)
        if force_mask_provenance:
            norm_feats = norm_feats.clone()
            norm_feats[:, :, PROVENANCE_FEAT_SLICE] = 0.0
        elif self.training and provenance_dropout_p > 0.0:
            drop_mask = (torch.rand(bsz, 1, 1, device=feats.device) < provenance_dropout_p)
            if drop_mask.any():
                norm_feats = norm_feats.clone()
                prov = norm_feats[:, :, PROVENANCE_FEAT_SLICE]
                norm_feats[:, :, PROVENANCE_FEAT_SLICE] = torch.where(drop_mask, torch.zeros_like(prov), prov)

        f_emb = self.feat_proj(norm_feats)  # [B, K, 128]
        pair_in = torch.cat(
            [
                z_ctx_exp,
                z_cand,
                (z_ctx_exp - z_cand).abs(),
                z_ctx_exp * z_cand,
                f_emb,
                z_mech_exp,
            ],
            dim=-1,
        )
        h = self.pair_fuse(pair_in)  # [B, K, H]
        if cand_pad_mask is not None and k_len > 1:
            h = self.set_encoder(h, src_key_padding_mask=cand_pad_mask)
        else:
            h = self.set_encoder(h)

        plaus_logits = self.head_b1_plaus(h).squeeze(-1)  # [B, K]
        list_logits = self.head_b2_list(h).squeeze(-1)  # [B, K]
        flag_logits = self.head_c_redflags(h)  # [B, K, 6]
        temp = self.plaus_temperature.clamp_min(0.1)
        plaus_probs = torch.sigmoid(plaus_logits / temp)

        return {
            "mech_logits": mech_logits,
            "plaus_logits": plaus_logits,
            "plaus_probs": plaus_probs,
            "list_logits": list_logits,
            "flag_logits": flag_logits,
        }


@dataclass
class JevRouterConfig:
    w_raw: float = 0.0
    w_list: float = 1.0
    w_plaus: float = 0.35
    w_flag: float = 0.65
    tau_accept: float = 0.62
    tau_veto: float = 0.22
    tau_margin: float = 0.45
    severe_flag_thresh: float = 0.65

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "JevRouterConfig":
        if not d:
            return cls()
        return cls(
            w_raw=float(d.get("w_raw", 0.0)),
            w_list=float(d.get("w_list", 1.0)),
            w_plaus=float(d.get("w_plaus", 0.35)),
            w_flag=float(d.get("w_flag", 0.65)),
            tau_accept=float(d.get("tau_accept", 0.62)),
            tau_veto=float(d.get("tau_veto", 0.22)),
            tau_margin=float(d.get("tau_margin", 0.45)),
            severe_flag_thresh=float(d.get("severe_flag_thresh", 0.65)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "w_raw": self.w_raw,
            "w_list": self.w_list,
            "w_plaus": self.w_plaus,
            "w_flag": self.w_flag,
            "tau_accept": self.tau_accept,
            "tau_veto": self.tau_veto,
            "tau_margin": self.tau_margin,
            "severe_flag_thresh": self.severe_flag_thresh,
        }


def combine_jev_scores(
    raw_scores: np.ndarray,
    list_logits: np.ndarray,
    plaus_logits: np.ndarray,
    plaus_temp: float,
    flag_probs: np.ndarray,
    det_flag_counts: np.ndarray,
    cfg: JevRouterConfig,
) -> np.ndarray:
    """Compute final combined ranking scores for K candidates."""
    # Center listwise logits per group for stable margin thresholding
    l_centered = list_logits - float(np.mean(list_logits))
    cal_plaus_logit = plaus_logits / max(0.1, float(plaus_temp))
    max_flag_p = np.max(flag_probs, axis=-1) if flag_probs.ndim == 2 else np.zeros_like(list_logits)
    det_pen = np.minimum(2.0, det_flag_counts.astype(np.float32))
    return (
        cfg.w_raw * raw_scores
        + cfg.w_list * l_centered
        + cfg.w_plaus * cal_plaus_logit
        - cfg.w_flag * (max_flag_p + 0.5 * det_pen)
    )


def route_jev_group(
    combined_scores: np.ndarray,
    plaus_probs: np.ndarray,
    flag_probs: np.ndarray,
    det_flags_list: list[list[str]],
    cfg: JevRouterConfig,
) -> tuple[list[int], list[str], list[list[str]]]:
    """Return `(sorted_indices, decisions, active_red_flag_names)` under 3-way Jev routing."""
    k = len(combined_scores)
    if k == 0:
        return [], [], []
    order = [int(i) for i in np.argsort(-combined_scores)]
    margin = float(combined_scores[order[0]] - combined_scores[order[1]]) if k >= 2 else 2.0

    decisions: list[str] = [""] * k
    active_flags: list[list[str]] = [[] for _ in range(k)]

    for idx in range(k):
        flist: list[str] = list(det_flags_list[idx]) if idx < len(det_flags_list) else []
        if flag_probs.ndim == 2:
            for f_i, fname in enumerate(RED_FLAG_CLASSES):
                if float(flag_probs[idx, f_i]) >= cfg.severe_flag_thresh and fname not in flist:
                    flist.append(fname)
        active_flags[idx] = flist

        p = float(plaus_probs[idx])
        severe = bool(det_flags_list[idx]) or (
            flag_probs.ndim == 2 and float(np.max(flag_probs[idx])) >= cfg.severe_flag_thresh
        )
        if p < cfg.tau_veto or severe:
            decisions[idx] = "DEMOTE"
        else:
            decisions[idx] = "ESCALATE"

    top0 = order[0]
    p0 = float(plaus_probs[top0])
    top0_severe = bool(det_flags_list[top0]) or (
        flag_probs.ndim == 2 and float(np.max(flag_probs[top0])) >= cfg.severe_flag_thresh
    )
    if (p0 >= cfg.tau_accept) and (margin >= cfg.tau_margin) and (not top0_severe):
        decisions[top0] = "ACCEPT"
    else:
        # Never return a top-1 marked DEMOTE; ambiguous/flagged top-1 routes to ESCALATE
        decisions[top0] = "ESCALATE"

    return order, decisions, active_flags


_JEV_MODEL: ChemJevLiteModel | None = None
_JEV_CFG: JevRouterConfig = JevRouterConfig()
_JEV_DEVICE: torch.device | None = None
_JEV_LOADED = False


def reload_l6_chem_jev_lite() -> tuple[ChemJevLiteModel, JevRouterConfig, torch.device] | None:
    global _JEV_MODEL, _JEV_CFG, _JEV_DEVICE, _JEV_LOADED
    _JEV_MODEL = None
    _JEV_CFG = JevRouterConfig()
    _JEV_DEVICE = None
    _JEV_LOADED = False
    return get_l6_chem_jev_lite()


def get_l6_chem_jev_lite() -> tuple[ChemJevLiteModel, JevRouterConfig, torch.device] | None:
    global _JEV_MODEL, _JEV_CFG, _JEV_DEVICE, _JEV_LOADED
    if _JEV_LOADED:
        if _JEV_MODEL is None or _JEV_DEVICE is None:
            return None
        return _JEV_MODEL, _JEV_CFG, _JEV_DEVICE
    _JEV_LOADED = True
    override = os.environ.get("ORGCHEM_L6_JEV_MODEL")
    if override and override.strip().lower() in ("off", "none", "disable"):
        return None
    if override:
        p = Path(override).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
    else:
        p = Path(__file__).resolve().parents[3] / "models" / "l6_chem_jev_lite.pt"
    if not p.exists():
        return None
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        m_cfg = ckpt.get("model_config", {})
        model = ChemJevLiteModel(
            emb_dim=int(m_cfg.get("emb_dim", 1536)),
            feat_dim=int(m_cfg.get("feat_dim", 64)),
            hidden_dim=int(m_cfg.get("hidden_dim", 256)),
            n_mech=int(m_cfg.get("n_mech", len(MECHANISM_FAMILIES))),
            n_flags=int(m_cfg.get("n_flags", len(RED_FLAG_CLASSES))),
            dropout=0.0,
        )
        model.load_state_dict(ckpt["model_state"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(dev)
        model.eval()
        _JEV_MODEL = model
        _JEV_CFG = JevRouterConfig.from_dict(ckpt.get("router_config"))
        _JEV_DEVICE = dev
        return _JEV_MODEL, _JEV_CFG, _JEV_DEVICE
    except Exception:
        _JEV_MODEL = None
        _JEV_DEVICE = None
        return None


@torch.inference_mode()
def score_and_route_with_chem_jev(
    pathways: list[Any],
    init_sub_frags: list[str],
    init_all_frags: list[str],
    reagent_smiles_str: str = "",
    v6_scores: list[tuple[float, float]] | None = None,
) -> list[Any] | None:
    """Score, sort, and annotate candidate `BeamSearchPathway` objects with Chem-Jev-Lite.

    Returns the reordered list if Chem-Jev-Lite and L5 encoder are available, else `None`.
    """
    if len(pathways) < 2:
        return None
    bundle = get_l6_chem_jev_lite()
    if bundle is None:
        return None
    model, rcfg, dev = bundle

    from .l5_macro_transformer import encode_smiles_pooled_l5

    ctx_str = format_l5_context_smiles(init_sub_frags, reagent_smiles_str)
    cand_strs = [_canon_no_map(getattr(bp, "major_product_smiles", "") or "") for bp in pathways]
    embs = encode_smiles_pooled_l5([ctx_str] + cand_strs, batch_size=32, to_cpu_fp16=False)
    if embs is None or embs.size(0) != 1 + len(pathways):
        return None

    feats_np, reports = extract_dual_track_v3_features(
        pathways,
        init_all_frags,
        reagent_smiles_str=reagent_smiles_str,
        v6_scores=v6_scores,
    )

    ctx_t = embs[0:1].to(device=dev, dtype=torch.float32)  # [1, 1536]
    cand_t = embs[1:].unsqueeze(0).to(device=dev, dtype=torch.float32)  # [1, K, 1536]
    feat_t = torch.from_numpy(feats_np).unsqueeze(0).to(device=dev, dtype=torch.float32)  # [1, K, 64]

    out = model(ctx_t, cand_t, feat_t)
    mech_probs = torch.sigmoid(out["mech_logits"][0]).detach().cpu().numpy()
    plaus_logits = out["plaus_logits"][0].detach().cpu().numpy()
    plaus_probs = out["plaus_probs"][0].detach().cpu().numpy()
    list_logits = out["list_logits"][0].detach().cpu().numpy()
    flag_probs = torch.sigmoid(out["flag_logits"][0]).detach().cpu().numpy()

    top_mech_idx = np.argsort(-mech_probs)[:3]
    top_mechs = [(MECHANISM_FAMILIES[int(i)], round(float(mech_probs[int(i)]), 4)) for i in top_mech_idx]

    raw_scores = np.array([float(getattr(bp, "total_score", 0.0)) for bp in pathways], dtype=np.float32)
    det_flags_list = [list(r.red_flags) for r in reports]
    det_counts = np.array([len(r.red_flags) for r in reports], dtype=np.float32)
    temp = float(model.plaus_temperature.item())

    comb = combine_jev_scores(
        raw_scores,
        list_logits,
        plaus_logits,
        temp,
        flag_probs,
        det_counts,
        rcfg,
    )
    order, decisions, active_flags = route_jev_group(
        comb,
        plaus_probs,
        flag_probs,
        det_flags_list,
        rcfg,
    )

    reordered: list[Any] = []
    for idx in order:
        bp = pathways[idx]
        bp.total_score = round(float(comb[idx]), 4)
        bp.jev_decision = decisions[idx]
        bp.jev_plausibility = round(float(plaus_probs[idx]), 4)
        bp.jev_top_mechanisms = list(top_mechs)
        bp.jev_red_flags = list(active_flags[idx])
        bp.macro_audit_flags = list(det_flags_list[idx])
        reordered.append(bp)
    return reordered
