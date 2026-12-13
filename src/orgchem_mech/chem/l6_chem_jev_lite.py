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
import warnings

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


# ---------------------------------------------------------------------------
# L6 Chem-Jev-Lite v2: Condition-Aware + Reaction-Diff + Ensemble
# ---------------------------------------------------------------------------

_MORGAN_GEN_256 = None
_FG_SMARTS_CACHE: list[tuple[Chem.Mol, float]] | None = None


def _get_morgan_gen_256():
    global _MORGAN_GEN_256
    if _MORGAN_GEN_256 is None:
        from rdkit.Chem import rdFingerprintGenerator

        _MORGAN_GEN_256 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    return _MORGAN_GEN_256


def _get_fg_smarts_list() -> list[tuple[Chem.Mol, float]]:
    global _FG_SMARTS_CACHE
    if _FG_SMARTS_CACHE is None:
        defs = [
            ("[CX3]=[OX1]", 2.0),                     # 0: C=O
            ("[CX3]=[CX3]", 2.0),                     # 1: non-arom C=C
            ("[CX2]#[CX2,NX1]", 2.0),                 # 2: triple bond
            ("[OX2H1]", 2.0),                         # 3: -OH
            ("[NX3H1,NX3H2]", 2.0),                   # 4: -NH / -NH2
            ("[F,Cl,Br,I]", 2.0),                     # 5: Halogens
            ("[CX3](=O)[OX2,NX3]", 2.0),              # 6: Ester / Acid / Amide
            ("[NX3+](=O)[O-]", 2.0),                  # 7: Nitro
        ]
        _FG_SMARTS_CACHE = [(Chem.MolFromSmarts(sma), sc) for sma, sc in defs if Chem.MolFromSmarts(sma) is not None]
    return _FG_SMARTS_CACHE


def _mol_morgan256_and_fg(mols: list[Chem.Mol]) -> tuple[np.ndarray, np.ndarray]:
    fp_vec = np.zeros(256, dtype=np.float32)
    fg_vec = np.zeros(12, dtype=np.float32)
    gen = _get_morgan_gen_256()
    fg_defs = _get_fg_smarts_list()
    for m in mols:
        if m is None:
            continue
        nz = gen.GetCountFingerprint(m).GetNonzeroElements()
        for k, v in nz.items():
            fp_vec[int(k)] += float(v)
        for idx, (pat, _) in enumerate(fg_defs):
            fg_vec[idx] += float(len(m.GetSubstructMatches(pat)))
        ri = m.GetRingInfo()
        fg_vec[8] += float(ri.NumRings())
        fg_vec[9] += float(
            sum(1 for r in ri.AtomRings() if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r))
        )
        fg_vec[10] += float(
            sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3)
        )
        fg_vec[11] += float(sum(abs(a.GetFormalCharge()) for a in m.GetAtoms()))
    return fp_vec, fg_vec


def extract_reaction_diff_and_fg_features(
    init_sub_frags: list[str],
    cand_smiles_list: list[str],
) -> np.ndarray:
    """Compute `[K, 268]` signed reaction-difference Morgan-256 + 12 FG-delta features."""
    k = len(cand_smiles_list)
    out = np.zeros((k, 268), dtype=np.float32)
    if k == 0:
        return out
    fg_scales = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 2.0], dtype=np.float32)
    with suppress_rdkit_warnings():
        sub_mols = [Chem.MolFromSmiles(s) for s in init_sub_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        rct_fp, rct_fg = _mol_morgan256_and_fg(sub_mols)
        for i, smi in enumerate(cand_smiles_list):
            cm = Chem.MolFromSmiles(smi) if smi else None
            if cm is None:
                continue
            cfp, cfg = _mol_morgan256_and_fg([cm])
            out[i, :256] = np.clip(cfp - rct_fp, -4.0, 4.0) / 4.0
            out[i, 256:268] = np.clip((cfg - rct_fg) / fg_scales, -3.0, 3.0)
    return out


class ChemJevLiteV2Model(nn.Module):
    """Condition-aware, reaction-difference-augmented 3-layer Set-Transformer System-1 model."""

    def __init__(
        self,
        emb_dim: int = 1536,
        feat_dim: int = 64,
        cond_dim: int = 28,
        diff_dim: int = 268,
        hidden_dim: int = 256,
        diff_hidden: int = 128,
        n_mech: int = len(MECHANISM_FAMILIES),
        n_flags: int = len(RED_FLAG_CLASSES),
        n_set_layers: int = 3,
        nhead: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.cond_dim = cond_dim
        self.diff_dim = diff_dim
        self.hidden_dim = hidden_dim
        self.diff_hidden = diff_hidden
        self.n_mech = n_mech
        self.n_flags = n_flags
        self.n_set_layers = n_set_layers
        self.nhead = nhead
        self.ff_dim = ff_dim

        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(emb_dim + 64, hidden_dim),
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
            nn.Linear(n_mech + 1, 64),  # +1 condition-vs-HeadA alignment scalar
            nn.GELU(),
        )

        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.diff_proj = nn.Sequential(
            nn.Linear(diff_dim, diff_hidden),
            nn.LayerNorm(diff_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(diff_hidden, diff_hidden),
        )

        fuse_in = hidden_dim * 4 + 128 + diff_hidden + 64
        self.pair_fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_set_layers, enable_nested_tensor=False)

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
        cond_vec: torch.Tensor | None = None,
        diff_vec: torch.Tensor | None = None,
        provenance_dropout_p: float = 0.0,
        force_mask_provenance: bool = False,
    ) -> dict[str, torch.Tensor]:
        bsz, k_len, _ = cand_embs.shape
        if cond_vec is None:
            cond_vec = torch.zeros((bsz, self.cond_dim), dtype=ctx_emb.dtype, device=ctx_emb.device)
        if diff_vec is None:
            diff_vec = torch.zeros((bsz, k_len, self.diff_dim), dtype=ctx_emb.dtype, device=ctx_emb.device)

        c_emb = self.cond_proj(cond_vec)  # [B, 64]
        z_ctx = self.ctx_proj(torch.cat([ctx_emb, c_emb], dim=-1))  # [B, H]
        mech_logits = self.head_a_mech(z_ctx)  # [B, 12] (product-blind)
        mech_probs = torch.sigmoid(mech_logits)

        # Explicit alignment between condition mechanism priors (cond_vec[:, 16:28]) and Head A
        cond_priors = cond_vec[:, 16 : 16 + self.n_mech]
        align = F.cosine_similarity(mech_probs.detach(), cond_priors, dim=-1, eps=1e-6).unsqueeze(-1)
        z_mech = self.mech_emb_proj(torch.cat([mech_probs.detach(), align], dim=-1))  # [B, 64]

        z_cand = self.cand_proj(cand_embs)  # [B, K, H]
        z_ctx_exp = z_ctx.unsqueeze(1).expand(bsz, k_len, self.hidden_dim)
        z_mech_exp = z_mech.unsqueeze(1).expand(bsz, k_len, 64)

        norm_feats = (feats - self.feat_mean) / self.feat_std.clamp_min(1e-5)
        if force_mask_provenance:
            norm_feats = norm_feats.clone()
            norm_feats[:, :, PROVENANCE_FEAT_SLICE] = 0.0
        elif self.training and provenance_dropout_p > 0.0:
            drop_mask = torch.rand(bsz, 1, 1, device=feats.device) < provenance_dropout_p
            if drop_mask.any():
                norm_feats = norm_feats.clone()
                prov = norm_feats[:, :, PROVENANCE_FEAT_SLICE]
                norm_feats[:, :, PROVENANCE_FEAT_SLICE] = torch.where(drop_mask, torch.zeros_like(prov), prov)

        f_emb = self.feat_proj(norm_feats)  # [B, K, 128]
        d_emb = self.diff_proj(diff_vec)  # [B, K, 128]

        pair_in = torch.cat(
            [
                z_ctx_exp,
                z_cand,
                (z_ctx_exp - z_cand).abs(),
                z_ctx_exp * z_cand,
                f_emb,
                d_emb,
                z_mech_exp,
            ],
            dim=-1,
        )
        h = self.pair_fuse(pair_in)
        if cand_pad_mask is not None and k_len > 1:
            h = self.set_encoder(h, src_key_padding_mask=cand_pad_mask)
        else:
            h = self.set_encoder(h)

        plaus_logits = self.head_b1_plaus(h).squeeze(-1)
        list_logits = self.head_b2_list(h).squeeze(-1)
        flag_logits = self.head_c_redflags(h)
        temp = self.plaus_temperature.clamp_min(0.1)
        plaus_probs = torch.sigmoid(plaus_logits / temp)

        return {
            "mech_logits": mech_logits,
            "plaus_logits": plaus_logits,
            "plaus_probs": plaus_probs,
            "list_logits": list_logits,
            "flag_logits": flag_logits,
        }


class ChemJevEnsembleWrapper(nn.Module):
    """Lightweight multi-seed ensemble wrapper preserving `ChemJevLiteV2Model` forward API."""

    def __init__(self, members: list[ChemJevLiteV2Model], plaus_temperature: float = 1.0) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("plaus_temperature", torch.tensor([float(plaus_temperature)], dtype=torch.float32))

    def forward(
        self,
        ctx_emb: torch.Tensor,
        cand_embs: torch.Tensor,
        feats: torch.Tensor,
        cand_pad_mask: torch.Tensor | None = None,
        *,
        cond_vec: torch.Tensor | None = None,
        diff_vec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outs = [
            m(ctx_emb, cand_embs, feats, cand_pad_mask, cond_vec=cond_vec, diff_vec=diff_vec)
            for m in self.members
        ]
        mech_logits = torch.stack([o["mech_logits"] for o in outs], dim=0).mean(dim=0)
        plaus_logits = torch.stack([o["plaus_logits"] for o in outs], dim=0).mean(dim=0)
        list_logits = torch.stack([o["list_logits"] for o in outs], dim=0).mean(dim=0)
        flag_logits = torch.stack([o["flag_logits"] for o in outs], dim=0).mean(dim=0)
        temp = self.plaus_temperature.clamp_min(0.1)
        plaus_probs = torch.sigmoid(plaus_logits / temp)
        return {
            "mech_logits": mech_logits,
            "plaus_logits": plaus_logits,
            "plaus_probs": plaus_probs,
            "list_logits": list_logits,
            "flag_logits": flag_logits,
        }


# ---------------------------------------------------------------------------
# L6b: Stage-2 Top-4 Inversion Arbiter
# ---------------------------------------------------------------------------


def compute_precision_flag_penalty(feats_64: np.ndarray) -> np.ndarray:
    """Compute per-candidate OOF-verified precision-weighted deterministic conservation penalty."""
    fn = np.asarray(feats_64, dtype=np.float32)
    if fn.ndim != 2 or fn.shape[1] < 61:
        return np.zeros((fn.shape[0],), dtype=np.float32)
    return (
        3.0 * (fn[:, 53] < 0.5).astype(np.float32)
        + 3.0 * (fn[:, 55] > 0.5).astype(np.float32)
        + 3.5 * (fn[:, 56] > 0.5).astype(np.float32)
        + 3.5 * (fn[:, 58] > 0.5).astype(np.float32)
        + 2.5 * (fn[:, 59] > 0.5).astype(np.float32)
        + 1.5 * (fn[:, 51] > 0.5).astype(np.float32)
        + 1.5 * (fn[:, 57] > 0.5).astype(np.float32)
        + 1.5 * (fn[:, 60] > 0.5).astype(np.float32)
    )


def build_top4_s1_rel_features(
    s1_scores_4: np.ndarray,
    plaus_probs_4: np.ndarray,
    det_hard_pen_4: np.ndarray,
    max_flag_p_4: np.ndarray,
) -> np.ndarray:
    """Build `[K4, 8]` Stage-1 Top-4 relative context features (row 0 = Stage-1 Top-1 anchor)."""
    k4 = len(s1_scores_4)
    if k4 == 0:
        return np.zeros((0, 8), dtype=np.float32)
    s1 = np.asarray(s1_scores_4, dtype=np.float32)
    pp = np.asarray(plaus_probs_4, dtype=np.float32)
    dp = np.asarray(det_hard_pen_4, dtype=np.float32)
    fp = np.asarray(max_flag_p_4, dtype=np.float32)
    exp_s = np.exp(np.clip((s1 - float(np.max(s1))) / 2.0, -20.0, 0.0))
    prob_s1 = exp_s / max(1e-6, float(np.sum(exp_s)))
    ranks = np.arange(k4, dtype=np.float32) / 3.0
    return np.stack(
        [
            np.clip((s1 - s1[0]) / 5.0, -3.0, 3.0),
            prob_s1,
            pp - pp[0],
            pp,
            ranks,
            dp / 4.0,
            (dp - dp[0]) / 4.0,
            fp - fp[0],
        ],
        axis=-1,
    ).astype(np.float32)


class Top4InversionArbiterModel(nn.Module):
    """Pairwise/Set Stage-2 arbiter resolving Top-1 vs Top-4 inversions strictly among Top-4 finalists."""

    def __init__(
        self,
        emb_dim: int = 1536,
        feat_dim: int = 64,
        cond_dim: int = 28,
        diff_dim: int = 268,
        rel_dim: int = 8,
        hidden_dim: int = 192,
        n_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.cond_dim = cond_dim
        self.diff_dim = diff_dim
        self.rel_dim = rel_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(emb_dim + 64, hidden_dim),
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
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.diff_proj = nn.Sequential(
            nn.Linear(diff_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )
        self.rel_proj = nn.Sequential(
            nn.Linear(rel_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        fuse_in = hidden_dim * 4 + 96 + 64 + 64 + 32
        self.pair_fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

        self.register_buffer("feat_mean", torch.zeros(feat_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(feat_dim, dtype=torch.float32))

    def set_feature_stats(self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor) -> None:
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-5))

    def forward(
        self,
        ctx_emb: torch.Tensor,
        cand_embs: torch.Tensor,
        feats: torch.Tensor,
        cond_vec: torch.Tensor,
        diff_vec: torch.Tensor,
        s1_rel: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        *,
        provenance_dropout_p: float = 0.0,
    ) -> torch.Tensor:
        """Return centered `[B, K]` intra-Top-4 delta logits (`sum == 0` across valid slots)."""
        bsz, k_len, _ = cand_embs.shape
        c_hid = self.cond_proj(cond_vec)
        z_ctx = self.ctx_proj(torch.cat([ctx_emb, c_hid], dim=-1))
        z_cand = self.cand_proj(cand_embs)
        z_ctx_exp = z_ctx.unsqueeze(1).expand(bsz, k_len, self.hidden_dim)
        z_anc = z_cand[:, 0:1, :].expand(bsz, k_len, self.hidden_dim)

        norm_feats = (feats - self.feat_mean) / self.feat_std.clamp_min(1e-5)
        if self.training and provenance_dropout_p > 0.0:
            drop_mask = torch.rand(bsz, 1, 1, device=feats.device) < provenance_dropout_p
            if drop_mask.any():
                norm_feats = norm_feats.clone()
                prov = norm_feats[:, :, PROVENANCE_FEAT_SLICE]
                norm_feats[:, :, PROVENANCE_FEAT_SLICE] = torch.where(drop_mask, torch.zeros_like(prov), prov)

        f_emb = self.feat_proj(norm_feats)
        d_emb = self.diff_proj(diff_vec)
        d_anc = d_emb[:, 0:1, :].expand(bsz, k_len, 64)
        r_emb = self.rel_proj(s1_rel)

        pair_in = torch.cat(
            [
                z_ctx_exp,
                z_cand,
                z_cand - z_anc,
                (z_ctx_exp - z_cand).abs(),
                f_emb,
                d_emb,
                d_emb - d_anc,
                r_emb,
            ],
            dim=-1,
        )
        h = self.pair_fuse(pair_in)
        if pad_mask is not None and k_len > 1:
            h = self.set_encoder(h, src_key_padding_mask=pad_mask)
        else:
            h = self.set_encoder(h)
        delta = self.delta_head(h).squeeze(-1)  # [B, K]
        if pad_mask is not None:
            valid = (~pad_mask).to(delta.dtype)
            cnt = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean_d = (delta * valid).sum(dim=1, keepdim=True) / cnt
            delta = (delta - mean_d) * valid
        else:
            delta = delta - delta.mean(dim=1, keepdim=True)
        return delta


class Top4ArbiterEnsembleWrapper(nn.Module):
    """Average Stage-2 Top-4 delta logits across 5-fold CV arbiter models."""

    def __init__(self, members: list[Top4InversionArbiterModel]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(
        self,
        ctx_emb: torch.Tensor,
        cand_embs: torch.Tensor,
        feats: torch.Tensor,
        cond_vec: torch.Tensor,
        diff_vec: torch.Tensor,
        s1_rel: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        deltas = [m(ctx_emb, cand_embs, feats, cond_vec, diff_vec, s1_rel, pad_mask) for m in self.members]
        return torch.stack(deltas, dim=0).mean(dim=0)


@dataclass
class JevRouterConfig:
    w_raw: float = 0.0
    w_list: float = 1.0
    w_plaus: float = 0.35
    w_flag: float = 0.65
    w_l4c: float = 0.0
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
            w_l4c=float(d.get("w_l4c", 0.0)),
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
            "w_l4c": self.w_l4c,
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
    l4c_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Compute final combined ranking scores for K candidates."""
    # Center listwise logits per group for stable margin thresholding
    l_centered = list_logits - float(np.mean(list_logits))
    cal_plaus_logit = plaus_logits / max(0.1, float(plaus_temp))
    max_flag_p = np.max(flag_probs, axis=-1) if flag_probs.ndim == 2 else np.zeros_like(list_logits)
    det_pen = np.minimum(2.0, det_flag_counts.astype(np.float32))
    score = (
        cfg.w_raw * raw_scores
        + cfg.w_list * l_centered
        + cfg.w_plaus * cal_plaus_logit
        - cfg.w_flag * (max_flag_p + 0.5 * det_pen)
    )
    if cfg.w_l4c > 0.0 and l4c_scores is not None and len(l4c_scores) == len(list_logits):
        l4c_centered = np.asarray(l4c_scores, dtype=np.float32) - float(np.mean(l4c_scores))
        score = score + cfg.w_l4c * l4c_centered
    return score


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


_JEV_MODEL: nn.Module | None = None
_JEV_CFG: JevRouterConfig = JevRouterConfig()
_JEV_DEVICE: torch.device | None = None
_JEV_LOADED = False


def reload_l6_chem_jev_lite() -> tuple[nn.Module, JevRouterConfig, torch.device] | None:
    global _JEV_MODEL, _JEV_CFG, _JEV_DEVICE, _JEV_LOADED
    _JEV_MODEL = None
    _JEV_CFG = JevRouterConfig()
    _JEV_DEVICE = None
    _JEV_LOADED = False
    return get_l6_chem_jev_lite()


def get_l6_chem_jev_lite() -> tuple[nn.Module, JevRouterConfig, torch.device] | None:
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
        schema = str(ckpt.get("schema", ""))
        m_cfg = ckpt.get("model_config", {})
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if schema == "orgchem_mech.l6_chem_jev_lite.v2":
            def _make_v2() -> ChemJevLiteV2Model:
                return ChemJevLiteV2Model(
                    emb_dim=int(m_cfg.get("emb_dim", 1536)),
                    feat_dim=int(m_cfg.get("feat_dim", 64)),
                    cond_dim=int(m_cfg.get("cond_dim", 28)),
                    diff_dim=int(m_cfg.get("diff_dim", 268)),
                    hidden_dim=int(m_cfg.get("hidden_dim", 256)),
                    diff_hidden=int(m_cfg.get("diff_hidden", 128)),
                    n_mech=int(m_cfg.get("n_mech", len(MECHANISM_FAMILIES))),
                    n_flags=int(m_cfg.get("n_flags", len(RED_FLAG_CLASSES))),
                    n_set_layers=int(m_cfg.get("n_set_layers", 3)),
                    nhead=int(m_cfg.get("nhead", 4)),
                    ff_dim=int(m_cfg.get("ff_dim", 512)),
                    dropout=0.0,
                )

            ens_states = ckpt.get("ensemble_states")
            if isinstance(ens_states, list) and len(ens_states) >= 2:
                members = []
                for sd in ens_states:
                    m = _make_v2()
                    m.load_state_dict(sd)
                    m.eval()
                    members.append(m)
                temp_val = float(ckpt.get("metrics", {}).get("temperature", members[0].plaus_temperature.item()))
                model: nn.Module = ChemJevEnsembleWrapper(members, plaus_temperature=temp_val)
            else:
                m = _make_v2()
                m.load_state_dict(ckpt["model_state"])
                model = m
        else:
            model = ChemJevLiteModel(
                emb_dim=int(m_cfg.get("emb_dim", 1536)),
                feat_dim=int(m_cfg.get("feat_dim", 64)),
                hidden_dim=int(m_cfg.get("hidden_dim", 256)),
                n_mech=int(m_cfg.get("n_mech", len(MECHANISM_FAMILIES))),
                n_flags=int(m_cfg.get("n_flags", len(RED_FLAG_CLASSES))),
                dropout=0.0,
            )
            model.load_state_dict(ckpt["model_state"])

        try:
            model = model.to(dev)
        except RuntimeError:
            warnings.warn(
                "L6 Chem-Jev-Lite CUDA allocation failed; falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            dev = torch.device("cpu")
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


_L6B_MODEL: nn.Module | None = None
_L6B_CFG: dict[str, float] = {"flag_scale": 1.0, "alpha_neural": 0.45, "margin_gate": 0.0}
_L6B_DEVICE: torch.device | None = None
_L6B_LOADED = False


def reload_l6b_top4_arbiter() -> tuple[nn.Module, dict[str, float], torch.device] | None:
    global _L6B_MODEL, _L6B_CFG, _L6B_DEVICE, _L6B_LOADED
    _L6B_MODEL = None
    _L6B_CFG = {"flag_scale": 1.0, "alpha_neural": 0.45, "margin_gate": 0.0}
    _L6B_DEVICE = None
    _L6B_LOADED = False
    return get_l6b_top4_arbiter()


def get_l6b_top4_arbiter() -> tuple[nn.Module, dict[str, float], torch.device] | None:
    global _L6B_MODEL, _L6B_CFG, _L6B_DEVICE, _L6B_LOADED
    if _L6B_LOADED:
        if _L6B_MODEL is None or _L6B_DEVICE is None:
            return None
        return _L6B_MODEL, _L6B_CFG, _L6B_DEVICE
    _L6B_LOADED = True
    override = os.environ.get("ORGCHEM_L6B_ARBITER_MODEL")
    if override and override.strip().lower() in ("off", "none", "disable"):
        return None
    if override:
        p = Path(override).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
    else:
        p = Path(__file__).resolve().parents[3] / "models" / "l6b_top4_arbiter.pt"
    if not p.exists():
        return None
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        m_cfg = ckpt.get("model_config", {})
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def _make_arb() -> Top4InversionArbiterModel:
            return Top4InversionArbiterModel(
                emb_dim=int(m_cfg.get("emb_dim", 1536)),
                feat_dim=int(m_cfg.get("feat_dim", 64)),
                cond_dim=int(m_cfg.get("cond_dim", 28)),
                diff_dim=int(m_cfg.get("diff_dim", 268)),
                rel_dim=int(m_cfg.get("rel_dim", 8)),
                hidden_dim=int(m_cfg.get("hidden_dim", 192)),
                n_layers=int(m_cfg.get("n_layers", 2)),
                dropout=0.0,
            )

        ens_states = ckpt.get("ensemble_states")
        if isinstance(ens_states, list) and len(ens_states) >= 2:
            members = []
            for sd in ens_states:
                m = _make_arb()
                m.load_state_dict(sd)
                m.eval()
                members.append(m)
            arb: nn.Module = Top4ArbiterEnsembleWrapper(members)
        else:
            m = _make_arb()
            m.load_state_dict(ckpt["model_state"])
            arb = m

        arb = arb.to(dev)
        arb.eval()
        raw_acfg = ckpt.get("arbiter_config") or {}
        _L6B_MODEL = arb
        _L6B_CFG = {
            "flag_scale": float(raw_acfg.get("flag_scale", 1.0)),
            "alpha_neural": float(raw_acfg.get("alpha_neural", 0.45)),
            "margin_gate": float(raw_acfg.get("margin_gate", 0.0)),
        }
        _L6B_DEVICE = dev
        return _L6B_MODEL, _L6B_CFG, _L6B_DEVICE
    except Exception:
        _L6B_MODEL = None
        _L6B_DEVICE = None
        return None


def apply_l6b_top4_arbitration(
    comb: np.ndarray,
    det_hard_pen: np.ndarray,
    delta_top4: np.ndarray,
    top4_idx: np.ndarray,
    *,
    flag_scale: float,
    alpha_neural: float,
    margin_gate: float,
    elec_ok: list[bool] | None = None,
) -> np.ndarray:
    """Apply precision-flag + Stage-2 Top-4 arbitration while strictly locking Top-4 membership."""
    out = np.asarray(comb, dtype=np.float32).copy()
    if len(top4_idx) < 2:
        return out
    s1_order = np.argsort(-out)
    s1_margin = float(out[top4_idx[0]] - out[top4_idx[1]])
    top0_flagged = float(det_hard_pen[top4_idx[0]]) > 0.0
    if margin_gate > 0.0 and s1_margin > margin_gate and not top0_flagged:
        return out

    sub_comb = (
        out[top4_idx]
        - float(flag_scale) * det_hard_pen[top4_idx]
        + float(alpha_neural) * np.asarray(delta_top4, dtype=np.float32)
    )
    if elec_ok is not None:
        top4_elec_any = any(elec_ok[int(i)] for i in top4_idx)
        if top4_elec_any:
            for j, idx in enumerate(top4_idx):
                if not elec_ok[int(idx)]:
                    sub_comb[j] = float(np.min(sub_comb)) - 8.0

    # Preserve exact Top-4 membership above Rank 5 while keeping intra-Top-4 score differences unchanged
    if len(out) > len(top4_idx):
        floor_rank5 = float(np.max(out[s1_order[len(top4_idx) :]]))
        shift = max(0.0, floor_rank5 + 0.05 - float(np.min(sub_comb)))
        sub_comb = sub_comb + shift

    out[top4_idx] = sub_comb
    return out


def _check_pathway_electronic_integrity(
    bp: Any,
    init_sub_frags: list[str],
    init_all_frags: list[str],
    reagent_smiles_str: str = "",
    parsed_cond_json: dict[str, Any] | None = None,
) -> bool:
    """First-principles electronic integrity guardrail matching `audit_predicted_pathway`."""
    from .mechanism_chain_validator import (
        _check_mol_electronic_integrity,
        _parse_side_mols,
        audit_reaction_step,
    )

    cond_switches = (parsed_cond_json or {}).get("switches", {}) if isinstance(parsed_cond_json, dict) else {}
    allow_radical = bool(cond_switches.get("is_radical_or_photo")) if isinstance(cond_switches, dict) else False
    if not allow_radical:
        rad_kws = (
            "aibn",
            "nbs",
            "peroxide",
            "过氧化物",
            "过氧苯甲酰",
            "bu3snh",
            "hnu",
            "hv",
            "光照",
            "紫外",
            "自由基",
            "radical",
        )
        haystack = " ".join(
            [
                str(reagent_smiles_str or ""),
                str(getattr(bp, "pathway_id", "") or ""),
                str(getattr(bp, "rationale_zh", "") or ""),
            ]
            + [
                f"{getattr(st, 'step_type', '')} {getattr(st, 'name_en', '')} {getattr(st, 'name_zh', '')}"
                for st in (getattr(bp, "steps", []) or [])
            ]
        ).lower()
        if any(k in haystack for k in rad_kws):
            allow_radical = True

    rct_str = ".".join([s for s in (init_sub_frags or init_all_frags) if s])
    major_smi = getattr(bp, "major_product_smiles", "") or ""
    with suppress_rdkit_warnings():
        rct_mols, _ = _parse_side_mols(rct_str) if rct_str else ([], True)
        _, _, rct_rad, _, _ = _check_mol_electronic_integrity(rct_mols, allow_radical=allow_radical)
        p_mols, p_ok = _parse_side_mols(major_smi)
        p_nodum, p_oct, p_rad, _, _ = _check_mol_electronic_integrity(p_mols, allow_radical=allow_radical)
        if not (p_ok and p_nodum and p_oct and (allow_radical or p_rad <= rct_rad)):
            return False

        for idx, st in enumerate(getattr(bp, "steps", []) or [], start=1):
            rxn_smi = getattr(st, "rxn_smiles", "") or ""
            if ">>" not in rxn_smi:
                lhs = getattr(st, "reactant_smiles", "") or ""
                rhs = getattr(st, "all_product_smiles", "") or getattr(st, "major_product_smiles", "") or ""
                if lhs and rhs:
                    rxn_smi = f"{lhs}>>{rhs}"
            if ">>" in rxn_smi:
                sa = audit_reaction_step(rxn_smi, step_index=idx, allow_radical=allow_radical)
                if not (sa.sanitized_ok and sa.no_dummy_ok and sa.octet_ok and sa.closed_shell_ok):
                    return False
    return True


@torch.inference_mode()
def score_and_route_with_chem_jev(
    pathways: list[Any],
    init_sub_frags: list[str],
    init_all_frags: list[str],
    reagent_smiles_str: str = "",
    v6_scores: list[tuple[float, float]] | None = None,
    parsed_cond_json: dict[str, Any] | None = None,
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
    from .llm_condition_parser import _SPECTATOR_ION_SMILES

    ctx_str = format_l5_context_smiles(init_sub_frags, reagent_smiles_str)
    cand_strs = [_canon_no_map(getattr(bp, "major_product_smiles", "") or "") for bp in pathways]
    embs = encode_smiles_pooled_l5([ctx_str] + cand_strs, batch_size=32, to_cpu_fp16=False)
    if embs is None or embs.size(0) != 1 + len(pathways):
        return None

    cons_reag_str = reagent_smiles_str
    if isinstance(parsed_cond_json, dict) and parsed_cond_json:
        protic_solvents = {"O", "CO", "CCO", "CC(=O)O"}
        cons_toks: list[str] = []
        for k in ("active_reagent_smiles", "catalyst_smiles", "workup_smiles"):
            for tok in parsed_cond_json.get(k) or []:
                ts = str(tok).strip()
                if ts and ts not in _SPECTATOR_ION_SMILES and ts not in cons_toks:
                    cons_toks.append(ts)
        for tok in parsed_cond_json.get("solvent_smiles") or []:
            ts = str(tok).strip()
            if ts in protic_solvents and ts not in cons_toks:
                cons_toks.append(ts)
        if cons_toks:
            cons_reag_str = ".".join(cons_toks)

    feats_np, reports = extract_dual_track_v3_features(
        pathways,
        init_all_frags,
        reagent_smiles_str=cons_reag_str,
        v6_scores=v6_scores,
        parsed_cond_json=parsed_cond_json,
    )

    ctx_t = embs[0:1].to(device=dev, dtype=torch.float32)  # [1, 1536]
    cand_t = embs[1:].unsqueeze(0).to(device=dev, dtype=torch.float32)  # [1, K, 1536]
    feat_t = torch.from_numpy(feats_np).unsqueeze(0).to(device=dev, dtype=torch.float32)  # [1, K, 64]

    cond_t: torch.Tensor | None = None
    diff_t: torch.Tensor | None = None
    if isinstance(model, (ChemJevLiteV2Model, ChemJevEnsembleWrapper)):
        from .llm_condition_parser import condition_parse_to_vector

        c_vec = condition_parse_to_vector(parsed_cond_json, reagent_smiles_str=reagent_smiles_str)
        d_vec = extract_reaction_diff_and_fg_features(init_sub_frags, cand_strs)
        cond_t = torch.from_numpy(c_vec).unsqueeze(0).to(device=dev, dtype=torch.float32)
        diff_t = torch.from_numpy(d_vec).unsqueeze(0).to(device=dev, dtype=torch.float32)
        out = model(ctx_t, cand_t, feat_t, cond_vec=cond_t, diff_vec=diff_t)
    else:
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

    elec_ok = [
        _check_pathway_electronic_integrity(bp, init_sub_frags, init_all_frags, reagent_smiles_str, parsed_cond_json)
        for bp in pathways
    ]
    for i, ok in enumerate(elec_ok):
        if not ok:
            if "electronic_integrity_violation" not in det_flags_list[i]:
                det_flags_list[i].append("electronic_integrity_violation")
            det_counts[i] += 1.0

    l4c_scores: np.ndarray | None = None
    if rcfg.w_l4c > 0.0:
        from .l4_pathway_reranker import get_l4c_dual_track_reranker

        dr = get_l4c_dual_track_reranker()
        if dr is not None and feats_np.shape[1] >= dr.mean.shape[0]:
            l4c_scores = dr.score_batch(feats_np[:, : dr.mean.shape[0]])

    temp = float(model.plaus_temperature.item())

    comb = combine_jev_scores(
        raw_scores,
        list_logits,
        plaus_logits,
        temp,
        flag_probs,
        det_counts,
        rcfg,
        l4c_scores=l4c_scores,
    )
    if any(elec_ok):
        min_valid = float(np.min([comb[i] for i, ok in enumerate(elec_ok) if ok]))
        for i, ok in enumerate(elec_ok):
            if not ok:
                comb[i] = min(float(comb[i]) - 8.0, min_valid - 8.0)

    # Stage-2 Top-4 Arbitration (always apply zero-parameter precision conservation flags
    # unless explicitly disabled; run neural delta only when an enabled L6b checkpoint has alpha_neural > 0)
    l6b_override = (os.environ.get("ORGCHEM_L6B_ARBITER_MODEL") or "").strip().lower()
    if l6b_override not in ("off", "none", "disable") and len(comb) >= 2:
        arbiter_bundle = get_l6b_top4_arbiter()
        s1_order = np.argsort(-comb)
        top4_idx = s1_order[: min(4, len(comb))]
        det_hard_pen = compute_precision_flag_penalty(feats_np)

        flag_scale = 1.0
        alpha_neural = 0.0
        margin_gate = 0.0
        delta_4 = np.zeros(len(top4_idx), dtype=np.float32)

        if arbiter_bundle is not None:
            arb_model, arb_cfg, arb_dev = arbiter_bundle
            flag_scale = float(arb_cfg.get("flag_scale", 1.0))
            alpha_neural = float(arb_cfg.get("alpha_neural", 0.0))
            margin_gate = float(arb_cfg.get("margin_gate", 0.0))
            if alpha_neural > 0.0:
                if cond_t is None or diff_t is None:
                    from .llm_condition_parser import condition_parse_to_vector

                    c_vec = condition_parse_to_vector(parsed_cond_json, reagent_smiles_str=reagent_smiles_str)
                    d_vec = extract_reaction_diff_and_fg_features(init_sub_frags, cand_strs)
                    cond_t = torch.from_numpy(c_vec).unsqueeze(0).to(device=arb_dev, dtype=torch.float32)
                    diff_t = torch.from_numpy(d_vec).unsqueeze(0).to(device=arb_dev, dtype=torch.float32)
                top4_t = torch.as_tensor(top4_idx, dtype=torch.long, device=dev)
                max_flag_p = np.max(flag_probs, axis=-1) if flag_probs.ndim == 2 else np.zeros_like(comb)
                s1_rel_np = build_top4_s1_rel_features(
                    comb[top4_idx],
                    plaus_probs[top4_idx],
                    det_hard_pen[top4_idx],
                    max_flag_p[top4_idx],
                )
                s1_rel_t = torch.from_numpy(s1_rel_np).unsqueeze(0).to(device=arb_dev, dtype=torch.float32)
                delta_t = arb_model(
                    ctx_t.to(arb_dev),
                    cand_t[:, top4_t, :].to(arb_dev),
                    feat_t[:, top4_t, :].to(arb_dev),
                    cond_t.to(arb_dev),
                    diff_t[:, top4_t, :].to(arb_dev),
                    s1_rel_t,
                )
                delta_4 = delta_t[0].detach().cpu().numpy()

        comb = apply_l6b_top4_arbitration(
            comb,
            det_hard_pen,
            delta_4,
            top4_idx,
            flag_scale=flag_scale,
            alpha_neural=alpha_neural,
            margin_gate=margin_gate,
            elec_ok=elec_ok,
        )

    # Phase 3 (#13 + #8 + #9): Discriminative MechanismPlausibilityScore & Per-Family Hierarchical Calibration
    family_weights: list[tuple[str, float]] = [("other", 1.0)]
    primary_family = "other"
    try:
        from .reaction_family_router import classify_reaction_families

        fw = classify_reaction_families(init_sub_frags, reagent_smiles_str, parsed_cond_json)
        if fw:
            family_weights = fw
            primary_family = str(fw[0][0])
    except Exception:
        pass

    from .mechanism_chain_validator import build_multi_frag_rc_priors, score_pathway_mechanism_plausibility

    rc_priors = build_multi_frag_rc_priors(
        init_sub_frags,
        conditions_text=reagent_smiles_str,
        parsed_cond_json=parsed_cond_json,
        family_weights=family_weights,
    )
    mech_reports = [
        score_pathway_mechanism_plausibility(
            bp,
            init_sub_frags,
            effective_reag_str=reagent_smiles_str,
            parsed_cond_json=parsed_cond_json,
            family_weights=family_weights,
            rc_priors=rc_priors,
            red_flags=det_flags_list[i],
            hard_gate_passed=elec_ok[i],
        )
        for i, bp in enumerate(pathways)
    ]

    cal_probs = plaus_probs.copy()
    try:
        from .l6_family_calibrator import extract_l6_calibrator_features, get_l6_family_calibrator

        calibrator = get_l6_family_calibrator()
        if calibrator is not None and len(comb) >= 2:
            feats_cal = extract_l6_calibrator_features(
                pathways, comb, plaus_probs, mech_reports, det_counts
            )
            comb, cal_probs = calibrator.calibrate_group(
                comb, feats_cal, family_weights=family_weights, elec_ok=elec_ok
            )
    except Exception:
        cal_probs = plaus_probs.copy()

    # CGR-BiBE-ESM Pillar 3: Sub-ms Quantum-Local KS & Kozuch-Shaik Energetic-Span Arbitration
    try:
        from .quantum_energetic_span_arbiter import get_cgr_bibe_esm_arbiter

        cgr_arbiter = get_cgr_bibe_esm_arbiter()
        if cgr_arbiter is not None and len(comb) >= 2:
            comb, _cgr_feats = cgr_arbiter.score_pool(
                pathways,
                comb,
                init_sub_frags,
                reagent_smiles_str=reagent_smiles_str,
                parsed_cond_json=parsed_cond_json,
                elec_ok=elec_ok,
                top_k_arbitrate=6,
            )
    except Exception:
        pass

    # Close-Margin Teacher-Forced L5 PMI & Charged-Input Regime Arbitrator
    try:
        from .tf_pmi_arbiter import get_tf_pmi_arbiter

        tf_pmi_arbiter = get_tf_pmi_arbiter()
        if tf_pmi_arbiter is not None and len(comb) >= 2:
            comb = tf_pmi_arbiter.score_pool(
                pathways,
                comb,
                init_sub_frags,
                init_all_frags,
                reagent_smiles_str=reagent_smiles_str,
                elec_ok=elec_ok,
            )
    except Exception:
        pass

    order, decisions, active_flags = route_jev_group(
        comb,
        cal_probs,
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
        bp.mech_plausibility_score = float(mech_reports[idx].composite_plausibility)
        bp.mech_plausibility_breakdown = dict(mech_reports[idx].details)
        bp.routed_family = primary_family
        bp.calibrated_prob = round(float(cal_probs[idx]), 4)
        reordered.append(bp)
    return reordered
