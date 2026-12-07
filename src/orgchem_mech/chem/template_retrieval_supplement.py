"""Tier-1 Template & Retrieval Supplement with Strict RC & Conservation Filtering (#12).

Loads `models/tier1_rc_templates.json` (built strictly from Tier-1 sources with 0
Tier-2/Tier-3 overlap). Used ONLY as a low-priority supplement when L2/L5 are
uncertain, and filters every retrieved transform through:
  1. Reaction-family & reagent-tag matching
  2. Closed-shell octet validity
  3. Unaccounted heavy-element check (no phantom heteroatoms)
  4. Plausible skeleton/heavy-atom change ratio
  5. Reaction-center alignment (`score_candidate_rc_alignment >= 0.35`)
  6. Learned bond-change prior (`predict_bond_change_prior >= 0.30`)
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from .rc_multistep_predictor import predict_bond_change_prior
from .reaction_center_constraints import score_candidate_rc_alignment
from .reaction_family_router import classify_reaction_families
from .rdkit_utils import suppress_rdkit_warnings


_DEFAULT_TPL_PATH = Path(__file__).resolve().parents[3] / "models" / "tier1_rc_templates.json"
_TPL_CACHE: dict[str, Any] | None = None
_TPL_LOADED = False
_RXN_CACHE: dict[str, Any] = {}


def reload_tier1_rc_templates() -> dict[str, Any] | None:
    global _TPL_CACHE, _TPL_LOADED
    _TPL_CACHE = None
    _TPL_LOADED = False
    return get_tier1_rc_templates()


def get_tier1_rc_templates() -> dict[str, Any] | None:
    global _TPL_CACHE, _TPL_LOADED
    if _TPL_LOADED:
        return _TPL_CACHE
    _TPL_LOADED = True
    override = os.environ.get("ORGCHEM_TIER1_TPL_PATH", "").strip()
    path = Path(override) if override else _DEFAULT_TPL_PATH
    if not path.exists():
        _TPL_CACHE = None
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        _TPL_CACHE = data
    except Exception:
        _TPL_CACHE = None
    return _TPL_CACHE


def _get_compiled_rxn(smirks: str) -> Any:
    if smirks not in _RXN_CACHE:
        try:
            _RXN_CACHE[smirks] = AllChem.ReactionFromSmarts(smirks)
        except Exception:
            _RXN_CACHE[smirks] = None
    return _RXN_CACHE[smirks]


def _allowed_elements(init_sub_frags: list[str], parsed_cond_json: dict[str, Any] | None) -> Counter[int]:
    counts: Counter[int] = Counter()
    toks = list(init_sub_frags)
    if isinstance(parsed_cond_json, dict):
        for k in ("active_reagent_smiles", "catalyst_smiles", "workup_smiles"):
            toks.extend(str(x) for x in (parsed_cond_json.get(k) or []) if x)
        for s in parsed_cond_json.get("solvent_smiles") or []:
            if str(s) in ("O", "CO", "CCO", "CC(=O)O"):
                toks.append(str(s))
    for smi in toks:
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is not None:
            for a in m.GetAtoms():
                if a.GetAtomicNum() > 1:
                    counts[a.GetAtomicNum()] += 1
    return counts


def filter_template_product(
    init_sub_frags: list[str],
    prod_smi: str,
    family: str,
    rc_priors: dict[str, Any] | None,
    parsed_cond_json: dict[str, Any] | None,
) -> tuple[bool, float]:
    """Strict structural-change, conservation & reaction-center filter for template proposals."""
    if not prod_smi or not init_sub_frags:
        return False, 0.0
    with suppress_rdkit_warnings():
        pm = Chem.MolFromSmiles(prod_smi)
        sub_mols = [Chem.MolFromSmiles(s) for s in init_sub_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        if pm is None or not sub_mols:
            return False, 0.0

        p_canon = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
        in_canons = {Chem.MolToSmiles(m, isomericSmiles=False, canonical=True) for m in sub_mols}
        if p_canon in in_canons:
            return False, 0.0

        # Closed-shell & no dummy atoms
        for a in pm.GetAtoms():
            if a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() > 0:
                return False, 0.0

        # No phantom heavy elements beyond reactants + active/workup/protic media
        allowed = _allowed_elements(init_sub_frags, parsed_cond_json)
        p_elems = Counter(a.GetAtomicNum() for a in pm.GetAtoms() if a.GetAtomicNum() > 1)
        if any(allowed[z] == 0 for z in p_elems):
            return False, 0.0

        # Heavy-atom plausibility guard (no catastrophic >60% destruction unless deprotection/hydrolysis)
        max_sub_h = max(m.GetNumHeavyAtoms() for m in sub_mols)
        p_h = pm.GetNumHeavyAtoms()
        if max_sub_h >= 6:
            min_ratio = 0.35 if family == "deprotection_hydrolysis" else 0.45
            if p_h < max(2, int(max_sub_h * min_ratio)) or p_h > int(max_sub_h * 1.85) + 4:
                return False, 0.0

        rc_align = score_candidate_rc_alignment(init_sub_frags, p_canon, rc_priors)
        if rc_align < 0.35:
            return False, 0.0

        bond_prior = predict_bond_change_prior(init_sub_frags, p_canon, family, parsed_cond_json)
        if bond_prior < 0.30:
            return False, 0.0

        return True, round(0.55 * rc_align + 0.45 * bond_prior, 4)


def propose_template_supplement_pathways(
    init_sub_frags: list[str],
    effective_reag_str: str = "",
    parsed_cond_json: dict[str, Any] | None = None,
    *,
    family_weights: list[tuple[str, float]] | None = None,
    rc_priors: dict[str, Any] | None = None,
    top_bu_score: float = 9.0,
    max_proposals: int = 3,
    existing_prods: set[str] | None = None,
) -> list[Any]:
    """Retrieve and strictly filter supplemental candidates from Tier-1 template bank."""
    from .elementary_beam_search import BeamSearchPathway, _is_closed_shell_neutral
    from .polar_elementary_engine import ElementaryPolarCandidate

    bank = get_tier1_rc_templates()
    if not bank or not init_sub_frags:
        return []
    templates = bank.get("templates") or []
    if not templates:
        return []

    parsed = parsed_cond_json if isinstance(parsed_cond_json, dict) else {}
    raw_cond = str(parsed.get("raw_conditions") or effective_reag_str or "").strip()
    tags = {str(t).strip().lower() for t in (parsed.get("detected_reagent_tags") or []) if t}
    if family_weights is None:
        family_weights = classify_reaction_families(init_sub_frags, raw_cond, parsed, top_k=3)
    fam_map = dict(family_weights)

    with suppress_rdkit_warnings():
        sub_mols = [Chem.MolFromSmiles(s) for s in init_sub_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        if not sub_mols:
            return []
        main_mol = max(sub_mols, key=lambda m: m.GetNumHeavyAtoms())
        main_smi = Chem.MolToSmiles(main_mol, isomericSmiles=False, canonical=True)
        skip_set = set(existing_prods or ()) | {main_smi}

        # Rank templates by family weight + tag overlap + Tier-1 frequency
        scored_tpls: list[tuple[float, dict[str, Any]]] = []
        for tpl in templates:
            tfam = str(tpl.get("family") or "")
            fw = fam_map.get(tfam, 0.0)
            ttags = set(tpl.get("tags") or [])
            tag_ov = len(tags & ttags)
            if fw <= 0.0 and tag_ov == 0:
                continue
            sc = 1.5 * fw + 0.4 * tag_ov + 0.05 * min(10.0, float(tpl.get("count", 1)))
            scored_tpls.append((sc, tpl))
        scored_tpls.sort(key=lambda x: x[0], reverse=True)

        candidates: dict[str, tuple[float, str, str]] = {}
        for _, tpl in scored_tpls[:30]:
            rxn = _get_compiled_rxn(str(tpl.get("smirks") or ""))
            if rxn is None:
                continue
            try:
                prods_list = rxn.RunReactants((main_mol,))
            except Exception:
                continue
            for prods in prods_list[:2]:
                for pm in prods:
                    try:
                        Chem.SanitizeMol(pm)
                        p_smi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    except Exception:
                        continue
                    if not p_smi or p_smi in skip_set:
                        continue
                    ok, filt_sc = filter_template_product(
                        init_sub_frags, p_smi, str(tpl.get("family") or ""), rc_priors, parsed
                    )
                    if not ok:
                        continue
                    prev = candidates.get(p_smi)
                    if prev is None or filt_sc > prev[0]:
                        candidates[p_smi] = (filt_sc, str(tpl.get("family") or ""), str(tpl.get("smirks") or ""))
                if len(candidates) >= max_proposals * 2:
                    break
            if len(candidates) >= max_proposals * 2:
                break

        ranked = sorted(candidates.items(), key=lambda kv: kv[1][0], reverse=True)[:max_proposals]
        rct_all = ".".join(init_sub_frags)
        out: list[Any] = []
        for idx, (p_smi, (filt_sc, fam, _smirks)) in enumerate(ranked, start=1):
            step = ElementaryPolarCandidate(
                step_type="tier1_rc_template_supp",
                name_zh=f"Tier-1 反应中心模板补充 ({fam})",
                name_en=f"Tier-1 RC Template Supplement ({fam})",
                score=round(7.1 + 1.8 * filt_sc, 4),
                reactant_smiles=main_smi,
                major_product_smiles=p_smi,
                all_product_smiles=p_smi,
                rationale_zh=f"Tier-1 模板库补充候选，已通过反应中心对齐与守恒校验（{filt_sc:.2f}）。",
            )
            out.append(
                BeamSearchPathway(
                    pathway_id=f"tpl_supp_{fam}_{idx}",
                    reactant_smiles=rct_all,
                    major_product_smiles=p_smi,
                    all_product_smiles=p_smi,
                    total_score=round(top_bu_score - 0.55 + 0.90 * filt_sc - 0.10 * (idx - 1), 4),
                    depth=1,
                    steps=[step],
                    is_closed_shell_neutral=_is_closed_shell_neutral(p_smi),
                    aromaticity_gain=0,
                    charge_neutralized=0,
                    rationale_zh=f"Tier-1 反应中心模板补充 [{fam}]（对齐分 {filt_sc:.2f}）。",
                    bu_raw_score=top_bu_score - 0.75,
                    bu_rank=-1,
                    is_macro_only=True,
                )
            )
        return out
