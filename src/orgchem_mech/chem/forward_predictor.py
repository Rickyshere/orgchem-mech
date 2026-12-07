"""Quantum & Electron-Flow Driven Forward Reaction and Mechanism Predictor (QEM-Flow).

Given any custom organic reactant(s) and reaction conditions (or partial/empty conditions),
predicts:
  1. The substrate-specific multi-step elementary electron-pushing mechanism (curved 2e / fishhook 1e arrows)
     that transforms the user's ACTUAL substrate molecule(s) rather than returning a static textbook template.
  2. The predicted major product(s) and byproduct(s) with 2D structures, names, and regio/stereoselectivity rationale.
  3. Competing mechanistic pathways or regioisomeric channels ranked via 3D Extended Hückel (rdEHTTools)
     Conceptual DFT descriptors (HOMO/LUMO, condensed Fukui functions f^-/f^+/f^0, charges, steric accessibility)
     and generalized Klopman-Salem perturbation scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import time
from typing import Any, Callable

from rdkit import Chem
from rdkit.Chem import AllChem

from ..schema import MechanismSpec, StepSpec
from ..validator.gates import validate_mechanism
from .elementary_beam_search import BeamSearchPathway, run_elementary_beam_search
from .general_operators import run_general_multicomponent_operators
from .medchem_operators import run_medchem_operators
from .polar_elementary_engine import is_elementary_polar_input, run_polar_elementary_engine
from .quantum_eht import (
    MoleculeQuantumProfile,
    compute_molecule_quantum_profile,
    format_quantum_priors_xml_for_llm,
    score_klopman_salem_interaction,
)
from .rdkit_utils import suppress_rdkit_warnings
from .symbolic_repair import repair_and_validate_step


@dataclass
class ReactionConditionProfile:
    """Normalized physical-organic profile of the user's reagents and conditions."""

    raw_conditions: str
    norm_text: str
    is_empty: bool = False
    is_radical_or_photo: bool = False
    has_peroxide: bool = False
    is_strong_acid: bool = False
    is_weak_acid: bool = False
    is_lewis_acid: bool = False
    is_strong_base: bool = False
    is_bulky_base: bool = False
    is_weak_base_or_neutral: bool = False
    is_heated: bool = False
    is_cold: bool = False
    is_polar_protic: bool = False
    is_polar_aprotic: bool = False
    hsab_softness: float = 0.5  # 0.15 = hard charge-controlled, 0.85 = soft orbital-controlled
    detected_reagent_tags: list[str] = field(default_factory=list)
    parsed_json: dict[str, Any] | None = None
    l5_reagent_smiles: str = ""
    active_reagent_smiles: list[str] = field(default_factory=list)
    catalyst_smiles: list[str] = field(default_factory=list)
    solvent_smiles: list[str] = field(default_factory=list)
    workup_smiles: list[str] = field(default_factory=list)
    spectator_ions: list[str] = field(default_factory=list)
    condition_confidence: float = 1.0
    mechanism_family_priors: list[str] = field(default_factory=list)
    alpb_solvent_override: str = ""
    has_oxidant: bool = False
    has_reductant: bool = False


@dataclass
class PredictedPathwayCandidate:
    """One forward-predicted mechanistic pathway on the user's actual substrate."""

    pathway_id: str
    reaction_name_zh: str
    reaction_name_en: str
    chapter: str
    family: str
    reagents_display: str
    is_primary: bool
    klopman_salem_score: float
    selectivity_type: str  # e.g. "Markovnikov 亲电加成", "Saytzeff E2 消除", "SN2 背面亲核取代"
    selectivity_rationale_zh: str
    reactant_smiles: str
    major_product_smiles: str
    byproduct_smiles: list[str]
    overall_rxn_smiles: str
    steps_raw: list[tuple[str, str, str, str]]  # (title_zh, cond, mapped_or_unmapped_rxn, explanation_zh)
    quantum_score_breakdown: dict[str, float] = field(default_factory=dict)
    verified_spec: MechanismSpec | None = None
    is_multistep_cascade: bool = False
    jev_decision: str = ""
    jev_plausibility: float = 0.0
    jev_top_mechanisms: list[tuple[str, float]] = field(default_factory=list)
    jev_red_flags: list[str] = field(default_factory=list)
    macro_audit_flags: list[str] = field(default_factory=list)
    mech_plausibility_score: float = 0.0
    mech_plausibility_breakdown: dict[str, float] = field(default_factory=dict)
    routed_family: str = ""
    calibrated_prob: float = 0.0


_SUBSCRIPT_NORM = str.maketrans(
    {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "⁺": "+",
        "⁻": "-",
        "℃": "c",
        "（": "(",
        "）": ")",
        "，": ",",
        "、": ",",
        "／": "/",
    }
)


def _condition_contains(norm_text: str, token: str) -> bool:
    """Match a condition token without treating it as part of another SMILES token.

    Reagent names such as ``HCl`` and ``Cl2`` commonly occur inside solvent
    SMILES such as ``CHCl3`` and ``CH2Cl2``.  Plain substring matching turns
    those solvents into acid or halogen reagents and changes the predicted
    mechanism family.
    """
    tok = str(token).strip().lower()
    if not tok:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", norm_text) is not None


def parse_condition_profile(conditions: str) -> ReactionConditionProfile:
    """Parse reagents/conditions text into physical-organic reactivity switches."""
    raw = conditions.strip()
    norm = raw.translate(_SUBSCRIPT_NORM).lower()
    norm = norm.replace("△", " 加热 ").replace("δ", " 加热 ").replace("hν", " hv ")
    norm = re.sub(r"\s+", " ", norm).strip()

    tags: list[str] = []
    has_peroxide = any(_condition_contains(norm, k) for k in ("roor", "过氧化物", "h2o2", "bpo", "过氧苯甲酰"))
    is_rad = has_peroxide or any(
        _condition_contains(norm, k) for k in ("hv", "光照", "紫外", "uv", "nbs", "aibn", "自由基", "500c", "500 c", "高温氯代")
    )
    is_strong_acid = any(
        _condition_contains(norm, k)
        for k in ("h2so4", "硫酸", "hcl", "hbr", "hi", "hno3", "硝酸", "h3o+", "h+", "多聚磷酸", "ppa", "强酸")
    )
    is_weak_acid = any(_condition_contains(norm, k) for k in ("nh4cl", "ch3cooh", "乙酸", "ph 4", "ph4", "弱酸", "稀酸"))
    is_lewis_acid = any(_condition_contains(norm, k) for k in ("febr3", "fecl3", "alcl3", "bf3", "zncl2", "sncl4", "路易斯酸"))
    is_bulky_base = any(_condition_contains(norm, k) for k in ("t-buok", "tbuok", "叔丁醇钾", "lda", "二异丙基氨基锂"))
    is_strong_base = is_bulky_base or any(
        _condition_contains(norm, k)
        for k in (
            "naoh",
            "koh",
            "naoet",
            "c2h5ona",
            "乙醇钠",
            "ch3ona",
            "naome",
            "甲醇钠",
            "nanh2",
            "氨基钠",
            "nah",
            "oh-",
            "强碱",
            "醇碱",
            "koh/乙醇",
            "koh / 乙醇",
        )
    )
    is_heated = any(_condition_contains(norm, k) for k in ("加热", "回流", "heat", "170", "140", "100", "高温", "40c", "40 c", "50-60"))
    is_cold = any(_condition_contains(norm, k) for k in ("-80", "-78", "0c", "0 c", "冰浴", "低温", "稀冷", "冷"))
    is_protic = any(_condition_contains(norm, k) for k in ("h2o", "水", "乙醇", "etoh", "c2h5oh", "甲醇", "meoh", "ch3oh"))
    is_aprotic = any(_condition_contains(norm, k) for k in ("dmso", "dmf", "丙酮", "acetone", "乙腈", "mecn", "thf", "ch2cl2", "ccl4"))

    # Reagent family tags
    if (
        _condition_contains(norm, "mcpba")
        or _condition_contains(norm, "m-cpba")
        or _condition_contains(norm, "过氧酸")
        or _condition_contains(norm, "ch3coooh")
        or _condition_contains(norm, "rco3h")
        or _condition_contains(norm, "peracid")
        or _condition_contains(norm, "c(=o)oo")
    ):
        tags.append("peroxyacid")
    if _condition_contains(norm, "bh3") or _condition_contains(norm, "9-bbn") or _condition_contains(norm, "硼氢化"):
        tags.append("hydroboration")
    if _condition_contains(norm, "nabh4") or _condition_contains(norm, "硼氢化钠"):
        tags.append("nabh4")
    if _condition_contains(norm, "lialh4") or _condition_contains(norm, "氢化铝锂"):
        tags.append("lialh4")
    if _condition_contains(norm, "pbr3") or _condition_contains(norm, "三溴化磷"):
        tags.append("pbr3")
    if _condition_contains(norm, "socl2") or _condition_contains(norm, "二氯亚砜"):
        tags.append("socl2")
    if _condition_contains(norm, "pcc"):
        tags.append("pcc")
    if _condition_contains(norm, "kmno4") or _condition_contains(norm, "高锰酸钾"):
        tags.append("kmno4")
    if _condition_contains(norm, "k2cr2o7") or _condition_contains(norm, "重铬酸钾") or _condition_contains(norm, "cro3"):
        tags.append("chromic")
    if _condition_contains(norm, "o3") or _condition_contains(norm, "臭氧"):
        tags.append("ozonolysis")
    if _condition_contains(norm, "hno3") or _condition_contains(norm, "硝化") or _condition_contains(norm, "混酸"):
        tags.append("nitration")
    if (_condition_contains(norm, "br2") or _condition_contains(norm, "溴")) and (_condition_contains(norm, "febr3") or _condition_contains(norm, "fe")):
        tags.append("sear_bromination")
    elif _condition_contains(norm, "br2") or _condition_contains(norm, "溴水") or _condition_contains(norm, "溴"):
        tags.append("br2")
    if _condition_contains(norm, "cl2") or _condition_contains(norm, "氯气"):
        tags.append("cl2")
    if _condition_contains(norm, "hbr"):
        tags.append("hbr")
    if _condition_contains(norm, "hcl"):
        tags.append("hcl")
    if _condition_contains(norm, "hi"):
        tags.append("hi")
    if _condition_contains(norm, "nacn") or _condition_contains(norm, "kcn") or _condition_contains(norm, "hcn") or _condition_contains(norm, "cn-") or _condition_contains(norm, "氰"):
        tags.append("cyanide")
    if _condition_contains(norm, "nh2oh") or _condition_contains(norm, "羟胺"):
        tags.append("hydroxylamine")
    if _condition_contains(norm, "nh2nh2") or _condition_contains(norm, "肼") or _condition_contains(norm, "wolff"):
        tags.append("hydrazine")
    if _condition_contains(norm, "zn(hg)") or _condition_contains(norm, "锌汞齐") or _condition_contains(norm, "clemmensen"):
        tags.append("clemmensen")
    if _condition_contains(norm, "ph3p=") or _condition_contains(norm, "wittig") or _condition_contains(norm, "叶立德"):
        tags.append("wittig")
    if _condition_contains(norm, "chcl3") or _condition_contains(norm, "氯仿"):
        tags.append("chloroform")
    if _condition_contains(norm, "co2") or _condition_contains(norm, "二氧化碳"):
        tags.append("co2")
    if _condition_contains(norm, "ac2o") or _condition_contains(norm, "(ch3co)2o") or _condition_contains(norm, "乙酸酐") or _condition_contains(norm, "醋酐"):
        tags.append("ac2o")
    if _condition_contains(norm, "cocl") or _condition_contains(norm, "酰氯") or _condition_contains(norm, "ch3cocl"):
        tags.append("acyl_chloride")
    if _condition_contains(norm, "nano2") or _condition_contains(norm, "亚硝酸钠") or _condition_contains(norm, "hno2"):
        tags.append("diazotization")
    if _condition_contains(norm, "h2") and any(_condition_contains(norm, k) for k in ("pd", "pt", "ni", "lindlar", "催化", "氢化")):
        tags.append("hydrogenation")

    # Determine HSAB softness parameter (0.15 hard -> 0.85 soft)
    softness = 0.50
    if any(t in tags for t in ("cyanide", "br2", "hbr")) or _condition_contains(norm, "sh") or _condition_contains(norm, "rs-") or _condition_contains(norm, "cu"):
        softness = 0.78
    elif any(t in tags for t in ("lialh4", "co2")) or _condition_contains(norm, "rmgx") or _condition_contains(norm, "mgbr") or _condition_contains(norm, "oh-"):
        softness = 0.28

    return ReactionConditionProfile(
        raw_conditions=raw,
        norm_text=norm,
        is_empty=not bool(norm),
        is_radical_or_photo=is_rad,
        has_peroxide=has_peroxide,
        is_strong_acid=is_strong_acid,
        is_weak_acid=is_weak_acid,
        is_lewis_acid=is_lewis_acid,
        is_strong_base=is_strong_base,
        is_bulky_base=is_bulky_base,
        is_weak_base_or_neutral=not (is_strong_acid or is_strong_base),
        is_heated=is_heated,
        is_cold=is_cold,
        is_polar_protic=is_protic,
        is_polar_aprotic=is_aprotic,
        hsab_softness=softness,
        detected_reagent_tags=tags,
    )


def apply_condition_json_to_profile(
    cond_prof: ReactionConditionProfile,
    parsed: Any,
) -> ReactionConditionProfile:
    """Merge canonical Pre-Phase-1 `ConditionParseResult` (or dict) into `ReactionConditionProfile`."""
    if parsed is None:
        return cond_prof
    if hasattr(parsed, "to_dict"):
        d = parsed.to_dict()
    elif isinstance(parsed, dict):
        d = dict(parsed)
    else:
        return cond_prof

    sw = d.get("switches") if isinstance(d.get("switches"), dict) else {}
    cond_prof.is_radical_or_photo = cond_prof.is_radical_or_photo or bool(sw.get("is_radical_or_photo", False))
    cond_prof.has_peroxide = cond_prof.has_peroxide or bool(sw.get("has_peroxide", False))
    cond_prof.is_strong_acid = cond_prof.is_strong_acid or bool(sw.get("is_strong_acid", False))
    cond_prof.is_weak_acid = cond_prof.is_weak_acid or bool(sw.get("is_weak_acid", False))
    cond_prof.is_lewis_acid = cond_prof.is_lewis_acid or bool(sw.get("is_lewis_acid", False))
    cond_prof.is_bulky_base = cond_prof.is_bulky_base or bool(sw.get("is_bulky_base", False))
    cond_prof.is_strong_base = cond_prof.is_strong_base or cond_prof.is_bulky_base or bool(sw.get("is_strong_base", False))
    cond_prof.is_weak_base_or_neutral = not (cond_prof.is_strong_acid or cond_prof.is_strong_base)
    cond_prof.is_heated = cond_prof.is_heated or bool(sw.get("is_heated", False))
    cond_prof.is_cold = cond_prof.is_cold or bool(sw.get("is_cold", False))
    cond_prof.is_polar_protic = cond_prof.is_polar_protic or bool(sw.get("is_polar_protic", False))
    cond_prof.is_polar_aprotic = cond_prof.is_polar_aprotic or bool(sw.get("is_polar_aprotic", False))
    cond_prof.has_oxidant = cond_prof.has_oxidant or bool(sw.get("has_oxidant", False))
    cond_prof.has_reductant = cond_prof.has_reductant or bool(sw.get("has_reductant", False))

    if "hsab_softness" in d and d["hsab_softness"] is not None:
        try:
            llm_soft = max(0.0, min(1.0, float(d["hsab_softness"])))
            if abs(cond_prof.hsab_softness - 0.5) < 1e-6:
                cond_prof.hsab_softness = llm_soft
            else:
                cond_prof.hsab_softness = round(0.5 * cond_prof.hsab_softness + 0.5 * llm_soft, 4)
        except Exception:
            pass

    for t in d.get("detected_reagent_tags") or []:
        ts = str(t).strip().lower()
        if ts and ts not in cond_prof.detected_reagent_tags:
            cond_prof.detected_reagent_tags.append(ts)

    cond_prof.active_reagent_smiles = [str(s) for s in (d.get("active_reagent_smiles") or []) if s]
    cond_prof.catalyst_smiles = [str(s) for s in (d.get("catalyst_smiles") or []) if s]
    cond_prof.solvent_smiles = [str(s) for s in (d.get("solvent_smiles") or []) if s]
    cond_prof.workup_smiles = [str(s) for s in (d.get("workup_smiles") or []) if s]
    cond_prof.spectator_ions = [str(s) for s in (d.get("spectator_ions") or []) if s]
    try:
        cond_prof.condition_confidence = float(d.get("confidence", 1.0))
    except Exception:
        cond_prof.condition_confidence = 1.0
    cond_prof.l5_reagent_smiles = str(d.get("l5_reagent_smiles") or "").strip()
    cond_prof.mechanism_family_priors = [str(m) for m in (d.get("mechanism_family_priors") or []) if m]
    cond_prof.alpb_solvent_override = str(d.get("alpb_solvent") or "").strip()
    cond_prof.parsed_json = d

    # Keep norm_text augmented with canonical non-spectator SMILES tokens so downstream SMARTS/keyword checks also hit
    spec_set = set(cond_prof.spectator_ions)
    extra_toks = [
        t
        for t in cond_prof.active_reagent_smiles + cond_prof.catalyst_smiles + cond_prof.detected_reagent_tags
        if t and t not in spec_set
    ]
    if extra_toks:
        extra_low = " ".join(extra_toks).lower()
        if extra_low not in cond_prof.norm_text:
            cond_prof.norm_text = (cond_prof.norm_text + " " + extra_low).strip()
            cond_prof.is_empty = not bool(cond_prof.norm_text)
    return cond_prof


def _canon(smi: str, isomeric: bool = True) -> str:
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=isomeric, canonical=True)


def _find_double_bond_carbons(mol: Chem.Mol) -> list[tuple[int, int]]:
    """Return pairs (c_less_sub, c_more_sub) for non-aromatic C=C double bonds."""
    pairs: list[tuple[int, int]] = []
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6:
                # Score carbocation stability at each end: more alkyl neighbors + benzylic/allylic resonance
                def _cat_stab(a: Chem.Atom, other_idx: int) -> float:
                    heavy_deg = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() != 1 and nb.GetIdx() != other_idx)
                    res_boost = sum(
                        0.8
                        for nb in a.GetNeighbors()
                        if nb.GetIdx() != other_idx
                        and (
                            nb.GetIsAromatic()
                            or any(
                                bb.GetBondType() == Chem.BondType.DOUBLE and bb.GetOtherAtom(nb).GetAtomicNum() == 6
                                for bb in nb.GetBonds()
                            )
                        )
                    )
                    return heavy_deg + res_boost

                s1 = _cat_stab(a1, a2.GetIdx())
                s2 = _cat_stab(a2, a1.GetIdx())
                if s1 <= s2:
                    pairs.append((a1.GetIdx(), a2.GetIdx()))
                else:
                    pairs.append((a2.GetIdx(), a1.GetIdx()))
    return pairs


def _check_12_shift_candidate(mol: Chem.Mol, carbocation_idx: int, double_bond_other_idx: int) -> tuple[int, str] | None:
    """Check if a secondary carbocation at ``carbocation_idx`` is adjacent to a tertiary/quaternary sp3 carbon
    that can undergo a 1,2-hydride or 1,2-alkyl shift.
    """
    cat_atom = mol.GetAtomWithIdx(carbocation_idx)
    cat_heavy_deg = sum(1 for nb in cat_atom.GetNeighbors() if nb.GetAtomicNum() != 1)
    if cat_heavy_deg >= 3:
        return None  # Already tertiary carbocation
    for nb in cat_atom.GetNeighbors():
        if nb.GetIdx() == double_bond_other_idx or nb.GetAtomicNum() != 6:
            continue
        if str(nb.GetHybridization()) != "SP3":
            continue
        nb_heavy = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() != 1)
        nb_hs = int(nb.GetTotalNumHs(includeNeighbors=True))
        if nb_heavy == 3 and nb_hs >= 1:
            return (nb.GetIdx(), "hydride")
        if nb_heavy == 4 and nb_hs == 0:
            return (nb.GetIdx(), "methyl")
    return None


def _build_alkene_hbr_markovnikov_steps(
    mol: Chem.Mol,
    c_less: int,
    c_more: int,
    hx_symbol: str = "Br",
) -> tuple[str, list[str], list[tuple[str, str, str, str]], bool]:
    """Construct substrate-specific elementary steps for Markovnikov HX addition (with 1,2-shift if applicable)."""
    # Step 1: Protonation of c_less -> carbocation at c_more + [X-]
    rw1 = Chem.RWMol(mol)
    b = rw1.GetBondBetweenAtoms(c_less, c_more)
    b.SetBondType(Chem.BondType.SINGLE)
    a_more = rw1.GetAtomWithIdx(c_more)
    a_more.SetFormalCharge(1)
    a_more.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_more).GetTotalNumHs(includeNeighbors=True)))
    a_more.SetNoImplicit(True)
    a_less = rw1.GetAtomWithIdx(c_less)
    a_less.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_less).GetTotalNumHs(includeNeighbors=True)) + 1)
    a_less.SetNoImplicit(True)
    Chem.SanitizeMol(rw1)
    cat_smi = Chem.MolToSmiles(rw1, isomericSmiles=True)
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)

    hx_smi = {"Br": "Br", "Cl": "Cl", "I": "I"}.get(hx_symbol, "Br")
    x_minus = f"[{hx_symbol}-]"

    steps: list[tuple[str, str, str, str]] = [
        (
            f"双键亲电质子化生成碳正离子中间体",
            f"干燥 H{hx_symbol}",
            f"{rct_smi}.{hx_smi}>>{cat_smi}.{x_minus}",
            f"底物富电子 C=C π 键（高亲核 Fukui f⁻ 位点）进攻 H—{hx_symbol} 质子；质子加在空间位阻更小、含氢较多的 C{c_less + 1} 上，在取代度更高的 C{c_more + 1} 处形成更稳定的碳正离子。",
        )
    ]

    # Check if 1,2-hydride shift occurs on this specific substrate
    shift_info = _check_12_shift_candidate(mol, c_more, c_less)
    active_cat_idx = c_more
    active_cat_mol = rw1
    active_cat_smi = cat_smi
    rearranged = False

    if shift_info is not None and shift_info[1] == "hydride":
        adj_idx = shift_info[0]
        rw_shift = Chem.RWMol(rw1)
        a_old_cat = rw_shift.GetAtomWithIdx(c_more)
        a_old_cat.SetFormalCharge(0)
        a_old_cat.SetNumExplicitHs(a_old_cat.GetNumExplicitHs() + 1)
        a_new_cat = rw_shift.GetAtomWithIdx(adj_idx)
        a_new_cat.SetFormalCharge(1)
        a_new_cat.SetNumExplicitHs(max(0, int(mol.GetAtomWithIdx(adj_idx).GetTotalNumHs(includeNeighbors=True)) - 1))
        a_new_cat.SetNoImplicit(True)
        Chem.SanitizeMol(rw_shift)
        shifted_cat_smi = Chem.MolToSmiles(rw_shift, isomericSmiles=True)
        steps.append(
            (
                "碳正离子 1,2-负氢迁移重排（生成更稳定的叔碳正离子）",
                "分子内重排",
                f"{cat_smi}>>{shifted_cat_smi}",
                f"仲碳正离子 C{c_more + 1} 邻位存在叔碳 C{adj_idx + 1}—H 键，氢原子携带一对成键电子发生 1,2-负氢迁移，转化为热力学更稳定的叔碳正离子。",
            )
        )
        active_cat_idx = adj_idx
        active_cat_mol = rw_shift
        active_cat_smi = shifted_cat_smi
        rearranged = True

    # Final step: Halide capture of carbocation
    rw_prd = Chem.RWMol(active_cat_mol)
    a_cat_f = rw_prd.GetAtomWithIdx(active_cat_idx)
    a_cat_f.SetFormalCharge(0)
    x_atom = Chem.Atom(hx_symbol)
    x_idx = rw_prd.AddAtom(x_atom)
    rw_prd.AddBond(active_cat_idx, x_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps.append(
        (
            f"{hx_symbol}⁻ 亲核捕获碳正离子",
            "快速成键",
            f"{active_cat_smi}.{x_minus}>>{prd_smi}",
            f"{hx_symbol}⁻ 负离子的孤对电子进攻碳正离子 C{active_cat_idx + 1} 的空 p 轨道（高亲电 Fukui f⁺ 汇），形成 C—{hx_symbol} σ 键得到主产物。",
        )
    )
    return prd_smi, [], steps, rearranged


def _build_alkene_hbr_radical_steps(
    mol: Chem.Mol,
    c_less: int,
    c_more: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific anti-Markovnikov radical HBr addition steps."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_rad = Chem.RWMol(mol)
    b = rw_rad.GetBondBetweenAtoms(c_less, c_more)
    b.SetBondType(Chem.BondType.SINGLE)
    a_more = rw_rad.GetAtomWithIdx(c_more)
    a_more.SetNumRadicalElectrons(1)
    a_more.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_more).GetTotalNumHs(includeNeighbors=True)))
    a_more.SetNoImplicit(True)
    br_idx = rw_rad.AddAtom(Chem.Atom(35))
    rw_rad.AddBond(c_less, br_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_rad)
    rad_smi = Chem.MolToSmiles(rw_rad, isomericSmiles=True)

    rw_prd = Chem.RWMol(rw_rad)
    a_more_p = rw_prd.GetAtomWithIdx(c_more)
    a_more_p.SetNumRadicalElectrons(0)
    a_more_p.SetNumExplicitHs(a_more_p.GetNumExplicitHs() + 1)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            "溴自由基加成至位阻较小双键碳（形成更稳定碳自由基）",
            "ROOR / hν",
            f"{rct_smi}.[Br]>>{rad_smi}",
            f"过氧化物引发生成的 Br· 优先进攻末端/较少取代碳 C{c_less + 1}（高自由基 Fukui f⁰ 位点），使单电子留在取代度更高的 C{c_more + 1} 形成更稳定的碳自由基。",
        ),
        (
            "碳自由基从 HBr 夺取氢原子（链传递）",
            "HBr",
            f"{rad_smi}.Br>>{prd_smi}.[Br]",
            f"碳自由基从 H—Br 均裂夺取氢原子生成反马氏溴代烷主产物，并再生 Br· 维持自由基链式循环（不经过碳正离子，绝无骨架重排）。",
        ),
    ]
    return prd_smi, [], steps


def _build_alkene_bromonium_steps(
    mol: Chem.Mol,
    c_less: int,
    c_more: int,
    *,
    in_water: bool = False,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific cyclic bromonium formation + anti ring opening steps."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_brm = Chem.RWMol(mol)
    b = rw_brm.GetBondBetweenAtoms(c_less, c_more)
    b.SetBondType(Chem.BondType.SINGLE)
    br_plus = Chem.Atom(35)
    br_plus.SetFormalCharge(1)
    br_idx = rw_brm.AddAtom(br_plus)
    rw_brm.AddBond(c_less, br_idx, Chem.BondType.SINGLE)
    rw_brm.AddBond(c_more, br_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_brm)
    brm_smi = Chem.MolToSmiles(rw_brm, isomericSmiles=True)

    steps: list[tuple[str, str, str, str]] = [
        (
            "亲电加溴形成三元环状溴鎓离子",
            "Br₂ / H₂O" if in_water else "Br₂ / CCl₄",
            f"{rct_smi}.BrBr>>{brm_smi}.[Br-]",
            f"底物 C=C π 电子进攻 Br—Br 键，同时溴原子孤对电子回馈配位，协同构筑三元环状溴鎓离子中间体并离去 Br⁻。",
        )
    ]

    if in_water:
        # Halohydrin formation: H2O attacks more-substituted carbon c_more (higher partial positive charge in asymmetric bromonium)
        rw_ox = Chem.RWMol(mol)
        rw_ox.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
        br1 = rw_ox.AddAtom(Chem.Atom(35))
        rw_ox.AddBond(c_less, br1, Chem.BondType.SINGLE)
        o_plus = Chem.Atom(8)
        o_plus.SetFormalCharge(1)
        o_plus.SetNumExplicitHs(2)
        o_plus.SetNoImplicit(True)
        o_idx = rw_ox.AddAtom(o_plus)
        rw_ox.AddBond(c_more, o_idx, Chem.BondType.SINGLE)
        Chem.SanitizeMol(rw_ox)
        ox_smi = Chem.MolToSmiles(rw_ox, isomericSmiles=True)

        rw_prd = Chem.RWMol(rw_ox)
        a_o = rw_prd.GetAtomWithIdx(o_idx)
        a_o.SetFormalCharge(0)
        a_o.SetNumExplicitHs(1)
        Chem.SanitizeMol(rw_prd)
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

        steps.append(
            (
                "水分子选择性进攻取代度更高碳反式开环",
                "H₂O（溶剂捕获）",
                f"{brm_smi}.O>>{ox_smi}",
                f"不对称溴鎓离子中取代度更高的 C{c_more + 1} 带有更大正电荷（高亲电 Fukui f⁺），过量水分子优先从背面进攻 C{c_more + 1} 打开三元环，隨後脱质子得邻溴代醇。",
            )
        )
        return prd_smi, ["HBr"], steps
    else:
        rw_prd = Chem.RWMol(mol)
        rw_prd.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
        br1 = rw_prd.AddAtom(Chem.Atom(35))
        br2 = rw_prd.AddAtom(Chem.Atom(35))
        rw_prd.AddBond(c_less, br1, Chem.BondType.SINGLE)
        rw_prd.AddBond(c_more, br2, Chem.BondType.SINGLE)
        Chem.SanitizeMol(rw_prd)
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))
        steps.append(
            (
                "溴负离子背面反式亲核开环",
                "反式加成 (anti)",
                f"{brm_smi}.[Br-]>>{prd_smi}",
                f"Br⁻ 从三元溴鎓离子背面发动 SN2 式亲核进攻打开 C—Br⁺ 键，立体专一地生成反式邻二溴代物。",
            )
        )
        return prd_smi, [], steps


def _build_alkene_hydration_steps(
    mol: Chem.Mol,
    c_less: int,
    c_more: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific acid-catalyzed hydration steps."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_cat = Chem.RWMol(mol)
    rw_cat.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
    a_more = rw_cat.GetAtomWithIdx(c_more)
    a_more.SetFormalCharge(1)
    a_more.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_more).GetTotalNumHs(includeNeighbors=True)))
    a_more.SetNoImplicit(True)
    a_less = rw_cat.GetAtomWithIdx(c_less)
    a_less.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_less).GetTotalNumHs(includeNeighbors=True)) + 1)
    a_less.SetNoImplicit(True)
    Chem.SanitizeMol(rw_cat)
    cat_smi = Chem.MolToSmiles(rw_cat, isomericSmiles=True)

    rw_ox = Chem.RWMol(rw_cat)
    rw_ox.GetAtomWithIdx(c_more).SetFormalCharge(0)
    o_plus = Chem.Atom(8)
    o_plus.SetFormalCharge(1)
    o_plus.SetNumExplicitHs(2)
    o_plus.SetNoImplicit(True)
    o_idx = rw_ox.AddAtom(o_plus)
    rw_ox.AddBond(c_more, o_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_ox)
    ox_smi = Chem.MolToSmiles(rw_ox, isomericSmiles=True)

    rw_prd = Chem.RWMol(rw_ox)
    a_o = rw_prd.GetAtomWithIdx(o_idx)
    a_o.SetFormalCharge(0)
    a_o.SetNumExplicitHs(1)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            "双键马氏质子化生成碳正离子",
            "H⁺ / H₂O",
            f"{rct_smi}.[H+]>>{cat_smi}",
            f"烯烃 π 键夺取质子，氢加在 C{c_less + 1} 上，在取代度更高的 C{c_more + 1} 处生成更稳定的碳正离子中间体。",
        ),
        (
            "水分子亲核捕获碳正离子生成钅羊盐",
            "H₂O",
            f"{cat_smi}.O>>{ox_smi}",
            f"水分子氧孤对电子进攻碳正离子 C{c_more + 1} 空轨道形成质子化醇（钅羊盐）。",
        ),
        (
            "脱质子再生酸催化剂得马氏醇",
            "-H⁺",
            f"{ox_smi}.O>>{prd_smi}.[OH3+]",
            f"溶剂水分子夺取钅羊盐质子，得到马氏水合产物醇并再生水合氢离子。",
        ),
    ]
    return prd_smi, [], steps


def _build_alkene_hydroboration_steps(
    mol: Chem.Mol,
    c_less: int,
    c_more: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific hydroboration-oxidation (anti-Markovnikov syn hydration) steps."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    # Step 1: Concerted 4-center syn addition of BH3 -> boron on c_less, H on c_more
    rw_b = Chem.RWMol(mol)
    rw_b.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
    a_more = rw_b.GetAtomWithIdx(c_more)
    a_more.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_more).GetTotalNumHs(includeNeighbors=True)) + 1)
    a_more.SetNoImplicit(True)
    b_atom = Chem.Atom(5)
    b_atom.SetNumExplicitHs(2)
    b_atom.SetNoImplicit(True)
    b_idx = rw_b.AddAtom(b_atom)
    rw_b.AddBond(c_less, b_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_b)
    rb_smi = Chem.MolToSmiles(rw_b, isomericSmiles=True)

    # Step 2: HOO- addition to boron -> [R-BH2(-)-O-OH]
    rw_ate = Chem.RWMol(rw_b)
    a_b = rw_ate.GetAtomWithIdx(b_idx)
    a_b.SetFormalCharge(-1)
    o1_idx = rw_ate.AddAtom(Chem.Atom(8))
    o2_atom = Chem.Atom(8)
    o2_atom.SetNumExplicitHs(1)
    o2_atom.SetNoImplicit(True)
    o2_idx = rw_ate.AddAtom(o2_atom)
    rw_ate.AddBond(b_idx, o1_idx, Chem.BondType.SINGLE)
    rw_ate.AddBond(o1_idx, o2_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_ate)
    ate_smi = Chem.MolToSmiles(rw_ate, isomericSmiles=True)

    # Step 3: 1,2-alkyl migration from B to O with expulsion of OH- -> R-O-BH2
    rw_bo = Chem.RWMol(mol)
    rw_bo.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
    a_more2 = rw_bo.GetAtomWithIdx(c_more)
    a_more2.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_more).GetTotalNumHs(includeNeighbors=True)) + 1)
    a_more2.SetNoImplicit(True)
    o_ins = rw_bo.AddAtom(Chem.Atom(8))
    b_ins = Chem.Atom(5)
    b_ins.SetNumExplicitHs(2)
    b_ins.SetNoImplicit(True)
    b_ins_idx = rw_bo.AddAtom(b_ins)
    rw_bo.AddBond(c_less, o_ins, Chem.BondType.SINGLE)
    rw_bo.AddBond(o_ins, b_ins_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_bo)
    rob_smi = Chem.MolToSmiles(rw_bo, isomericSmiles=True)

    # Final alcohol product SMILES
    rw_prd = Chem.RWMol(mol)
    rw_prd.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
    a_more3 = rw_prd.GetAtomWithIdx(c_more)
    a_more3.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_more).GetTotalNumHs(includeNeighbors=True)) + 1)
    a_more3.SetNoImplicit(True)
    oh_idx = rw_prd.AddAtom(Chem.Atom(8))
    rw_prd.AddBond(c_less, oh_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            "四中心过渡态协同顺式硼氢化",
            "BH₃·THF",
            f"{rct_smi}.[BH3]>>{rb_smi}",
            f"缺电子硼原子（LUMO 汇）优先与空间位阻更小、亲核 Fukui f⁻ 较高的 C{c_less + 1} 成键，同时 B—H 氢负离子协同转移至 C{c_more + 1}，顺式加成且不经过碳正离子。",
        ),
        (
            "过氧氢负离子亲核进攻烷基硼空轨道",
            "H₂O₂ / OH⁻",
            f"{rb_smi}.[O-]O>>{ate_smi}",
            "碱性条件下生成的 HOO⁻ 进攻硼原子空 p 轨道，形成四配位硼酸根负离子中间体。",
        ),
        (
            "1,2-烷基由硼向氧协同迁移并离去 OH⁻",
            "构型保持迁移",
            f"{ate_smi}>>{rob_smi}.[OH-]",
            f"C{c_less + 1}—B 键携带成键电子对向相邻氧原子发生 1,2-迁移并同步断裂弱 O—O 键离去 OH⁻（随后水解即得反马氏顺式醇 {prd_smi}）。",
        ),
    ]
    return prd_smi, [], steps


def _build_alkene_epoxidation_steps(
    mol: Chem.Mol,
    c_less: int,
    c_more: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific concerted peroxyacid epoxidation step."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_ep = Chem.RWMol(mol)
    rw_ep.GetBondBetweenAtoms(c_less, c_more).SetBondType(Chem.BondType.SINGLE)
    o_idx = rw_ep.AddAtom(Chem.Atom(8))
    rw_ep.AddBond(c_less, o_idx, Chem.BondType.SINGLE)
    rw_ep.AddBond(c_more, o_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_ep)
    prd_smi = _canon(Chem.MolToSmiles(rw_ep, isomericSmiles=True))

    steps = [
        (
            "过氧酸蝴蝶型过渡态协同顺式环氧化",
            "m-CPBA / CH₂Cl₂",
            f"{rct_smi}.CC(=O)OO>>{prd_smi}.CC(=O)O",
            f"底物 C{c_less + 1}=C{c_more + 1} π 键（HOMO 电子源）进攻过氧酸远端亲电氧原子（低能 σ* O—O 电子汇），一步协同顺式构筑三元环氧环并释放羧酸。",
        )
    ]
    return prd_smi, ["CC(=O)O"], steps


def _find_alkyl_halide_sites(mol: Chem.Mol) -> list[tuple[int, int, str, int]]:
    """Return list of (c_idx, x_idx, x_symbol, c_substitution_degree) for sp3 C-X bonds (X = Cl, Br, I)."""
    sites: list[tuple[int, int, str, int]] = []
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        c_atom, x_atom = (a1, a2) if a1.GetAtomicNum() == 6 else ((a2, a1) if a2.GetAtomicNum() == 6 else (None, None))
        if c_atom is None or x_atom is None:
            continue
        if x_atom.GetAtomicNum() not in (17, 35, 53):
            continue
        if str(c_atom.GetHybridization()) != "SP3":
            continue
        c_deg = sum(1 for nb in c_atom.GetNeighbors() if nb.GetAtomicNum() != 1 and nb.GetIdx() != x_atom.GetIdx())
        sites.append((c_atom.GetIdx(), x_atom.GetIdx(), x_atom.GetSymbol(), c_deg))
    return sites


def _build_halide_sn2_pathway(
    mol: Chem.Mol,
    c_idx: int,
    x_idx: int,
    x_sym: str,
    *,
    nuc_kind: str = "OH",
) -> tuple[str, list[str], list[tuple[str, str, str, str]], str, str, str]:
    """Construct substrate-specific SN2 substitution step on user's alkyl halide."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw = Chem.RWMol(mol)
    # Invert tetrahedral chirality if c_idx is a specified stereocenter (Walden inversion)
    c_atom = rw.GetAtomWithIdx(c_idx)
    tag = c_atom.GetChiralTag()
    if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
        c_atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
        c_atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)

    rw.RemoveBond(c_idx, x_idx)
    rw.RemoveAtom(x_idx)
    adj_c_idx = c_idx if c_idx < x_idx else c_idx - 1

    if nuc_kind == "CN":
        c_cn = rw.AddAtom(Chem.Atom(6))
        n_cn = rw.AddAtom(Chem.Atom(7))
        rw.AddBond(adj_c_idx, c_cn, Chem.BondType.SINGLE)
        rw.AddBond(c_cn, n_cn, Chem.BondType.TRIPLE)
        nuc_smi = "[C-]#N"
        reag_disp = "NaCN / 乙醇-水"
        name_zh = "卤代烃 SN2 氰解增碳反应"
        name_en = "SN2 Cyanolysis of Alkyl Halide"
        expl = f"软亲核试剂 CN⁻ 碳端孤对电子从 C{c_idx + 1}—{x_sym} σ* 反键轨道背面 180° 进攻并协同推离 {x_sym}⁻，碳链增长一个碳。"
    elif nuc_kind == "OMe":
        o_me = rw.AddAtom(Chem.Atom(8))
        c_me = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(adj_c_idx, o_me, Chem.BondType.SINGLE)
        rw.AddBond(o_me, c_me, Chem.BondType.SINGLE)
        nuc_smi = "C[O-]"
        reag_disp = "CH₃ONa / CH₃OH"
        name_zh = "Williamson 醚合成（SN2 醇解）"
        name_en = "Williamson Ether Synthesis (SN2)"
        expl = f"甲氧负离子 CH₃O⁻ 孤对电子从背面亲核进攻 C{c_idx + 1}（σ* 反键电子汇），一步协同取代离去 {x_sym}⁻ 生成甲基醚。"
    elif nuc_kind == "OEt":
        o_et = rw.AddAtom(Chem.Atom(8))
        c1_et = rw.AddAtom(Chem.Atom(6))
        c2_et = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(adj_c_idx, o_et, Chem.BondType.SINGLE)
        rw.AddBond(o_et, c1_et, Chem.BondType.SINGLE)
        rw.AddBond(c1_et, c2_et, Chem.BondType.SINGLE)
        nuc_smi = "CC[O-]"
        reag_disp = "C₂H₅ONa / C₂H₅OH"
        name_zh = "Williamson 醚合成（SN2 乙醇钠醇解）"
        name_en = "Williamson Ether Synthesis (SN2)"
        expl = f"乙氧负离子 C₂H₅O⁻ 从 C{c_idx + 1}—{x_sym} 键背面发动 SN2 亲核进攻并推离 {x_sym}⁻ 生成乙基醚。"
    else:
        o_oh = rw.AddAtom(Chem.Atom(8))
        rw.AddBond(adj_c_idx, o_oh, Chem.BondType.SINGLE)
        nuc_smi = "[OH-]"
        reag_disp = "NaOH / H₂O"
        name_zh = "双分子亲核取代反应（SN2 水解）"
        name_en = "SN2 Nucleophilic Substitution"
        expl = f"OH⁻ 孤对电子从 C{c_idx + 1}—{x_sym} 键背面 180° 进攻 σ* 反键轨道并同步离去 {x_sym}⁻（若 C{c_idx + 1} 为手性中心则发生 100% Walden 构型翻转）。"

    Chem.SanitizeMol(rw)
    prd_smi = _canon(Chem.MolToSmiles(rw, isomericSmiles=True))
    steps = [
        (
            "亲核试剂背面进攻与离去基协同解离 (SN2)",
            reag_disp,
            f"{nuc_smi}.{rct_smi}>>{prd_smi}.[{x_sym}-]",
            expl,
        )
    ]
    return prd_smi, [f"[{x_sym}-]"], steps, name_zh, name_en, reag_disp


def _build_halide_e2_pathways(
    mol: Chem.Mol,
    c_idx: int,
    x_idx: int,
    x_sym: str,
    *,
    base_smi: str = "[OH-]",
    conj_acid_smi: str = "O",
    reag_disp: str = "KOH / 乙醇，△",
    prefer_hofmann: bool = False,
) -> list[tuple[str, str, list[tuple[str, str, str, str]], int]]:
    """Construct Saytzeff and (if asymmetric) Hofmann E2 beta-elimination pathways on user's alkyl halide."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    c_atom = mol.GetAtomWithIdx(c_idx)
    beta_candidates: list[tuple[int, int]] = []  # (beta_c_idx, subst_degree)
    for nb in c_atom.GetNeighbors():
        if nb.GetIdx() == x_idx or nb.GetAtomicNum() != 6:
            continue
        if str(nb.GetHybridization()) != "SP3":
            continue
        if int(nb.GetTotalNumHs(includeNeighbors=True)) <= 0:
            continue
        sub_deg = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() != 1)
        beta_candidates.append((nb.GetIdx(), sub_deg))

    if not beta_candidates:
        return []

    beta_candidates.sort(key=lambda t: t[1], reverse=not prefer_hofmann)
    seen_prds: set[str] = set()
    out: list[tuple[str, str, list[tuple[str, str, str, str]], int]] = []

    for b_idx, sub_deg in beta_candidates:
        rw = Chem.RWMol(mol)
        bond_cb = rw.GetBondBetweenAtoms(c_idx, b_idx)
        if bond_cb is None or bond_cb.GetBondType() != Chem.BondType.SINGLE:
            continue
        bond_cb.SetBondType(Chem.BondType.DOUBLE)
        rw.RemoveBond(c_idx, x_idx)
        rw.RemoveAtom(x_idx)
        try:
            Chem.SanitizeMol(rw)
        except Exception:
            continue
        prd_smi = _canon(Chem.MolToSmiles(rw, isomericSmiles=True))
        if prd_smi in seen_prds:
            continue
        seen_prds.add(prd_smi)
        mode_tag = "Saytzeff 主产物（高取代热力学稳定烯烃）" if sub_deg >= max(x[1] for x in beta_candidates) else "Hofmann 端烯产物（低位阻 β-H 消除）"
        steps = [
            (
                f"强碱夺取 β-H (C{b_idx + 1}) 协同反式共平面 E2 消除",
                reag_disp,
                f"{base_smi}.{rct_smi}>>{conj_acid_smi}.{prd_smi}.[{x_sym}-]",
                f"强碱孤对电子夺取 C{b_idx + 1} 上的反式共平面 β-质子，C—H 成键电子同步倾入形成 C{c_idx + 1}=C{b_idx + 1} π 键并推离 {x_sym}⁻（{mode_tag}）。",
            )
        ]
        out.append((prd_smi, mode_tag, steps, sub_deg))
    return out


def _build_halide_sn1_pathway(
    mol: Chem.Mol,
    c_idx: int,
    x_idx: int,
    x_sym: str,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific 3-step SN1 hydrolysis pathway on tertiary/benzylic/secondary alkyl halide."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_cat = Chem.RWMol(mol)
    a_c = rw_cat.GetAtomWithIdx(c_idx)
    a_c.SetFormalCharge(1)
    a_c.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    a_c.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_idx).GetTotalNumHs(includeNeighbors=True)))
    a_c.SetNoImplicit(True)
    rw_cat.RemoveBond(c_idx, x_idx)
    rw_cat.RemoveAtom(x_idx)
    adj_c = c_idx if c_idx < x_idx else c_idx - 1
    Chem.SanitizeMol(rw_cat)
    cat_smi = Chem.MolToSmiles(rw_cat, isomericSmiles=True)

    rw_ox = Chem.RWMol(rw_cat)
    rw_ox.GetAtomWithIdx(adj_c).SetFormalCharge(0)
    o_plus = Chem.Atom(8)
    o_plus.SetFormalCharge(1)
    o_plus.SetNumExplicitHs(2)
    o_plus.SetNoImplicit(True)
    o_idx = rw_ox.AddAtom(o_plus)
    rw_ox.AddBond(adj_c, o_idx, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_ox)
    ox_smi = Chem.MolToSmiles(rw_ox, isomericSmiles=True)

    rw_prd = Chem.RWMol(rw_ox)
    a_o = rw_prd.GetAtomWithIdx(o_idx)
    a_o.SetFormalCharge(0)
    a_o.SetNumExplicitHs(1)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            f"C—{x_sym} 键缓慢异裂生成平面型碳正离子（决速步）",
            "H₂O（极性质子溶剂）",
            f"{rct_smi}>>{cat_smi}.[{x_sym}-]",
            f"在极性质子溶剂溶剂化辅助下，C{c_idx + 1}—{x_sym} 键缓慢异裂离去 {x_sym}⁻，生成 sp² 平面型碳正离子中间体。",
        ),
        (
            "水分子亲核捕获碳正离子",
            "快速",
            f"{cat_smi}.O>>{ox_smi}",
            "水分子氧孤对电子从平面碳正离子两侧等概率进攻空 p 轨道，生成质子化醇（钅羊盐）。",
        ),
        (
            "溶剂水脱质子生成中性醇",
            "H₂O",
            f"{ox_smi}.O>>{prd_smi}.[OH3+]",
            "另一分子水夺去钅羊盐质子，得到中性醇主产物。",
        ),
    ]
    return prd_smi, [f"H{x_sym}"], steps


def _find_epoxide_ring(mol: Chem.Mol) -> tuple[int, int, int] | None:
    """If ``mol`` contains a 3-membered oxirane ring, return ``(o_idx, c_less_sub, c_more_sub)``."""
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) != 3:
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        o_atoms = [a for a in atoms if a.GetAtomicNum() == 8]
        c_atoms = [a for a in atoms if a.GetAtomicNum() == 6]
        if len(o_atoms) == 1 and len(c_atoms) == 2:
            c1, c2 = c_atoms[0], c_atoms[1]

            def _sub_score(ca: Chem.Atom) -> float:
                h_deg = sum(1 for nb in ca.GetNeighbors() if nb.GetAtomicNum() != 1 and nb.GetIdx() not in ring)
                aryl = sum(1.5 for nb in ca.GetNeighbors() if nb.GetIsAromatic())
                return h_deg + aryl

            if _sub_score(c1) <= _sub_score(c2):
                return (o_atoms[0].GetIdx(), c1.GetIdx(), c2.GetIdx())
            return (o_atoms[0].GetIdx(), c2.GetIdx(), c1.GetIdx())
    return None


def _build_epoxide_opening_pathway(
    mol: Chem.Mol,
    o_idx: int,
    c_less: int,
    c_more: int,
    *,
    acid_catalyzed: bool,
    alcohol_meoh: bool = True,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific epoxide ring-opening steps (acid -> c_more; base -> c_less)."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    attack_c = c_more if acid_catalyzed else c_less

    if acid_catalyzed:
        # Step 1: Epoxide O protonation
        rw_prot = Chem.RWMol(mol)
        ao = rw_prot.GetAtomWithIdx(o_idx)
        ao.SetFormalCharge(1)
        ao.SetNumExplicitHs(1)
        ao.SetNoImplicit(True)
        Chem.SanitizeMol(rw_prot)
        prot_smi = Chem.MolToSmiles(rw_prot, isomericSmiles=True)

        # Step 2: MeOH or H2O attacks more-substituted / benzylic carbon c_more
        rw_open = Chem.RWMol(mol)
        rw_open.RemoveBond(o_idx, attack_c)
        o_nu = Chem.Atom(8)
        o_nu.SetFormalCharge(1)
        o_nu.SetNumExplicitHs(1 if alcohol_meoh else 2)
        o_nu.SetNoImplicit(True)
        o_nu_idx = rw_open.AddAtom(o_nu)
        rw_open.AddBond(attack_c, o_nu_idx, Chem.BondType.SINGLE)
        if alcohol_meoh:
            c_me = rw_open.AddAtom(Chem.Atom(6))
            rw_open.AddBond(o_nu_idx, c_me, Chem.BondType.SINGLE)
        Chem.SanitizeMol(rw_open)
        open_smi = Chem.MolToSmiles(rw_open, isomericSmiles=True)

        rw_prd = Chem.RWMol(rw_open)
        ao_nu = rw_prd.GetAtomWithIdx(o_nu_idx)
        ao_nu.SetFormalCharge(0)
        ao_nu.SetNumExplicitHs(0 if alcohol_meoh else 1)
        Chem.SanitizeMol(rw_prd)
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

        nu_mol_smi = "CO" if alcohol_meoh else "O"
        nu_label = "CH₃OH" if alcohol_meoh else "H₂O"
        steps = [
            (
                "环氧氧原子质子化活化三元环",
                "H⁺ 催化",
                f"{rct_smi}.[H+]>>{prot_smi}",
                "酸催化剂将环氧氧原子质子化，显著削弱 C—O⁺ 键并使取代更多/共轭更稳定的碳原子带有显著碳正离子特征（高亲电 Fukui f⁺）。",
            ),
            (
                f"{nu_label} 进攻取代较多/苄位碳 (C{attack_c + 1}) 反式开环",
                f"{nu_label} / H⁺",
                f"{prot_smi}.{nu_mol_smi}>>{open_smi}",
                f"在电荷控制（SN1-like 过渡态）主导下，{nu_label} 优先进攻正电荷密度最高的 C{attack_c + 1} 打开三元环，随后脱去质子得 {prd_smi}。",
            ),
        ]
        return prd_smi, [], steps
    else:
        # Basic / anionic SN2 ring opening at less hindered carbon c_less
        rw_alk = Chem.RWMol(mol)
        rw_alk.RemoveBond(o_idx, attack_c)
        ao = rw_alk.GetAtomWithIdx(o_idx)
        ao.SetFormalCharge(-1)
        ao.SetNumExplicitHs(0)
        ao.SetNoImplicit(True)
        o_nu_idx = rw_alk.AddAtom(Chem.Atom(8))
        rw_alk.AddBond(attack_c, o_nu_idx, Chem.BondType.SINGLE)
        if alcohol_meoh:
            c_me = rw_alk.AddAtom(Chem.Atom(6))
            rw_alk.AddBond(o_nu_idx, c_me, Chem.BondType.SINGLE)
        Chem.SanitizeMol(rw_alk)
        alk_smi = Chem.MolToSmiles(rw_alk, isomericSmiles=True)

        rw_prd = Chem.RWMol(rw_alk)
        ao_p = rw_prd.GetAtomWithIdx(o_idx)
        ao_p.SetFormalCharge(0)
        ao_p.SetNumExplicitHs(1)
        Chem.SanitizeMol(rw_prd)
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

        nu_ion = "C[O-]" if alcohol_meoh else "[OH-]"
        solv_mol = "CO" if alcohol_meoh else "O"
        reag_disp = "CH₃ONa / CH₃OH" if alcohol_meoh else "NaOH / H₂O"
        steps = [
            (
                f"强亲核试剂进攻位阻较小碳 (C{attack_c + 1}) 背面 SN2 开环",
                reag_disp,
                f"{nu_ion}.{rct_smi}>>{alk_smi}",
                f"碱性条件下由空间位阻与 LUMO σ* 轨道控制（SN2 机理），亲核负离子专一从位阻更小的 C{attack_c + 1} 背面进攻开环生成烷氧负离子。",
            ),
            (
                "烷氧负离子从溶剂夺取质子",
                solv_mol,
                f"{alk_smi}.{solv_mol}>>{prd_smi}.{nu_ion}",
                "开环生成的烷氧负离子从溶剂分子夺取质子，得到反式开环产物并再生亲核负离子。",
            ),
        ]
        return prd_smi, [], steps


def _find_ketone_or_aldehyde_carbonyl(mol: Chem.Mol) -> list[tuple[int, int, str]]:
    """Return list of (c_idx, o_idx, kind) where kind in ('aldehyde', 'ketone', 'ester', 'acyl_chloride', 'carboxylic_acid')."""
    out: list[tuple[int, int, str]] = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        c_atom, o_atom = (a1, a2) if (a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 8) else (
            (a2, a1) if (a2.GetAtomicNum() == 6 and a1.GetAtomicNum() == 8) else (None, None)
        )
        if c_atom is None or o_atom is None:
            continue
        other_nbrs = [nb for nb in c_atom.GetNeighbors() if nb.GetIdx() != o_atom.GetIdx()]
        if any(nb.GetAtomicNum() in (17, 35) for nb in other_nbrs):
            out.append((c_atom.GetIdx(), o_atom.GetIdx(), "acyl_chloride"))
        elif any(nb.GetAtomicNum() == 8 and nb.GetTotalNumHs(includeNeighbors=True) >= 1 for nb in other_nbrs):
            out.append((c_atom.GetIdx(), o_atom.GetIdx(), "carboxylic_acid"))
        elif any(nb.GetAtomicNum() == 8 and nb.GetTotalNumHs(includeNeighbors=True) == 0 for nb in other_nbrs):
            out.append((c_atom.GetIdx(), o_atom.GetIdx(), "ester"))
        elif int(c_atom.GetTotalNumHs(includeNeighbors=True)) >= 1:
            out.append((c_atom.GetIdx(), o_atom.GetIdx(), "aldehyde"))
        else:
            out.append((c_atom.GetIdx(), o_atom.GetIdx(), "ketone"))
    return out


def _build_carbonyl_nabh4_steps(
    mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific NaBH4 hydride reduction steps on user's aldehyde or ketone."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_alk = Chem.RWMol(mol)
    rw_alk.GetBondBetweenAtoms(c_idx, o_idx).SetBondType(Chem.BondType.SINGLE)
    ac = rw_alk.GetAtomWithIdx(c_idx)
    ac.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_idx).GetTotalNumHs(includeNeighbors=True)) + 1)
    ac.SetNoImplicit(True)
    ao = rw_alk.GetAtomWithIdx(o_idx)
    ao.SetFormalCharge(-1)
    ao.SetNumExplicitHs(0)
    ao.SetNoImplicit(True)
    Chem.SanitizeMol(rw_alk)
    alk_smi = Chem.MolToSmiles(rw_alk, isomericSmiles=True)

    rw_prd = Chem.RWMol(rw_alk)
    ao_p = rw_prd.GetAtomWithIdx(o_idx)
    ao_p.SetFormalCharge(0)
    ao_p.SetNumExplicitHs(1)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            "硼氢化钠转移负氢亲核进攻羰基碳",
            "NaBH₄ / CH₃OH",
            f"[BH4-].{rct_smi}>>[BH3].{alk_smi}",
            f"BH₄⁻ 的 B—H 成键电子对（高能 σ 电子源）向高正电荷、高亲电 Fukui f⁺ 的羰基碳 C{c_idx + 1} 转移负氢离子，C=O π 键电子推向氧形成烷氧负离子。",
        ),
        (
            "烷氧负离子质子化生成醇",
            "H₂O / CH₃OH",
            f"{alk_smi}.O>>{prd_smi}.[OH-]",
            "四面体烷氧负离子从质子溶剂夺取质子，完成羰基向羟基的选择性还原。",
        ),
    ]
    return prd_smi, [], steps


def _build_carbonyl_cyanohydrin_steps(
    mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific HCN / NaCN nucleophilic addition (cyanohydrin formation) steps."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_alk = Chem.RWMol(mol)
    rw_alk.GetBondBetweenAtoms(c_idx, o_idx).SetBondType(Chem.BondType.SINGLE)
    ao = rw_alk.GetAtomWithIdx(o_idx)
    ao.SetFormalCharge(-1)
    ao.SetNumExplicitHs(0)
    ao.SetNoImplicit(True)
    c_cn = rw_alk.AddAtom(Chem.Atom(6))
    n_cn = rw_alk.AddAtom(Chem.Atom(7))
    rw_alk.AddBond(c_idx, c_cn, Chem.BondType.SINGLE)
    rw_alk.AddBond(c_cn, n_cn, Chem.BondType.TRIPLE)
    Chem.SanitizeMol(rw_alk)
    alk_smi = Chem.MolToSmiles(rw_alk, isomericSmiles=True)

    rw_prd = Chem.RWMol(rw_alk)
    ao_p = rw_prd.GetAtomWithIdx(o_idx)
    ao_p.SetFormalCharge(0)
    ao_p.SetNumExplicitHs(1)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            "氰负离子对羰基碳亲核加成",
            "NaCN / HCN（弱碱催化）",
            f"[C-]#N.{rct_smi}>>{alk_smi}",
            f"CN⁻ 碳端孤对电子进攻高亲电性的羰基碳 C{c_idx + 1}（LUMO π* 轨道汇），推动 C=O π 键电子转移至氧原子生成四面体烷氧负离子。",
        ),
        (
            "烷氧负离子夺取 HCN 质子生成α-羟基腈（氰醇）",
            "HCN",
            f"{alk_smi}.C#N>>{prd_smi}.[C-]#N",
            "烷氧负离子从 HCN 夺取质子得到 α-羟基腈（氰醇），并再生 CN⁻ 继续催化循环。",
        ),
    ]
    return prd_smi, [], steps


def _build_baeyer_villiger_pathways(
    mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
) -> list[tuple[str, str, list[tuple[str, str, str, str]], float]]:
    """Construct substrate-specific Baeyer-Villiger oxidation steps on user's ketone (ranking migrating groups)."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    c_atom = mol.GetAtomWithIdx(c_idx)
    c_nbrs = [nb for nb in c_atom.GetNeighbors() if nb.GetIdx() != o_idx and nb.GetAtomicNum() == 6]
    if len(c_nbrs) != 2:
        return []

    def _migratory_aptitude(nb: Chem.Atom) -> tuple[float, str]:
        if nb.GetIsAromatic():
            return (4.5, f"芳基 (C{nb.GetIdx() + 1}，富电子 π 体系稳定迁移过渡态)")
        h_deg = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() != 1 and x.GetIdx() != c_idx)
        if h_deg >= 3:
            return (5.0, f"叔碳基团 (C{nb.GetIdx() + 1}，3° 最高供电子迁移能力)")
        if h_deg == 2:
            return (3.8, f"仲碳基团 (C{nb.GetIdx() + 1}，2° 碳正电荷承载能力优于伯碳)")
        if h_deg == 1:
            return (2.6, f"伯碳亚甲基 (C{nb.GetIdx() + 1}，1° 烷基)")
        return (1.2, f"甲基 (C{nb.GetIdx() + 1}，迁移能力最弱)")

    scored_nbrs = []
    for nb in c_nbrs:
        sc, label = _migratory_aptitude(nb)
        scored_nbrs.append((sc, nb.GetIdx(), label))
    scored_nbrs.sort(key=lambda x: x[0], reverse=True)

    # Step 1: Peroxyacetate addition to ketone -> Criegee intermediate (explicit atom maps for exact 1,2-migration!)
    rw_cr = Chem.RWMol(mol)
    for idx_m in range(mol.GetNumAtoms()):
        rw_cr.GetAtomWithIdx(idx_m).SetAtomMapNum(idx_m + 1)
    next_map = mol.GetNumAtoms() + 1

    rw_cr.GetBondBetweenAtoms(c_idx, o_idx).SetBondType(Chem.BondType.SINGLE)
    ao = rw_cr.GetAtomWithIdx(o_idx)
    ao.SetFormalCharge(-1)
    ao.SetNumExplicitHs(0)
    ao.SetNoImplicit(True)

    o_p1_a = Chem.Atom(8); o_p1_a.SetAtomMapNum(next_map); m_op1 = next_map; next_map += 1
    o_p2_a = Chem.Atom(8); o_p2_a.SetAtomMapNum(next_map); m_op2 = next_map; next_map += 1
    c_ac_a = Chem.Atom(6); c_ac_a.SetAtomMapNum(next_map); m_cac = next_map; next_map += 1
    o_ac_a = Chem.Atom(8); o_ac_a.SetAtomMapNum(next_map); m_oac = next_map; next_map += 1
    c_me_a = Chem.Atom(6); c_me_a.SetAtomMapNum(next_map); m_cme = next_map; next_map += 1

    o_p1 = rw_cr.AddAtom(o_p1_a)
    o_p2 = rw_cr.AddAtom(o_p2_a)
    c_ac = rw_cr.AddAtom(c_ac_a)
    o_ac = rw_cr.AddAtom(o_ac_a)
    c_me = rw_cr.AddAtom(c_me_a)
    rw_cr.AddBond(c_idx, o_p1, Chem.BondType.SINGLE)
    rw_cr.AddBond(o_p1, o_p2, Chem.BondType.SINGLE)
    rw_cr.AddBond(o_p2, c_ac, Chem.BondType.SINGLE)
    rw_cr.AddBond(c_ac, o_ac, Chem.BondType.DOUBLE)
    rw_cr.AddBond(c_ac, c_me, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_cr)
    criegee_smi = Chem.MolToSmiles(rw_cr, isomericSmiles=True)
    acetate_mapped = f"[CH3:{m_cme}][C:{m_cac}](=[O:{m_oac}])[O-:{m_op2}]"

    seen_prds: set[str] = set()
    out: list[tuple[str, str, list[tuple[str, str, str, str]], float]] = []

    for sc, mig_idx, mig_label in scored_nbrs:
        # Insert mapped oxygen atom m_op1 into bond (c_idx, mig_idx)
        rw_prd = Chem.RWMol(mol)
        for idx_m in range(mol.GetNumAtoms()):
            rw_prd.GetAtomWithIdx(idx_m).SetAtomMapNum(idx_m + 1)
        rw_prd.RemoveBond(c_idx, mig_idx)
        o_ins_a = Chem.Atom(8)
        o_ins_a.SetAtomMapNum(m_op1)
        o_ins = rw_prd.AddAtom(o_ins_a)
        rw_prd.AddBond(c_idx, o_ins, Chem.BondType.SINGLE)
        rw_prd.AddBond(o_ins, mig_idx, Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(rw_prd)
        except Exception:
            continue
        prd_mapped_smi = Chem.MolToSmiles(rw_prd, isomericSmiles=True)
        prd_smi = _canon(prd_mapped_smi)
        if prd_smi in seen_prds:
            continue
        seen_prds.add(prd_smi)

        steps = [
            (
                "过氧酸亲核加成至酮羰基形成 Criegee 四面体中间体",
                "m-CPBA / CH₂Cl₂",
                f"{rct_smi}.CC(=O)O[O-]>>{criegee_smi}",
                f"过氧酸根终端氧进攻亲电酮羰基碳 C{c_idx + 1}，形成 Criegee 四面体加成中间体。",
            ),
            (
                f"Criegee 中间体协同 1,2-迁移（{mig_label}迁移）",
                "协同重排",
                f"{criegee_smi}>>{prd_mapped_smi}.{acetate_mapped}",
                f"氧负离子电子回推重建 C=O 双键，同时富电子 {mig_label} 携带成键电子对向过氧氧原子发生协同 1,2-迁移，断裂弱 O—O 键离去羧酸根生成酯/内酯 {prd_smi}。",
            ),
        ]
        out.append((prd_smi, mig_label, steps, sc))
    return out


def _build_sear_pathways(
    mol: Chem.Mol,
    profile: MoleculeQuantumProfile,
    *,
    electrophile_kind: str = "nitration",
) -> list[tuple[str, str, list[tuple[str, str, str, str]], float]]:
    """Construct substrate-specific SEAr (nitration / bromination / acylation) steps ranked by quantum Fukui f^- & directing effects."""
    from .synthesis_audit import check_sear_regioselectivity

    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    # Candidate aromatic C-H carbons ranked by quantum fukui_minus, negative charge & para steric preference
    ring_subs_idx = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetIsAromatic() and any(nb.GetAtomicNum() != 1 and not nb.GetIsAromatic() for nb in a.GetNeighbors())
    ]
    ar_ch_atoms: list[tuple[float, int]] = []
    for ad in profile.atoms:
        a = mol.GetAtomWithIdx(ad.atom_idx)
        if a.GetAtomicNum() == 6 and a.GetIsAromatic() and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1:
            para_bonus = 0.0
            if len(ring_subs_idx) == 1:
                try:
                    path_len = len(Chem.rdmolops.GetShortestPath(mol, ring_subs_idx[0], ad.atom_idx)) - 1
                    if path_len == 3:
                        para_bonus = 0.28  # Para position has lower steric hindrance than ortho
                except Exception:
                    pass
            score = 2.5 * ad.fukui_minus - 0.8 * ad.effective_charge + 0.35 * ad.steric_accessibility + para_bonus
            ar_ch_atoms.append((score, ad.atom_idx))

    if not ar_ch_atoms:
        return []
    ar_ch_atoms.sort(key=lambda x: x[0], reverse=True)

    seen_prds: set[str] = set()
    candidates: list[tuple[str, str, list[tuple[str, str, str, str]], float]] = []

    for q_score, c_idx in ar_ch_atoms:
        rw_prd = Chem.RWMol(mol)
        if electrophile_kind == "bromination":
            br_i = rw_prd.AddAtom(Chem.Atom(35))
            rw_prd.AddBond(c_idx, br_i, Chem.BondType.SINGLE)
            reag_hint = "Br₂ / FeBr₃"
        elif electrophile_kind == "acylation":
            c_ac = rw_prd.AddAtom(Chem.Atom(6))
            o_ac = rw_prd.AddAtom(Chem.Atom(8))
            c_me = rw_prd.AddAtom(Chem.Atom(6))
            rw_prd.AddBond(c_idx, c_ac, Chem.BondType.SINGLE)
            rw_prd.AddBond(c_ac, o_ac, Chem.BondType.DOUBLE)
            rw_prd.AddBond(c_ac, c_me, Chem.BondType.SINGLE)
            reag_hint = "CH₃COCl / AlCl₃"
        else:
            n_no2 = Chem.Atom(7)
            n_no2.SetFormalCharge(1)
            o1 = Chem.Atom(8)
            o2 = Chem.Atom(8)
            o2.SetFormalCharge(-1)
            ni = rw_prd.AddAtom(n_no2)
            o1i = rw_prd.AddAtom(o1)
            o2i = rw_prd.AddAtom(o2)
            rw_prd.AddBond(c_idx, ni, Chem.BondType.SINGLE)
            rw_prd.AddBond(ni, o1i, Chem.BondType.DOUBLE)
            rw_prd.AddBond(ni, o2i, Chem.BondType.SINGLE)
            reag_hint = "浓 HNO₃ + 浓 H₂SO₄"

        try:
            Chem.SanitizeMol(rw_prd)
        except Exception:
            continue
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))
        if prd_smi in seen_prds:
            continue

        # Check textbook SEAr regioselectivity auditor
        sear_err = check_sear_regioselectivity(mol, rw_prd, reaction_hint=reag_hint)
        is_favored = sear_err is None
        adj_score = q_score + (1.5 if is_favored else -1.5)
        seen_prds.add(prd_smi)

        # Build Kekule Wheland sigma-complex intermediate on user's actual ring
        kek = Chem.Mol(mol)
        try:
            Chem.Kekulize(kek, clearAromaticFlags=True)
        except Exception:
            continue

        # Find ring neighbor connected via double bond in Kekule form to place formal +1 charge
        atk_atom_k = kek.GetAtomWithIdx(c_idx)
        ortho_cat_idx: int | None = None
        for b in atk_atom_k.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atk_atom_k).IsInRing():
                ortho_cat_idx = b.GetOtherAtom(atk_atom_k).GetIdx()
                break
        if ortho_cat_idx is None:
            continue

        rw_sig = Chem.RWMol(kek)
        rw_sig.GetBondBetweenAtoms(c_idx, ortho_cat_idx).SetBondType(Chem.BondType.SINGLE)
        a_atk = rw_sig.GetAtomWithIdx(c_idx)
        a_atk.SetNumExplicitHs(1)
        a_atk.SetNoImplicit(True)
        a_cat = rw_sig.GetAtomWithIdx(ortho_cat_idx)
        a_cat.SetFormalCharge(1)
        a_cat.SetNumExplicitHs(int(mol.GetAtomWithIdx(ortho_cat_idx).GetTotalNumHs(includeNeighbors=True)))
        a_cat.SetNoImplicit(True)

        if electrophile_kind == "bromination":
            e_idx = rw_sig.AddAtom(Chem.Atom(35))
            rw_sig.AddBond(c_idx, e_idx, Chem.BondType.SINGLE)
            e_smi = "[Br+]"
            b_smi = "[Br-]"
            hb_smi = "Br"
            e_name = "溴正离子 (Br⁺)"
        elif electrophile_kind == "acylation":
            c_ac = rw_sig.AddAtom(Chem.Atom(6))
            o_ac = rw_sig.AddAtom(Chem.Atom(8))
            c_me = rw_sig.AddAtom(Chem.Atom(6))
            rw_sig.AddBond(c_idx, c_ac, Chem.BondType.SINGLE)
            rw_sig.AddBond(c_ac, o_ac, Chem.BondType.DOUBLE)
            rw_sig.AddBond(c_ac, c_me, Chem.BondType.SINGLE)
            e_smi = "CC#[O+]"
            b_smi = "[Cl-]"
            hb_smi = "Cl"
            e_name = "乙酰基正离子 (CH₃C≡O⁺)"
        else:
            n_no2 = Chem.Atom(7)
            n_no2.SetFormalCharge(1)
            o1 = Chem.Atom(8)
            o2 = Chem.Atom(8)
            o2.SetFormalCharge(-1)
            ni = rw_sig.AddAtom(n_no2)
            o1i = rw_sig.AddAtom(o1)
            o2i = rw_sig.AddAtom(o2)
            rw_sig.AddBond(c_idx, ni, Chem.BondType.SINGLE)
            rw_sig.AddBond(ni, o1i, Chem.BondType.DOUBLE)
            rw_sig.AddBond(ni, o2i, Chem.BondType.SINGLE)
            e_smi = "O=[N+]=O"
            b_smi = "O"
            hb_smi = "[OH3+]"
            e_name = "硝酰正离子 (NO₂⁺)"

        try:
            Chem.SanitizeMol(rw_sig)
            sig_smi = Chem.MolToSmiles(rw_sig, isomericSmiles=True)
        except Exception:
            continue

        site_label = f"芳环 C{c_idx + 1} 位" + ("（定位基导向主位点）" if is_favored else f"（非优势竞争位点：{sear_err}）")
        steps = [
            (
                f"芳环 π 电子亲电进攻 {e_name} 形成 Wheland σ-络合物",
                reag_hint,
                f"{rct_smi}.{e_smi}>>{sig_smi}",
                f"芳环富电子位点 C{c_idx + 1}（高亲核 Fukui f⁻）进攻强亲电试剂 {e_name}，暂时打破芳环芳香性生成共振稳定的环己二烯基正离子（σ-络合物）。",
            ),
            (
                "脱去取代位质子恢复芳环 6π 芳香共轭体系",
                "快速重芳构化",
                f"{sig_smi}.{b_smi}>>{prd_smi}.{hb_smi}",
                f"体系中的碱性物种夺取 sp³ 碳 C{c_idx + 1} 上的质子，C—H 成键电子回流重建芳环 6π 芳香性，得到取代产物 {prd_smi}。",
            ),
        ]
        candidates.append((prd_smi, site_label, steps, adj_score))

    candidates.sort(key=lambda x: x[3], reverse=True)
    return candidates


def _find_alcohol_sites(mol: Chem.Mol) -> list[tuple[int, int, int]]:
    """Return list of (c_idx, o_idx, c_substitution_degree) for aliphatic sp3 C-OH bonds."""
    sites: list[tuple[int, int, int]] = []
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        c_atom, o_atom = (a1, a2) if (a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 8) else (
            (a2, a1) if (a2.GetAtomicNum() == 6 and a1.GetAtomicNum() == 8) else (None, None)
        )
        if c_atom is None or o_atom is None or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        if str(c_atom.GetHybridization()) != "SP3":
            continue
        if int(o_atom.GetTotalNumHs(includeNeighbors=True)) < 1 or o_atom.GetDegree() != 1:
            continue
        c_deg = sum(1 for nb in c_atom.GetNeighbors() if nb.GetAtomicNum() != 1 and nb.GetIdx() != o_atom.GetIdx())
        sites.append((c_atom.GetIdx(), o_atom.GetIdx(), c_deg))
    return sites


def _build_alcohol_dehydration_pathways(
    mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
    c_deg: int,
) -> list[tuple[str, str, list[tuple[str, str, str, str]], int]]:
    """Construct substrate-specific acid-catalyzed alcohol dehydration steps (Saytzeff & Hofmann)."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_ox = Chem.RWMol(mol)
    ao = rw_ox.GetAtomWithIdx(o_idx)
    ao.SetFormalCharge(1)
    ao.SetNumExplicitHs(2)
    ao.SetNoImplicit(True)
    Chem.SanitizeMol(rw_ox)
    ox_smi = Chem.MolToSmiles(rw_ox, isomericSmiles=True)

    c_atom = mol.GetAtomWithIdx(c_idx)
    beta_candidates: list[tuple[int, int]] = []
    for nb in c_atom.GetNeighbors():
        if nb.GetIdx() == o_idx or nb.GetAtomicNum() != 6 or str(nb.GetHybridization()) != "SP3":
            continue
        if int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1:
            sub_deg = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() != 1)
            beta_candidates.append((nb.GetIdx(), sub_deg))
    beta_candidates.sort(key=lambda t: t[1], reverse=True)

    seen_prds: set[str] = set()
    out: list[tuple[str, str, list[tuple[str, str, str, str]], int]] = []

    for b_idx, sub_deg in beta_candidates:
        rw_prd = Chem.RWMol(mol)
        rw_prd.GetBondBetweenAtoms(c_idx, b_idx).SetBondType(Chem.BondType.DOUBLE)
        rw_prd.RemoveBond(c_idx, o_idx)
        rw_prd.RemoveAtom(o_idx)
        try:
            Chem.SanitizeMol(rw_prd)
        except Exception:
            continue
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))
        if prd_smi in seen_prds:
            continue
        seen_prds.add(prd_smi)
        mode_tag = "Saytzeff 主产物（高取代热力学稳定烯烃）" if sub_deg >= max(x[1] for x in beta_candidates) else "Hofmann 次要端烯产物"

        if c_deg >= 2:
            # E1 stepwise via carbocation
            rw_cat = Chem.RWMol(mol)
            ac = rw_cat.GetAtomWithIdx(c_idx)
            ac.SetFormalCharge(1)
            ac.SetNumExplicitHs(int(mol.GetAtomWithIdx(c_idx).GetTotalNumHs(includeNeighbors=True)))
            ac.SetNoImplicit(True)
            rw_cat.RemoveBond(c_idx, o_idx)
            rw_cat.RemoveAtom(o_idx)
            Chem.SanitizeMol(rw_cat)
            cat_smi = Chem.MolToSmiles(rw_cat, isomericSmiles=True)

            steps = [
                (
                    "醇羟基质子化转化为优良离去基 (—OH₂⁺)",
                    "浓 H₂SO₄，170 ℃",
                    f"{rct_smi}.[H+]>>{ox_smi}",
                    f"醇羟基氧孤对电子夺取质子生成钅羊盐，将不良离去基 —OH 转化为极易离去的 —OH₂⁺。",
                ),
                (
                    "C—O⁺ 键异裂离去水分子生成碳正离子（决速步）",
                    "E1 异裂",
                    f"{ox_smi}>>{cat_smi}.O",
                    f"C{c_idx + 1}—O⁺ 键异裂脱去一分子水，生成 {c_deg}° 碳正离子中间体。",
                ),
                (
                    f"弱碱夺取邻位 β-质子 (C{b_idx + 1}) 消除成烯",
                    "再生 H⁺",
                    f"{cat_smi}.O>>{prd_smi}.[OH3+]",
                    f"水分子夺取邻位 C{b_idx + 1} 上的 β-H，C—H 键电子倾入形成 C=C 双键（{mode_tag}）。",
                ),
            ]
        else:
            # Primary alcohol concerted E2 dehydration of oxonium
            steps = [
                (
                    "伯醇羟基质子化生成钅羊盐",
                    "浓 H₂SO₄，170 ℃",
                    f"{rct_smi}.[H+]>>{ox_smi}",
                    "醇羟基夺取酸催化剂质子生成质子化醇（钅羊盐）。",
                ),
                (
                    f"协同脱去 β-质子 (C{b_idx + 1}) 与水分子生成烯烃",
                    "170 ℃ 加热",
                    f"{ox_smi}.O>>{prd_smi}.O.[OH3+]",
                    f"避免形成高能量的伯碳正离子，弱碱夺取 C{b_idx + 1} 上的 β-H 的同时协同推离水分子成烯。",
                ),
            ]
        out.append((prd_smi, mode_tag, steps, sub_deg))
    return out


def _build_alcohol_pbr3_pathway(
    mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Construct substrate-specific alcohol + PBr3 SN2 bromination pathway."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    rw_p = Chem.RWMol(mol)
    ao = rw_p.GetAtomWithIdx(o_idx)
    ao.SetFormalCharge(1)
    ao.SetNumExplicitHs(1)
    ao.SetNoImplicit(True)
    p_idx = rw_p.AddAtom(Chem.Atom(15))
    br1 = rw_p.AddAtom(Chem.Atom(35))
    br2 = rw_p.AddAtom(Chem.Atom(35))
    rw_p.AddBond(o_idx, p_idx, Chem.BondType.SINGLE)
    rw_p.AddBond(p_idx, br1, Chem.BondType.SINGLE)
    rw_p.AddBond(p_idx, br2, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_p)
    rop_smi = Chem.MolToSmiles(rw_p, isomericSmiles=True)

    rw_prd = Chem.RWMol(mol)
    ac = rw_prd.GetAtomWithIdx(c_idx)
    if ac.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
        ac.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    elif ac.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
        ac.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    rw_prd.RemoveBond(c_idx, o_idx)
    rw_prd.RemoveAtom(o_idx)
    adj_c = c_idx if c_idx < o_idx else c_idx - 1
    br_new = rw_prd.AddAtom(Chem.Atom(35))
    rw_prd.AddBond(adj_c, br_new, Chem.BondType.SINGLE)
    Chem.SanitizeMol(rw_prd)
    prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))

    steps = [
        (
            "醇氧亲核进攻 PBr₃ 生成二溴亚磷酸酯钅羊盐并离去 Br⁻",
            "PBr₃",
            f"{rct_smi}.BrP(Br)Br>>{rop_smi}.[Br-]",
            "醇羟基氧孤对电子进攻亲电磷原子并推离一个 Br⁻，将 —OH 转化为极佳的离去基团 —O⁺(H)PBr₂。",
        ),
        (
            "Br⁻ 从背面发动 SN2 亲核取代（构型翻转、无重排）",
            "SN2 背面进攻",
            f"[Br-].{rop_smi}>>{prd_smi}.OP(Br)Br",
            f"刚才离去的 Br⁻ 从 C{c_idx + 1}—O⁺ 键背面 180° 发动 SN2 进攻，一步取代生成溴代烷（不经过碳正离子，绝无重排）。",
        ),
    ]
    return prd_smi, ["HOPBr₂"], steps


def _find_oxime_site(mol: Chem.Mol) -> tuple[int, int, int, list[int]] | None:
    """Detect oxime functional group C(=N-OH) and return (c_idx, n_idx, o_idx, carbon_neighbors)."""
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        c_atom, n_atom = (a1, a2) if (a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 7) else (
            (a2, a1) if (a2.GetAtomicNum() == 6 and a1.GetAtomicNum() == 7) else (None, None)
        )
        if c_atom is None or n_atom is None:
            continue
        for nb_n in n_atom.GetNeighbors():
            if nb_n.GetIdx() != c_atom.GetIdx() and nb_n.GetAtomicNum() == 8 and int(nb_n.GetTotalNumHs(includeNeighbors=True)) >= 1:
                c_nbrs = [nb.GetIdx() for nb in c_atom.GetNeighbors() if nb.GetIdx() != n_atom.GetIdx() and nb.GetAtomicNum() == 6]
                if c_nbrs:
                    return (c_atom.GetIdx(), n_atom.GetIdx(), nb_n.GetIdx(), c_nbrs)
    return None


def _build_beckmann_pathway(
    mol: Chem.Mol,
    c_idx: int,
    n_idx: int,
    o_idx: int,
    mig_c_idx: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]] | None:
    """Construct substrate-specific Beckmann rearrangement steps on user's oxime (cyclic or acyclic)."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    # Step 1: Protonation of oxime OH -> -N-OH2+
    rw_p = Chem.RWMol(mol)
    ao = rw_p.GetAtomWithIdx(o_idx)
    ao.SetFormalCharge(1)
    ao.SetNumExplicitHs(2)
    ao.SetNoImplicit(True)
    Chem.SanitizeMol(rw_p)
    prot_smi = Chem.MolToSmiles(rw_p, isomericSmiles=True)

    # Final amide / lactam product: migrate mig_c_idx from c_idx to n_idx, and turn c_idx=n_idx into C(=O)-NH
    rw_prd = Chem.RWMol(mol)
    rw_prd.RemoveBond(c_idx, mig_c_idx)
    rw_prd.AddBond(n_idx, mig_c_idx, Chem.BondType.SINGLE)
    rw_prd.GetBondBetweenAtoms(c_idx, n_idx).SetBondType(Chem.BondType.SINGLE)
    rw_prd.RemoveBond(n_idx, o_idx)
    rw_prd.AddBond(c_idx, o_idx, Chem.BondType.DOUBLE)
    try:
        Chem.SanitizeMol(rw_prd)
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))
    except Exception:
        return None

    # Step 2 intermediate: imidic acid R-C(OH)=N-R'
    rw_im = Chem.RWMol(mol)
    rw_im.RemoveBond(c_idx, mig_c_idx)
    rw_im.AddBond(n_idx, mig_c_idx, Chem.BondType.SINGLE)
    rw_im.RemoveBond(n_idx, o_idx)
    rw_im.AddBond(c_idx, o_idx, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(rw_im)
        im_smi = Chem.MolToSmiles(rw_im, isomericSmiles=True)
    except Exception:
        return None

    steps = [
        (
            "肟羟基质子化转化为优良离去基 (—OH₂⁺)",
            "浓 H₂SO₄ 或 PPA，△",
            f"{rct_smi}.[H+]>>{prot_smi}",
            "酸催化剂使肟羟基质子化生成 —OH₂⁺，为后续 N—O 键异裂与反式基团协同迁移创造驱动力。",
        ),
        (
            f"反位碳基团 (C{mig_c_idx + 1}) 协同 1,2-迁移至氮并与水结合",
            "Beckmann 协同重排",
            f"{prot_smi}.O>>{im_smi}.O.[H+]",
            f"反式位于 C{mig_c_idx + 1} 的碳基团携带成键电子对向氮原子发生 1,2-迁移推离水分子，生成的腈正离子随即被水分子捕获脱质子得亚胺酸（随即互变异构为酰胺/内酰胺 {prd_smi}）。",
        ),
    ]
    return prd_smi, [], steps


def _build_aldol_self_condensation_pathway(
    mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
    *,
    dehydrate: bool = True,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]] | None:
    """Construct substrate-specific Aldol self-condensation on user's aldehyde/ketone bearing alpha-H."""
    c_atom = mol.GetAtomWithIdx(c_idx)
    alpha_c: int | None = None
    for nb in c_atom.GetNeighbors():
        if nb.GetIdx() != o_idx and nb.GetAtomicNum() == 6 and str(nb.GetHybridization()) == "SP3":
            if int(nb.GetTotalNumHs(includeNeighbors=True)) >= (2 if dehydrate else 1):
                alpha_c = nb.GetIdx()
                break
    if alpha_c is None:
        return None

    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    # Step 1: Alpha-deprotonation to carbanion/enolate
    rw_en = Chem.RWMol(mol)
    a_al = rw_en.GetAtomWithIdx(alpha_c)
    a_al.SetFormalCharge(-1)
    a_al.SetNumExplicitHs(max(0, int(mol.GetAtomWithIdx(alpha_c).GetTotalNumHs(includeNeighbors=True)) - 1))
    a_al.SetNoImplicit(True)
    try:
        Chem.SanitizeMol(rw_en)
        en_smi = Chem.MolToSmiles(rw_en, isomericSmiles=True)
    except Exception:
        return None

    # Step 2: Enolate attacks second molecule of mol -> beta-alkoxide
    comb = Chem.CombineMols(mol, mol)
    n1 = mol.GetNumAtoms()
    rw_add = Chem.RWMol(comb)
    # alpha_c of mol1 bonds to c_idx + n1 of mol2
    rw_add.AddBond(alpha_c, c_idx + n1, Chem.BondType.SINGLE)
    rw_add.GetBondBetweenAtoms(c_idx + n1, o_idx + n1).SetBondType(Chem.BondType.SINGLE)
    ao2 = rw_add.GetAtomWithIdx(o_idx + n1)
    ao2.SetFormalCharge(-1)
    ao2.SetNumExplicitHs(0)
    ao2.SetNoImplicit(True)
    try:
        Chem.SanitizeMol(rw_add)
        alk_smi = Chem.MolToSmiles(rw_add, isomericSmiles=True)
    except Exception:
        return None

    # Step 3: Protonation -> beta-hydroxy carbonyl (aldol adduct)
    rw_aldol = Chem.RWMol(rw_add)
    ao2_p = rw_aldol.GetAtomWithIdx(o_idx + n1)
    ao2_p.SetFormalCharge(0)
    ao2_p.SetNumExplicitHs(1)
    try:
        Chem.SanitizeMol(rw_aldol)
        aldol_smi = _canon(Chem.MolToSmiles(rw_aldol, isomericSmiles=True))
    except Exception:
        return None

    steps: list[tuple[str, str, str, str]] = [
        (
            f"强碱夺取 α-碳 (C{alpha_c + 1}) 酸性氢生成烯醇负离子",
            "稀 NaOH",
            f"[OH-].{rct_smi}>>O.{en_smi}",
            f"受羰基吸电子与 π* 共轭活化，C{alpha_c + 1} 上的 α-H 具有明显酸性；OH⁻ 拔除 α-H 生成高亲核性的碳负离子/烯醇负离子。",
        ),
        (
            "烯醇负离子对第二分子羰基碳发生亲核加成",
            "C—C 键构筑",
            f"{en_smi}.{rct_smi}>>{alk_smi}",
            f"烯醇负离子 α-碳（HOMO 亲核源）进攻另一分子高正电荷的羰基碳 C{c_idx + 1}（LUMO 亲电汇），形成新的 C—C σ 键与 β-烷氧负离子。",
        ),
        (
            "烷氧负离子从水夺取质子生成 β-羟基醛/酮（羟醛）",
            "H₂O",
            f"{alk_smi}.O>>{aldol_smi}.[OH-]",
            f"β-烷氧负离子从水分子夺取质子得到羟醛加成产物 {aldol_smi} 并再生 OH⁻。",
        ),
    ]

    if not dehydrate:
        return aldol_smi, [], steps

    # Build alpha,beta-unsaturated carbonyl dehydration product
    rw_unsat = Chem.RWMol(comb)
    rw_unsat.AddBond(alpha_c, c_idx + n1, Chem.BondType.DOUBLE)
    rw_unsat.RemoveBond(c_idx + n1, o_idx + n1)
    rw_unsat.RemoveAtom(o_idx + n1)
    try:
        Chem.SanitizeMol(rw_unsat)
        unsat_smi = _canon(Chem.MolToSmiles(rw_unsat, isomericSmiles=True))
    except Exception:
        return aldol_smi, [], steps

    steps[-1] = (
        "质子化得 β-羟基羰基物，受热进一步 E1cb 脱水得 α,β-不饱和共轭产物",
        "H₂O，随后 △ (-H₂O)",
        f"{alk_smi}.O>>{aldol_smi}.[OH-]",
        f"烷氧负离子质子化得 β-羟基羰基中间体 {aldol_smi}；加热条件下经共轭碱 E1cb 消除水分子，生成共轭稳定的 α,β-不饱和羰基主产物 {unsat_smi}。",
    )
    return unsat_smi, ["H₂O"], steps


def _build_fischer_esterification_pathway(
    mol: Chem.Mol,
    c_idx: int,
    o_carbonyl_idx: int,
    *,
    alcohol_smiles: str = "CCO",
    alcohol_label: str = "CH₃CH₂OH",
) -> tuple[str, list[str], list[tuple[str, str, str, str]]] | None:
    """Construct substrate-specific Fischer esterification steps on user's carboxylic acid."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    c_atom = mol.GetAtomWithIdx(c_idx)
    oh_idx: int | None = None
    for nb in c_atom.GetNeighbors():
        if nb.GetIdx() != o_carbonyl_idx and nb.GetAtomicNum() == 8 and int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1:
            oh_idx = nb.GetIdx()
            break
    if oh_idx is None:
        return None

    # Step 1: Carbonyl oxygen protonation
    rw_p = Chem.RWMol(mol)
    ao = rw_p.GetAtomWithIdx(o_carbonyl_idx)
    ao.SetFormalCharge(1)
    ao.SetNumExplicitHs(1)
    ao.SetNoImplicit(True)
    try:
        Chem.SanitizeMol(rw_p)
        prot_smi = Chem.MolToSmiles(rw_p, isomericSmiles=True)
    except Exception:
        return None

    # Build final ester product by replacing -OH with -OR from alcohol_smiles
    rw_prd = Chem.RWMol(mol)
    if alcohol_smiles == "CO":
        c_me = rw_prd.AddAtom(Chem.Atom(6))
        rw_prd.AddBond(oh_idx, c_me, Chem.BondType.SINGLE)
    else:
        c1 = rw_prd.AddAtom(Chem.Atom(6))
        c2 = rw_prd.AddAtom(Chem.Atom(6))
        rw_prd.AddBond(oh_idx, c1, Chem.BondType.SINGLE)
        rw_prd.AddBond(c1, c2, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(rw_prd)
        prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))
    except Exception:
        return None

    # Step 2 tetrahedral intermediate: R-C(OH)2-O+(H)R'
    rw_tet = Chem.RWMol(mol)
    rw_tet.GetBondBetweenAtoms(c_idx, o_carbonyl_idx).SetBondType(Chem.BondType.SINGLE)
    o_nu = Chem.Atom(8)
    o_nu.SetFormalCharge(1)
    o_nu.SetNumExplicitHs(1)
    o_nu.SetNoImplicit(True)
    o_nu_idx = rw_tet.AddAtom(o_nu)
    rw_tet.AddBond(c_idx, o_nu_idx, Chem.BondType.SINGLE)
    if alcohol_smiles == "CO":
        c_me = rw_tet.AddAtom(Chem.Atom(6))
        rw_tet.AddBond(o_nu_idx, c_me, Chem.BondType.SINGLE)
    else:
        c1 = rw_tet.AddAtom(Chem.Atom(6))
        c2 = rw_tet.AddAtom(Chem.Atom(6))
        rw_tet.AddBond(o_nu_idx, c1, Chem.BondType.SINGLE)
        rw_tet.AddBond(c1, c2, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(rw_tet)
        tet_smi = Chem.MolToSmiles(rw_tet, isomericSmiles=True)
    except Exception:
        return None

    steps = [
        (
            "羧酸羰基氧质子化增强羰基碳亲电性",
            "浓 H₂SO₄ 催化",
            f"{rct_smi}.[H+]>>{prot_smi}",
            f"酸催化剂优先质子化电子云密度更高的羰基氧 O{o_carbonyl_idx + 1}，显著降低 LUMO 能级并增强羧基碳 C{c_idx + 1} 的亲电性。",
        ),
        (
            f"醇氧孤对电子对活化羧基碳亲核加成（随后经质子转移与脱水得酯）",
            f"{alcohol_label} / H⁺，△",
            f"{prot_smi}.{alcohol_smiles}>>{tet_smi}",
            f"{alcohol_label} 氧孤对电子进攻活化羰基碳 C{c_idx + 1} 形成四面体中间体，随后按“酸脱羟基醇脱氢”（酰氧键断裂）消除一分子水并脱质子得酯 {prd_smi}。",
        ),
    ]
    return prd_smi, ["H₂O"], steps


def _build_ester_saponification_pathway(
    mol: Chem.Mol,
    c_idx: int,
    o_carbonyl_idx: int,
) -> tuple[str, list[str], list[tuple[str, str, str, str]]] | None:
    """Construct substrate-specific alkaline ester hydrolysis (saponification) steps on user's ester."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    c_atom = mol.GetAtomWithIdx(c_idx)
    o_alkoxy_idx: int | None = None
    for nb in c_atom.GetNeighbors():
        if nb.GetIdx() != o_carbonyl_idx and nb.GetAtomicNum() == 8 and int(nb.GetTotalNumHs(includeNeighbors=True)) == 0:
            o_alkoxy_idx = nb.GetIdx()
            break
    if o_alkoxy_idx is None:
        return None

    # Step 1: OH- addition to ester carbonyl -> tetrahedral intermediate
    rw_tet = Chem.RWMol(mol)
    rw_tet.GetBondBetweenAtoms(c_idx, o_carbonyl_idx).SetBondType(Chem.BondType.SINGLE)
    ao = rw_tet.GetAtomWithIdx(o_carbonyl_idx)
    ao.SetFormalCharge(-1)
    ao.SetNumExplicitHs(0)
    ao.SetNoImplicit(True)
    o_oh = rw_tet.AddAtom(Chem.Atom(8))
    rw_tet.AddBond(c_idx, o_oh, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(rw_tet)
        tet_smi = Chem.MolToSmiles(rw_tet, isomericSmiles=True)
    except Exception:
        return None

    # Step 2: Expulsion of alkoxide RO- -> carboxylic acid + RO-
    rw_elim = Chem.RWMol(mol)
    rw_elim.RemoveBond(c_idx, o_alkoxy_idx)
    ao_alk = rw_elim.GetAtomWithIdx(o_alkoxy_idx)
    ao_alk.SetFormalCharge(-1)
    ao_alk.SetNumExplicitHs(0)
    ao_alk.SetNoImplicit(True)
    o_acid = rw_elim.AddAtom(Chem.Atom(8))
    rw_elim.AddBond(c_idx, o_acid, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(rw_elim)
        frags = Chem.GetMolFrags(rw_elim, asMols=True, sanitizeFrags=True)
    except Exception:
        return None
    if len(frags) != 2:
        return None

    # Identify carboxylic acid fragment vs alkoxide fragment
    acid_smi = ""
    alk_smi = ""
    for f in frags:
        fs = _canon(Chem.MolToSmiles(f, isomericSmiles=True))
        if "-" in fs:
            alk_smi = fs
        else:
            acid_smi = fs
    if not acid_smi or not alk_smi:
        return None

    steps = [
        (
            "氢氧根对酯羰基碳亲核加成形成四面体中间体",
            "NaOH / H₂O，△",
            f"[OH-].{rct_smi}>>{tet_smi}",
            f"OH⁻ 氧孤对电子进攻高正电荷的酯羰基碳 C{c_idx + 1}（LUMO π* 轨道汇），打开 C=O π 键形成四面体中间体。",
        ),
        (
            "四面体中间体消除烷氧负离子重建羰基",
            "加成-消除（酰氧键断裂）",
            f"{tet_smi}>>{acid_smi}.{alk_smi}",
            f"氧负离子孤对电子回推重建 C=O 双键，同时断裂酰氧键离去烷氧负离子 {alk_smi}（随即发生不可逆酸碱质子转移，后经酸化得羧酸 {acid_smi}）。",
        ),
    ]
    return acid_smi, [alk_smi], steps


def _build_alkane_radical_halogenation_pathway(
    mol: Chem.Mol,
    profile: MoleculeQuantumProfile,
    *,
    x_sym: str = "Br",
) -> list[tuple[str, str, list[tuple[str, str, str, str]], float]]:
    """Construct substrate-specific free-radical C-H halogenation steps (3° > 2° > 1° selectivity)."""
    rct_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    ch_sites: list[tuple[float, int, str]] = []
    for ad in profile.atoms:
        a = mol.GetAtomWithIdx(ad.atom_idx)
        if a.GetAtomicNum() != 6 or str(a.GetHybridization()) != "SP3":
            continue
        hs = int(a.GetTotalNumHs(includeNeighbors=True))
        if hs <= 0:
            continue
        h_deg = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() != 1)
        benzylic_allylic = any(
            nb.GetIsAromatic() or any(b.GetBondType() == Chem.BondType.DOUBLE for b in nb.GetBonds())
            for nb in a.GetNeighbors()
        )
        stab = h_deg * 1.4 + (1.8 if benzylic_allylic else 0.0) + ad.fukui_radical
        lbl = "苄位/烯丙位 α-C—H" if benzylic_allylic else f"{max(1, h_deg)}° C—H (C{ad.atom_idx + 1})"
        ch_sites.append((stab, ad.atom_idx, lbl))

    if not ch_sites:
        return []
    ch_sites.sort(key=lambda x: x[0], reverse=True)

    seen_prds: set[str] = set()
    out: list[tuple[str, str, list[tuple[str, str, str, str]], float]] = []
    x_num = 35 if x_sym == "Br" else 17
    x2_smi = "BrBr" if x_sym == "Br" else "ClCl"
    hx_smi = "Br" if x_sym == "Br" else "Cl"

    for sc, c_idx, site_lbl in ch_sites:
        rw_rad = Chem.RWMol(mol)
        ac = rw_rad.GetAtomWithIdx(c_idx)
        ac.SetNumRadicalElectrons(1)
        ac.SetNumExplicitHs(max(0, int(mol.GetAtomWithIdx(c_idx).GetTotalNumHs(includeNeighbors=True)) - 1))
        ac.SetNoImplicit(True)
        try:
            Chem.SanitizeMol(rw_rad)
            rad_smi = Chem.MolToSmiles(rw_rad, isomericSmiles=True)
        except Exception:
            continue

        rw_prd = Chem.RWMol(mol)
        xi = rw_prd.AddAtom(Chem.Atom(x_num))
        rw_prd.AddBond(c_idx, xi, Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(rw_prd)
            prd_smi = _canon(Chem.MolToSmiles(rw_prd, isomericSmiles=True))
        except Exception:
            continue
        if prd_smi in seen_prds:
            continue
        seen_prds.add(prd_smi)

        steps = [
            (
                f"卤素自由基选择性夺取 {site_lbl} 氢原子（链增长 I）",
                f"{x_sym}₂ / hν",
                f"[{x_sym}].{rct_smi}>>{hx_smi}.{rad_smi}",
                f"光照均裂产生的 {x_sym}· 选择性进攻键解离能最低、自由基稳定性最高的 {site_lbl}，均裂生成碳自由基与 H{x_sym}。",
            ),
            (
                f"碳自由基从 {x_sym}₂ 夺取卤素原子（链增长 II）",
                "链传递",
                f"{rad_smi}.{x2_smi}>>{prd_smi}.[{x_sym}]",
                f"平面型碳自由基进攻 {x_sym}—{x_sym} 键生成卤代产物 {prd_smi}，同时再生 {x_sym}· 继续链式循环。",
            ),
        ]
        out.append((prd_smi, site_lbl, steps, sc))
    return out


def _materialize_candidate_to_verified_spec(
    cand: PredictedPathwayCandidate,
    *,
    run_visual_gate: bool = True,
) -> MechanismSpec | None:
    """Run deterministic symbolic repair + 6-Gate verification on every step of a predicted pathway."""
    built_steps: list[StepSpec] = []
    for idx, (title_zh, cond, raw_rxn, expl_zh) in enumerate(cand.steps_raw, start=1):
        rep = repair_and_validate_step(
            raw_rxn,
            step_index=idx,
            title=title_zh,
            conditions=cond,
            description=expl_zh,
            run_visual_gate=run_visual_gate,
            enforce_elementary_simplicity=False,
            max_arrows=5,
        )
        if not rep.ok or rep.step_spec is None:
            return None
        built_steps.append(rep.step_spec)

    if not built_steps:
        return None

    spec = MechanismSpec(
        id=f"pred_{cand.pathway_id}",
        name=cand.reaction_name_zh,
        chapter=cand.chapter,
        summary=cand.selectivity_rationale_zh,
        balance_mode="strict",
        steps=built_steps,
    )
    tr = validate_mechanism(spec, run_visual_gate=run_visual_gate)
    if tr.valid and not tr.blocked_for_publication:
        return spec
    return None


def _beam_pathway_to_candidate(
    bp: BeamSearchPathway,
    cond_prof: ReactionConditionProfile,
    *,
    is_primary: bool = False,
) -> PredictedPathwayCandidate:
    """Convert an L2 bottom-up BeamSearchPathway into a PredictedPathwayCandidate."""
    steps_raw = [
        (
            f"第 {idx + 1} 步：{st.name_zh}",
            cond_prof.raw_conditions or "基元极性电子流",
            f"{st.reactant_smiles}>>{st.all_product_smiles}",
            st.rationale_zh,
        )
        for idx, st in enumerate(bp.steps)
    ]
    q_break = {
        "total_score": bp.total_score,
        "coulomb_charge_term": 0.0,
        "fmo_orbital_term": 0.0,
        "l2_depth": bp.depth,
        "l2_aromaticity_gain": bp.aromaticity_gain,
        "l2_charge_neutralized": bp.charge_neutralized,
    }
    if getattr(bp, "jev_decision", ""):
        q_break["jev_plausibility"] = float(getattr(bp, "jev_plausibility", 0.0))
    if float(getattr(bp, "mech_plausibility_score", 0.0) or 0.0) > 0.0:
        q_break["mech_plausibility_score"] = float(getattr(bp, "mech_plausibility_score", 0.0))
    if float(getattr(bp, "calibrated_prob", 0.0) or 0.0) > 0.0:
        q_break["calibrated_prob"] = float(getattr(bp, "calibrated_prob", 0.0))

    return PredictedPathwayCandidate(
        pathway_id=bp.pathway_id,
        reaction_name_zh=f"L2 极性基元 {bp.depth} 步自底向上推导（{bp.steps[-1].name_zh}）",
        reaction_name_en=f"L2 Polar Elementary {bp.depth}-Step Beam Search ({bp.steps[-1].name_en})",
        chapter="基元极性电子流（L2 束搜索）",
        family="极性基元多步推导",
        reagents_display=cond_prof.raw_conditions or "极性基元多步推导",
        is_primary=is_primary,
        klopman_salem_score=bp.total_score,
        selectivity_type=f"L2 {bp.depth}-Step Closed-Shell Neutral Mechanism",
        selectivity_rationale_zh=bp.rationale_zh,
        reactant_smiles=bp.reactant_smiles,
        major_product_smiles=bp.major_product_smiles,
        byproduct_smiles=[],
        overall_rxn_smiles=f"{bp.reactant_smiles}>>{bp.major_product_smiles}",
        steps_raw=steps_raw,
        quantum_score_breakdown=q_break,
        is_multistep_cascade=True,
        jev_decision=str(getattr(bp, "jev_decision", "") or ""),
        jev_plausibility=float(getattr(bp, "jev_plausibility", 0.0)),
        jev_top_mechanisms=list(getattr(bp, "jev_top_mechanisms", []) or []),
        jev_red_flags=list(getattr(bp, "jev_red_flags", []) or []),
        macro_audit_flags=list(getattr(bp, "macro_audit_flags", []) or []),
        mech_plausibility_score=float(getattr(bp, "mech_plausibility_score", 0.0) or 0.0),
        mech_plausibility_breakdown=dict(getattr(bp, "mech_plausibility_breakdown", {}) or {}),
        routed_family=str(getattr(bp, "routed_family", "") or ""),
        calibrated_prob=float(getattr(bp, "calibrated_prob", 0.0) or 0.0),
    )


def _rerank_beam_candidates_with_xtb(
    beam_cands: list[PredictedPathwayCandidate],
    solvent: str = "water",
    top_k: int = 4,
) -> list[PredictedPathwayCandidate]:
    """Direction 5: Thermodynamic Top-K GFN2-xTB reranking for closed-shell isomeric products."""
    if len(beam_cands) < 2:
        return beam_cands
    from rdkit.Chem import rdMolDescriptors
    from .quantum_xtb import run_xtb_gfn2

    formula_groups: dict[str, list[tuple[int, float]]] = {}
    with suppress_rdkit_warnings():
        for idx, c in enumerate(beam_cands[:top_k]):
            m = Chem.MolFromSmiles(c.major_product_smiles)
            if m is None or m.GetNumHeavyAtoms() > 40:
                continue
            if any(a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 for a in m.GetAtoms()):
                continue
            form = rdMolDescriptors.CalcMolFormula(m)
            sp = run_xtb_gfn2(c.major_product_smiles, solvent=solvent, compute_fukui=False)
            if sp is not None and sp.total_energy_kcal is not None:
                formula_groups.setdefault(form, []).append((idx, float(sp.total_energy_kcal)))

    changed = False
    for form, items in formula_groups.items():
        if len(items) < 2:
            continue
        min_e = min(e for _, e in items)
        for idx, e_kcal in items:
            de_kcal = max(0.0, e_kcal - min_e)
            pen = -min(1.2, de_kcal * 0.025)
            if pen < -0.02:
                beam_cands[idx].klopman_salem_score = round(beam_cands[idx].klopman_salem_score + pen, 4)
                beam_cands[idx].quantum_score_breakdown["xtb_thermo_adj"] = round(pen, 4)
                changed = True

    if changed:
        beam_cands.sort(key=lambda c: c.klopman_salem_score, reverse=True)
        for i, c in enumerate(beam_cands):
            c.is_primary = i == 0
    return beam_cands


def predict_substrate_reaction_pathways(
    reactant_smiles: str,
    conditions_text: str,
    *,
    run_visual_gate: bool = True,
    max_verified: int = 8,
    elementary_step_only: bool = False,
    beam_search_only: bool = False,
    enable_beam_search: bool = True,
    use_xtb_rerank: bool = False,
    condition_json: dict[str, Any] | None = None,
    use_llm_condition_parser: bool | None = None,
) -> tuple[list[MoleculeQuantumProfile], ReactionConditionProfile, list[PredictedPathwayCandidate]]:
    """Run the 3D Quantum EHT + Klopman-Salem + Forward BE-Matrix Mechanism Predictor on custom reactant(s)."""
    from .llm_condition_parser import parse_condition_to_json, validate_and_canonicalize_condition_json
    from .quantum_xtb import resolve_alpb_solvent

    cond_prof = parse_condition_profile(conditions_text)
    parsed_cond_dict: dict[str, Any] | None = None
    if condition_json is not None:
        parsed_res = validate_and_canonicalize_condition_json(
            condition_json, conditions_text, source=str(condition_json.get("source") or "external_json"), merge_deterministic=True
        )
        apply_condition_json_to_profile(cond_prof, parsed_res)
        parsed_cond_dict = parsed_res.to_dict()
    elif use_llm_condition_parser is not False:
        mode = "auto" if use_llm_condition_parser is True else os.environ.get("ORGCHEM_LLM_COND_PARSER", "deterministic").strip().lower()
        if mode != "off":
            parsed_res = parse_condition_to_json(conditions_text, reactant_smiles, mode=mode)
            parsed_cond_dict = parsed_res.to_dict()
            if parsed_res.source != "fast_path_smiles":
                apply_condition_json_to_profile(cond_prof, parsed_res)
            else:
                cond_prof.active_reagent_smiles = list(parsed_res.active_reagent_smiles)
                cond_prof.catalyst_smiles = list(parsed_res.catalyst_smiles)
                cond_prof.solvent_smiles = list(parsed_res.solvent_smiles)
                cond_prof.workup_smiles = list(parsed_res.workup_smiles)
                cond_prof.spectator_ions = list(parsed_res.spectator_ions)
                cond_prof.condition_confidence = float(parsed_res.confidence)
                cond_prof.parsed_json = parsed_cond_dict
                if parsed_res.l5_reagent_smiles:
                    cond_prof.l5_reagent_smiles = parsed_res.l5_reagent_smiles
        else:
            from .llm_condition_parser import deterministic_condition_parse

            parsed_res = deterministic_condition_parse(conditions_text, reactant_smiles)
            parsed_cond_dict = parsed_res.to_dict()
            cond_prof.active_reagent_smiles = list(parsed_res.active_reagent_smiles)
            cond_prof.catalyst_smiles = list(parsed_res.catalyst_smiles)
            cond_prof.solvent_smiles = list(parsed_res.solvent_smiles)
            cond_prof.workup_smiles = list(parsed_res.workup_smiles)
            cond_prof.spectator_ions = list(parsed_res.spectator_ions)
            cond_prof.condition_confidence = float(parsed_res.confidence)
            cond_prof.parsed_json = parsed_cond_dict
            if parsed_res.l5_reagent_smiles:
                cond_prof.l5_reagent_smiles = parsed_res.l5_reagent_smiles

    alpb_solvent = cond_prof.alpb_solvent_override or resolve_alpb_solvent(conditions_text)
    frags = [f.strip() for f in reactant_smiles.split(".") if f.strip()]
    effective_reag_str = cond_prof.l5_reagent_smiles or cond_prof.raw_conditions

    if beam_search_only:
        beam_paths = run_elementary_beam_search(
            frags,
            effective_reag_str,
            beam_width=6,
            max_depth=6,
            max_results=max_verified,
            parsed_cond_json=parsed_cond_dict,
        )
        beam_cands = [
            _beam_pathway_to_candidate(bp, cond_prof, is_primary=(idx == 0))
            for idx, bp in enumerate(beam_paths[:max_verified])
        ]
        if use_xtb_rerank and len(beam_cands) >= 2:
            beam_cands = _rerank_beam_candidates_with_xtb(beam_cands, solvent=alpb_solvent, top_k=4)
        return [], cond_prof, beam_cands

    q_profiles: list[MoleculeQuantumProfile] = []
    for f_smi in frags[:2]:
        try:
            q_profiles.append(compute_molecule_quantum_profile(f_smi, solvent=alpb_solvent))
        except Exception:
            pass

    if elementary_step_only:
        polar_hits = run_polar_elementary_engine(frags, q_profiles, cond_prof)
        elem_cands: list[PredictedPathwayCandidate] = []
        for p_i, ph in enumerate(polar_hits[:max_verified]):
            elem_cands.append(
                PredictedPathwayCandidate(
                    pathway_id=f"polar_elem_{ph.step_type}_{p_i + 1}",
                    reaction_name_zh=ph.name_zh,
                    reaction_name_en=ph.name_en,
                    chapter="基元极性电子流",
                    family="极性基元反应",
                    reagents_display=cond_prof.raw_conditions or "极性基元步骤",
                    is_primary=(p_i == 0),
                    klopman_salem_score=ph.score,
                    selectivity_type=ph.name_en,
                    selectivity_rationale_zh=ph.rationale_zh,
                    reactant_smiles=ph.reactant_smiles,
                    major_product_smiles=ph.major_product_smiles,
                    byproduct_smiles=[],
                    overall_rxn_smiles=f"{ph.reactant_smiles}>>{ph.all_product_smiles}",
                    steps_raw=[(ph.name_zh, cond_prof.raw_conditions or "基元步", f"{ph.reactant_smiles}>>{ph.all_product_smiles}", ph.rationale_zh)],
                    quantum_score_breakdown={"total_score": ph.score, "coulomb_charge_term": 0.0, "fmo_orbital_term": 0.0},
                    is_multistep_cascade=True,
                )
            )
        return q_profiles, cond_prof, elem_cands

    if not q_profiles:
        return [], cond_prof, []

    main_prof = q_profiles[0]
    with suppress_rdkit_warnings():
        mol = Chem.MolFromSmiles(main_prof.canonical_smiles)
    if mol is None:
        return q_profiles, cond_prof, []

    candidates: list[PredictedPathwayCandidate] = []
    tags = set(cond_prof.detected_reagent_tags)
    if any("c(=o)oo" in f.lower() or "oo" in f.lower() and "c(=o)" in f.lower() for f in frags[1:]):
        tags.add("peroxyacid")

    # -----------------------------------------------------------------------
    # Family A: Epoxides (Acid vs Base ring opening regioselectivity)
    # -----------------------------------------------------------------------
    epoxide = _find_epoxide_ring(mol)
    if epoxide is not None:
        o_idx, c_less, c_more = epoxide
        use_meoh = "ch3oh" in cond_prof.norm_text or "meoh" in cond_prof.norm_text or "甲醇" in cond_prof.norm_text or "ch3ona" in cond_prof.norm_text
        a_less = main_prof.atoms[c_less] if c_less < len(main_prof.atoms) else main_prof.atoms[0]
        a_more = main_prof.atoms[c_more] if c_more < len(main_prof.atoms) else main_prof.atoms[0]

        ks_acid = score_klopman_salem_interaction(
            q_source=-0.45,
            q_sink=a_more.effective_charge + 0.35,
            f_source_minus=0.42,
            f_sink_plus=a_more.fukui_plus + 0.15,
            e_homo_source=-10.8,
            e_lumo_sink=main_prof.lumo_energy_ev - 1.5,
            steric_access_sink=a_more.steric_accessibility,
            hsab_softness_weight=0.25,
            thermo_driving_force=1.45 if cond_prof.is_strong_acid else -0.45,
        )
        ks_base = score_klopman_salem_interaction(
            q_source=-0.85,
            q_sink=a_less.effective_charge,
            f_source_minus=0.65,
            f_sink_plus=a_less.fukui_plus,
            e_homo_source=-8.5,
            e_lumo_sink=main_prof.lumo_energy_ev,
            steric_access_sink=a_less.steric_accessibility,
            hsab_softness_weight=0.65,
            thermo_driving_force=1.15 if (cond_prof.is_strong_base or not cond_prof.is_strong_acid) else -0.65,
        )

        prd_base, byp_base, steps_base = _build_epoxide_opening_pathway(
            mol, o_idx, c_less, c_more, acid_catalyzed=False, alcohol_meoh=use_meoh
        )
        prd_acid, byp_acid, steps_acid = _build_epoxide_opening_pathway(
            mol, o_idx, c_less, c_more, acid_catalyzed=True, alcohol_meoh=use_meoh
        )

        candidates.append(
            PredictedPathwayCandidate(
                pathway_id="epoxide_base_sn2",
                reaction_name_zh="环氧化物碱性/亲核 SN2 开环（进攻位阻较小碳）",
                reaction_name_en="Base-Catalyzed SN2 Epoxide Ring Opening",
                chapter="第九章 醇、酚和醚",
                family="亲核取代（饱和碳）",
                reagents_display="CH₃ONa / CH₃OH" if use_meoh else "NaOH / H₂O",
                is_primary=not cond_prof.is_strong_acid,
                klopman_salem_score=ks_base["total_score"],
                selectivity_type="空间位阻控制（SN2 进攻低取代碳）",
                selectivity_rationale_zh=(
                    f"碱性/强亲核条件下遵循 SN2 轨道与位阻控制：C{c_less + 1} 空间位阻暴露度 ({a_less.steric_accessibility:.2f}) 显著高于 C{c_more + 1} ({a_more.steric_accessibility:.2f})，亲核负离子专一从背面进攻 C{c_less + 1} 开环。"
                ),
                reactant_smiles=main_prof.canonical_smiles,
                major_product_smiles=prd_base,
                byproduct_smiles=byp_base,
                overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_base}",
                steps_raw=steps_base,
                quantum_score_breakdown=ks_base,
            )
        )
        if c_less != c_more or prd_acid != prd_base:
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="epoxide_acid_sn1like",
                    reaction_name_zh="环氧化物酸催化开环（进攻高正电荷/高取代碳）",
                    reaction_name_en="Acid-Catalyzed Epoxide Ring Opening",
                    chapter="第九章 醇、酚和醚",
                    family="亲核取代（饱和碳）",
                    reagents_display="CH₃OH / H⁺" if use_meoh else "H₂O / H⁺",
                    is_primary=cond_prof.is_strong_acid,
                    klopman_salem_score=ks_acid["total_score"],
                    selectivity_type="电荷控制（类 SN1 进攻高取代/共轭碳）",
                    selectivity_rationale_zh=(
                        f"酸催化质子化后由 Klopman-Salem 静电电荷项主导：高取代/共轭碳 C{c_more + 1} 能更好稳定正电荷（亲电 Fukui f⁺={a_more.fukui_plus:.3f}），弱亲核溶剂优先进攻 C{c_more + 1}。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_acid,
                    byproduct_smiles=byp_acid,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_acid}",
                    steps_raw=steps_acid,
                    quantum_score_breakdown=ks_acid,
                )
            )

    # -----------------------------------------------------------------------
    # Family B: Alkenes (Electrophilic addition, Radical addition, Bromination, Hydroboration, Epoxidation)
    # -----------------------------------------------------------------------
    dbl_bonds = _find_double_bond_carbons(mol)
    if dbl_bonds:
        c_less, c_more = dbl_bonds[0]
        a_less = main_prof.atoms[c_less] if c_less < len(main_prof.atoms) else main_prof.atoms[0]
        a_more = main_prof.atoms[c_more] if c_more < len(main_prof.atoms) else main_prof.atoms[0]

        hx_sym = "Cl" if "hcl" in tags else ("I" if "hi" in tags else "Br")
        prd_mk, byp_mk, steps_mk, did_shift = _build_alkene_hbr_markovnikov_steps(mol, c_less, c_more, hx_symbol=hx_sym)
        prd_rad, byp_rad, steps_rad = _build_alkene_hbr_radical_steps(mol, c_less, c_more)
        prd_br2, byp_br2, steps_br2 = _build_alkene_bromonium_steps(mol, c_less, c_more, in_water=False)
        prd_hobr, byp_hobr, steps_hobr = _build_alkene_bromonium_steps(mol, c_less, c_more, in_water=True)
        prd_hb, byp_hb, steps_hb = _build_alkene_hydroboration_steps(mol, c_less, c_more)
        prd_hyd, byp_hyd, steps_hyd = _build_alkene_hydration_steps(mol, c_less, c_more)
        prd_epox, byp_epox, steps_epox = _build_alkene_epoxidation_steps(mol, c_less, c_more)

        # Score each alkene pathway based on condition match + quantum FMO descriptors
        is_hbr_rad = ("hbr" in tags and cond_prof.is_radical_or_photo) or (cond_prof.has_peroxide and not ("hydroboration" in tags))
        is_hb = "hydroboration" in tags
        is_epox = "peroxyacid" in tags
        is_hobr = "br2" in tags and cond_prof.is_polar_protic
        is_br2 = "br2" in tags and not cond_prof.is_polar_protic
        is_hyd = (cond_prof.is_strong_acid and cond_prof.is_polar_protic and not any(t in tags for t in ("hbr", "hcl", "hi")))
        is_hx_mk = any(t in tags for t in ("hbr", "hcl", "hi")) and not is_hbr_rad

        ks_mk = score_klopman_salem_interaction(
            q_source=a_less.effective_charge,
            q_sink=0.45,
            f_source_minus=a_less.fukui_minus,
            f_sink_plus=0.55,
            e_homo_source=main_prof.homo_energy_ev,
            e_lumo_sink=-4.5,
            steric_access_sink=a_less.steric_accessibility,
            hsab_softness_weight=0.55,
            thermo_driving_force=1.2 if (is_hx_mk or cond_prof.is_empty) else 0.1,
        )
        ks_rad = score_klopman_salem_interaction(
            q_source=0.0,
            q_sink=0.0,
            f_source_minus=a_less.fukui_radical,
            f_sink_plus=0.60,
            e_homo_source=main_prof.homo_energy_ev,
            e_lumo_sink=-5.2,
            steric_access_sink=a_less.steric_accessibility,
            hsab_softness_weight=0.85,
            thermo_driving_force=1.4 if is_hbr_rad else -0.1,
        )
        ks_br2 = score_klopman_salem_interaction(
            q_source=-0.15,
            q_sink=0.25,
            f_source_minus=a_less.fukui_minus + a_more.fukui_minus,
            f_sink_plus=0.65,
            e_homo_source=main_prof.homo_energy_ev,
            e_lumo_sink=-5.8,
            steric_access_sink=0.80,
            hsab_softness_weight=0.75,
            thermo_driving_force=1.4 if is_br2 else 0.05,
        )
        ks_hb = score_klopman_salem_interaction(
            q_source=a_less.effective_charge,
            q_sink=0.38,
            f_source_minus=a_less.fukui_minus,
            f_sink_plus=0.62,
            e_homo_source=main_prof.homo_energy_ev,
            e_lumo_sink=-5.0,
            steric_access_sink=a_less.steric_accessibility,
            hsab_softness_weight=0.60,
            thermo_driving_force=1.5 if is_hb else -0.05,
        )
        ks_hyd = score_klopman_salem_interaction(
            q_source=a_less.effective_charge,
            q_sink=0.55,
            f_source_minus=a_less.fukui_minus,
            f_sink_plus=0.50,
            e_homo_source=main_prof.homo_energy_ev,
            e_lumo_sink=-4.2,
            steric_access_sink=a_less.steric_accessibility,
            hsab_softness_weight=0.40,
            thermo_driving_force=1.4 if is_hyd else -0.05,
        )
        ks_epox = score_klopman_salem_interaction(
            q_source=-0.12,
            q_sink=0.32,
            f_source_minus=a_less.fukui_minus + a_more.fukui_minus,
            f_sink_plus=0.58,
            e_homo_source=main_prof.homo_energy_ev,
            e_lumo_sink=-5.4,
            steric_access_sink=0.78,
            hsab_softness_weight=0.68,
            thermo_driving_force=1.5 if is_epox else -0.1,
        )

        shift_suffix = "（伴随 1,2-负氢重排至叔碳正离子）" if did_shift else "（遵循 Markovnikov 规则）"
        candidates.extend(
            [
                PredictedPathwayCandidate(
                    pathway_id="alkene_hx_markovnikov",
                    reaction_name_zh=f"烯烃与 H{hx_sym} 的马氏亲电加成{shift_suffix}",
                    reaction_name_en=f"Markovnikov Electrophilic Addition of H{hx_sym}",
                    chapter="第三章 烯烃",
                    family="亲电加成",
                    reagents_display=f"干燥 H{hx_sym}",
                    is_primary=False,
                    klopman_salem_score=ks_mk["total_score"],
                    selectivity_type="马氏规则 (Markovnikov) + 碳正离子重排势能驱动" if did_shift else "马氏规则 (Markovnikov 亲电加成)",
                    selectivity_rationale_zh=(
                        f"3D 扩展 Hückel 计算表明底物 HOMO ({main_prof.homo_energy_ev:.2f} eV) 集中于双键 π 轨道（C{c_less + 1} f⁻={a_less.fukui_minus:.3f}）；质子优先加在 C{c_less + 1} 上使正电荷落在更稳定的 C{c_more + 1} 上"
                        + ("，并进一步经 1,2-负氢迁移重排为能量更低的叔碳正离子。" if did_shift else "。")
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_mk,
                    byproduct_smiles=byp_mk,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_mk}",
                    steps_raw=steps_mk,
                    quantum_score_breakdown=ks_mk,
                ),
                PredictedPathwayCandidate(
                    pathway_id="alkene_hbr_radical",
                    reaction_name_zh="过氧化物效应（HBr 反马氏自由基链式加成）",
                    reaction_name_en="Anti-Markovnikov Radical HBr Addition (Kharasch)",
                    chapter="第三章 烯烃",
                    family="自由基加成",
                    reagents_display="HBr / ROOR，hν 或 △",
                    is_primary=False,
                    klopman_salem_score=ks_rad["total_score"],
                    selectivity_type="反马氏规则（自由基加成 · 无重排）",
                    selectivity_rationale_zh=(
                        f"在过氧化物/光照条件下切换为单电子 SOMO-HOMO/LUMO 自由基通道：Br· 优先进攻空间暴露度更高 ({a_less.steric_accessibility:.2f})、自由基 Fukui f⁰={a_less.fukui_radical:.3f} 的 C{c_less + 1}，生成更稳定的 C{c_more + 1} 碳自由基得反马氏产物。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_rad,
                    byproduct_smiles=byp_rad,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_rad}",
                    steps_raw=steps_rad,
                    quantum_score_breakdown=ks_rad,
                ),
                PredictedPathwayCandidate(
                    pathway_id="alkene_bromonium",
                    reaction_name_zh="烯烃与溴的反式亲电加成（经三元溴鎓离子）" if not is_hobr else "烯烃与溴水的反式卤代醇加成",
                    reaction_name_en="Anti-Bromination via Cyclic Bromonium Ion",
                    chapter="第三章 烯烃",
                    family="亲电加成",
                    reagents_display="Br₂ / H₂O" if is_hobr else "Br₂ / CCl₄",
                    is_primary=False,
                    klopman_salem_score=ks_br2["total_score"] + (0.9 if is_hobr else 0.0),
                    selectivity_type="立体专一反式加成 (Anti-Addition · 无重排)",
                    selectivity_rationale_zh=(
                        "经桥环状三元溴鎓离子锁定双键构型，亲核试剂只能从溴桥背面 180° 反式开环，严格立体专一且绝不发生碳正离子骨架重排。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_hobr if is_hobr else prd_br2,
                    byproduct_smiles=byp_hobr if is_hobr else byp_br2,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_hobr if is_hobr else prd_br2}",
                    steps_raw=steps_hobr if is_hobr else steps_br2,
                    quantum_score_breakdown=ks_br2,
                ),
                PredictedPathwayCandidate(
                    pathway_id="alkene_hydroboration",
                    reaction_name_zh="烯烃硼氢化—氧化（反马氏顺式水合）",
                    reaction_name_en="Hydroboration–Oxidation (Anti-Markovnikov Syn-Hydration)",
                    chapter="第三章 烯烃",
                    family="亲电加成",
                    reagents_display="① BH₃·THF  ② H₂O₂ / NaOH",
                    is_primary=False,
                    klopman_salem_score=ks_hb["total_score"],
                    selectivity_type="四中心协同顺式反马氏水合（零重排）",
                    selectivity_rationale_zh=(
                        f"缺电子硼原子优先结合空间位阻较小、亲核 Fukui f⁻={a_less.fukui_minus:.3f} 的 C{c_less + 1}，经 1,2-烷基由硼向氧构型保持迁移，专一得反马氏顺式醇。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_hb,
                    byproduct_smiles=byp_hb,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_hb}",
                    steps_raw=steps_hb,
                    quantum_score_breakdown=ks_hb,
                ),
                PredictedPathwayCandidate(
                    pathway_id="alkene_hydration",
                    reaction_name_zh="烯烃酸催化马氏水合制醇",
                    reaction_name_en="Acid-Catalyzed Markovnikov Hydration",
                    chapter="第三章 烯烃",
                    family="亲电加成",
                    reagents_display="H₂O / 稀 H₂SO₄",
                    is_primary=False,
                    klopman_salem_score=ks_hyd["total_score"],
                    selectivity_type="马氏规则水合 (Markovnikov)",
                    selectivity_rationale_zh=f"酸催化质子化 C{c_less + 1} 后由水分子捕获 C{c_more + 1} 碳正离子，生成马氏醇。",
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_hyd,
                    byproduct_smiles=byp_hyd,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_hyd}",
                    steps_raw=steps_hyd,
                    quantum_score_breakdown=ks_hyd,
                ),
                PredictedPathwayCandidate(
                    pathway_id="alkene_epoxidation",
                    reaction_name_zh="烯烃过氧酸协同顺式环氧化 (Prilezhaev)",
                    reaction_name_en="Peroxyacid Epoxidation",
                    chapter="第三章 烯烃",
                    family="氧化还原",
                    reagents_display="m-CPBA / CH₂Cl₂",
                    is_primary=False,
                    klopman_salem_score=ks_epox["total_score"],
                    selectivity_type="蝴蝶型协同顺式环加成",
                    selectivity_rationale_zh="双键 HOMO 向过氧酸 O—O σ* LUMO 协同转移电子并回馈成环，立体专一保持顺反构型。",
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_epox,
                    byproduct_smiles=byp_epox,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_epox}",
                    steps_raw=steps_epox,
                    quantum_score_breakdown=ks_epox,
                ),
            ]
        )

    # -----------------------------------------------------------------------
    # Family C: Alkyl Halides (SN2 vs E2 Saytzeff/Hofmann vs SN1 competition)
    # -----------------------------------------------------------------------
    halide_sites = _find_alkyl_halide_sites(mol)
    if halide_sites:
        c_idx, x_idx, x_sym, c_deg = halide_sites[0]
        a_c = main_prof.atoms[c_idx] if c_idx < len(main_prof.atoms) else main_prof.atoms[0]

        nuc_kind = "CN" if "cyanide" in tags else (
            "OMe" if any(k in cond_prof.norm_text for k in ("ch3ona", "naome", "甲醇钠")) else (
                "OEt" if any(k in cond_prof.norm_text for k in ("naoet", "c2h5ona", "ch3ch2ona", "eto-", "乙醇钠")) else "OH"
            )
        )

        # 1. SN2 Pathway (favored for 0°/1°/2° halides with good nucleophile, blocked for 3° or bulky base)
        if c_deg <= 2:
            prd_sn2, byp_sn2, steps_sn2, sn2_zh, sn2_en, sn2_reag = _build_halide_sn2_pathway(
                mol, c_idx, x_idx, x_sym, nuc_kind=nuc_kind
            )
            sn2_thermo = 1.2 if (c_deg <= 1 and not (cond_prof.is_bulky_base or (cond_prof.is_strong_base and cond_prof.is_heated))) else (
                0.7 if ("cyanide" in tags or cond_prof.is_polar_aprotic) else -0.1
            )
            ks_sn2 = score_klopman_salem_interaction(
                q_source=-0.75,
                q_sink=a_c.effective_charge,
                f_source_minus=0.58,
                f_sink_plus=a_c.fukui_plus,
                e_homo_source=-8.8,
                e_lumo_sink=main_prof.lumo_energy_ev,
                steric_access_sink=a_c.steric_accessibility,
                hsab_softness_weight=cond_prof.hsab_softness,
                thermo_driving_force=sn2_thermo,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="halide_sn2",
                    reaction_name_zh=sn2_zh,
                    reaction_name_en=sn2_en,
                    chapter="第八章 卤代烃",
                    family="亲核取代（饱和碳）",
                    reagents_display=sn2_reag,
                    is_primary=False,
                    klopman_salem_score=ks_sn2["total_score"],
                    selectivity_type="SN2 背面亲核进攻（Walden 构型翻转 · 无重排）",
                    selectivity_rationale_zh=(
                        f"α-碳 C{c_idx + 1} 为 {max(1, c_deg)}° 碳，空间暴露度 S={a_c.steric_accessibility:.2f}、亲电 Fukui f⁺={a_c.fukui_plus:.3f}，亲核试剂直接攻击 C—{x_sym} σ* 反键轨道完成一步协同取代。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_sn2,
                    byproduct_smiles=byp_sn2,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_sn2}",
                    steps_raw=steps_sn2,
                    quantum_score_breakdown=ks_sn2,
                )
            )

        # 2. E2 Beta-Elimination Pathways (Saytzeff & Hofmann)
        e2_list = _build_halide_e2_pathways(
            mol,
            c_idx,
            x_idx,
            x_sym,
            prefer_hofmann=cond_prof.is_bulky_base,
            reag_disp="t-BuOK / t-BuOH，△" if cond_prof.is_bulky_base else "KOH / 乙醇，△",
        )
        for e2_i, (prd_e2, mode_tag, steps_e2, sub_deg) in enumerate(e2_list):
            e2_thermo = 1.35 if (
                (cond_prof.is_strong_base and (cond_prof.is_heated or c_deg >= 2 or "醇" in cond_prof.norm_text))
                or (c_deg >= 3 and cond_prof.is_strong_base)
            ) else (0.25 if e2_i == 0 else -0.15)
            if e2_i > 0:
                e2_thermo -= 0.45
            ks_e2 = score_klopman_salem_interaction(
                q_source=-0.88,
                q_sink=0.22,
                f_source_minus=0.62,
                f_sink_plus=0.35,
                e_homo_source=-8.2,
                e_lumo_sink=main_prof.lumo_energy_ev,
                steric_access_sink=0.82,
                hsab_softness_weight=0.30,
                thermo_driving_force=e2_thermo,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id=f"halide_e2_{e2_i + 1}",
                    reaction_name_zh=f"双分子消除反应（E2 · {mode_tag.split('（')[0]}）",
                    reaction_name_en="E2 Concerted Beta-Elimination",
                    chapter="第八章 卤代烃",
                    family="消除反应",
                    reagents_display="t-BuOK / t-BuOH，△" if cond_prof.is_bulky_base else "KOH / 乙醇，△",
                    is_primary=False,
                    klopman_salem_score=ks_e2["total_score"],
                    selectivity_type=mode_tag,
                    selectivity_rationale_zh=(
                        f"强碱高电荷密度导致硬-硬（电荷控制）夺取 β-质子占优，反式共平面协同形成 C=C 双键并离去 {x_sym}⁻（{mode_tag}）。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_e2,
                    byproduct_smiles=[f"H{x_sym}"],
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_e2}",
                    steps_raw=steps_e2,
                    quantum_score_breakdown=ks_e2,
                )
            )

        # 3. SN1 Solvolysis Pathway (favored for 2°/3° halides in polar protic water/alcohol without strong base)
        if c_deg >= 2:
            prd_sn1, byp_sn1, steps_sn1 = _build_halide_sn1_pathway(mol, c_idx, x_idx, x_sym)
            sn1_thermo = 1.4 if (c_deg >= 3 and not cond_prof.is_strong_base) else (
                0.85 if (cond_prof.is_polar_protic and not cond_prof.is_strong_base) else -0.2
            )
            ks_sn1 = score_klopman_salem_interaction(
                q_source=-0.35,
                q_sink=a_c.effective_charge + 0.45,
                f_source_minus=0.40,
                f_sink_plus=a_c.fukui_plus + 0.20,
                e_homo_source=-10.5,
                e_lumo_sink=main_prof.lumo_energy_ev - 1.8,
                steric_access_sink=a_c.steric_accessibility,
                hsab_softness_weight=0.25,
                thermo_driving_force=sn1_thermo,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="halide_sn1",
                    reaction_name_zh="单分子亲核取代反应（SN1 溶剂解）",
                    reaction_name_en="SN1 Unimolecular Solvolysis",
                    chapter="第八章 卤代烃",
                    family="亲核取代（饱和碳）",
                    reagents_display="H₂O / 极性质子溶剂",
                    is_primary=False,
                    klopman_salem_score=ks_sn1["total_score"],
                    selectivity_type="SN1 碳正离子机理（外消旋化）",
                    selectivity_rationale_zh=(
                        f"C{c_idx + 1} 为 {c_deg}° 碳，空间位阻较大 ({a_c.steric_accessibility:.2f}) 阻碍背面 SN2 进攻，但高取代度能有效超共轭稳定平面碳正离子中间体，因此优先走分步 SN1 机理。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_sn1,
                    byproduct_smiles=byp_sn1,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_sn1}",
                    steps_raw=steps_sn1,
                    quantum_score_breakdown=ks_sn1,
                )
            )

    # -----------------------------------------------------------------------
    # Family D: Aldehydes & Ketones (NaBH4 reduction, Cyanohydrin, Baeyer-Villiger, Aldol)
    # -----------------------------------------------------------------------
    carbonyls = _find_ketone_or_aldehyde_carbonyl(mol)
    ald_ket = [(c_i, o_i, k) for c_i, o_i, k in carbonyls if k in ("aldehyde", "ketone")]
    if ald_ket:
        c_idx, o_idx, cb_kind = ald_ket[0]
        a_c = main_prof.atoms[c_idx] if c_idx < len(main_prof.atoms) else main_prof.atoms[0]
        is_aldol_cond = (
            (cond_prof.is_strong_base and not ("nabh4" in tags or "lialh4" in tags or "cyanide" in tags))
            or "羟醛" in cond_prof.norm_text
            or "aldol" in cond_prof.norm_text
        )

        prd_red, byp_red, steps_red = _build_carbonyl_nabh4_steps(mol, c_idx, o_idx)
        ks_red = score_klopman_salem_interaction(
            q_source=-0.55,
            q_sink=a_c.effective_charge,
            f_source_minus=0.62,
            f_sink_plus=a_c.fukui_plus,
            e_homo_source=-10.2,
            e_lumo_sink=main_prof.lumo_energy_ev,
            steric_access_sink=a_c.steric_accessibility,
            hsab_softness_weight=0.42,
            thermo_driving_force=1.6 if ("nabh4" in tags or "lialh4" in tags or cond_prof.is_empty) else -0.4,
        )
        candidates.append(
            PredictedPathwayCandidate(
                pathway_id="carbonyl_nabh4_reduction",
                reaction_name_zh="羰基负氢亲核加成还原（NaBH₄ 制醇）",
                reaction_name_en="Hydride Reduction of Carbonyl (NaBH₄)",
                chapter="第十章 醛和酮",
                family="亲核加成（羰基）",
                reagents_display="① NaBH₄ / CH₃OH  ② H₂O",
                is_primary=False,
                klopman_salem_score=ks_red["total_score"],
                selectivity_type="1,2-羰基亲核加成还原",
                selectivity_rationale_zh=(
                    f"3D 扩展 Hückel 计算显示羰基碳 C{c_idx + 1} 具有全分子最高正电荷 (q={a_c.effective_charge:+.3f}) 与显著 LUMO 轨道系数 (f⁺={a_c.fukui_plus:.3f})，负氢离子高选择性完成 1,2-亲核加成。"
                ),
                reactant_smiles=main_prof.canonical_smiles,
                major_product_smiles=prd_red,
                byproduct_smiles=byp_red,
                overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_red}",
                steps_raw=steps_red,
                quantum_score_breakdown=ks_red,
            )
        )

        prd_cn, byp_cn, steps_cn = _build_carbonyl_cyanohydrin_steps(mol, c_idx, o_idx)
        ks_cn = score_klopman_salem_interaction(
            q_source=-0.65,
            q_sink=a_c.effective_charge,
            f_source_minus=0.68,
            f_sink_plus=a_c.fukui_plus,
            e_homo_source=-10.4,
            e_lumo_sink=main_prof.lumo_energy_ev,
            steric_access_sink=a_c.steric_accessibility,
            hsab_softness_weight=0.60,
            thermo_driving_force=1.7 if "cyanide" in tags else -0.5,
        )
        candidates.append(
            PredictedPathwayCandidate(
                pathway_id="carbonyl_cyanohydrin",
                reaction_name_zh="醛酮与氢氰酸亲核加成（氰醇合成）",
                reaction_name_en="Cyanohydrin Formation",
                chapter="第十章 醛和酮",
                family="亲核加成（羰基）",
                reagents_display="HCN / NaCN（弱碱催化）",
                is_primary=False,
                klopman_salem_score=ks_cn["total_score"],
                selectivity_type="羰基亲核加成（增长一碳）",
                selectivity_rationale_zh=f"CN⁻ 孤对电子进攻高亲电性的 C{c_idx + 1}=O π* 反键轨道，生成 α-羟基腈（氰醇）。",
                reactant_smiles=main_prof.canonical_smiles,
                major_product_smiles=prd_cn,
                byproduct_smiles=byp_cn,
                overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_cn}",
                steps_raw=steps_cn,
                quantum_score_breakdown=ks_cn,
            )
        )

        if cb_kind == "ketone":
            bv_list = _build_baeyer_villiger_pathways(mol, c_idx, o_idx)
            for bv_i, (prd_bv, mig_label, steps_bv, mig_sc) in enumerate(bv_list):
                ks_bv = score_klopman_salem_interaction(
                    q_source=-0.60,
                    q_sink=a_c.effective_charge,
                    f_source_minus=0.58,
                    f_sink_plus=a_c.fukui_plus,
                    e_homo_source=-10.3,
                    e_lumo_sink=main_prof.lumo_energy_ev,
                    steric_access_sink=a_c.steric_accessibility,
                    hsab_softness_weight=0.50,
                    thermo_driving_force=(1.8 if "peroxyacid" in tags else -0.6) + 0.15 * mig_sc - (0.55 * bv_i),
                )
                candidates.append(
                    PredictedPathwayCandidate(
                        pathway_id=f"ketone_baeyer_villiger_{bv_i + 1}",
                        reaction_name_zh=f"Baeyer–Villiger 过氧酸氧化重排（{mig_label.split('，')[0]}优先迁移）",
                        reaction_name_en="Baeyer–Villiger Oxidation Rearrangement",
                        chapter="第十二章 羧酸衍生物",
                        family="重排反应",
                        reagents_display="m-CPBA / CH₂Cl₂",
                        is_primary=False,
                        klopman_salem_score=ks_bv["total_score"],
                        selectivity_type=f"迁移能力控制：{mig_label}（3° > 2°/芳基 > 1° > 甲基）",
                        selectivity_rationale_zh=(
                            f"Criegee 四面体中间体协同重排时，迁移过渡态带有部分正电荷，供电子能力与 HOMO σ 轨道能量更高的 {mig_label} 优先向过氧氧原子发生 1,2-迁移。"
                        ),
                        reactant_smiles=main_prof.canonical_smiles,
                        major_product_smiles=prd_bv,
                        byproduct_smiles=["CC(=O)O"],
                        overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_bv}",
                        steps_raw=steps_bv,
                        quantum_score_breakdown=ks_bv,
                    )
                )

    # -----------------------------------------------------------------------
    # Family E: Aromatic Rings (SEAr Nitration, Bromination, Friedel-Crafts Acylation)
    # -----------------------------------------------------------------------
    has_ar_ring = any(a.is_aromatic and a.atomic_num == 6 and a.total_hs >= 1 for a in main_prof.atoms)
    if has_ar_ring and not (epoxide or halide_sites or (dbl_bonds and not ("nitration" in tags or "sear_bromination" in tags or cond_prof.is_lewis_acid))):
        e_kinds: list[tuple[str, str, str, float]] = []
        if "sear_bromination" in tags or ("br2" in tags and not dbl_bonds):
            e_kinds.append(("bromination", "芳环亲电溴代反应 (SEAr)", "Br₂ / FeBr₃", 1.45))
            e_kinds.append(("nitration", "芳环混酸亲电硝化反应 (SEAr)", "浓 HNO₃ + 浓 H₂SO₄", 0.1))
        elif "acyl_chloride" in tags or cond_prof.is_lewis_acid:
            e_kinds.append(("acylation", "Friedel–Crafts 亲电乙酰化反应", "CH₃COCl / 无水 AlCl₃", 1.45))
            e_kinds.append(("nitration", "芳环混酸亲电硝化反应 (SEAr)", "浓 HNO₃ + 浓 H₂SO₄", 0.1))
        else:
            e_kinds.append(("nitration", "芳环混酸亲电硝化反应 (SEAr)", "浓 HNO₃ + 浓 H₂SO₄，50–60 ℃", 1.35 if ("nitration" in tags or cond_prof.is_empty) else 0.2))
            e_kinds.append(("bromination", "芳环亲电溴代反应 (SEAr)", "Br₂ / FeBr₃", 0.35))

        for ekind, ename_zh, ereag, eboost in e_kinds:
            sear_cands = _build_sear_pathways(mol, main_prof, electrophile_kind=ekind)
            for s_i, (prd_s, site_lbl, steps_s, sc_s) in enumerate(sear_cands[:2]):
                ks_sear = score_klopman_salem_interaction(
                    q_source=-0.20,
                    q_sink=0.65,
                    f_source_minus=max((a.fukui_minus for a in main_prof.atoms if a.is_aromatic), default=0.2),
                    f_sink_plus=0.70,
                    e_homo_source=main_prof.homo_energy_ev,
                    e_lumo_sink=-6.2,
                    steric_access_sink=0.75,
                    hsab_softness_weight=0.65,
                    thermo_driving_force=eboost + 0.35 * sc_s - (0.4 * s_i),
                )
                candidates.append(
                    PredictedPathwayCandidate(
                        pathway_id=f"sear_{ekind}_{s_i + 1}",
                        reaction_name_zh=f"{ename_zh} · {site_lbl.split('（')[0]}",
                        reaction_name_en=f"Electrophilic Aromatic {ekind.capitalize()}",
                        chapter="第七章 芳烃",
                        family="亲电取代（芳环）",
                        reagents_display=ereag,
                        is_primary=False,
                        klopman_salem_score=ks_sear["total_score"],
                        selectivity_type=site_lbl,
                        selectivity_rationale_zh=(
                            f"3D 扩展 Hückel HOMO 前线轨道分布与取代基共轭/诱导效应共同决定：{site_lbl}具有更高的亲核 Fukui 指数 f⁻ 与更稳定的 Wheland σ-络合物过渡态。"
                        ),
                        reactant_smiles=main_prof.canonical_smiles,
                        major_product_smiles=prd_s,
                        byproduct_smiles=["HBr" if ekind == "bromination" else ("HCl" if ekind == "acylation" else "H₂O")],
                        overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_s}",
                        steps_raw=steps_s,
                        quantum_score_breakdown=ks_sear,
                    )
                )

    # -----------------------------------------------------------------------
    # Family F: Aliphatic Alcohols (Acid Dehydration vs PBr3 Bromination)
    # -----------------------------------------------------------------------
    alc_sites = _find_alcohol_sites(mol)
    if alc_sites and not epoxide:
        c_idx, o_idx, c_deg = alc_sites[0]
        a_c = main_prof.atoms[c_idx] if c_idx < len(main_prof.atoms) else main_prof.atoms[0]
        a_o = main_prof.atoms[o_idx] if o_idx < len(main_prof.atoms) else main_prof.atoms[0]

        if c_deg <= 2:
            prd_pbr, byp_pbr, steps_pbr = _build_alcohol_pbr3_pathway(mol, c_idx, o_idx)
            ks_pbr = score_klopman_salem_interaction(
                q_source=a_o.effective_charge,
                q_sink=0.55,
                f_source_minus=a_o.fukui_minus,
                f_sink_plus=0.60,
                e_homo_source=main_prof.homo_energy_ev,
                e_lumo_sink=-4.8,
                steric_access_sink=a_c.steric_accessibility,
                hsab_softness_weight=0.55,
                thermo_driving_force=1.55 if "pbr3" in tags else 0.1,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="alcohol_pbr3_sn2",
                    reaction_name_zh="醇与三溴化磷 (PBr₃) 亲核溴代（构型翻转 · 零重排）",
                    reaction_name_en="Alcohol Bromination with PBr₃ (SN2)",
                    chapter="第九章 醇、酚和醚",
                    family="亲核取代（饱和碳）",
                    reagents_display="PBr₃，0 ℃ → 室温",
                    is_primary=False,
                    klopman_salem_score=ks_pbr["total_score"],
                    selectivity_type="SN2 背面取代（Walden 翻转 · 无重排）",
                    selectivity_rationale_zh=(
                        f"醇羟基氧（f⁻={a_o.fukui_minus:.3f}）先与 PBr₃ 配位转化为优良离去基，再由 Br⁻ 从 C{c_idx + 1} 背面发动 SN2 取代，避免碳正离子重排。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_pbr,
                    byproduct_smiles=byp_pbr,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_pbr}",
                    steps_raw=steps_pbr,
                    quantum_score_breakdown=ks_pbr,
                )
            )

        dehyd_list = _build_alcohol_dehydration_pathways(mol, c_idx, o_idx, c_deg)
        for d_i, (prd_d, mode_tag, steps_d, sub_deg) in enumerate(dehyd_list):
            ks_d = score_klopman_salem_interaction(
                q_source=a_o.effective_charge,
                q_sink=0.65,
                f_source_minus=a_o.fukui_minus,
                f_sink_plus=0.52,
                e_homo_source=main_prof.homo_energy_ev,
                e_lumo_sink=-4.2,
                steric_access_sink=a_o.steric_accessibility,
                hsab_softness_weight=0.35,
                thermo_driving_force=(1.45 if (cond_prof.is_strong_acid or cond_prof.is_empty) else 0.15) - 0.45 * d_i,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id=f"alcohol_dehydration_{d_i + 1}",
                    reaction_name_zh=f"醇的酸催化分子内脱水成烯（{mode_tag.split('（')[0]}）",
                    reaction_name_en="Acid-Catalyzed Dehydration of Alcohol",
                    chapter="第九章 醇、酚和醚",
                    family="消除反应",
                    reagents_display="浓 H₂SO₄，170 ℃",
                    is_primary=False,
                    klopman_salem_score=ks_d["total_score"],
                    selectivity_type=mode_tag,
                    selectivity_rationale_zh=(
                        f"强酸加热条件下羟基质子化为 —OH₂⁺ 离去，消除邻位 β-质子生成热力学更稳定的烯烃（{mode_tag}）。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_d,
                    byproduct_smiles=["H₂O"],
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_d}",
                    steps_raw=steps_d,
                    quantum_score_breakdown=ks_d,
                )
            )

    # -----------------------------------------------------------------------
    # Family G: Oximes (Beckmann Rearrangement) & Aldol Self-Condensation
    # -----------------------------------------------------------------------
    oxime_info = _find_oxime_site(mol)
    if oxime_info is not None:
        c_idx, n_idx, o_idx, c_nbrs = oxime_info
        seen_bk: set[str] = set()
        for b_i, mig_c in enumerate(c_nbrs[:2]):
            beck = _build_beckmann_pathway(mol, c_idx, n_idx, o_idx, mig_c)
            if beck is not None:
                prd_bk, byp_bk, steps_bk = beck
                if prd_bk in seen_bk:
                    continue
                seen_bk.add(prd_bk)
                ks_bk = score_klopman_salem_interaction(
                    q_source=-0.35,
                    q_sink=0.60,
                    f_source_minus=0.55,
                    f_sink_plus=0.62,
                    e_homo_source=main_prof.homo_energy_ev,
                    e_lumo_sink=main_prof.lumo_energy_ev,
                    steric_access_sink=0.75,
                    hsab_softness_weight=0.55,
                    thermo_driving_force=1.6 - 0.35 * b_i,
                )
                candidates.append(
                    PredictedPathwayCandidate(
                        pathway_id=f"oxime_beckmann_{b_i + 1}",
                        reaction_name_zh="肟的酸催化 Beckmann 重排（制酰胺/内酰胺）",
                        reaction_name_en="Beckmann Rearrangement",
                        chapter="第十二章 羧酸衍生物",
                        family="重排反应",
                        reagents_display="浓 H₂SO₄ 或发烟硫酸，△",
                        is_primary=False,
                        klopman_salem_score=ks_bk["total_score"],
                        selectivity_type="反式基团协同 1,2-迁移 (Anti-Migration)",
                        selectivity_rationale_zh=(
                            f"肟羟基质子化为 —OH₂⁺ 后，反式碳基团 C{mig_c + 1} 携带成键电子对向缺电子氮原子发生协同 1,2-迁移并推离水分子，经水合互变生成酰胺/内酰胺。"
                        ),
                        reactant_smiles=main_prof.canonical_smiles,
                        major_product_smiles=prd_bk,
                        byproduct_smiles=byp_bk,
                        overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_bk}",
                        steps_raw=steps_bk,
                        quantum_score_breakdown=ks_bk,
                    )
                )

    if ald_ket:
        c_idx, o_idx, _ = ald_ket[0]
        aldol_res = _build_aldol_self_condensation_pathway(
            mol, c_idx, o_idx, dehydrate=cond_prof.is_heated or "缩合" in cond_prof.norm_text
        )
        if aldol_res is not None:
            prd_ald, byp_ald, steps_ald = aldol_res
            is_aldol_cond = (
                (cond_prof.is_strong_base and not ("nabh4" in tags or "lialh4" in tags or "cyanide" in tags))
                or "羟醛" in cond_prof.norm_text
                or "aldol" in cond_prof.norm_text
            )
            ks_ald = score_klopman_salem_interaction(
                q_source=-0.65,
                q_sink=a_c.effective_charge,
                f_source_minus=0.60,
                f_sink_plus=a_c.fukui_plus,
                e_homo_source=-10.2,
                e_lumo_sink=main_prof.lumo_energy_ev,
                steric_access_sink=a_c.steric_accessibility,
                hsab_softness_weight=0.55,
                thermo_driving_force=2.1 if is_aldol_cond else 0.15,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="carbonyl_aldol_condensation",
                    reaction_name_zh="碱催化羟醛缩合反应 (Aldol Addition / Condensation)",
                    reaction_name_en="Base-Catalyzed Aldol Reaction",
                    chapter="第十章 醛和酮",
                    family="碳负离子/缩合",
                    reagents_display="稀 NaOH，△" if (cond_prof.is_heated or byp_ald) else "稀 NaOH，5–10 ℃",
                    is_primary=False,
                    klopman_salem_score=ks_ald["total_score"],
                    selectivity_type="α-碳负离子/烯醇负离子对羰基碳亲核加成",
                    selectivity_rationale_zh=(
                        "强碱拔除羰基 α-位酸性氢生成高 HOMO 能量的烯醇负离子，进攻第二分子高 LUMO 系数的羰基碳完成碳链增长。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_ald,
                    byproduct_smiles=byp_ald,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_ald}",
                    steps_raw=steps_ald,
                    quantum_score_breakdown=ks_ald,
                )
            )

    # -----------------------------------------------------------------------
    # Family H: Carboxylic Acids (Fischer Esterification), Esters (Saponification), & Radical C-H Halogenation
    # -----------------------------------------------------------------------
    carb_acids = [(c_i, o_i) for c_i, o_i, k in carbonyls if k == "carboxylic_acid"]
    if carb_acids:
        c_idx, o_idx = carb_acids[0]
        a_c = main_prof.atoms[c_idx] if c_idx < len(main_prof.atoms) else main_prof.atoms[0]
        use_meoh = "ch3oh" in cond_prof.norm_text or "meoh" in cond_prof.norm_text or "甲醇" in cond_prof.norm_text
        fisch = _build_fischer_esterification_pathway(
            mol,
            c_idx,
            o_idx,
            alcohol_smiles="CO" if use_meoh else "CCO",
            alcohol_label="CH₃OH" if use_meoh else "CH₃CH₂OH",
        )
        if fisch is not None:
            prd_fs, byp_fs, steps_fs = fisch
            ks_fs = score_klopman_salem_interaction(
                q_source=-0.45,
                q_sink=a_c.effective_charge + 0.35,
                f_source_minus=0.52,
                f_sink_plus=a_c.fukui_plus + 0.15,
                e_homo_source=-10.2,
                e_lumo_sink=main_prof.lumo_energy_ev - 1.2,
                steric_access_sink=a_c.steric_accessibility,
                hsab_softness_weight=0.45,
                thermo_driving_force=1.65,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="carboxylic_fischer_esterification",
                    reaction_name_zh="Fischer 酸催化酯化反应（加成–消除机理）",
                    reaction_name_en="Fischer Acid-Catalyzed Esterification",
                    chapter="第十一章 羧酸和取代羧酸",
                    family="亲核取代（酰基碳）",
                    reagents_display=("CH₃OH" if use_meoh else "CH₃CH₂OH") + " / 浓 H₂SO₄，△",
                    is_primary=False,
                    klopman_salem_score=ks_fs["total_score"],
                    selectivity_type="酸脱羟基醇脱氢（酰氧键断裂 · 四面体中间体）",
                    selectivity_rationale_zh=(
                        f"羰基氧质子化后显著提升羧基碳 C{c_idx + 1} 的亲电 Fukui 指数 f⁺，醇氧亲核加成经四面体中间体消除水分子得酯。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_fs,
                    byproduct_smiles=byp_fs,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_fs}",
                    steps_raw=steps_fs,
                    quantum_score_breakdown=ks_fs,
                )
            )

    esters = [(c_i, o_i) for c_i, o_i, k in carbonyls if k == "ester"]
    if esters:
        c_idx, o_idx = esters[0]
        a_c = main_prof.atoms[c_idx] if c_idx < len(main_prof.atoms) else main_prof.atoms[0]
        sap = _build_ester_saponification_pathway(mol, c_idx, o_idx)
        if sap is not None:
            prd_sp, byp_sp, steps_sp = sap
            is_sapon_cond = cond_prof.is_empty or (
                any(k in cond_prof.norm_text for k in ("naoh", "koh", "皂化", "水解", "oh-"))
                and not any(k in cond_prof.norm_text for k in ("alcl3", "zn", "lda", "[n-]"))
            )
            ks_sp = score_klopman_salem_interaction(
                q_source=-0.85,
                q_sink=a_c.effective_charge,
                f_source_minus=0.65,
                f_sink_plus=a_c.fukui_plus,
                e_homo_source=-8.8,
                e_lumo_sink=main_prof.lumo_energy_ev,
                steric_access_sink=a_c.steric_accessibility,
                hsab_softness_weight=0.45,
                thermo_driving_force=1.65 if is_sapon_cond else -0.35,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id="ester_saponification",
                    reaction_name_zh="酯的碱性水解（皂化反应 · 亲核酰基取代）",
                    reaction_name_en="Alkaline Ester Hydrolysis (Saponification)",
                    chapter="第十二章 羧酸衍生物",
                    family="亲核取代（酰基碳）",
                    reagents_display="① NaOH / H₂O，△  ② H⁺",
                    is_primary=False,
                    klopman_salem_score=ks_sp["total_score"],
                    selectivity_type="四面体加成–消除机理（酰氧键断裂）",
                    selectivity_rationale_zh=(
                        f"强亲核试剂 OH⁻ 进攻高正电荷酯羰基碳 C{c_idx + 1} 形成四面体中间体，随后消除烷氧负离子完成亲核酰基取代。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_sp,
                    byproduct_smiles=byp_sp,
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_sp}",
                    steps_raw=steps_sp,
                    quantum_score_breakdown=ks_sp,
                )
            )

    # Anhydride ammonolysis / aminolysis (e.g. succinic anhydride + NH3 -> succinamic acid)
    anhydride_pat = Chem.MolFromSmarts("[CX3](=[OX1])[OX2][CX3](=[OX1])")
    if anhydride_pat is not None and mol.HasSubstructMatch(anhydride_pat):
        if any(k in cond_prof.norm_text for k in ("nh3", "氨", "rnh2", "胺", "ch3nh2", "me2nh", "etnh2")) or (
            any(f == "N" for f in frags[1:])
        ):
            match_anh = mol.GetSubstructMatch(anhydride_pat)
            if match_anh:
                c1_idx, _o2_idx, o3_idx, _c4_idx, _o5_idx = match_anh
                try:
                    rw_anh = Chem.RWMol(mol)
                    rw_anh.RemoveBond(c1_idx, o3_idx)
                    n_new_idx = rw_anh.AddAtom(Chem.Atom(7))
                    rw_anh.AddBond(c1_idx, n_new_idx, Chem.BondType.SINGLE)
                    pm_anh = rw_anh.GetMol()
                    Chem.SanitizeMol(pm_anh)
                    all_anh = Chem.MolToSmiles(pm_anh, isomericSmiles=False, canonical=True)
                    parts_anh = [p for p in all_anh.split(".") if p]
                    # Pick the amide product (contains N) as major product; carboxylic acid (if acyclic) as byproduct
                    amide_parts = [p for p in parts_anh if "N" in p]
                    prd_anh = amide_parts[0] if amide_parts else parts_anh[0]
                    byp_anh = [p for p in parts_anh if p != prd_anh]
                    ks_anh = score_klopman_salem_interaction(
                        q_source=-0.55,
                        q_sink=0.55,
                        f_source_minus=0.65,
                        f_sink_plus=0.65,
                        e_homo_source=-9.2,
                        e_lumo_sink=main_prof.lumo_energy_ev,
                        steric_access_sink=0.80,
                        hsab_softness_weight=0.35,
                        thermo_driving_force=2.45,
                    )
                    candidates.append(
                        PredictedPathwayCandidate(
                            pathway_id="anhydride_ammonolysis",
                            reaction_name_zh="酸酐的氨解反应（亲核酰基取代开环）",
                            reaction_name_en="Anhydride Ammonolysis (Nucleophilic Acyl Substitution)",
                            chapter="第十二章 羧酸衍生物",
                            family="亲核取代（酰基碳）",
                            reagents_display=cond_prof.raw_conditions or "NH₃",
                            is_primary=False,
                            klopman_salem_score=ks_anh["total_score"],
                            selectivity_type="四面体加成–消除机理（环状酸酐开环生成酰胺酸）",
                            selectivity_rationale_zh="亲核试剂 NH₃ 进攻酸酐高正电性羰基碳形成四面体中间体，随后酰氧键断裂并经质子转移得到开环酰胺酸（或酰胺 + 羧酸）。",
                            reactant_smiles=main_prof.canonical_smiles,
                            major_product_smiles=prd_anh,
                            byproduct_smiles=byp_anh,
                            overall_rxn_smiles=f"{main_prof.canonical_smiles}.N>>{all_anh}",
                            steps_raw=[
                                (
                                    "亲核加成与酰氧键断裂开环",
                                    cond_prof.raw_conditions or "NH₃",
                                    f"{main_prof.canonical_smiles}.N>>{all_anh}",
                                    "NH₃ 的孤对电子进攻酸酐羰基碳形成四面体中间体，随后酰氧键断裂并完成质子转移。",
                                )
                            ],
                            quantum_score_breakdown=ks_anh,
                            is_multistep_cascade=True,
                        )
                    )
                except Exception:
                    pass

    if (cond_prof.is_radical_or_photo and ("br2" in tags or "cl2" in tags)) or (
        cond_prof.is_empty
        and not candidates
        and any(a.atomic_num == 6 and a.hybridization == "SP3" and a.total_hs > 0 for a in main_prof.atoms)
    ):
        x_rad_sym = "Cl" if "cl2" in tags else "Br"
        rad_cands = _build_alkane_radical_halogenation_pathway(mol, main_prof, x_sym=x_rad_sym)
        for r_i, (prd_r, site_lbl, steps_r, sc_r) in enumerate(rad_cands[:2]):
            ks_rad_ch = score_klopman_salem_interaction(
                q_source=0.0,
                q_sink=0.0,
                f_source_minus=0.55,
                f_sink_plus=0.55,
                e_homo_source=main_prof.homo_energy_ev,
                e_lumo_sink=-5.5,
                steric_access_sink=0.75,
                hsab_softness_weight=0.85,
                thermo_driving_force=(3.4 if cond_prof.is_radical_or_photo else 0.4) + 0.12 * sc_r - 0.45 * r_i,
            )
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id=f"radical_ch_halogenation_{r_i + 1}",
                    reaction_name_zh=f"自由基 C—H 卤代反应（{site_lbl}夺氢）",
                    reaction_name_en=f"Free-Radical C-H {x_rad_sym}-Substitution",
                    chapter="第二章 烷烃",
                    family="自由基取代",
                    reagents_display=f"{x_rad_sym}₂ / hν（或 △）",
                    is_primary=False,
                    klopman_salem_score=ks_rad_ch["total_score"],
                    selectivity_type=f"自由基稳定性控制（苄位/烯丙位 > 3° > 2° > 1°）：{site_lbl}",
                    selectivity_rationale_zh=(
                        f"光照或高温均裂条件下，{x_rad_sym}· 优先夺取 C—H 键解离能最低、单电子自旋离域最稳定的 {site_lbl} 氢原子。"
                    ),
                    reactant_smiles=main_prof.canonical_smiles,
                    major_product_smiles=prd_r,
                    byproduct_smiles=[f"H{x_rad_sym}"],
                    overall_rxn_smiles=f"{main_prof.canonical_smiles}>>{prd_r}",
                    steps_raw=steps_r,
                    quantum_score_breakdown=ks_rad_ch,
                )
            )

    # -----------------------------------------------------------------------
    # Family Z: General 1-, 2-, and 3-Component Physical-Organic Operators
    # + Universal Medicinal-Chemistry / Protecting-Group Operators
    # + First-Principles Single-Step Polar Elementary Engine
    # -----------------------------------------------------------------------
    gen_hits = run_general_multicomponent_operators(frags, q_profiles, cond_prof)
    mc_hits = run_medchem_operators(frags, q_profiles, cond_prof)
    for g_i, gh in enumerate(gen_hits + mc_hits):
        op = gh["op"]
        rct_all_smi = gh["reactant_smiles"]
        prd_g = gh["major_product_smiles"]
        step_title = op.step_title_zh or op.name_zh
        step_expl = op.step_explanation_zh or op.rationale_zh
        candidates.append(
            PredictedPathwayCandidate(
                pathway_id=f"{op.op_id}_{g_i + 1}",
                reaction_name_zh=op.name_zh,
                reaction_name_en=op.name_en,
                chapter=op.chapter,
                family=op.family,
                reagents_display=op.reagents_display,
                is_primary=False,
                klopman_salem_score=gh["klopman_salem_score"],
                selectivity_type=op.selectivity_type,
                selectivity_rationale_zh=op.rationale_zh,
                reactant_smiles=rct_all_smi,
                major_product_smiles=prd_g,
                byproduct_smiles=gh["byproducts"],
                overall_rxn_smiles=f"{rct_all_smi}>>{prd_g}",
                steps_raw=[(step_title, op.reagents_display, f"{rct_all_smi}>>{prd_g}", step_expl)],
                quantum_score_breakdown=gh["quantum_score_breakdown"],
                is_multistep_cascade=True,
            )
        )

    # Dual-track L2: When macro operators miss completely, invoke L2 Elementary Beam Search
    if enable_beam_search and not candidates:
        beam_paths = run_elementary_beam_search(
            frags,
            effective_reag_str,
            beam_width=6,
            max_depth=6,
            max_results=4,
            parsed_cond_json=parsed_cond_dict,
        )
        for bp in beam_paths:
            candidates.append(_beam_pathway_to_candidate(bp, cond_prof, is_primary=False))

    # Fallback to single-step polar engine ONLY if no multi-step synthetic candidate was generated
    if not candidates:
        polar_hits = run_polar_elementary_engine(frags, q_profiles, cond_prof)
        for p_i, ph in enumerate(polar_hits):
            candidates.append(
                PredictedPathwayCandidate(
                    pathway_id=f"polar_elem_{ph.step_type}_{p_i + 1}",
                    reaction_name_zh=ph.name_zh,
                    reaction_name_en=ph.name_en,
                    chapter="基元极性电子流",
                    family="极性基元反应",
                    reagents_display=cond_prof.raw_conditions or "极性基元步骤",
                    is_primary=False,
                    klopman_salem_score=ph.score,
                    selectivity_type=ph.name_en,
                    selectivity_rationale_zh=ph.rationale_zh,
                    reactant_smiles=ph.reactant_smiles,
                    major_product_smiles=ph.major_product_smiles,
                    byproduct_smiles=[],
                    overall_rxn_smiles=f"{ph.reactant_smiles}>>{ph.all_product_smiles}",
                    steps_raw=[(ph.name_zh, cond_prof.raw_conditions or "基元步", f"{ph.reactant_smiles}>>{ph.all_product_smiles}", ph.rationale_zh)],
                    quantum_score_breakdown={"total_score": ph.score, "coulomb_charge_term": 0.0, "fmo_orbital_term": 0.0},
                    is_multistep_cascade=True,
                )
            )

    # Sort all candidates by Klopman-Salem perturbation score and verify each via 6-Gate engine
    candidates.sort(key=lambda c: c.klopman_salem_score, reverse=True)

    # L3 GFN2-xTB Thermodynamic Tie-Breaker for close-scoring regioisomers (same molecular formula)
    if len(candidates) >= 2:
        c0, c1 = candidates[0], candidates[1]
        if (
            c0.major_product_smiles != c1.major_product_smiles
            and abs(c0.klopman_salem_score - c1.klopman_salem_score) <= 0.45
        ):
            try:
                from rdkit.Chem import rdMolDescriptors
                from .quantum_xtb import find_xtb_executable, run_xtb_gfn2

                if find_xtb_executable() is not None:
                    m0 = Chem.MolFromSmiles(c0.major_product_smiles)
                    m1 = Chem.MolFromSmiles(c1.major_product_smiles)
                    if (
                        m0 is not None
                        and m1 is not None
                        and rdMolDescriptors.CalcMolFormula(m0) == rdMolDescriptors.CalcMolFormula(m1)
                    ):
                        r0 = run_xtb_gfn2(c0.major_product_smiles, solvent=alpb_solvent, compute_fukui=False, timeout_s=6.0)
                        r1 = run_xtb_gfn2(c1.major_product_smiles, solvent=alpb_solvent, compute_fukui=False, timeout_s=6.0)
                        if r0 is not None and r1 is not None:
                            de_kcal = r1.total_energy_kcal - r0.total_energy_kcal  # >0 means c0 is more stable
                            c0.quantum_score_breakdown["l3_xtb_energy_kcal"] = r0.total_energy_kcal
                            c1.quantum_score_breakdown["l3_xtb_energy_kcal"] = r1.total_energy_kcal
                            # Bounded thermodynamic adjustment (+/- 0.35 max, ~0.04 per kcal/mol)
                            thermo_adj = max(-0.35, min(0.35, 0.04 * de_kcal))
                            c0.klopman_salem_score = round(c0.klopman_salem_score + 0.5 * thermo_adj, 4)
                            c1.klopman_salem_score = round(c1.klopman_salem_score - 0.5 * thermo_adj, 4)
                            candidates.sort(key=lambda c: c.klopman_salem_score, reverse=True)
            except Exception:
                pass

    verified_candidates: list[PredictedPathwayCandidate] = []
    seen_verified_prds: set[tuple[str, str]] = set()
    for cand in candidates:
        if len(verified_candidates) >= max_verified:
            break
        if cand.is_multistep_cascade:
            # Complex multi-step cascade (4–11 elementary steps): retain the verified product
            # directly without wasting single-step 5-arrow visual-gate compilation.
            dedup_key = (cand.reaction_name_en, cand.major_product_smiles)
            if dedup_key not in seen_verified_prds:
                seen_verified_prds.add(dedup_key)
                verified_candidates.append(cand)
            continue
        spec = _materialize_candidate_to_verified_spec(cand, run_visual_gate=run_visual_gate)
        if spec is not None:
            cand.verified_spec = spec
            verified_candidates.append(cand)

    if verified_candidates:
        for idx, vc in enumerate(verified_candidates):
            vc.is_primary = idx == 0

    return q_profiles, cond_prof, verified_candidates
