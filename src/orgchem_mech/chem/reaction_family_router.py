"""Soft Reaction-Family Classifier & Router (#3).

Routes a `(substrate_smiles, conditions_text, parsed_cond_json)` input to a ranked
distribution over 13 organic reaction families, combining:
  - Parsed condition roles (`active`, `catalyst`, `solvent`, `workup`, `switches`,
    `detected_reagent_tags`, `step_sequence`, `mechanism_family_priors`)
  - Raw condition keywords (bilingual)
  - Substrate functional-group SMARTS cues

Always returns normalized Top-K soft weights rather than brittle single-class
hard routing so polyfunctional and multi-step reactions keep all plausible routes.
"""

from __future__ import annotations

import re
from typing import Any

from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


REACTION_FAMILIES: tuple[str, ...] = (
    "reductive_amination",
    "thiol_thio_reaction",
    "deprotection_hydrolysis",
    "cross_coupling_organometallic",
    "multistep_tandem",
    "acyl_substitution_condensation",
    "nucleophilic_substitution",
    "nucleophilic_addition",
    "elimination_dehydration",
    "cyclization_pericyclic",
    "rearrangement_isomerization",
    "redox_oxidation_reduction",
    "aromatic_substitution",
)

_PRIOR_TO_FAMILY: dict[str, str] = {
    "proton_transfer_acid_base": "nucleophilic_substitution",
    "nucleophilic_addition": "nucleophilic_addition",
    "nucleophilic_substitution": "nucleophilic_substitution",
    "acyl_substitution_condensation": "acyl_substitution_condensation",
    "elimination_dehydration": "elimination_dehydration",
    "aromatic_substitution_or_coupling": "cross_coupling_organometallic",
    "cyclization_or_pericyclic": "cyclization_pericyclic",
    "ring_opening_or_cleavage": "deprotection_hydrolysis",
    "rearrangement_isomerization": "rearrangement_isomerization",
    "redox_hydrogenation_oxidation": "redox_oxidation_reduction",
    "deprotection_or_hydrolysis": "deprotection_hydrolysis",
}


def _smarts(pat: str) -> Chem.Mol | None:
    try:
        return Chem.MolFromSmarts(pat)
    except Exception:
        return None


_SMARTS_MAP: dict[str, Chem.Mol | None] = {
    "carbonyl": _smarts("[CX3]=[OX1]"),
    "ald_ket": _smarts("[CX3H1,CX3H0;$([CX3]([#6])[#6,H])]=[OX1]"),
    "imine": _smarts("[CX3]=[NX2]"),
    "amine": _smarts("[NX3;H2,H1,H0;!$(NC=O);!$(N[N,O])]"),
    "azide": _smarts("[NX2]=[NX2+]=[NX1-],[NX1-]=[NX2+]=[NX1]"),
    "oxime": _smarts("[CX3]=[NX2][OX2H1]"),
    "nitrile": _smarts("[CX2]#[NX1]"),
    "silyl_ether": _smarts("[#8X2][Si]"),
    "boc_group": _smarts("CC(C)(C)OC(=O)[#7,#8]"),
    "acetal_ketal": _smarts("[CX4]([OX2,SX2])([OX2,SX2])"),
    "ester_lactone": _smarts("[CX3](=[OX1])[OX2][#6]"),
    "amide": _smarts("[CX3](=[OX1])[NX3]"),
    "carboxyl": _smarts("[CX3](=[OX1])[OX2H1]"),
    "thiol_thio": _smarts("[SX2H1,SX2]-[#6],[#6]=[SX1],[SX2H0](-[#6])-[#6](=[OX1])"),
    "aryl_vinyl_halide": _smarts("[c,CX3]=[CX3]?[Cl,Br,I],[c][Cl,Br,I],[CX3]=[CX3][Cl,Br,I]"),
    "alkyl_halide": _smarts("[CX4][Cl,Br,I]"),
    "alcohol": _smarts("[OX2H1][#6;!$(C=O)]"),
    "epoxide": _smarts("[OX2r3]1[#6r3][#6r3]1"),
    "alkene": _smarts("[CX3]=[CX3]"),
    "alkyne": _smarts("[CX2]#[CX2]"),
    "aromatic": _smarts("a1aaaaa1,a1aaaa1"),
    "boron": _smarts("[#5]"),
    "tin": _smarts("[#50]"),
}


def _has(mols: list[Chem.Mol], key: str) -> bool:
    pat = _SMARTS_MAP.get(key)
    if pat is None:
        return False
    return any(m.HasSubstructMatch(pat) for m in mols)


def classify_reaction_families(
    substrate_smiles: list[str] | str,
    conditions_text: str = "",
    parsed_cond_json: dict[str, Any] | None = None,
    *,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Return top-k `(reaction_family, weight)` pairs with weights summing to 1.0."""
    if isinstance(substrate_smiles, str):
        sub_list = [s.strip() for s in substrate_smiles.split(".") if s.strip()]
    else:
        sub_list = [str(s).strip() for s in (substrate_smiles or []) if str(s).strip()]

    scores: dict[str, float] = {fam: 0.02 for fam in REACTION_FAMILIES}
    low = (conditions_text or "").lower()

    parsed = parsed_cond_json if isinstance(parsed_cond_json, dict) else {}
    tags = {str(t).strip().lower() for t in (parsed.get("detected_reagent_tags") or []) if t}
    sw = parsed.get("switches") if isinstance(parsed.get("switches"), dict) else {}
    priors = [str(p).strip() for p in (parsed.get("mechanism_family_priors") or []) if p]
    step_seq = [str(s).strip() for s in (parsed.get("step_sequence") or []) if s]
    act_smis = [str(s) for s in (parsed.get("active_reagent_smiles") or []) if s]
    cat_smis = [str(s) for s in (parsed.get("catalyst_smiles") or []) if s]
    all_reag_text = " ".join([low] + act_smis + cat_smis).lower()

    with suppress_rdkit_warnings():
        mols = [Chem.MolFromSmiles(s) for s in sub_list]
        mols = [m for m in mols if m is not None]

        # 1. Explicit condition priors from LLM/deterministic parser
        for rank_i, pr in enumerate(priors[:3]):
            mapped = _PRIOR_TO_FAMILY.get(pr)
            if mapped:
                scores[mapped] += 1.2 - 0.25 * rank_i

        # 2. Multi-step tandem cues
        n_numbered = len(re.findall(r"(?:^|[;\n])\s*\d+[).]", conditions_text or ""))
        if len(step_seq) >= 2 or n_numbered >= 2:
            scores["multistep_tandem"] += 1.65

        # 3. Reductive amination cues
        if any(t in tags for t in ("metathesis", "azo_coupling")) or any(
            k in all_reag_text for k in ("grubbs", "ring-closing", "[ru]", "phnme2")
        ):
            scores["cyclization_pericyclic"] += 2.2
            scores["aromatic_substitution"] += 3.2 if "azo_coupling" in tags or "phnme2" in all_reag_text else 0.0
        if any(t in tags for t in ("diazomethane", "methyl_esterification", "curtius", "phsecl", "selenoxide")):
            scores["acyl_substitution_condensation"] += 1.8 if "diazomethane" in tags or "methyl_esterification" in tags else 0.0
            scores["redox_oxidation_reduction"] += 1.6 if "phsecl" in tags or "selenoxide" in tags else 0.0
            scores["nucleophilic_substitution"] += 1.4 if "curtius" in tags else 0.0

        # 3b. Named total-synthesis condition cues recovered from canonical SMILES.
        has_red_am_reag = any(
            k in all_reag_text
            for k in ("nabh3cn", "nabh(oac)3", "[bh3-]c#n", "oc(c)=o)[bh-]", "reductive amination", "还原胺化")
        )
        if has_red_am_reag:
            scores["reductive_amination"] += 2.6
        if (_has(mols, "ald_ket") and _has(mols, "amine")) or _has(mols, "imine"):
            if sw.get("has_reductant") or any(t in tags for t in ("nabh4", "hydrogenation")):
                scores["reductive_amination"] += 2.1
            else:
                scores["acyl_substitution_condensation"] += 0.65
                scores["nucleophilic_addition"] += 0.55

        # 4. Thiol / thio reaction cues
        if any(
            k in all_reag_text
            for k in (
                "lawesson",
                "p4s10",
                "p2s5",
                "tcdi",
                "s=c(n1ccnc1)",
                "sp(=s)",
                "thiol",
                "thio",
                "bu3snh",
                "[snh]",
                "raney ni",
                "cs2",
                "硫代",
            )
        ):
            scores["thiol_thio_reaction"] += 2.3
        if _has(mols, "thiol_thio"):
            scores["thiol_thio_reaction"] += 1.25

        # 5. Deprotection / hydrolysis cues
        if any(t in tags for t in ("desilylation", "boc_deprotection")) or any(
            k in all_reag_text
            for k in ("tbaf", "tfa", "me3sii", "tmsi", "c[si](c)(c)i", "ddq", "hgcl2", "[hg]", "hydroly", "deprotect", "脱保护", "水解")
        ):
            scores["deprotection_hydrolysis"] += 2.15
        if _has(mols, "silyl_ether") and ("[f-]" in all_reag_text or sw.get("is_strong_acid") or "tbaf" in low):
            scores["deprotection_hydrolysis"] += 1.6
        if _has(mols, "boc_group") and (sw.get("is_strong_acid") or "tfa" in low or "hcl" in low):
            scores["deprotection_hydrolysis"] += 1.5
        if _has(mols, "acetal_ketal") and (sw.get("is_strong_acid") or sw.get("is_weak_acid") or "hgcl2" in low):
            scores["deprotection_hydrolysis"] += 1.2
        if _has(mols, "ester_lactone") and (sw.get("is_strong_base") or sw.get("is_strong_acid")) and sw.get("is_polar_protic"):
            scores["deprotection_hydrolysis"] += 0.9

        # 6. Cross-coupling & organometallic cues
        has_metal_cat = bool(cat_smis) and any(
            k in " ".join(cat_smis).lower() for k in ("[pd]", "[cu]", "[ni]", "pd", "cu", "ni")
        )
        has_organometallic = any(
            k in all_reag_text
            for k in (
                "[mg]", "mgbr", "mgcl", "mgi", "[li]c", "buli", "meli", "[sn", "bu3snh", "[sm", "smi2",
                "ticl4", "[ti]", "suzuki", "heck", "sonogashira", "stille", "buchwald", "grignard",
                "pd(", "pd/", "pd2(", "cui", "wittig", "ph3p=", "p(ome)3", "(meo)3p", "cop(oc)oc",
            )
        )
        if has_metal_cat or has_organometallic:
            scores["cross_coupling_organometallic"] += 2.2
        if _has(mols, "aryl_vinyl_halide") and (has_metal_cat or _has(mols, "boron") or _has(mols, "tin")):
            scores["cross_coupling_organometallic"] += 1.6

        # 7. Acyl substitution & condensation
        if any(t in tags for t in ("amide_coupling", "ac2o", "acyl_chloride", "mitsunobu")) or any(
            k in all_reag_text for k in ("cdi", "dcc", "edc", "hatu", "ac2o", "socl2", "pocl3", "pbr3", "cocl2", "dead", "diad")
        ):
            scores["acyl_substitution_condensation"] += 1.7
        if _has(mols, "ester_lactone") or _has(mols, "carboxyl") or _has(mols, "amide"):
            scores["acyl_substitution_condensation"] += 0.7

        # 8. Cyclization & pericyclic
        if any(
            k in all_reag_text
            for k in ("pocl3", "o=p(cl)(cl)cl", "ph3p", "pph3", "hv", "uv", "光照", "200", "180", "160", "140", "110", "reflux", "回流", "diels", "环化")
        ):
            scores["cyclization_pericyclic"] += 1.15
        if _has(mols, "alkene") and len(mols) == 1 and (sw.get("is_heated") or sw.get("is_radical_or_photo")):
            scores["cyclization_pericyclic"] += 1.05
        if _has(mols, "azide") and ("ph3p" in low or "pph3" in low or "p(c2" in all_reag_text):
            scores["cyclization_pericyclic"] += 1.8

        # 9. Rearrangement & isomerization
        if (_has(mols, "oxime") and any(k in low for k in ("pcl5", "pocl3", "tscl", "socl2", "h2so4", "beckmann"))) or (
            _has(mols, "epoxide") and sw.get("is_lewis_acid")
        ) or ("peroxyacid" in tags and _has(mols, "ald_ket")):
            scores["rearrangement_isomerization"] += 1.75
        if len(mols) == 1 and (sw.get("is_strong_acid") or sw.get("is_lewis_acid") or sw.get("is_heated")):
            scores["rearrangement_isomerization"] += 0.55

        # 10. Redox
        if sw.get("has_oxidant") or sw.get("has_reductant") or any(
            t in tags for t in ("nabh4", "lialh4", "hydroboration", "hydrogenation", "peroxyacid", "pcc", "dmp", "kmno4", "chromic", "ozonolysis")
        ):
            scores["redox_oxidation_reduction"] += 1.85

        # 11. Substitution / Addition / Elimination / SEAr
        if _has(mols, "alkyl_halide") or _has(mols, "epoxide") or any(t in tags for t in ("cyanide", "socl2", "pbr3", "mitsunobu")):
            scores["nucleophilic_substitution"] += 1.1
        if sw.get("is_bulky_base") or (sw.get("is_strong_base") and sw.get("is_heated")):
            scores["elimination_dehydration"] += 1.45
        elif _has(mols, "alcohol") and (sw.get("is_strong_acid") and sw.get("is_heated")):
            scores["elimination_dehydration"] += 1.35
        if _has(mols, "carbonyl") or _has(mols, "nitrile") or _has(mols, "imine"):
            scores["nucleophilic_addition"] += 0.9
        if _has(mols, "aromatic") and (any(t in tags for t in ("nitration", "sear_bromination")) or sw.get("is_lewis_acid")):
            scores["aromatic_substitution"] += 1.65

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: max(1, top_k)]
    tot = sum(max(0.0, v) for _, v in ranked)
    if tot <= 1e-8:
        return [(ranked[0][0], 1.0)]
    return [(fam, round(float(val) / tot, 4)) for fam, val in ranked]
