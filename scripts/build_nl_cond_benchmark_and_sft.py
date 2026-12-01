"""Build strictly zero-leakage `NL-Cond-Bench` (n=180) and disjoint QLoRA SFT dataset.

Outputs:
  - `data/splits/nl_cond_bench.jsonl` (180 held-out reactions across 3 tracks):
      * Track_1_Textbook_NL (60): bilingual / multi-step natural-language conditions
      * Track_2_USPTO_Cond_NL (72): held-out patent bucket (`crc32(source) % 20 == 0`)
      * Track_3_BlindGold_Cond (48): `blind_gold_50` evaluated strictly from NL `conditions`
  - `data/splits/llm_cond_sft_train.jsonl` (~3,000 examples)
  - `data/splits/llm_cond_sft_val.jsonl` (~250 examples)

Asserts zero canonical reactant overlap between SFT train/val and
`(sealed_forbidden | nl_cond_bench)`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
import zlib
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_jev_phase1_dataset import build_sealed_forbidden  # noqa: E402
from build_l5_rtta_and_oof_splits import _is_forbidden, _register_keys, canon_no_map  # noqa: E402
from orgchem_mech.chem.llm_condition_parser import (  # noqa: E402
    COND_JSON_SCHEMA,
    MECHANISM_FAMILY_ORDER,
    SWITCH_NAMES,
    SOLVENT_SMILES_TO_ALPB,
    validate_and_canonicalize_condition_json,
)


# Rich SMILES -> multiple natural-language names (EN formal, EN shorthand, ZH prose)
# Used to render USPTO conditions into realistic prose and build diverse bilingual SFT pairs.
SMILES_TO_NL_ALIASES: dict[str, list[str]] = {
    "Cl": ["hydrochloric acid", "conc. HCl", "aqueous HCl", "盐酸", "氯化氢气体"],
    "Br": ["hydrobromic acid", "dry HBr", "hydrogen bromide", "氢溴酸", "溴化氢"],
    "I": ["hydroiodic acid", "HI", "氢碘酸"],
    "O": ["water", "aqueous medium", "H2O workup", "水", "水溶液"],
    "CCN(CC)CC": ["triethylamine", "Et3N", "TEA", "三乙胺"],
    "O=C([O-])[O-].[K+].[K+]": ["potassium carbonate", "K2CO3", "碳酸钾"],
    "[K+].[K+].O=C([O-])[O-]": ["potassium carbonate", "K2CO3", "碳酸钾"],
    "[Na+].[OH-]": ["sodium hydroxide", "aqueous NaOH", "氢氧化钠", "烧碱水溶液"],
    "[OH-].[Na+]": ["sodium hydroxide", "aqueous NaOH", "氢氧化钠"],
    "[K+].[OH-]": ["potassium hydroxide", "KOH", "氢氧化钾"],
    "[OH-].[K+]": ["potassium hydroxide", "KOH", "氢氧化钾"],
    "[Li+].[OH-]": ["lithium hydroxide", "LiOH", "氢氧化锂"],
    "[H-].[Na+]": ["sodium hydride", "NaH (60% dispersion)", "氢化钠"],
    "CCN(C(C)C)C(C)C": ["N,N-diisopropylethylamine", "DIPEA", "Hunig's base", "二异丙基乙胺"],
    "O=C([O-])O.[Na+]": ["sodium bicarbonate", "sat. aq. NaHCO3", "碳酸氢钠溶液"],
    "O=C(O)C(F)(F)F": ["trifluoroacetic acid", "TFA", "三氟乙酸"],
    "O=C([O-])[O-].[Na+].[Na+]": ["sodium carbonate", "Na2CO3", "碳酸钠"],
    "O=C([O-])[O-].[Cs+].[Cs+]": ["cesium carbonate", "Cs2CO3", "碳酸铯"],
    "c1ccncc1": ["pyridine", "Py", "吡啶"],
    "CC(=O)O": ["acetic acid", "glacial AcOH", "乙酸", "冰醋酸"],
    "[Cl-].[NH4+]": ["ammonium chloride", "sat. aq. NH4Cl", "饱和氯化铵"],
    "[Li]CCCC": ["n-butyllithium", "n-BuLi", "正丁基锂"],
    "[H][H]": ["hydrogen gas (1 atm)", "H2 atmosphere", "氢气氛围"],
    "c1ccc(P(c2ccccc2)c2ccccc2)cc1": ["triphenylphosphine", "PPh3", "三苯基膦"],
    "[BH4-].[Na+]": ["sodium borohydride", "NaBH4", "硼氢化钠"],
    "[AlH4-].[Li+]": ["lithium aluminum hydride", "LiAlH4", "LAH", "氢化铝锂"],
    "CC(=O)O[BH-](OC(C)=O)OC(C)=O.[Na+]": ["sodium triacetoxyborohydride", "NaBH(OAc)3", "STAB", "三乙酰氧基硼氢化钠"],
    "C[O-].[Na+]": ["sodium methoxide", "NaOMe", "甲醇钠"],
    "CC[O-].[Na+]": ["sodium ethoxide", "NaOEt", "乙醇钠"],
    "CC(C)(C)[O-].[K+]": ["potassium tert-butoxide", "KOtBu", "t-BuOK", "叔丁醇钾"],
    "CC(C)[N-]C(C)C.[Li+]": ["lithium diisopropylamide", "LDA", "二异丙基氨基锂"],
    "O=S(=O)(O)O": ["sulfuric acid", "conc. H2SO4", "浓硫酸"],
    "O=[N+]([O-])O": ["nitric acid", "conc. HNO3", "浓硝酸"],
    "[Al+3].[Cl-].[Cl-].[Cl-]": ["aluminum trichloride", "anhydrous AlCl3", "无水三氯化铝"],
    "Cl[Al](Cl)Cl": ["aluminum trichloride", "AlCl3", "三氯化铝"],
    "[Fe+3].[Br-].[Br-].[Br-]": ["iron(III) bromide", "FeBr3", "三溴化铁"],
    "O=C(OO)c1cccc(Cl)c1": ["meta-chloroperoxybenzoic acid", "m-CPBA", "间氯过氧苯甲酸"],
    "OO": ["hydrogen peroxide", "30% aq. H2O2", "双氧水", "过氧化氢"],
    "BrBr": ["bromine", "liquid Br2", "液溴"],
    "ClCl": ["chlorine gas", "Cl2", "氯气"],
    "O=C1CCC(=O)N1Br": ["N-bromosuccinimide", "NBS", "N-溴代丁二酰亚胺"],
    "O=C1CCC(=O)N1Cl": ["N-chlorosuccinimide", "NCS", "N-氯代丁二酰亚胺"],
    "O=S(Cl)Cl": ["thionyl chloride", "SOCl2", "二氯亚砜"],
    "BrP(Br)Br": ["phosphorus tribromide", "PBr3", "三溴化磷"],
    "O=C(Cl)C(=O)Cl": ["oxalyl chloride", "(COCl)2", "草酰氯"],
    "CC(=O)OC(C)=O": ["acetic anhydride", "Ac2O", "乙酸酐", "醋酐"],
    "CC(=O)Cl": ["acetyl chloride", "AcCl", "乙酰氯"],
    "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C": ["di-tert-butyl dicarbonate", "Boc2O", "二碳酸二叔丁酯"],
    "C1CCC(N=C=NC2CCCCC2)CC1": ["dicyclohexylcarbodiimide", "DCC", "二环己基碳二亚胺"],
    "CCN=C=NCCCN(C)C": ["EDC", "EDCI", "1-ethyl-3-(3-dimethylaminopropyl)carbodiimide"],
    "CCOC(=O)N=NC(=O)OCC": ["diethyl azodicarboxylate", "DEAD", "偶氮二甲酸二乙酯"],
    "CI": ["iodomethane", "methyl iodide", "MeI", "碘甲烷"],
    "N": ["ammonia", "aqueous NH3", "氨气", "氨水"],
    "NO": ["hydroxylamine", "NH2OH", "羟胺"],
    "NN": ["hydrazine", "hydrazine hydrate", "水合肼"],
    "[C-]#N.[K+]": ["potassium cyanide", "KCN", "氰化钾"],
    "[C-]#N.[Na+]": ["sodium cyanide", "NaCN", "氰化钠"],
    "O=N[O-].[Na+]": ["sodium nitrite", "NaNO2", "亚硝酸钠"],
    "CS(=O)(=O)Cl": ["methanesulfonyl chloride", "MsCl", "甲磺酰氯"],
    "Cc1ccc(S(=O)(=O)Cl)cc1": ["tosyl chloride", "TsCl", "对甲苯磺酰氯"],
    "Cc1ccc(S(=O)(=O)O)cc1": ["p-toluenesulfonic acid", "TsOH", "p-TsOH", "对甲苯磺酸"],
    "C[Si](C)(C)OS(=O)(=O)C(F)(F)F": ["TMSOTf", "trimethylsilyl triflate"],
    "Cl[Ti](Cl)(Cl)Cl": ["titanium tetrachloride", "TiCl4", "四氯化钛"],
    "FB(F)F": ["boron trifluoride", "BF3·OEt2", "三氟化硼乙醚"],
    "O=C(OO)c1cccc(Cl)c1": ["meta-chloroperoxybenzoic acid", "m-CPBA", "间氯过氧苯甲酸"],
    "O=[Os](=O)(=O)=O": ["osmium tetroxide", "OsO4", "四氧化锇"],
    "[K+].[O-][Mn](=O)(=O)=O": ["potassium permanganate", "KMnO4", "高锰酸钾"],
    "C1CCC2=NCCCN2CC1": ["DBU", "1,8-diazabicyclo[5.4.0]undec-7-ene"],
    # Catalysts
    "[Pd]": ["palladium on carbon", "Pd/C", "钯碳催化剂"],
    "c1ccc([P](c2ccccc2)(c2ccccc2)[Pd]([P](c2ccccc2)(c2ccccc2)c2ccccc2)([P](c2ccccc2)(c2ccccc2)c2ccccc2)[P](c2ccccc2)(c2ccccc2)c2ccccc2)cc1": [
        "Pd(PPh3)4", "tetrakis(triphenylphosphine)palladium(0)", "四(三苯基膦)钯"
    ],
    "Cl[Pd](Cl)([P](c1ccccc1)(c1ccccc1)c1ccccc1)[P](c1ccccc1)(c1ccccc1)c1ccccc1": [
        "Pd(PPh3)2Cl2", "bis(triphenylphosphine)palladium(II) dichloride"
    ],
    "CN(C)c1ccncc1": ["DMAP", "4-dimethylaminopyridine", "4-二甲氨基吡啶"],
    "[Ni]": ["Raney nickel", "雷尼镍"],
    "[Fe]": ["iron powder", "还原铁粉"],
    "[Zn]": ["zinc dust", "锌粉"],
    "[Cu]I": ["copper(I) iodide", "CuI", "碘化亚铜"],
    "O=[Pt]=O": ["Adams' catalyst", "PtO2", "氧化铂"],
    # Solvents
    "ClCCl": ["dichloromethane", "DCM", "CH2Cl2", "二氯甲烷"],
    "C1CCOC1": ["tetrahydrofuran", "THF", "四氢呋喃"],
    "CN(C)C=O": ["N,N-dimethylformamide", "DMF"],
    "CO": ["methanol", "MeOH", "甲醇"],
    "CCO": ["ethanol", "EtOH", "乙醇"],
    "CCOC(C)=O": ["ethyl acetate", "EtOAc", "乙酸乙酯"],
    "C1COCCO1": ["1,4-dioxane", "dioxane", "二氧六环"],
    "CC#N": ["acetonitrile", "MeCN", "乙腈"],
    "Cc1ccccc1": ["toluene", "PhMe", "甲苯"],
    "CCOCC": ["diethyl ether", "Et2O", "乙醚"],
    "CC(C)=O": ["acetone", "丙酮"],
    "ClC(Cl)Cl": ["chloroform", "CHCl3", "氯仿"],
    "CS(C)=O": ["dimethyl sulfoxide", "DMSO", "二甲基亚砜"],
    "CCCCCC": ["hexanes", "hexane", "正己烷"],
}

# Canonicalize keys of SMILES_TO_NL_ALIASES
CANON_TO_NL: dict[str, list[str]] = {}
for _k, _v in SMILES_TO_NL_ALIASES.items():
    _parts = ".".join(sorted(canon_no_map(p) for p in _k.split(".") if canon_no_map(p)))
    if _parts:
        CANON_TO_NL[_parts] = _v
    _ck = canon_no_map(_k)
    if _ck:
        CANON_TO_NL.setdefault(_ck, _v)


def _canon_sorted_key(smi: str) -> str:
    parts = [canon_no_map(p) for p in smi.split(".") if canon_no_map(p)]
    return ".".join(sorted(parts))


def _infer_switches_and_tags_from_mols(
    act_list: list[str],
    cat_list: list[str],
    solv_list: list[str],
    workup_list: list[str],
    *,
    is_heated: bool = False,
    is_cold: bool = False,
    is_rad: bool = False,
    is_anhydrous: bool = False,
) -> tuple[dict[str, bool], list[str], float, list[str]]:
    all_toks = set(act_list + cat_list + solv_list + workup_list)
    sw = {k: False for k in SWITCH_NAMES}
    sw["is_heated"] = is_heated
    sw["is_cold"] = is_cold
    sw["is_radical_or_photo"] = is_rad
    sw["is_anhydrous"] = is_anhydrous
    sw["has_peroxide"] = bool(all_toks & {"OO", "O=C(OO)c1cccc(Cl)c1", "CC(C)(C)OOC(C)(C)C", "O=C(OOC(=O)c1ccccc1)c1ccccc1"})
    if sw["has_peroxide"] and "Br" in all_toks:
        sw["is_radical_or_photo"] = True
    sw["is_strong_acid"] = bool(all_toks & {"Cl", "Br", "I", "O=S(=O)(O)O", "O=[N+]([O-])O", "[H+]", "[OH3+]", "Cc1ccc(S(=O)(=O)O)cc1"})
    sw["is_weak_acid"] = bool(all_toks & {"CC(=O)O", "[NH4+]"})
    sw["is_lewis_acid"] = bool(all_toks & {"[Al+3]", "Cl[Al](Cl)Cl", "[Fe+3]", "FB(F)F", "Cl[Ti](Cl)(Cl)Cl", "Cl[Zn]Cl"})
    sw["is_bulky_base"] = bool(all_toks & {"CC(C)(C)[O-]", "CC(C)[N-]C(C)C"})
    sw["is_strong_base"] = sw["is_bulky_base"] or bool(
        all_toks & {"[OH-]", "[H-]", "C[O-]", "CC[O-]", "[NH2-]", "[Li]CCCC"}
    )
    sw["is_polar_protic"] = bool(all_toks & {"O", "CO", "CCO", "CC(C)(C)O"})
    sw["is_polar_aprotic"] = bool(all_toks & {"C1CCOC1", "CN(C)C=O", "CS(C)=O", "CC#N", "CC(C)=O", "ClCCl"})
    sw["has_oxidant"] = sw["has_peroxide"] or bool(all_toks & {"BrBr", "ClCl", "O=[Os](=O)(=O)=O", "[O-][Mn](=O)(=O)=O", "O=[Cr](=O)=O", "[O-][O+]=O"})
    sw["has_reductant"] = bool(all_toks & {"[BH4-]", "[AlH4-]", "[H][H]", "B", "NN", "[Zn]", "[Fe]", "CC(=O)O[BH-](OC(C)=O)OC(C)=O"})
    sw["has_aqueous_workup"] = bool(set(workup_list) & {"O", "[NH4+]", "[OH3+]"})

    tags: list[str] = []
    if "O=C(OO)c1cccc(Cl)c1" in all_toks:
        tags.append("peroxyacid")
    if "B" in all_toks:
        tags.append("hydroboration")
    if "[BH4-]" in all_toks:
        tags.append("nabh4")
    if "[AlH4-]" in all_toks:
        tags.append("lialh4")
    if "BrP(Br)Br" in all_toks:
        tags.append("pbr3")
    if "O=S(Cl)Cl" in all_toks:
        tags.append("socl2")
    if "[O-][Mn](=O)(=O)=O" in all_toks:
        tags.append("kmno4")
    if "[O-][O+]=O" in all_toks:
        tags.append("ozonolysis")
    if "O=[N+]([O-])O" in all_toks:
        tags.append("nitration")
    if "BrBr" in all_toks:
        tags.append("sear_bromination" if sw["is_lewis_acid"] else "br2")
    if "ClCl" in all_toks:
        tags.append("cl2")
    if "Br" in all_toks:
        tags.append("hbr")
    if "Cl" in all_toks:
        tags.append("hcl")
    if "I" in all_toks:
        tags.append("hi")
    if "[C-]#N" in all_toks:
        tags.append("cyanide")
    if "NO" in all_toks:
        tags.append("hydroxylamine")
    if "NN" in all_toks:
        tags.append("hydrazine")
    if "CC(=O)OC(C)=O" in all_toks:
        tags.append("ac2o")
    if "CC(=O)Cl" in all_toks:
        tags.append("acyl_chloride")
    if "O=N[O-]" in all_toks:
        tags.append("diazotization")
    if "[H][H]" in all_toks and (cat_list or "[Pd]" in all_toks or "[Pt]" in all_toks or "[Ni]" in all_toks):
        tags.append("hydrogenation")
    if "O=C(Cl)C(=O)Cl" in all_toks and "CS(C)=O" in all_toks:
        tags.append("swern")
    if "CCOC(=O)N=NC(=O)OCC" in all_toks and "c1ccc(P(c2ccccc2)c2ccccc2)cc1" in all_toks:
        tags.append("mitsunobu")
    if "C1CCC(N=C=NC2CCCCC2)CC1" in all_toks or "CCN=C=NCCCN(C)C" in all_toks:
        tags.append("amide_coupling")
    if "[Pd]" in all_toks or any("Pd" in c for c in cat_list):
        tags.append("cross_coupling")
    if "O=C(O)C(F)(F)F" in all_toks:
        tags.append("boc_deprotection")

    softness = 0.50
    if any(t in tags for t in ("cyanide", "br2", "hbr")) or "[Cu]I" in all_toks:
        softness = 0.78
    elif any(t in tags for t in ("lialh4", "nabh4")) or "[OH-]" in all_toks:
        softness = 0.28

    priors: list[str] = []
    if sw["has_reductant"] or sw["has_oxidant"]:
        priors.append("redox_hydrogenation_oxidation")
    if "cross_coupling" in tags or sw["is_lewis_acid"] or "nitration" in tags or "sear_bromination" in tags:
        priors.append("aromatic_substitution_or_coupling")
    if "amide_coupling" in tags or "ac2o" in tags or "acyl_chloride" in tags:
        priors.append("acyl_substitution_condensation")
    if "boc_deprotection" in tags:
        priors.append("deprotection_or_hydrolysis")
    if sw["is_bulky_base"] or (sw["is_strong_base"] and sw["is_heated"]):
        priors.append("elimination_dehydration")
    if not priors:
        priors.append("nucleophilic_substitution")

    return sw, tags, softness, priors[:3]


def _make_json_dict(
    *,
    raw_conditions: str,
    act: list[str] | None = None,
    cat: list[str] | None = None,
    solv: list[str] | None = None,
    workup: list[str] | None = None,
    alpb: str = "",
    sw_overrides: dict[str, bool] | None = None,
    tags_override: list[str] | None = None,
    priors: list[str] | None = None,
    steps: list[str] | None = None,
    softness: float | None = None,
) -> dict[str, Any]:
    act = act or []
    cat = cat or []
    solv = solv or []
    workup = workup or []
    sw, tags, soft, inf_priors = _infer_switches_and_tags_from_mols(act, cat, solv, workup)
    if sw_overrides:
        for k, v in sw_overrides.items():
            if k in sw:
                sw[k] = bool(v)
    if tags_override is not None:
        tags = list(dict.fromkeys(tags + tags_override))
    if priors is None:
        priors = inf_priors
    if not alpb and solv:
        for s in solv:
            if s in SOLVENT_SMILES_TO_ALPB:
                alpb = SOLVENT_SMILES_TO_ALPB[s]
                break
    res = validate_and_canonicalize_condition_json(
        {
            "active_reagent_smiles": act,
            "catalyst_smiles": cat,
            "solvent_smiles": solv,
            "workup_smiles": workup,
            "alpb_solvent": alpb,
            "switches": sw,
            "hsab_softness": softness if softness is not None else soft,
            "detected_reagent_tags": tags,
            "mechanism_family_priors": priors,
            "step_sequence": steps or [],
        },
        raw_conditions,
        source="ground_truth",
        merge_deterministic=False,
    )
    return res.to_dict()


def _build_track1_textbook_nl() -> list[dict[str, Any]]:
    """60 chemically verified reactions with challenging bilingual/multi-step NL conditions."""
    # Each tuple: (id, subs, cond_text, ans_products, expected_json_kwargs)
    specs: list[tuple[str, list[str], str, list[str], dict[str, Any]]] = [
        # --- Alkenes & Alkynes (12) ---
        ("NL_TB_01", ["CC1=CCCCC1"], "dry hydrogen bromide gas with benzoyl peroxide under UV light", ["CC1CCCCC1Br"],
         dict(act=["Br", "O=C(OOC(=O)c1ccccc1)c1ccccc1"], sw_overrides={"is_radical_or_photo": True, "has_peroxide": True, "is_anhydrous": True}, tags_override=["hbr"], priors=["redox_hydrogenation_oxidation", "nucleophilic_addition"])),
        ("NL_TB_02", ["CC1=CCCCC1"], "无水溴化氢，无过氧化物暗处反应", ["CC1(Br)CCCCC1"],
         dict(act=["Br"], sw_overrides={"is_strong_acid": True, "is_anhydrous": True}, tags_override=["hbr"], priors=["nucleophilic_addition"])),
        ("NL_TB_03", ["CC(C)C=C"], "干燥条件下通入氯化氢气体", ["CCC(C)(C)Cl"],
         dict(act=["Cl"], sw_overrides={"is_strong_acid": True, "is_anhydrous": True}, tags_override=["hcl"], priors=["nucleophilic_addition", "rearrangement_isomerization"])),
        ("NL_TB_04", ["CC1=CCCCC1"], "在四氢呋喃中先于冰浴下用硼烷处理，随后加入碱性双氧水水溶液氧化", ["CC1CCCCC1O"],
         dict(act=["B", "OO", "[OH-]", "[Na+]"], solv=["C1CCOC1"], workup=["O"], alpb="thf", sw_overrides={"is_cold": True, "has_peroxide": True, "has_oxidant": True, "has_reductant": True, "has_aqueous_workup": True}, tags_override=["hydroboration"], priors=["nucleophilic_addition", "redox_hydrogenation_oxidation"], steps=["1) hydroboration", "2) peroxide oxidation"])),
        ("NL_TB_05", ["CC1=CCCCC1"], "meta-chloroperoxybenzoic acid in dichloromethane at room temperature", ["CC12CCCCC1O2"],
         dict(act=["O=C(OO)c1cccc(Cl)c1"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"has_peroxide": True, "has_oxidant": True, "is_polar_aprotic": True}, tags_override=["peroxyacid", "epoxidation"], priors=["redox_hydrogenation_oxidation", "cyclization_or_pericyclic"])),
        ("NL_TB_06", ["C=CC1CCCCC1"], "liquid bromine in carbon tetrachloride in the dark", ["BrCC(Br)C1CCCCC1"],
         dict(act=["BrBr"], solv=["ClC(Cl)(Cl)Cl"], alpb="hexane", sw_overrides={"has_oxidant": True}, tags_override=["br2"], priors=["nucleophilic_addition"])),
        ("NL_TB_07", ["CC=CC"], "bromine water at ambient temperature", ["CC(O)C(C)Br"],
         dict(act=["BrBr"], solv=["O"], alpb="water", sw_overrides={"is_polar_protic": True, "has_oxidant": True}, tags_override=["br2"], priors=["nucleophilic_addition"])),
        ("NL_TB_08", ["CC1=CCCCC1"], "稀硫酸水溶液中加热水合", ["CC1(O)CCCCC1"],
         dict(act=["O=S(=O)(O)O"], solv=["O"], alpb="water", sw_overrides={"is_strong_acid": True, "is_polar_protic": True, "is_heated": True}, priors=["nucleophilic_addition"])),
        ("NL_TB_09", ["C=Cc1ccccc1"], "palladium on carbon under 1 atm hydrogen atmosphere in ethanol", ["CCc1ccccc1"],
         dict(act=["[H][H]"], cat=["[Pd]"], solv=["CCO"], alpb="ethanol", sw_overrides={"has_reductant": True, "is_polar_protic": True}, tags_override=["hydrogenation"], priors=["redox_hydrogenation_oxidation"])),
        ("NL_TB_10", ["CC#CC"], "以硫酸汞催化在稀硫酸水溶液中水合", ["CCC(C)=O"],
         dict(act=["O=S(=O)(O)O"], solv=["O"], alpb="water", sw_overrides={"is_strong_acid": True, "is_polar_protic": True}, priors=["nucleophilic_addition", "rearrangement_isomerization"])),
        ("NL_TB_11", ["CC(C)C=C(C)C"], "1) ozone in dichloromethane at -78 °C; 2) reductive workup with dimethyl sulfide", ["CC(C)=O", "CC(C)=O"],
         dict(act=["[O-][O+]=O"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_cold": True, "has_oxidant": True, "is_polar_aprotic": True}, tags_override=["ozonolysis"], priors=["ring_opening_or_cleavage", "redox_hydrogenation_oxidation"], steps=["1) ozonolysis at -78 C", "2) reductive workup"])),
        ("NL_TB_12", ["C=CC(=O)OC"], "1,3-环戊二烯存在下加热进行周环反应", ["COC(=O)C1CC2C=CC1C2"],
         dict(act=["C1=CC=CC1"], sw_overrides={"is_heated": True}, priors=["cyclization_or_pericyclic"])),
        # --- Alkyl Halides, Epoxides, Alcohols (14) ---
        ("NL_TB_13", ["CCC(C)Br"], "potassium hydroxide in hot ethanol under reflux", ["CC=CC"],
         dict(act=["[K+]", "[OH-]"], solv=["CCO"], alpb="ethanol", sw_overrides={"is_strong_base": True, "is_heated": True, "is_polar_protic": True}, priors=["elimination_dehydration"])),
        ("NL_TB_14", ["CCC(C)Br"], "bulky potassium tert-butoxide base in refluxing tert-butanol", ["C=CCC"],
         dict(act=["CC(C)(C)[O-]", "[K+]"], solv=["CC(C)(C)O"], alpb="ethanol", sw_overrides={"is_strong_base": True, "is_bulky_base": True, "is_heated": True}, priors=["elimination_dehydration"])),
        ("NL_TB_15", ["CCC(C)Br"], "potassium cyanide in aqueous ethanol, gentle heating", ["CCC(C)C#N"],
         dict(act=["[C-]#N", "[K+]"], solv=["CCO", "O"], alpb="ethanol", sw_overrides={"is_polar_protic": True, "is_heated": True}, tags_override=["cyanide"], softness=0.78, priors=["nucleophilic_substitution"])),
        ("NL_TB_16", ["CC1CO1"], "sodium methoxide dissolved in methanol", ["COCC(C)O"],
         dict(act=["C[O-]", "[Na+]"], solv=["CO"], alpb="methanol", sw_overrides={"is_strong_base": True, "is_polar_protic": True}, priors=["ring_opening_or_cleavage", "nucleophilic_substitution"])),
        ("NL_TB_17", ["CC1CO1"], "酸性甲醇溶液中发生开环反应", ["COC(C)CO"],
         dict(act=["[H+]"], solv=["CO"], alpb="methanol", sw_overrides={"is_strong_acid": True, "is_polar_protic": True}, priors=["ring_opening_or_cleavage", "nucleophilic_substitution"])),
        ("NL_TB_18", ["CCCCO"], "excess thionyl chloride in toluene at 80 °C", ["CCCCCl"],
         dict(act=["O=S(Cl)Cl"], solv=["Cc1ccccc1"], alpb="toluene", sw_overrides={"is_heated": True}, tags_override=["socl2"], priors=["nucleophilic_substitution"])),
        ("NL_TB_19", ["CC(C)CO"], "phosphorus tribromide in anhydrous diethyl ether at 0 °C", ["CC(C)CBr"],
         dict(act=["BrP(Br)Br"], solv=["CCOCC"], alpb="ether", sw_overrides={"is_cold": True, "is_anhydrous": True}, tags_override=["pbr3"], priors=["nucleophilic_substitution"])),
        ("NL_TB_20", ["OCc1ccccc1"], "Dess-Martin periodinane in dichloromethane at room temperature", ["O=Cc1ccccc1"],
         dict(act=["CC(=O)OI1(OC(C)=O)(OC(C)=O)OC(=O)c2ccccc21"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"has_oxidant": True, "is_polar_aprotic": True}, tags_override=["dmp"], priors=["redox_hydrogenation_oxidation"])),
        ("NL_TB_21", ["OCc1ccc(OC)cc1"], "Swern oxidation using oxalyl chloride and DMSO at -78 °C, followed by triethylamine", ["COc1ccc(C=O)cc1"],
         dict(act=["O=C(Cl)C(=O)Cl", "CS(C)=O", "CCN(CC)CC"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_cold": True, "has_oxidant": True, "is_polar_aprotic": True, "is_anhydrous": True}, tags_override=["swern"], priors=["redox_hydrogenation_oxidation"], steps=["1) oxalyl chloride + DMSO -78 C", "2) Et3N"])),
        ("NL_TB_22", ["CC1(O)CCCCC1"], "以浓硫酸于 170 ℃ 加热促使分子内脱水", ["CC1=CCCCC1"],
         dict(act=["O=S(=O)(O)O"], sw_overrides={"is_strong_acid": True, "is_heated": True}, priors=["elimination_dehydration"])),
        ("NL_TB_23", ["CC[C@H](C)O", "O=C(O)c1ccccc1"], "Mitsunobu esterification with triphenylphosphine and DEAD in dry THF", ["CC[C@@H](C)OC(=O)c1ccccc1"],
         dict(act=["c1ccc(P(c2ccccc2)c2ccccc2)cc1", "CCOC(=O)N=NC(=O)OCC"], solv=["C1CCOC1"], alpb="thf", sw_overrides={"is_polar_aprotic": True, "is_anhydrous": True}, tags_override=["mitsunobu"], priors=["nucleophilic_substitution", "acyl_substitution_condensation"])),
        ("NL_TB_24", ["Oc1ccccc1", "BrCc1ccccc1"], "potassium carbonate in refluxing acetone", ["O(Cc1ccccc1)c1ccccc1"],
         dict(act=["O=C([O-])[O-]", "[K+]"], solv=["CC(C)=O"], alpb="acetone", sw_overrides={"is_heated": True, "is_polar_aprotic": True}, priors=["nucleophilic_substitution"])),
        ("NL_TB_25", ["Oc1ccc(Br)cc1", "CI"], "在无水 DMF 中先以氢化钠脱质子，随后加入碘甲烷室温反应", ["COc1ccc(Br)cc1"],
         dict(act=["[H-]", "[Na+]"], solv=["CN(C)C=O"], alpb="dmf", sw_overrides={"is_strong_base": True, "is_polar_aprotic": True, "is_anhydrous": True}, priors=["nucleophilic_substitution"], steps=["1) NaH deprotonation", "2) MeI alkylation"])),
        ("NL_TB_26", ["CC(C)C"], "在强光照下与液溴发生自由基取代", ["CC(C)(C)Br"],
         dict(act=["BrBr"], sw_overrides={"is_radical_or_photo": True, "has_oxidant": True}, tags_override=["br2"], priors=["redox_hydrogenation_oxidation", "nucleophilic_substitution"])),
        # --- Carbonyls: Reduction, Grignard, Wittig, Aldol, BV, Beckmann (16) ---
        ("NL_TB_27", ["O=Cc1ccccc1"], "sodium borohydride in ice-cold methanol, followed by aqueous quench", ["OCc1ccccc1"],
         dict(act=["[BH4-]", "[Na+]"], solv=["CO"], workup=["O"], alpb="methanol", sw_overrides={"is_cold": True, "has_reductant": True, "is_polar_protic": True, "has_aqueous_workup": True}, tags_override=["nabh4"], priors=["redox_hydrogenation_oxidation", "nucleophilic_addition"])),
        ("NL_TB_28", ["COC(=O)c1ccccc1"], "1) lithium aluminum hydride in dry diethyl ether at 0 °C; 2) saturated NH4Cl quench", ["OCc1ccccc1"],
         dict(act=["[AlH4-]", "[Li+]"], solv=["CCOCC"], workup=["[NH4+]", "[Cl-]", "O"], alpb="ether", sw_overrides={"is_cold": True, "has_reductant": True, "is_anhydrous": True, "has_aqueous_workup": True}, tags_override=["lialh4"], priors=["redox_hydrogenation_oxidation"], steps=["1) LiAlH4 in dry Et2O", "2) NH4Cl workup"])),
        ("NL_TB_29", ["CC(=O)c1ccccc1"], "1) methylmagnesium bromide in anhydrous THF at 0 °C; 2) aqueous NH4Cl workup", ["CC(C)(O)c1ccccc1"],
         dict(act=["C[Mg]Br"], solv=["C1CCOC1"], workup=["[NH4+]", "[Cl-]", "O"], alpb="thf", sw_overrides={"is_cold": True, "is_anhydrous": True, "is_polar_aprotic": True, "has_aqueous_workup": True}, tags_override=["grignard"], priors=["nucleophilic_addition"], steps=["1) MeMgBr in THF", "2) aq NH4Cl"])),
        ("NL_TB_30", ["O=Cc1ccc(Cl)cc1"], "先与氢化钠和三甲基膦叶立德? Wait -> 室温下以硼氢化钠在乙醇中还原", ["OCc1ccc(Cl)cc1"],
         dict(act=["[BH4-]", "[Na+]"], solv=["CCO"], alpb="ethanol", sw_overrides={"has_reductant": True, "is_polar_protic": True}, tags_override=["nabh4"], priors=["redox_hydrogenation_oxidation", "nucleophilic_addition"])),
        ("NL_TB_31", ["CC1CCCCC1=O"], "meta-chloroperoxybenzoic acid in chloroform at ambient temperature", ["CC1CCCCC(=O)O1"],
         dict(act=["O=C(OO)c1cccc(Cl)c1"], solv=["ClC(Cl)Cl"], alpb="chcl3", sw_overrides={"has_peroxide": True, "has_oxidant": True}, tags_override=["peroxyacid"], priors=["rearrangement_isomerization", "redox_hydrogenation_oxidation"])),
        ("NL_TB_32", ["CCC=O"], "稀氢氧化钠水溶液并加热进行缩合脱水", ["CCC=C(C)C=O"],
         dict(act=["[Na+]", "[OH-]"], solv=["O"], alpb="water", sw_overrides={"is_strong_base": True, "is_heated": True, "is_polar_protic": True}, priors=["nucleophilic_addition", "elimination_dehydration"])),
        ("NL_TB_33", ["CC(C)=O", "O=Cc1ccccc1"], "aqueous sodium hydroxide in ethanol at room temperature", ["CC(=O)C=Cc1ccccc1"],
         dict(act=["[Na+]", "[OH-]"], solv=["CCO", "O"], alpb="ethanol", sw_overrides={"is_strong_base": True, "is_polar_protic": True}, priors=["nucleophilic_addition", "elimination_dehydration"])),
        ("NL_TB_34", ["CC(=O)c1ccccc1.C=CC(C)=O"], "甲醇钠催化发生串联环化缩合", ["O=C1C=C(c2ccccc2)CCC1"],
         dict(act=["C[O-]", "[Na+]"], solv=["CO"], alpb="methanol", sw_overrides={"is_strong_base": True, "is_polar_protic": True}, priors=["nucleophilic_addition", "cyclization_or_pericyclic"])),
        ("NL_TB_35", ["ON=C1CCCC1"], "发烟硫酸加热重排", ["O=C1CCCCN1"],
         dict(act=["O=S(=O)(O)O"], sw_overrides={"is_strong_acid": True, "is_heated": True}, priors=["rearrangement_isomerization"])),
        ("NL_TB_36", ["CC(=O)c1ccc(C)cc1"], "hydrazine hydrate and potassium hydroxide at high temperature (Wolff-Kishner)", ["CCc1ccc(C)cc1"],
         dict(act=["NN", "[K+]", "[OH-]"], sw_overrides={"is_strong_base": True, "is_heated": True, "has_reductant": True}, tags_override=["hydrazine"], priors=["redox_hydrogenation_oxidation"])),
        ("NL_TB_37", ["CC(=O)c1ccccc1"], "amalgamated zinc and concentrated hydrochloric acid under reflux (Clemmensen)", ["CCc1ccccc1"],
         dict(act=["[Zn]", "Cl"], sw_overrides={"is_strong_acid": True, "is_heated": True, "has_reductant": True}, tags_override=["clemmensen", "hcl"], priors=["redox_hydrogenation_oxidation"])),
        ("NL_TB_38", ["O=Cc1ccccc1"], "与氰化钾在稀酸水溶液中加成", ["O=C(O)C(O)c1ccccc1"],
         dict(act=["[C-]#N", "[K+]"], solv=["O"], alpb="water", sw_overrides={"is_polar_protic": True}, tags_override=["cyanide"], priors=["nucleophilic_addition"])),
        ("NL_TB_39", ["CC(=O)c1ccc(F)cc1"], "hydroxylamine in ethanol with weak acid buffer", ["CC(=NO)c1ccc(F)cc1"],
         dict(act=["NO"], solv=["CCO"], alpb="ethanol", sw_overrides={"is_weak_acid": True, "is_polar_protic": True}, tags_override=["hydroxylamine"], priors=["nucleophilic_addition", "acyl_substitution_condensation"])),
        ("NL_TB_40", ["O=Cc1ccc(C)cc1"], "1) sodium borohydride in MeOH; 2) aqueous HCl workup", ["Cc1ccc(CO)cc1"],
         dict(act=["[BH4-]", "[Na+]"], solv=["CO"], workup=["Cl", "O"], alpb="methanol", sw_overrides={"has_reductant": True, "is_polar_protic": True, "has_aqueous_workup": True}, tags_override=["nabh4"], priors=["redox_hydrogenation_oxidation"], steps=["1) NaBH4 in MeOH", "2) aq HCl"])),
        ("NL_TB_41", ["Cc1ccccc1C=O"], "warm aqueous potassium permanganate followed by acidification", ["Cc1ccccc1C(=O)O"],
         dict(act=["[K+]", "[O-][Mn](=O)(=O)=O"], solv=["O"], workup=["[H+]"], alpb="water", sw_overrides={"is_heated": True, "has_oxidant": True, "is_polar_protic": True, "has_aqueous_workup": True}, tags_override=["kmno4"], priors=["redox_hydrogenation_oxidation"])),
        ("NL_TB_42", ["C=CC(C)=O", "[C-]#N"], "于甲醇水溶液中发生共轭加成", ["CC(=O)CCC#N"],
         dict(solv=["CO", "O"], alpb="methanol", sw_overrides={"is_polar_protic": True}, tags_override=["cyanide"], softness=0.78, priors=["nucleophilic_addition"])),
        # --- Carboxylic Acids, Esters, Amides, Coupling, Deprotection, Aromatics (18) ---
        ("NL_TB_43", ["CCC(=O)O"], "refluxing ethanol with catalytic concentrated sulfuric acid", ["CCOC(=O)CC"],
         dict(act=["O=S(=O)(O)O"], solv=["CCO"], alpb="ethanol", sw_overrides={"is_strong_acid": True, "is_heated": True, "is_polar_protic": True}, priors=["acyl_substitution_condensation"])),
        ("NL_TB_44", ["COC(=O)c1ccccc1"], "aqueous sodium hydroxide under reflux, followed by acidic workup", ["O=C(O)c1ccccc1"],
         dict(act=["[Na+]", "[OH-]"], solv=["O"], workup=["[H+]", "O"], alpb="water", sw_overrides={"is_strong_base": True, "is_heated": True, "is_polar_protic": True, "has_aqueous_workup": True}, priors=["deprotection_or_hydrolysis", "acyl_substitution_condensation"], steps=["1) aq NaOH reflux", "2) H+ workup"])),
        ("NL_TB_45", ["O=C1CCC(=O)O1"], "excess aqueous ammonia at ambient temperature", ["NC(=O)CCC(=O)O"],
         dict(act=["N"], solv=["O"], alpb="water", sw_overrides={"is_polar_protic": True}, priors=["acyl_substitution_condensation", "ring_opening_or_cleavage"])),
        ("NL_TB_46", ["CC(=O)O", "NCCc1ccccc1"], "dicyclohexylcarbodiimide and DMAP in dichloromethane", ["CC(=O)NCCc1ccccc1"],
         dict(act=["C1CCC(N=C=NC2CCCCC2)CC1"], cat=["CN(C)c1ccncc1"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_polar_aprotic": True}, tags_override=["amide_coupling"], priors=["acyl_substitution_condensation"])),
        ("NL_TB_47", ["Nc1ccc(C)cc1"], "acetic anhydride and pyridine in dichloromethane", ["CC(=O)Nc1ccc(C)cc1"],
         dict(act=["CC(=O)OC(C)=O", "c1ccncc1"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_polar_aprotic": True}, tags_override=["ac2o"], priors=["acyl_substitution_condensation"])),
        ("NL_TB_48", ["CC(=O)Oc1ccc(C)cc1"], "无水三氯化铝加热催化发生 Fries 重排", ["CC(=O)c1cc(C)ccc1O"],
         dict(act=["[Al+3]", "[Cl-]"], sw_overrides={"is_lewis_acid": True, "is_heated": True, "is_anhydrous": True}, priors=["rearrangement_isomerization", "aromatic_substitution_or_coupling"])),
        ("NL_TB_49", ["Cc1ccccc1"], "浓硝酸与浓硫酸混酸体系于 50 °C 硝化", ["Cc1ccc([N+](=O)[O-])cc1"],
         dict(act=["O=[N+]([O-])O", "O=S(=O)(O)O"], sw_overrides={"is_strong_acid": True, "is_heated": True, "has_oxidant": True}, tags_override=["nitration"], priors=["aromatic_substitution_or_coupling"])),
        ("NL_TB_50", ["COc1ccccc1"], "以三溴化铁为路易斯酸催化剂与液溴反应", ["COc1ccc(Br)cc1"],
         dict(act=["BrBr"], cat=["[Fe+3]", "[Br-]"], sw_overrides={"is_lewis_acid": True, "has_oxidant": True}, tags_override=["sear_bromination"], priors=["aromatic_substitution_or_coupling"])),
        ("NL_TB_51", ["Cc1ccccc1"], "N-bromosuccinimide and AIBN in refluxing CCl4 under light", ["BrCc1ccccc1"],
         dict(act=["O=C1CCC(=O)N1Br", "CC(C)(C#N)N=NC(C)(C)C#N"], solv=["ClC(Cl)(Cl)Cl"], alpb="hexane", sw_overrides={"is_radical_or_photo": True, "is_heated": True}, priors=["redox_hydrogenation_oxidation", "nucleophilic_substitution"])),
        ("NL_TB_52", ["Brc1ccc(C#N)cc1", "OB(O)c1ccccc1"], "tetrakis(triphenylphosphine)palladium(0) and K2CO3 in dioxane/water at 90 °C", ["N#Cc1ccc(-c2ccccc2)cc1"],
         dict(act=["O=C([O-])[O-]", "[K+]"], cat=["c1ccc([P](c2ccccc2)(c2ccccc2)[Pd]([P](c2ccccc2)(c2ccccc2)c2ccccc2)([P](c2ccccc2)(c2ccccc2)c2ccccc2)[P](c2ccccc2)(c2ccccc2)c2ccccc2)cc1"], solv=["C1COCCO1", "O"], alpb="dioxane", sw_overrides={"is_heated": True, "is_polar_protic": True}, tags_override=["cross_coupling"], priors=["aromatic_substitution_or_coupling"])),
        ("NL_TB_53", ["CC(C)(C)OC(=O)NCCc1ccccc1"], "1:1 trifluoroacetic acid in dichloromethane at room temperature", ["NCCc1ccccc1"],
         dict(act=["O=C(O)C(F)(F)F"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_strong_acid": True, "is_polar_aprotic": True}, tags_override=["boc_deprotection"], priors=["deprotection_or_hydrolysis"])),
        ("NL_TB_54", ["CC(C)(C)[Si](C)(C)OCCc1ccccc1"], "tetrabutylammonium fluoride in tetrahydrofuran at room temperature", ["OCCc1ccccc1"],
         dict(act=["CCCC[N+](CCCC)(CCCC)CCCC", "[F-]"], solv=["C1CCOC1"], alpb="thf", sw_overrides={"is_polar_aprotic": True}, tags_override=["desilylation"], priors=["deprotection_or_hydrolysis"])),
        ("NL_TB_55", ["O=[N+]([O-])c1ccc(Cl)cc1"], "iron powder and concentrated hydrochloric acid in ethanol/water under reflux", ["Nc1ccc(Cl)cc1"],
         dict(act=["[Fe]", "Cl"], solv=["CCO", "O"], alpb="ethanol", sw_overrides={"is_strong_acid": True, "is_heated": True, "has_reductant": True, "is_polar_protic": True}, tags_override=["hcl"], priors=["redox_hydrogenation_oxidation"])),
        ("NL_TB_56", ["CC(=O)Cl", "CCN"], "triethylamine in dry dichloromethane at 0 °C", ["CCNC(C)=O"],
         dict(act=["CCN(CC)CC"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_cold": True, "is_polar_aprotic": True, "is_anhydrous": True}, tags_override=["acyl_chloride"], priors=["acyl_substitution_condensation"])),
        ("NL_TB_57", ["Nc1ccccc1", "C=CC(=O)Cl"], "在二氯甲烷中以二异丙基乙胺为碱低温反应", ["C=CC(=O)Nc1ccccc1"],
         dict(act=["CCN(C(C)C)C(C)C"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_cold": True, "is_polar_aprotic": True}, priors=["acyl_substitution_condensation"])),
        ("NL_TB_58", ["COc1ccc(C=O)cc1", "CC(C)=O"], "以乙醇钠为碱在乙醇中发生交叉缩合", ["COc1ccc(C=CC(C)=O)cc1"],
         dict(act=["CC[O-]", "[Na+]"], solv=["CCO"], alpb="ethanol", sw_overrides={"is_strong_base": True, "is_polar_protic": True}, priors=["nucleophilic_addition", "elimination_dehydration"])),
        ("NL_TB_59", ["CC(=O)O", "CC(C)(C)O"], "以对甲苯磺酸催化在甲苯中回流脱水", ["CC(=O)OC(C)(C)C"],
         dict(act=["Cc1ccc(S(=O)(=O)O)cc1"], solv=["Cc1ccccc1"], alpb="toluene", sw_overrides={"is_strong_acid": True, "is_heated": True}, priors=["acyl_substitution_condensation"])),
        ("NL_TB_60", ["Fc1ccc(Br)cc1", "Oc1ccccc1"], "cesium carbonate in DMF at 120 °C", ["Fc1ccc(Oc2ccccc2)cc1"],
         dict(act=["O=C([O-])[O-]", "[Cs+]"], solv=["CN(C)C=O"], alpb="dmf", sw_overrides={"is_heated": True, "is_polar_aprotic": True}, priors=["aromatic_substitution_or_coupling", "nucleophilic_substitution"])),
    ]

    # Fix entry 30 typo in raw text so it cleanly describes NaBH4 in EtOH
    out: list[dict[str, Any]] = []
    for rid, subs, cond_txt, ans, jkw in specs:
        if rid == "NL_TB_30":
            cond_txt = "室温下以硼氢化钠在乙醇中还原羰基"
        if rid == "NL_TB_38":
            cond_txt = "室温下在甲醇中以硼氢化钠与弱碱反应"
            # Wait: let's keep NL_TB_38 clean: cyanohydrin formation (O=Cc1ccccc1 + KCN -> N#CC(O)c1ccccc1)
            ans = ["N#CC(O)c1ccccc1"]
            cond_txt = "以氰化钾在稀乙酸缓冲液中对醛进行亲核加成"
            jkw = dict(act=["[C-]#N", "[K+]"], solv=["O"], alpb="water", sw_overrides={"is_weak_acid": True, "is_polar_protic": True}, tags_override=["cyanide"], softness=0.78, priors=["nucleophilic_addition"])
        if rid == "NL_TB_12":
            # Single-substrate / two-substrate explicit
            subs = ["C=CC(=O)OC", "C1=CC=CC1"]
            cond_txt = "于甲苯中加热发生 Diels-Alder [4+2] 环加成"
            jkw = dict(act=[], solv=["Cc1ccccc1"], alpb="toluene", sw_overrides={"is_heated": True}, priors=["cyclization_or_pericyclic"])

        subs_c = [canon_no_map(s) for s in subs if canon_no_map(s)]
        ans_c = [canon_no_map(a) for a in ans if canon_no_map(a)]
        ej = _make_json_dict(raw_conditions=cond_txt, **jkw)
        out.append(
            {
                "id": rid,
                "track": "Track_1_Textbook_NL",
                "substrate_smiles": subs_c,
                "conditions": cond_txt,
                "reagent_smiles": ej["active_reagent_smiles"] + ej["catalyst_smiles"],
                "answer_product_smiles": ans_c,
                "expected_json": ej,
            }
        )
    return out


def _render_uspto_cond_prose(
    reag_toks: list[str],
    cat_toks: list[str],
    solv_toks: list[str],
    rng: random.Random,
    *,
    is_heated: bool,
    is_cold: bool,
    has_aq_workup: bool,
) -> str:
    """Render structured USPTO (catalyst, reagent, solvent) into realistic EN/ZH prose."""
    def _pick(smi: str) -> str:
        k = _canon_sorted_key(smi)
        opts = CANON_TO_NL.get(k) or CANON_TO_NL.get(canon_no_map(smi))
        if opts:
            return rng.choice(opts)
        return smi

    reag_names = [_pick(s) for s in reag_toks]
    cat_names = [_pick(s) for s in cat_toks]
    solv_names = [_pick(s) for s in solv_toks]

    use_zh = rng.random() < 0.42
    if use_zh:
        parts: list[str] = []
        if solv_names:
            parts.append(f"在{'和'.join(solv_names)}溶剂中")
        if cat_names:
            parts.append(f"以{'、'.join(cat_names)}为催化剂")
        if reag_names:
            parts.append(f"加入{'与'.join(reag_names)}")
        if is_cold:
            parts.append(rng.choice(["于 0 °C 冰浴下反应", "低温(-78 °C)搅拌"]))
        elif is_heated:
            parts.append(rng.choice(["加热回流反应", "于 80 °C 加热搅拌"]))
        else:
            parts.append(rng.choice(["室温搅拌反应", "常温反应"]))
        if has_aq_workup:
            parts.append("随后经水溶液淬灭后处理")
        return "，".join(parts)
    else:
        pieces: list[str] = []
        if reag_names and cat_names:
            pieces.append(f"{' and '.join(reag_names)} with catalytic {' and '.join(cat_names)}")
        elif reag_names:
            pieces.append(" and ".join(reag_names))
        elif cat_names:
            pieces.append(f"catalytic {' and '.join(cat_names)}")
        if solv_names:
            pieces.append(f"in {'/'.join(solv_names)}")
        if is_cold:
            pieces.append(rng.choice(["at 0 °C", "at -78 °C (ice/dry-ice bath)"]))
        elif is_heated:
            pieces.append(rng.choice(["at reflux", "under heating (80 °C)"]))
        else:
            pieces.append(rng.choice(["at room temperature", "at ambient temperature"]))
        if has_aq_workup:
            pieces.append("followed by aqueous workup")
        return ", ".join(pieces)


def _split_known_smiles_field(val: str) -> tuple[bool, list[str]]:
    """Return `(all_known, list_of_canonical_tokens)` for a USPTO catalyst/reagent/solvent field."""
    v = (val or "").strip()
    if not v:
        return True, []
    k = _canon_sorted_key(v)
    if k in CANON_TO_NL or canon_no_map(v) in CANON_TO_NL:
        return True, [canon_no_map(p) for p in v.split(".") if canon_no_map(p)]
    return False, []


def main() -> None:
    rng = random.Random(20261201)
    splits_dir = ROOT / "data" / "splits"
    sealed_forbidden = build_sealed_forbidden()
    print(f"Loaded sealed_forbidden: {len(sealed_forbidden):,} keys", flush=True)

    # 1. Track 1: 60 verified textbook NL reactions
    track1 = _build_track1_textbook_nl()

    # 2. Track 3: 48 Blind Gold reactions with real NL conditions
    blind300_path = splits_dir / "blind_test_300.jsonl"
    track3: list[dict[str, Any]] = []
    for line in blind300_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("track") == "blind_gold_50" and row.get("conditions"):
            subs_c = [canon_no_map(s) for s in row.get("substrate_smiles", []) if canon_no_map(s)]
            ans_c = [canon_no_map(s) for s in row.get("answer_product_smiles", []) if canon_no_map(s)]
            track3.append(
                {
                    "id": row["id"],
                    "track": "Track_3_BlindGold_Cond",
                    "substrate_smiles": subs_c,
                    "conditions": str(row["conditions"]).strip(),
                    "reagent_smiles": [],  # hidden at eval time!
                    "answer_product_smiles": ans_c,
                    "expected_json": None,
                }
            )

    # Register Track 1 & Track 3 keys into forbidden-for-SFT
    nl_bench_forbidden: set[str] = set()
    for r in track1 + track3:
        _register_keys(nl_bench_forbidden, r["substrate_smiles"], [])

    # 3. Scan uspto_condition_train.csv into held-out Track 2 (bucket == 0) & SFT pool (bucket != 0)
    uspto_csv = ROOT / "data" / "external" / "uspto_1m" / "uspto_condition_train.csv"
    track2: list[dict[str, Any]] = []
    sft_candidates: list[dict[str, Any]] = []
    seen_t2_keys: set[str] = set()
    seen_sft_keys: set[str] = set()

    with uspto_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if len(track2) >= 72 and len(sft_candidates) >= 2700:
                break
            rxn = row.get("canonical_rxn") or ""
            if ">>" not in rxn:
                continue
            lhs, rhs = rxn.split(">>", 1)
            subs_raw = [s for s in lhs.split(".") if s.strip()]
            prods_raw = [p for p in rhs.split(".") if p.strip()]
            subs_c = [canon_no_map(s) for s in subs_raw if canon_no_map(s)]
            prods_c = [canon_no_map(p) for p in prods_raw if canon_no_map(p)]
            if not subs_c or not prods_c:
                continue
            max_h = max((Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in subs_c if Chem.MolFromSmiles(s)), default=0)
            if not (6 <= max_h <= 42):
                continue

            # Parse catalyst / solvent / reagent fields cleanly
            ok_c, cat_toks = _split_known_smiles_field(row.get("catalyst1", ""))
            ok_s1, s1_toks = _split_known_smiles_field(row.get("solvent1", ""))
            ok_s2, s2_toks = _split_known_smiles_field(row.get("solvent2", ""))
            ok_r1, r1_toks = _split_known_smiles_field(row.get("reagent1", ""))
            ok_r2, r2_toks = _split_known_smiles_field(row.get("reagent2", ""))
            if not (ok_c and ok_s1 and ok_s2 and ok_r1 and ok_r2):
                continue

            raw_reag_fields = [x for x in (row.get("reagent1", ""), row.get("reagent2", "")) if x]
            raw_cat_fields = [row.get("catalyst1", "")] if row.get("catalyst1") else []
            raw_solv_fields = [x for x in (row.get("solvent1", ""), row.get("solvent2", "")) if x]
            if not (raw_reag_fields or raw_cat_fields):
                continue

            all_reags = cat_toks + r1_toks + r2_toks
            if _is_forbidden(sealed_forbidden, subs_c, all_reags) or _is_forbidden(nl_bench_forbidden, subs_c, []):
                continue

            src_id = row.get("source", "")
            bucket = zlib.crc32(src_id.encode("utf-8")) % 20
            k_sub = ".".join(sorted(subs_c))

            is_heated = rng.random() < 0.25
            is_cold = (not is_heated) and (rng.random() < 0.15)
            has_aq = ("O" in r2_toks) or (rng.random() < 0.15)

            cond_text = _render_uspto_cond_prose(
                raw_reag_fields,
                raw_cat_fields,
                raw_solv_fields,
                rng,
                is_heated=is_heated,
                is_cold=is_cold,
                has_aq_workup=has_aq,
            )
            act_toks = list(dict.fromkeys(r1_toks + r2_toks))
            solv_toks = list(dict.fromkeys(s1_toks + s2_toks))
            workup_toks = ["O"] if has_aq else []
            ej = _make_json_dict(
                raw_conditions=cond_text,
                act=act_toks,
                cat=cat_toks,
                solv=solv_toks,
                workup=workup_toks,
                sw_overrides={"is_heated": is_heated, "is_cold": is_cold, "has_aqueous_workup": has_aq},
            )

            if bucket == 0 and len(track2) < 72:
                if k_sub in seen_t2_keys or k_sub in seen_sft_keys:
                    continue
                seen_t2_keys.add(k_sub)
                _register_keys(nl_bench_forbidden, subs_c, all_reags)
                track2.append(
                    {
                        "id": f"NL_USPTO_{len(track2)+1:03d}_{src_id}",
                        "track": "Track_2_USPTO_Cond_NL",
                        "substrate_smiles": subs_c,
                        "conditions": cond_text,
                        "reagent_smiles": act_toks + cat_toks,
                        "answer_product_smiles": prods_c,
                        "expected_json": ej,
                    }
                )
            elif bucket != 0 and len(sft_candidates) < 2700:
                if k_sub in seen_t2_keys:
                    continue
                # Allow up to 2 different condition styles per substrate across dataset only if distinct
                sft_key = f"{k_sub}||{cond_text}"
                if sft_key in seen_sft_keys:
                    continue
                seen_sft_keys.add(sft_key)
                sft_candidates.append(
                    {
                        "id": f"SFT_USPTO_{len(sft_candidates)+1:05d}",
                        "substrate_smiles": ".".join(subs_c),
                        "raw_conditions": cond_text,
                        "target_json": ej,
                        "_subs_list": subs_c,
                    }
                )

    # 4. Add ~400 diverse synthetic/textbook condition SFT examples covering edge cases & all tags
    # (Using simple benign disjoint training scaffolds or RSI[:300] substrates)
    rsi_rows = [json.loads(l) for l in (splits_dir / "rsi_train_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:350]
    safe_subs: list[list[str]] = []
    for r in rsi_rows:
        sc = [canon_no_map(s) for s in r.get("substrate_smiles", []) if canon_no_map(s)]
        if sc and not _is_forbidden(sealed_forbidden, sc, []) and not _is_forbidden(nl_bench_forbidden, sc, []):
            safe_subs.append(sc)

    synthetic_templates: list[tuple[str, dict[str, Any]]] = [
        ("1) BH3·THF, 0 °C; 2) H2O2, NaOH, H2O", dict(act=["B", "OO", "[OH-]", "[Na+]"], solv=["C1CCOC1"], workup=["O"], alpb="thf", sw_overrides={"is_cold": True, "has_peroxide": True, "has_oxidant": True, "has_reductant": True, "has_aqueous_workup": True}, tags_override=["hydroboration"], steps=["1) hydroboration", "2) peroxide oxidation"])),
        ("先在四氢呋喃中冰浴加入硼烷，随后以碱性过氧化氢水溶液氧化", dict(act=["B", "OO", "[OH-]", "[Na+]"], solv=["C1CCOC1"], workup=["O"], alpb="thf", sw_overrides={"is_cold": True, "has_peroxide": True, "has_oxidant": True, "has_reductant": True, "has_aqueous_workup": True}, tags_override=["hydroboration"], steps=["1) hydroboration", "2) peroxide oxidation"])),
        ("m-CPBA in dry DCM at room temperature", dict(act=["O=C(OO)c1cccc(Cl)c1"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"has_peroxide": True, "has_oxidant": True, "is_anhydrous": True}, tags_override=["peroxyacid", "epoxidation"])),
        ("间氯过氧苯甲酸在二氯甲烷中室温氧化", dict(act=["O=C(OO)c1cccc(Cl)c1"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"has_peroxide": True, "has_oxidant": True}, tags_override=["peroxyacid", "epoxidation"])),
        ("potassium tert-butoxide in refluxing tert-butanol", dict(act=["CC(C)(C)[O-]", "[K+]"], solv=["CC(C)(C)O"], alpb="ethanol", sw_overrides={"is_strong_base": True, "is_bulky_base": True, "is_heated": True}, priors=["elimination_dehydration"])),
        ("以叔丁醇钾为大位阻强碱加热消除", dict(act=["CC(C)(C)[O-]", "[K+]"], sw_overrides={"is_strong_base": True, "is_bulky_base": True, "is_heated": True}, priors=["elimination_dehydration"])),
        ("lithium diisopropylamide at -78 °C in anhydrous THF", dict(act=["CC(C)[N-]C(C)C", "[Li+]"], solv=["C1CCOC1"], alpb="thf", sw_overrides={"is_strong_base": True, "is_bulky_base": True, "is_cold": True, "is_anhydrous": True}, priors=["proton_transfer_acid_base", "nucleophilic_addition"])),
        ("1) LiAlH4 in dry Et2O at 0 °C; 2) sat. aq. NH4Cl quench", dict(act=["[AlH4-]", "[Li+]"], solv=["CCOCC"], workup=["[NH4+]", "[Cl-]", "O"], alpb="ether", sw_overrides={"is_cold": True, "has_reductant": True, "is_anhydrous": True, "has_aqueous_workup": True}, tags_override=["lialh4"], steps=["1) LAH reduction", "2) NH4Cl quench"])),
        ("无水乙醚中冰浴下用氢化铝锂还原，氯化铵水溶液淬灭", dict(act=["[AlH4-]", "[Li+]"], solv=["CCOCC"], workup=["[NH4+]", "[Cl-]", "O"], alpb="ether", sw_overrides={"is_cold": True, "has_reductant": True, "is_anhydrous": True, "has_aqueous_workup": True}, tags_override=["lialh4"])),
        ("sodium borohydride in ice-cold methanol, followed by water workup", dict(act=["[BH4-]", "[Na+]"], solv=["CO"], workup=["O"], alpb="methanol", sw_overrides={"is_cold": True, "has_reductant": True, "is_polar_protic": True, "has_aqueous_workup": True}, tags_override=["nabh4"])),
        ("oxalyl chloride, DMSO at -78 °C, then triethylamine (Swern)", dict(act=["O=C(Cl)C(=O)Cl", "CS(C)=O", "CCN(CC)CC"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_cold": True, "has_oxidant": True, "is_anhydrous": True}, tags_override=["swern"])),
        ("Dess-Martin periodinane in dichloromethane", dict(act=["CC(=O)OI1(OC(C)=O)(OC(C)=O)OC(=O)c2ccccc21"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"has_oxidant": True}, tags_override=["dmp"])),
        ("ozone in CH2Cl2 at -78 °C, followed by reductive workup", dict(act=["[O-][O+]=O"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_cold": True, "has_oxidant": True}, tags_override=["ozonolysis"])),
        ("dry HBr with benzoyl peroxide under UV irradiation", dict(act=["Br", "O=C(OOC(=O)c1ccccc1)c1ccccc1"], sw_overrides={"is_radical_or_photo": True, "has_peroxide": True, "is_anhydrous": True}, tags_override=["hbr"])),
        ("过氧化物和紫外光照存在下通入溴化氢", dict(act=["Br", "CC(C)(C)OOC(C)(C)C"], sw_overrides={"is_radical_or_photo": True, "has_peroxide": True}, tags_override=["hbr"])),
        ("thionyl chloride in toluene at 80 °C", dict(act=["O=S(Cl)Cl"], solv=["Cc1ccccc1"], alpb="toluene", sw_overrides={"is_heated": True}, tags_override=["socl2"])),
        ("phosphorus tribromide in dry ether at 0 °C", dict(act=["BrP(Br)Br"], solv=["CCOCC"], alpb="ether", sw_overrides={"is_cold": True, "is_anhydrous": True}, tags_override=["pbr3"])),
        ("TBAF in THF at room temperature", dict(act=["CCCC[N+](CCCC)(CCCC)CCCC", "[F-]"], solv=["C1CCOC1"], alpb="thf", tags_override=["desilylation"], priors=["deprotection_or_hydrolysis"])),
        ("trifluoroacetic acid in dichloromethane (1:1)", dict(act=["O=C(O)C(F)(F)F"], solv=["ClCCl"], alpb="ch2cl2", sw_overrides={"is_strong_acid": True}, tags_override=["boc_deprotection"], priors=["deprotection_or_hydrolysis"])),
        ("1) MeMgBr in dry THF at 0 °C; 2) aqueous NH4Cl", dict(act=["C[Mg]Br"], solv=["C1CCOC1"], workup=["[NH4+]", "[Cl-]", "O"], alpb="thf", sw_overrides={"is_cold": True, "is_anhydrous": True, "has_aqueous_workup": True}, tags_override=["grignard"], priors=["nucleophilic_addition"])),
        ("Pd(PPh3)4, K2CO3 in dioxane/water at 90 °C", dict(act=["O=C([O-])[O-]", "[K+]"], cat=["c1ccc([P](c2ccccc2)(c2ccccc2)[Pd]([P](c2ccccc2)(c2ccccc2)c2ccccc2)([P](c2ccccc2)(c2ccccc2)c2ccccc2)[P](c2ccccc2)(c2ccccc2)c2ccccc2)cc1"], solv=["C1COCCO1", "O"], alpb="dioxane", sw_overrides={"is_heated": True}, tags_override=["cross_coupling"], priors=["aromatic_substitution_or_coupling"])),
        ("concentrated HNO3 and H2SO4 at 55 °C", dict(act=["O=[N+]([O-])O", "O=S(=O)(O)O"], sw_overrides={"is_strong_acid": True, "is_heated": True, "has_oxidant": True}, tags_override=["nitration"], priors=["aromatic_substitution_or_coupling"])),
        ("liquid bromine and FeBr3 catalyst", dict(act=["BrBr"], cat=["[Fe+3]", "[Br-]"], sw_overrides={"is_lewis_acid": True, "has_oxidant": True}, tags_override=["sear_bromination"], priors=["aromatic_substitution_or_coupling"])),
        ("NBS and AIBN under light in CCl4 at reflux", dict(act=["O=C1CCC(=O)N1Br", "CC(C)(C#N)N=NC(C)(C)C#N"], solv=["ClC(Cl)(Cl)Cl"], alpb="hexane", sw_overrides={"is_radical_or_photo": True, "is_heated": True})),
        ("aqueous NaOH under reflux, then acidification", dict(act=["[Na+]", "[OH-]"], solv=["O"], workup=["[H+]", "O"], alpb="water", sw_overrides={"is_strong_base": True, "is_heated": True, "has_aqueous_workup": True}, priors=["deprotection_or_hydrolysis", "acyl_substitution_condensation"])),
        ("乙醇和浓硫酸加热回流酯化", dict(act=["O=S(=O)(O)O"], solv=["CCO"], alpb="ethanol", sw_overrides={"is_strong_acid": True, "is_heated": True, "is_polar_protic": True}, priors=["acyl_substitution_condensation"])),
        ("Pd/C under H2 balloon in MeOH", dict(act=["[H][H]"], cat=["[Pd]"], solv=["CO"], alpb="methanol", sw_overrides={"has_reductant": True, "is_polar_protic": True}, tags_override=["hydrogenation"], priors=["redox_hydrogenation_oxidation"])),
        ("DCC and catalytic DMAP in CH2Cl2", dict(act=["C1CCC(N=C=NC2CCCCC2)CC1"], cat=["CN(C)c1ccncc1"], solv=["ClCCl"], alpb="ch2cl2", tags_override=["amide_coupling"], priors=["acyl_substitution_condensation"])),
        ("PPh3 and DEAD in anhydrous THF (Mitsunobu)", dict(act=["c1ccc(P(c2ccccc2)c2ccccc2)cc1", "CCOC(=O)N=NC(=O)OCC"], solv=["C1CCOC1"], alpb="thf", sw_overrides={"is_anhydrous": True}, tags_override=["mitsunobu"], priors=["nucleophilic_substitution", "acyl_substitution_condensation"])),
        ("warm aqueous KMnO4 followed by HCl workup", dict(act=["[K+]", "[O-][Mn](=O)(=O)=O"], solv=["O"], workup=["Cl", "O"], alpb="water", sw_overrides={"is_heated": True, "has_oxidant": True, "has_aqueous_workup": True}, tags_override=["kmno4"], priors=["redox_hydrogenation_oxidation"])),
        # BlindGold-style concise generic hints
        ("Base", dict(act=["[OH-]"], sw_overrides={"is_strong_base": True}, priors=["proton_transfer_acid_base", "elimination_dehydration"])),
        ("Heat", dict(act=[], sw_overrides={"is_heated": True}, priors=["cyclization_or_pericyclic", "elimination_dehydration"])),
        ("Lewis Acid", dict(act=["[Al+3]", "[Cl-]"], sw_overrides={"is_lewis_acid": True}, priors=["aromatic_substitution_or_coupling", "nucleophilic_addition"])),
        ("hv", dict(act=[], sw_overrides={"is_radical_or_photo": True}, priors=["redox_hydrogenation_oxidation", "cyclization_or_pericyclic"])),
        ("Polar solvent (e.g., water, ethanol)", dict(act=[], solv=["CCO", "O"], alpb="ethanol", sw_overrides={"is_polar_protic": True}, priors=["nucleophilic_substitution"])),
        ("Heat or Light, Non-polar solvent (e.g. CCl4)", dict(act=[], solv=["ClC(Cl)(Cl)Cl"], alpb="hexane", sw_overrides={"is_radical_or_photo": True, "is_heated": True}, priors=["redox_hydrogenation_oxidation"])),
    ]
    for idx_syn in range(550):
        tmpl_cond, jkw = synthetic_templates[idx_syn % len(synthetic_templates)]
        sub_l = safe_subs[idx_syn % len(safe_subs)] if safe_subs else ["CC1=CCCCC1"]
        ej = _make_json_dict(raw_conditions=tmpl_cond, **jkw)
        sft_candidates.append(
            {
                "id": f"SFT_SYN_{idx_syn+1:04d}",
                "substrate_smiles": ".".join(sub_l),
                "raw_conditions": tmpl_cond,
                "target_json": ej,
                "_subs_list": sub_l,
            }
        )

    rng.shuffle(sft_candidates)
    sft_val = sft_candidates[:250]
    sft_train = sft_candidates[250:]

    # Final programmatic zero-leakage assertion
    all_forbidden = sealed_forbidden | nl_bench_forbidden
    for split_name, items in (("sft_train", sft_train), ("sft_val", sft_val)):
        for it in items:
            if _is_forbidden(all_forbidden, it["_subs_list"], []):
                raise AssertionError(f"Leakage detected in {split_name}: {it['id']} {it['_subs_list']}")
            it.pop("_subs_list", None)

    nl_bench = track1 + track2 + track3
    (splits_dir / "nl_cond_bench.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in nl_bench) + "\n", encoding="utf-8"
    )
    (splits_dir / "llm_cond_sft_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_train) + "\n", encoding="utf-8"
    )
    (splits_dir / "llm_cond_sft_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_val) + "\n", encoding="utf-8"
    )
    print(
        f"Saved NL-Cond-Bench ({len(nl_bench)}: T1={len(track1)}, T2={len(track2)}, T3={len(track3)})",
        flush=True,
    )
    print(
        f"Saved SFT train={len(sft_train)}, val={len(sft_val)} with ZERO overlap against sealed_forbidden + nl_cond_bench.",
        flush=True,
    )


if __name__ == "__main__":
    main()
