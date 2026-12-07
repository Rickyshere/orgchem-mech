"""Pre-Phase-1 LLM Condition-to-JSON Parser (Qwen3-4B / QLoRA + Deterministic Canonicalizer).

Normalizes complex, bilingual, multi-step, or natural-language reaction conditions
into a strict RDKit-validated canonical JSON schema (`orgchem_mech.cond_json.v1`)
BEFORE Phase 1 (Forward Predictor / L2 Beam Search / L5 Macro / Hard Conservation Audit
/ L6 Chem-Jev-Lite).

Also provides:
  - `is_already_pure_smiles_condition`: zero-latency bypass for pure SMILES inputs.
  - `deterministic_condition_parse`: fast rule/lexicon fallback when LLM is disabled.
  - `condition_parse_to_vector`: 28-dim float32 condition vector consumed by L6 v2.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np
from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


COND_JSON_SCHEMA = "orgchem_mech.cond_json.v1"

DEFAULT_QWEN3_MODEL_DIR = str(
    Path(os.environ.get("ORGCHEM_QWEN3_MODEL_DIR", ""))
    if os.environ.get("ORGCHEM_QWEN3_MODEL_DIR")
    else Path.home() / ".cache" / "orgchem_models" / "Qwen3-4B-bnb-4bit"
)

MECHANISM_FAMILY_ORDER: tuple[str, ...] = (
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
_MECH_SET = set(MECHANISM_FAMILY_ORDER)

SWITCH_NAMES: tuple[str, ...] = (
    "is_strong_acid",
    "is_weak_acid",
    "is_lewis_acid",
    "is_strong_base",
    "is_bulky_base",
    "is_radical_or_photo",
    "has_peroxide",
    "is_heated",
    "is_cold",
    "is_polar_protic",
    "is_polar_aprotic",
    "has_oxidant",
    "has_reductant",
    "has_aqueous_workup",
    "is_anhydrous",
)

ALPB_SOLVENTS: tuple[str, ...] = (
    "",
    "water",
    "methanol",
    "ethanol",
    "thf",
    "ch2cl2",
    "chcl3",
    "dmf",
    "dmso",
    "acetonitrile",
    "toluene",
    "ether",
    "acetone",
    "dioxane",
    "hexane",
)
_ALPB_SET = set(ALPB_SOLVENTS)

CANONICAL_REAGENT_TAGS: tuple[str, ...] = (
    "peroxyacid",
    "hydroboration",
    "nabh4",
    "lialh4",
    "pbr3",
    "socl2",
    "pcc",
    "kmno4",
    "chromic",
    "ozonolysis",
    "nitration",
    "sear_bromination",
    "br2",
    "cl2",
    "hbr",
    "hcl",
    "hi",
    "cyanide",
    "hydroxylamine",
    "hydrazine",
    "clemmensen",
    "wittig",
    "chloroform",
    "co2",
    "ac2o",
    "acyl_chloride",
    "diazotization",
    "hydrogenation",
    "swern",
    "dmp",
    "mitsunobu",
    "amide_coupling",
    "cross_coupling",
    "boc_deprotection",
    "desilylation",
    "grignard",
    "epoxidation",
    "metathesis",
)
_TAG_SET = set(CANONICAL_REAGENT_TAGS)

_SUBSCRIPT_MAP = str.maketrans(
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
        "℃": "C",
        "（": "(",
        "）": ")",
        "，": ",",
        "；": ";",
        "、": ",",
        "／": "/",
        "：": ":",
    }
)

# Comprehensive canonical reagent/catalyst/solvent/workup dictionary (lowercase key -> SMILES)
REAGENT_NAME_TO_SMILES: dict[str, str] = {
    # Hydrides & Reductants
    "nabh4": "[BH4-].[Na+]",
    "sodium borohydride": "[BH4-].[Na+]",
    "硼氢化钠": "[BH4-].[Na+]",
    "nabh(oac)3": "CC(=O)O[BH-](OC(C)=O)OC(C)=O.[Na+]",
    "nabh3cn": "[BH3-]C#N.[Na+]",
    "lialh4": "[AlH4-].[Li+]",
    "lah": "[AlH4-].[Li+]",
    "lithium aluminum hydride": "[AlH4-].[Li+]",
    "氢化铝锂": "[AlH4-].[Li+]",
    "dibal": "CC(C)C[AlH]CC(C)C",
    "dibal-h": "CC(C)C[AlH]CC(C)C",
    "bh3": "B",
    "bh3·thf": "B",
    "bh3.thf": "B",
    "bh3-thf": "B",
    "borane": "B",
    "硼烷": "B",
    "9-bbn": "B1C2CCCC1CCC2",
    "h2": "[H][H]",
    "hydrogen": "[H][H]",
    "氢气": "[H][H]",
    "zn": "[Zn]",
    "zinc": "[Zn]",
    "zn(hg)": "[Zn]",
    "fe": "[Fe]",
    "sncl2": "Cl[Sn]Cl",
    "nh2nh2": "NN",
    "hydrazine": "NN",
    "水合肼": "NN",
    "肼": "NN",
    "nahso3": "O=S([O-])O.[Na+]",
    # Bases & Alkoxides & Organometallics
    "naoh": "[Na+].[OH-]",
    "sodium hydroxide": "[Na+].[OH-]",
    "氢氧化钠": "[Na+].[OH-]",
    "koh": "[K+].[OH-]",
    "potassium hydroxide": "[K+].[OH-]",
    "氢氧化钾": "[K+].[OH-]",
    "lioh": "[Li+].[OH-]",
    "氢氧化锂": "[Li+].[OH-]",
    "oh-": "[OH-]",
    "nah": "[H-].[Na+]",
    "sodium hydride": "[H-].[Na+]",
    "氢化钠": "[H-].[Na+]",
    "kh": "[H-].[K+]",
    "naome": "C[O-].[Na+]",
    "ch3ona": "C[O-].[Na+]",
    "meona": "C[O-].[Na+]",
    "甲醇钠": "C[O-].[Na+]",
    "naoet": "CC[O-].[Na+]",
    "c2h5ona": "CC[O-].[Na+]",
    "etona": "CC[O-].[Na+]",
    "乙醇钠": "CC[O-].[Na+]",
    "t-buok": "CC(C)(C)[O-].[K+]",
    "tbuok": "CC(C)(C)[O-].[K+]",
    "kotbu": "CC(C)(C)[O-].[K+]",
    "ko-tbu": "CC(C)(C)[O-].[K+]",
    "叔丁醇钾": "CC(C)(C)[O-].[K+]",
    "lda": "CC(C)[N-]C(C)C.[Li+]",
    "二异丙基氨基锂": "CC(C)[N-]C(C)C.[Li+]",
    "lihmds": "C[Si](C)(C)[N-][Si](C)(C)C.[Li+]",
    "nahmds": "C[Si](C)(C)[N-][Si](C)(C)C.[Na+]",
    "khmds": "C[Si](C)(C)[N-][Si](C)(C)C.[K+]",
    "n-buli": "[Li]CCCC",
    "buli": "[Li]CCCC",
    "正丁基锂": "[Li]CCCC",
    "ch3li": "[Li]C",
    "meli": "[Li]C",
    "ch3mgbr": "C[Mg]Br",
    "memgbr": "C[Mg]Br",
    "ch3mgcl": "C[Mg]Cl",
    "memgi": "C[Mg]I",
    "phmgbr": "Br[Mg]c1ccccc1",
    "etmgbr": "CC[Mg]Br",
    "nanh2": "[NH2-].[Na+]",
    "氨基钠": "[NH2-].[Na+]",
    "k2co3": "O=C([O-])[O-].[K+].[K+]",
    "碳酸钾": "O=C([O-])[O-].[K+].[K+]",
    "na2co3": "O=C([O-])[O-].[Na+].[Na+]",
    "碳酸钠": "O=C([O-])[O-].[Na+].[Na+]",
    "cs2co3": "O=C([O-])[O-].[Cs+].[Cs+]",
    "碳酸铯": "O=C([O-])[O-].[Cs+].[Cs+]",
    "nahco3": "O=C([O-])O.[Na+]",
    "碳酸氢钠": "O=C([O-])O.[Na+]",
    "k3po4": "O=P([O-])([O-])[O-].[K+].[K+].[K+]",
    "et3n": "CCN(CC)CC",
    "tea": "CCN(CC)CC",
    "triethylamine": "CCN(CC)CC",
    "三乙胺": "CCN(CC)CC",
    "dipea": "CCN(C(C)C)C(C)C",
    "hunig's base": "CCN(C(C)C)C(C)C",
    "n-methylmorpholine": "CN1CCOCC1",
    "nmm": "CN1CCOCC1",
    "pyridine": "c1ccncc1",
    "吡啶": "c1ccncc1",
    "dmap": "CN(C)c1ccncc1",
    "dbu": "C1CCC2=NCCCN2CC1",
    "dabco": "C1CN2CCN1CC2",
    "imidazole": "c1c[nH]cn1",
    "咪唑": "c1c[nH]cn1",
    # Acids & Lewis Acids
    "hcl": "Cl",
    "hydrochloric acid": "Cl",
    "盐酸": "Cl",
    "氯化氢": "Cl",
    "hbr": "Br",
    "氢溴酸": "Br",
    "溴化氢": "Br",
    "hi": "I",
    "氢碘酸": "I",
    "h2so4": "O=S(=O)(O)O",
    "sulfuric acid": "O=S(=O)(O)O",
    "硫酸": "O=S(=O)(O)O",
    "浓硫酸": "O=S(=O)(O)O",
    "hno3": "O=[N+]([O-])O",
    "nitric acid": "O=[N+]([O-])O",
    "硝酸": "O=[N+]([O-])O",
    "h3po4": "O=P(O)(O)O",
    "磷酸": "O=P(O)(O)O",
    "acoh": "CC(=O)O",
    "hoac": "CC(=O)O",
    "acetic acid": "CC(=O)O",
    "ch3cooh": "CC(=O)O",
    "乙酸": "CC(=O)O",
    "醋酸": "CC(=O)O",
    "tfa": "O=C(O)C(F)(F)F",
    "trifluoroacetic acid": "O=C(O)C(F)(F)F",
    "三氟乙酸": "O=C(O)C(F)(F)F",
    "tsoh": "Cc1ccc(S(=O)(=O)O)cc1",
    "ptsa": "Cc1ccc(S(=O)(=O)O)cc1",
    "p-tsoh": "Cc1ccc(S(=O)(=O)O)cc1",
    "对甲苯磺酸": "Cc1ccc(S(=O)(=O)O)cc1",
    "h+": "[H+]",
    "h3o+": "[OH3+]",
    "alcl3": "[Al+3].[Cl-].[Cl-].[Cl-]",
    "三氯化铝": "[Al+3].[Cl-].[Cl-].[Cl-]",
    "febr3": "[Fe+3].[Br-].[Br-].[Br-]",
    "三溴化铁": "[Fe+3].[Br-].[Br-].[Br-]",
    "fecl3": "[Fe+3].[Cl-].[Cl-].[Cl-]",
    "bf3": "FB(F)F",
    "bf3·oet2": "FB(F)F",
    "bf3.oet2": "FB(F)F",
    "ticl4": "Cl[Ti](Cl)(Cl)Cl",
    "zncl2": "Cl[Zn]Cl",
    "tmsotf": "C[Si](C)(C)OS(=O)(=O)C(F)(F)F",
    # Oxidants & Peroxides & Electrophiles
    "mcpba": "O=C(OO)c1cccc(Cl)c1",
    "m-cpba": "O=C(OO)c1cccc(Cl)c1",
    "间氯过氧苯甲酸": "O=C(OO)c1cccc(Cl)c1",
    "h2o2": "OO",
    "过氧化氢": "OO",
    "双氧水": "OO",
    "roor": "CC(C)(C)OOC(C)(C)C",
    "过氧化物": "CC(C)(C)OOC(C)(C)C",
    "bpo": "O=C(OOC(=O)c1ccccc1)c1ccccc1",
    "aibn": "CC(C)(C#N)N=NC(C)(C)C#N",
    "o3": "[O-][O+]=O",
    "ozone": "[O-][O+]=O",
    "臭氧": "[O-][O+]=O",
    "kmno4": "[K+].[O-][Mn](=O)(=O)=O",
    "高锰酸钾": "[K+].[O-][Mn](=O)(=O)=O",
    "pcc": "O=[Cr](=O)([O-])Cl.[nH+]1ccccc1",
    "dmp": "CC(=O)OI1(OC(C)=O)(OC(C)=O)OC(=O)c2ccccc21",
    "dess-martin": "CC(=O)OI1(OC(C)=O)(OC(C)=O)OC(=O)c2ccccc21",
    "cro3": "O=[Cr](=O)=O",
    "oso4": "O=[Os](=O)(=O)=O",
    "ddq": "N#CC1=C(C#N)C(=O)C(Cl)=C(Cl)C1=O",
    "oxon": "O=S(=O)(O)OO",
    "br2": "BrBr",
    "bromine": "BrBr",
    "溴": "BrBr",
    "溴水": "BrBr.O",
    "cl2": "ClCl",
    "chlorine": "ClCl",
    "氯气": "ClCl",
    "i2": "II",
    "iodine": "II",
    "碘": "II",
    "nbs": "O=C1CCC(=O)N1Br",
    "ncs": "O=C1CCC(=O)N1Cl",
    "nis": "O=C1CCC(=O)N1I",
    # Halides / Acylating / Coupling / Deprotection / Misc
    "socl2": "O=S(Cl)Cl",
    "二氯亚砜": "O=S(Cl)Cl",
    "pbr3": "BrP(Br)Br",
    "三溴化磷": "BrP(Br)Br",
    "pocl3": "O=P(Cl)(Cl)Cl",
    "(cocl)2": "O=C(Cl)C(=O)Cl",
    "oxalyl chloride": "O=C(Cl)C(=O)Cl",
    "草酰氯": "O=C(Cl)C(=O)Cl",
    "ac2o": "CC(=O)OC(C)=O",
    "乙酸酐": "CC(=O)OC(C)=O",
    "醋酐": "CC(=O)OC(C)=O",
    "accl": "CC(=O)Cl",
    "乙酰氯": "CC(=O)Cl",
    "boc2o": "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C",
    "mscl": "CS(=O)(=O)Cl",
    "tscl": "Cc1ccc(S(=O)(=O)Cl)cc1",
    "tbaf": "CCCC[N+](CCCC)(CCCC)CCCC.[F-]",
    "四丁基氟化铵": "CCCC[N+](CCCC)(CCCC)CCCC.[F-]",
    "dcc": "C1CCC(N=C=NC2CCCCC2)CC1",
    "edc": "CCN=C=NCCCN(C)C",
    "edci": "CCN=C=NCCCN(C)C",
    "hatu": "CN(C)C(On1nnc2cccnc21)=[N+](C)C.F[P-](F)(F)(F)(F)F",
    "hobt": "On1nnc2ccccc12",
    "dead": "CCOC(=O)N=NC(=O)OCC",
    "diad": "CC(C)OC(=O)N=NC(=O)OC(C)C",
    "pph3": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "三苯基膦": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "kcn": "[C-]#N.[K+]",
    "nacn": "[C-]#N.[Na+]",
    "氰化钠": "[C-]#N.[Na+]",
    "氰化钾": "[C-]#N.[K+]",
    "hcn": "C#N",
    "nh2oh": "NO",
    "羟胺": "NO",
    "nh3": "N",
    "氨": "N",
    "氨气": "N",
    "nano2": "O=N[O-].[Na+]",
    "亚硝酸钠": "O=N[O-].[Na+]",
    "mei": "CI",
    "ch3i": "CI",
    "碘甲烷": "CI",
    "ch2i2": "ICI",
    "chcl3": "ClC(Cl)Cl",
    "氯仿": "ClC(Cl)Cl",
    "co2": "O=C=O",
    "二氧化碳": "O=C=O",
    # Silicon / Halide / Phosphorus / Mercury / Tin / Metal / Total-Synthesis Reagents
    "me3sii": "C[Si](C)(C)I",
    "tmsi": "C[Si](C)(C)I",
    "me3sicl": "C[Si](C)(C)Cl",
    "tmscl": "C[Si](C)(C)Cl",
    "tbscl": "CC(C)(C)[Si](C)(C)Cl",
    "tbdmscl": "CC(C)(C)[Si](C)(C)Cl",
    "pcl5": "ClP(Cl)(Cl)(Cl)Cl",
    "pcl3": "ClP(Cl)Cl",
    "hgcl2": "Cl[Hg]Cl",
    "hgo": "O=[Hg]",
    "hg(oac)2": "CC(=O)O[Hg]OC(C)=O",
    "(meo)3p": "COP(OC)OC",
    "p(ome)3": "COP(OC)OC",
    "(eto)3p": "CCOP(OCC)OCC",
    "p(oet)3": "CCOP(OCC)OCC",
    "ph3p": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "bu3snh": "CCCC[SnH](CCCC)CCCC",
    "n-bu3snh": "CCCC[SnH](CCCC)CCCC",
    "sncl4": "Cl[Sn](Cl)(Cl)Cl",
    "bf3-oet2": "FB(F)F",
    "bf3·et2o": "FB(F)F",
    "bf3.et2o": "FB(F)F",
    "smi2": "I[Sm]I",
    "al(oi-pr)3": "CC(C)O[Al](OC(C)C)OC(C)C",
    "i-pr2net": "CCN(C(C)C)C(C)C",
    "ipr2net": "CCN(C(C)C)C(C)C",
    "etn(i-pr)2": "CCN(C(C)C)C(C)C",
    "nmo": "C[N+]1([O-])CCOCC1",
    "tpap": "O=[Ru](=O)(=O)[O-]",
    "mno2": "O=[Mn]=O",
    "seo2": "O=[Se]=O",
    "naio4": "O=I(=O)(=O)[O-].[Na+]",
    "pb(oac)4": "CC(=O)O[Pb](OC(C)=O)(OC(C)=O)OC(C)=O",
    "me2s": "CSC",
    "dms": "CSC",
    "tf2o": "O=S(=O)(OS(=O)(=O)C(F)(F)F)C(F)(F)F",
    "lawesson": "COc1ccc(P2(=S)SP(=S)(c3ccc(OC)cc3)S2)cc1",
    "lawesson's reagent": "COc1ccc(P2(=S)SP(=S)(c3ccc(OC)cc3)S2)cc1",
    "p4s10": "S=P12SP3(=S)SP(=S)(S1)SP(=S)(S2)S3",
    "p2s5": "S=P12SP3(=S)SP(=S)(S1)SP(=S)(S2)S3",
    "cs2": "S=C=S",
    "cdi": "O=C(n1ccnc1)n1ccnc1",
    "tcdi": "S=C(n1ccnc1)n1ccnc1",
    "liq nh3": "N",
    "nh3(l)": "N",
    "ch2n2": "C=[N+]=[N-]",
    "diazomethane": "C=[N+]=[N-]",
    "b2h6": "B",
    "nan3": "[Na+].[N-]=[N+]=N",
    "phsecl": "Cl[Se]c1ccccc1",
    "phnme2": "CN(C)c1ccccc1",
    # Workup / Drying / Brine
    "nh4cl": "[NH4+].[Cl-]",
    "氯化铵": "[NH4+].[Cl-]",
    "na2so4": "O=S(=O)([O-])[O-].[Na+].[Na+]",
    "mgso4": "O=S(=O)([O-])[O-].[Mg+2]",
    "brine": "[Na+].[Cl-].O",
    "nacl": "[Na+].[Cl-]",
    "khco3": "O=C([O-])O.[K+]",
    "na2s2o3": "O=S(=O)([O-])[S-].[Na+].[Na+]",
    # Catalysts
    "pd": "[Pd]",
    "pd/c": "[Pd]",
    "pd-c": "[Pd]",
    "pd(oh)2": "[Pd]",
    "pd(oh)2/c": "[Pd]",
    "pd(pph3)4": "c1ccc([P](c2ccccc2)(c2ccccc2)[Pd]([P](c2ccccc2)(c2ccccc2)c2ccccc2)([P](c2ccccc2)(c2ccccc2)c2ccccc2)[P](c2ccccc2)(c2ccccc2)c2ccccc2)cc1",
    "pd(pph3)2cl2": "Cl[Pd](Cl)([P](c1ccccc1)(c1ccccc1)c1ccccc1)[P](c1ccccc1)(c1ccccc1)c1ccccc1",
    "pd(oac)2": "CC(=O)O[Pd]OC(C)=O",
    "pd2(dba)3": "[Pd]",
    "pt": "[Pt]",
    "pto2": "O=[Pt]=O",
    "ni": "[Ni]",
    "raney ni": "[Ni]",
    "cui": "[Cu]I",
    "cu": "[Cu]",
    # Common Solvents / Protic media
    "h2o": "O",
    "water": "O",
    "水": "O",
    "meoh": "CO",
    "ch3oh": "CO",
    "methanol": "CO",
    "甲醇": "CO",
    "etoh": "CCO",
    "c2h5oh": "CCO",
    "ethanol": "CCO",
    "乙醇": "CCO",
    "t-buoh": "CC(C)(C)O",
    "tbuoh": "CC(C)(C)O",
    "叔丁醇": "CC(C)(C)O",
    "thf": "C1CCOC1",
    "四氢呋喃": "C1CCOC1",
    "dcm": "ClCCl",
    "ch2cl2": "ClCCl",
    "二氯甲烷": "ClCCl",
    "dmf": "CN(C)C=O",
    "dmso": "CS(C)=O",
    "二甲基亚砜": "CS(C)=O",
    "mecn": "CC#N",
    "ch3cn": "CC#N",
    "acetonitrile": "CC#N",
    "乙腈": "CC#N",
    "toluene": "Cc1ccccc1",
    "甲苯": "Cc1ccccc1",
    "et2o": "CCOCC",
    "ether": "CCOCC",
    "乙醚": "CCOCC",
    "acetone": "CC(C)=O",
    "丙酮": "CC(C)=O",
    "dioxane": "C1COCCO1",
    "1,4-dioxane": "C1COCCO1",
    "etoac": "CCOC(C)=O",
    "乙酸乙酯": "CCOC(C)=O",
    "ccl4": "ClC(Cl)(Cl)Cl",
    "hexane": "CCCCCC",
}

SOLVENT_NAME_TO_ALPB: list[tuple[str, str]] = [
    ("ch2cl2", "ch2cl2"),
    ("dcm", "ch2cl2"),
    ("二氯甲烷", "ch2cl2"),
    ("chcl3", "chcl3"),
    ("chloroform", "chcl3"),
    ("氯仿", "chcl3"),
    ("thf", "thf"),
    ("四氢呋喃", "thf"),
    ("dmso", "dmso"),
    ("二甲基亚砜", "dmso"),
    ("dmf", "dmf"),
    ("acetonitrile", "acetonitrile"),
    ("mecn", "acetonitrile"),
    ("ch3cn", "acetonitrile"),
    ("乙腈", "acetonitrile"),
    ("methanol", "methanol"),
    ("meoh", "methanol"),
    ("ch3oh", "methanol"),
    ("甲醇", "methanol"),
    ("ethanol", "ethanol"),
    ("etoh", "ethanol"),
    ("c2h5oh", "ethanol"),
    ("乙醇", "ethanol"),
    ("toluene", "toluene"),
    ("甲苯", "toluene"),
    ("ether", "ether"),
    ("et2o", "ether"),
    ("乙醚", "ether"),
    ("acetone", "acetone"),
    ("丙酮", "acetone"),
    ("dioxane", "dioxane"),
    ("hexane", "hexane"),
    ("ccl4", "hexane"),
    ("water", "water"),
    ("aqueous", "water"),
    ("h2o", "water"),
    ("水", "water"),
]

SOLVENT_SMILES_TO_ALPB: dict[str, str] = {
    "O": "water",
    "CO": "methanol",
    "CCO": "ethanol",
    "C1CCOC1": "thf",
    "ClCCl": "ch2cl2",
    "ClC(Cl)Cl": "chcl3",
    "CN(C)C=O": "dmf",
    "CS(C)=O": "dmso",
    "CC#N": "acetonitrile",
    "Cc1ccccc1": "toluene",
    "CCOCC": "ether",
    "CC(C)=O": "acetone",
    "C1COCCO1": "dioxane",
    "CCCCCC": "hexane",
}

_NON_SMILES_PROSE_WORDS = {
    "i", "o", "n", "c", "b", "p", "s", "f",
    "in", "on", "at", "to", "or", "and", "of", "by", "as", "with", "then",
    "no", "none", "neat", "rt", "air", "hv", "uv", "heat", "hot", "cold",
    "cool", "warm", "mild", "dry", "anhydrous", "aqueous", "water", "light",
    "base", "acid", "lewis", "excess", "equiv", "cat", "catalyst", "solvent",
    "polar", "aprotic", "protic", "nonpolar", "non-polar", "reflux", "stir",
    "workup", "quench", "step", "reagents", "conditions", "brine",
}

_PURE_SMILES_CHARS_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#/\\%$.]+$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _canon_smi(smi: str) -> str:
    s = (smi or "").strip()
    if not s:
        return ""
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(s)
        if m is None:
            return ""
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


# Canonical SMILES occur frequently in the Fukuyama split, where reagent names
# are unavailable.  Recover a small alias vocabulary so family routing can use
# the same condition cues as the textual parser.
_CANONICAL_CONDITION_ALIASES: dict[str, tuple[str, ...]] = {
    "CC(C)N=C=NC(C)C": ("amide_coupling",),
    "C[Si](C)(C)OS(=O)(=O)C(F)(F)F": ("tmsotf", "lewis", "silyl"),
    "[I][Sm][I]": ("smi2", "reductant", "radical"),
    "O=C1CCC(=O)N1Br": ("nbs", "radical", "bromination"),
    "O=C1CCC(=O)N1Cl": ("ncs", "radical", "chlorination"),
    "O=C1CCC(=O)N1I": ("nis", "radical", "iodination"),
    "O=C(OO)c1cccc(Cl)c1": ("mcpba", "peracid", "oxidant"),
    "OO": ("h2o2", "peroxide", "oxidant"),
    "BrBr": ("br2", "bromination", "oxidant"),
    "ClCl": ("cl2", "chlorination", "oxidant"),
    "II": ("i2", "iodination", "oxidant"),
    "C1CCC(N=C=NC2CCCCC2)CC1": ("dcc", "amide_coupling"),
    "CCN=C=NCCCN(C)C": ("edc", "amide_coupling"),
    "CC(C)(C)[O-]": ("tbuok", "strong_base", "elimination"),
    "[H-]": ("nah", "strong_base"),
    "[BH4-]": ("nabh4", "reductant"),
    "[AlH4-]": ("lialh4", "reductant"),
    "B": ("bh3", "hydroboration", "reductant"),
    "C=[N+]=[N-]": ("diazomethane", "methyl_esterification"),
    "[CH2-][N+]#N": ("diazomethane", "methyl_esterification"),
    "[N-]=[N+]=N": ("azide", "curtius"),
    "Cl[Se]c1ccccc1": ("phsecl", "selenoxide"),
    "CN(C)c1ccccc1": ("phnme2", "azo_coupling"),
}


def _canonical_condition_aliases(reagent_smiles: list[str]) -> list[str]:
    aliases: list[str] = []
    for smi in reagent_smiles:
        for alias in _CANONICAL_CONDITION_ALIASES.get(str(smi), ()):
            if alias not in aliases:
                aliases.append(alias)
    return aliases


def is_already_pure_smiles_condition(text: str) -> bool:
    """Return True only if `text` is empty or strictly pure dot-separated SMILES."""
    raw = (text or "").strip()
    if not raw:
        return True
    if _CJK_RE.search(raw):
        return False
    if any(ch.isspace() for ch in raw):
        return False
    if not _PURE_SMILES_CHARS_RE.match(raw):
        return False
    toks = [t for t in raw.split(".") if t]
    if not toks:
        return True
    for t in toks:
        if t.lower() in _NON_SMILES_PROSE_WORDS and not (t in ("O", "N", "Cl", "Br", "I", "S", "P") and len(toks) > 1):
            # Single-token ambiguous words/letters like "I", "no", "Heat", "Base", "in" are NOT pure SMILES;
            # single-token "O" or "N" is ambiguous as prose vs water/ammonia, wait: in USPTO splits pure SMILES
            # reagents like "O" or "CCO" or "[OH-]" appear. "O" alone is safe to treat as water if single char "O",
            # whereas "I", "Base", "Heat", "hv", "no" must NOT be treated as pure SMILES.
            if t != "O":
                return False
        # Require RDKit parseability
        if not _canon_smi(t):
            return False
    return True


def _split_smiles_tokens(items: Any) -> list[str]:
    if items is None:
        return []
    if isinstance(items, str):
        items = [items]
    out: list[str] = []
    for it in items:
        if not isinstance(it, str):
            continue
        s = it.strip()
        if not s:
            continue
        # Handle dot-separated salts or compounds carefully: keep salt pairs if valid, else split
        c = _canon_smi(s)
        if c:
            if "." in c:
                for sub in c.split("."):
                    sc = _canon_smi(sub)
                    if sc and sc not in out:
                        out.append(sc)
            elif c not in out:
                out.append(c)
            continue
        # Fallback name lookup
        low = s.translate(_SUBSCRIPT_MAP).lower().strip()
        mapped = REAGENT_NAME_TO_SMILES.get(low)
        if mapped:
            for sub in mapped.split("."):
                sc = _canon_smi(sub)
                if sc and sc not in out:
                    out.append(sc)
    return out


def _normalize_alpb_solvent(val: str, solvent_smiles: list[str], raw_conditions: str) -> str:
    v = (val or "").strip().lower()
    if v in _ALPB_SET and v:
        return v
    for key, alpb in SOLVENT_NAME_TO_ALPB:
        if key == v or (v and key in v):
            return alpb
    for smi in solvent_smiles:
        if smi in SOLVENT_SMILES_TO_ALPB:
            return SOLVENT_SMILES_TO_ALPB[smi]
    low = raw_conditions.translate(_SUBSCRIPT_MAP).lower()
    for key, alpb in SOLVENT_NAME_TO_ALPB:
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", low) or (
            any(ord(c) > 127 for c in key) and key in low
        ):
            return alpb
    return ""


# Chemically inert spectator counterions / non-nucleophilic counter-anions.
# Never include active nucleophiles/bases/acids ([Cl-], [Br-], [I-], [F-], [OH-], [NH2-], [NH4+], [BH4-], etc.).
_SPECTATOR_ION_SMILES: frozenset[str] = frozenset(
    {
        "[Na+]",
        "[K+]",
        "[Li+]",
        "[Cs+]",
        "[Rb+]",
        "[Mg+2]",
        "[Ca+2]",
        "[Ba+2]",
        "CCCC[N+](CCCC)(CCCC)CCCC",
        "[BF4-]",
        "F[P-](F)(F)(F)(F)F",
        "[ClO4-]",
        "[SbF6-]",
    }
)

# Alkali counterions expected by L5 Macro Transformer (USPTO-2M format, e.g. [H-].[Na+], O=N[O-].[Na+]).
# L2 elementary search and L6 conservation audit still strip all _SPECTATOR_ION_SMILES.
_L5_KEEP_COUNTERIONS: frozenset[str] = frozenset({"[Na+]", "[K+]", "[Li+]"})

_KEY_HETEROATOMS: frozenset[int] = frozenset(
    {5, 14, 15, 16, 9, 17, 35, 53, 22, 24, 25, 26, 27, 28, 29, 30, 34, 44, 45, 46, 50, 62, 76, 78, 80, 82}
)

_HALOGEN_Z: frozenset[int] = frozenset({9, 17, 35, 53})

_CATALYST_LEXICON_KEYS: frozenset[str] = frozenset(
    {
        "pd",
        "pd/c",
        "pd-c",
        "pd(oh)2",
        "pd(oh)2/c",
        "pd(pph3)4",
        "pd(pph3)2cl2",
        "pd(oac)2",
        "pd2(dba)3",
        "pt",
        "pto2",
        "ni",
        "raney ni",
        "cui",
        "cu",
        "dmap",
        "tpap",
    }
)

_SOLVENT_LEXICON_KEYS: frozenset[str] = frozenset(
    {
        "h2o",
        "water",
        "水",
        "meoh",
        "ch3oh",
        "methanol",
        "甲醇",
        "etoh",
        "c2h5oh",
        "ethanol",
        "乙醇",
        "thf",
        "四氢呋喃",
        "dcm",
        "ch2cl2",
        "二氯甲烷",
        "dmf",
        "dmso",
        "二甲基亚砜",
        "mecn",
        "ch3cn",
        "acetonitrile",
        "乙腈",
        "toluene",
        "甲苯",
        "et2o",
        "ether",
        "乙醚",
        "acetone",
        "丙酮",
        "dioxane",
        "1,4-dioxane",
        "etoac",
        "乙酸乙酯",
        "ccl4",
        "hexane",
        "t-buoh",
        "tbuoh",
        "叔丁醇",
        "chcl3",
        "氯仿",
    }
)

_WORKUP_LEXICON_KEYS: frozenset[str] = frozenset(
    {"nh4cl", "氯化铵", "na2so4", "mgso4", "brine", "nacl", "khco3", "na2s2o3"}
)


def _extract_spectator_ions(smiles_lists: list[list[str]]) -> list[str]:
    out: list[str] = []
    for lst in smiles_lists:
        for s in lst or []:
            cs = _canon_smi(s)
            if cs and cs in _SPECTATOR_ION_SMILES and cs not in out:
                out.append(cs)
    return out


@dataclass
class ConditionParseResult:
    schema: str = COND_JSON_SCHEMA
    raw_conditions: str = ""
    active_reagent_smiles: list[str] = field(default_factory=list)
    catalyst_smiles: list[str] = field(default_factory=list)
    solvent_smiles: list[str] = field(default_factory=list)
    workup_smiles: list[str] = field(default_factory=list)
    spectator_ions: list[str] = field(default_factory=list)
    l5_reagent_smiles: str = ""
    alpb_solvent: str = ""
    switches: dict[str, bool] = field(default_factory=lambda: {k: False for k in SWITCH_NAMES})
    hsab_softness: float = 0.5
    detected_reagent_tags: list[str] = field(default_factory=list)
    mechanism_family_priors: list[str] = field(default_factory=list)
    step_sequence: list[str] = field(default_factory=list)
    confidence: float = 1.0
    source: str = "deterministic"
    conflicts: list[str] = field(default_factory=list)

    def non_spectator_active_smiles(self) -> list[str]:
        return [s for s in self.active_reagent_smiles if s not in _SPECTATOR_ION_SMILES]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "raw_conditions": self.raw_conditions,
            "active_reagent_smiles": list(self.active_reagent_smiles),
            "catalyst_smiles": list(self.catalyst_smiles),
            "solvent_smiles": list(self.solvent_smiles),
            "workup_smiles": list(self.workup_smiles),
            "spectator_ions": list(self.spectator_ions),
            "l5_reagent_smiles": self.l5_reagent_smiles,
            "alpb_solvent": self.alpb_solvent,
            "switches": {k: bool(self.switches.get(k, False)) for k in SWITCH_NAMES},
            "hsab_softness": round(float(self.hsab_softness), 4),
            "detected_reagent_tags": list(self.detected_reagent_tags),
            "mechanism_family_priors": list(self.mechanism_family_priors),
            "step_sequence": list(self.step_sequence),
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
            "conflicts": list(self.conflicts),
        }


def _build_l5_reagent_smiles(
    active_reagent_smiles: list[str],
    catalyst_smiles: list[str],
    workup_smiles: list[str] | None = None,
) -> str:
    l5_skip = _SPECTATOR_ION_SMILES - _L5_KEEP_COUNTERIONS
    toks: list[str] = []
    for s in active_reagent_smiles + catalyst_smiles:
        sc = _canon_smi(s)
        if sc and sc not in l5_skip and sc not in toks:
            toks.append(sc)
    if not toks and workup_smiles:
        for s in workup_smiles:
            sc = _canon_smi(s)
            if sc and sc not in l5_skip and sc not in toks:
                toks.append(sc)
    return ".".join(toks)


def _match_word_or_cjk(text_low: str, pat: str) -> bool:
    if any(ord(c) > 127 for c in pat):
        return pat in text_low
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", text_low))


def _extract_step_sequence(raw_conditions: str) -> list[str]:
    """Extract short numbered condition steps for deterministic multi-step routing."""
    raw = str(raw_conditions or "").strip()
    if not raw:
        return []
    chunks = re.split(r"(?:^|[;；\n])\s*(?=(?:\d+\s*[.)、]|step\s*\d+\s*[:.)]?))", raw, flags=re.I)
    steps: list[str] = []
    for chunk in chunks:
        text = re.sub(r"\s+", " ", chunk).strip()
        if re.match(r"^(?:\d+\s*[.)、]|step\s*\d+\s*[:.)]?)", text, flags=re.I) and len(text) > 3:
            steps.append(text[:240])
    return steps[:6]


def deterministic_condition_parse(
    conditions_text: str,
    substrate_smiles: str = "",
) -> ConditionParseResult:
    """Rule-based & RDKit-canonicalized fallback parser (zero-LLM, ~0.2 ms)."""
    raw = (conditions_text or "").strip()
    norm = raw.translate(_SUBSCRIPT_MAP).lower()
    norm = norm.replace("△", " 加热 ").replace("δ", " 加热 ").replace("hν", " hv ")
    norm = re.sub(r"\s+", " ", norm).strip()

    if is_already_pure_smiles_condition(raw):
        reags = _split_smiles_tokens(raw.split(".")) if raw else []
        solv = [r for r in reags if r in SOLVENT_SMILES_TO_ALPB and len(reags) > 1]
        act = [r for r in reags if r not in solv] or reags
        alpb = ""
        for r in reags:
            if r in SOLVENT_SMILES_TO_ALPB:
                alpb = SOLVENT_SMILES_TO_ALPB[r]
                break
        sw = {k: False for k in SWITCH_NAMES}
        aliases = _canonical_condition_aliases(reags)
        joined_low = (".".join(reags) + " " + " ".join(aliases)).lower()
        sw["is_strong_acid"] = any(r in ("[H+]", "[OH3+]", "Cl", "Br", "I", "O=S(=O)(O)O") for r in reags)
        sw["is_strong_base"] = any(r in ("[OH-]", "[H-]", "C[O-]", "CC[O-]", "CC(C)(C)[O-]", "CC(C)[N-]C(C)C", "[NH2-]") for r in reags)
        sw["is_bulky_base"] = any(r in ("CC(C)(C)[O-]", "CC(C)[N-]C(C)C") for r in reags)
        sw["is_lewis_acid"] = any(a in aliases for a in ("lewis", "tmsotf"))
        sw["is_radical_or_photo"] = any(a in aliases for a in ("radical", "nbs", "ncs", "nis"))
        sw["has_reductant"] = any(r in ("[BH4-]", "[AlH4-]", "[H][H]") for r in reags) or any(a in aliases for a in ("reductant", "hydroboration", "smi2"))
        sw["has_oxidant"] = any(r in ("O=C(OO)c1cccc(Cl)c1", "OO", "BrBr", "ClCl", "II", "O=[Os](=O)(=O)=O") for r in reags) or any(a in aliases for a in ("oxidant", "peroxide", "peracid"))
        sw["is_polar_protic"] = any(r in ("O", "CO", "CCO") for r in reags)
        sw["is_polar_aprotic"] = any(r in ("C1CCOC1", "CN(C)C=O", "CS(C)=O", "CC#N", "CC(C)=O") for r in reags)
        softness = 0.78 if any(r in ("BrBr", "Br", "[C-]#N") for r in reags) else (0.28 if sw["has_reductant"] or "[OH-]" in reags else 0.5)
        return ConditionParseResult(
            raw_conditions=raw,
            active_reagent_smiles=act,
            catalyst_smiles=[],
            solvent_smiles=solv,
            workup_smiles=[],
            spectator_ions=_extract_spectator_ions([act]),
            l5_reagent_smiles=_build_l5_reagent_smiles(act, []),
            alpb_solvent=alpb,
            switches=sw,
            hsab_softness=softness,
            detected_reagent_tags=[a for a in aliases if a not in ("strong_base", "lewis", "silyl", "reductant", "oxidant")],
            mechanism_family_priors=[],
            step_sequence=_extract_step_sequence(raw),
            confidence=1.0,
            source="fast_path_smiles",
        )

    # Extract genuine SMILES tokens embedded inside mixed prose (skip bare prose words/letters)
    active_smi: list[str] = []
    cat_smi: list[str] = []
    solv_smi: list[str] = []
    workup_smi: list[str] = []

    for tok in re.split(r"[\s,;，；、]+", raw):
        t = tok.strip().strip("()（）")
        if not t:
            continue
        t_low = t.lower()
        if t_low in _NON_SMILES_PROSE_WORDS:
            continue
        # Only accept embedded raw token as SMILES if it contains SMILES punctuation or >=2 atoms and not plain alpha word
        if not t.isalpha() or t in ("Cl", "Br", "CO", "CCO", "NO"):
            cs = _canon_smi(t)
            if cs and cs not in active_smi:
                if cs in SOLVENT_SMILES_TO_ALPB and cs not in ("O", "CO", "CCO"):
                    solv_smi.append(cs)
                else:
                    active_smi.append(cs)

    # Lexicon scan (sorted longest-first so "t-buok" matches before "koh", etc.)
    for key in sorted(REAGENT_NAME_TO_SMILES.keys(), key=len, reverse=True):
        if _match_word_or_cjk(norm, key):
            smi = REAGENT_NAME_TO_SMILES[key]
            for sub in smi.split("."):
                cs = _canon_smi(sub)
                if not cs:
                    continue
                if key in _CATALYST_LEXICON_KEYS:
                    if cs not in cat_smi:
                        cat_smi.append(cs)
                elif key in _SOLVENT_LEXICON_KEYS:
                    if cs not in solv_smi:
                        solv_smi.append(cs)
                elif key in _WORKUP_LEXICON_KEYS:
                    if cs not in workup_smi:
                        workup_smi.append(cs)
                else:
                    if cs not in active_smi:
                        active_smi.append(cs)

    # The mixed prose path also accepts embedded canonical SMILES.  Feed their
    # recovered aliases into the same switches and tag rules below.
    canonical_aliases = _canonical_condition_aliases(active_smi + cat_smi + solv_smi + workup_smi)
    if canonical_aliases:
        norm = f"{norm} {' '.join(canonical_aliases)}"

    # Physical-organic switches
    has_peroxide = any(_match_word_or_cjk(norm, k) for k in ("roor", "过氧化物", "h2o2", "双氧水", "过氧化氢", "bpo", "过氧苯甲酰"))
    is_rad = has_peroxide or any(
        _match_word_or_cjk(norm, k)
        for k in ("hv", "光照", "紫外", "uv", "nbs", "aibn", "radical", "自由基", "500c", "500 c", "高温氯代", "light")
    )
    is_strong_acid = any(
        _match_word_or_cjk(norm, k)
        for k in ("h2so4", "硫酸", "浓硫酸", "hcl", "盐酸", "hbr", "氢溴酸", "hi", "hno3", "硝酸", "h3o+", "h+", "多聚磷酸", "ppa", "强酸", "tsoh", "ptsa", "对甲苯磺酸")
    )
    is_weak_acid = any(
        _match_word_or_cjk(norm, k) for k in ("nh4cl", "ch3cooh", "acoh", "hoac", "乙酸", "醋酸", "ph 4", "ph4", "弱酸", "稀酸")
    )
    is_lewis_acid = any(
        _match_word_or_cjk(norm, k) for k in ("febr3", "fecl3", "alcl3", "bf3", "zncl2", "sncl4", "ticl4", "tmsotf", "路易斯酸", "lewis acid", "lewis")
    )
    is_bulky_base = any(_match_word_or_cjk(norm, k) for k in ("t-buok", "tbuok", "kotbu", "叔丁醇钾", "lda", "二异丙基氨基锂", "lihmds"))
    is_strong_base = is_bulky_base or any(
        _match_word_or_cjk(norm, k)
        for k in ("naoh", "氢氧化钠", "koh", "氢氧化钾", "lioh", "naoet", "c2h5ona", "乙醇钠", "ch3ona", "naome", "甲醇钠", "nanh2", "氨基钠", "nah", "氢化钠", "oh-", "强碱", "醇碱", "buli", "n-buli")
    )
    is_heated = any(_match_word_or_cjk(norm, k) for k in ("加热", "回流", "heat", "reflux", "170", "140", "100", "高温", "40c", "50-60", "80 c", "80°c"))
    is_cold = any(_match_word_or_cjk(norm, k) for k in ("-80", "-78", "0c", "0 c", "0 °c", "0°c", "冰浴", "低温", "稀冷", "cold", "ice bath"))
    is_protic = any(_match_word_or_cjk(norm, k) for k in ("h2o", "水", "乙醇", "etoh", "c2h5oh", "ethanol", "甲醇", "meoh", "ch3oh", "methanol"))
    is_aprotic = any(_match_word_or_cjk(norm, k) for k in ("dmso", "dmf", "丙酮", "acetone", "乙腈", "mecn", "ch3cn", "thf", "四氢呋喃", "ch2cl2", "dcm", "ccl4"))
    has_oxidant = has_peroxide or any(_match_word_or_cjk(norm, k) for k in ("mcpba", "m-cpba", "过氧酸", "peracid", "oxidant", "kmno4", "pcc", "dmp", "cro3", "o3", "臭氧", "oso4", "br2", "cl2", "oxon", "氧化"))
    has_reductant = any(_match_word_or_cjk(norm, k) for k in ("nabh4", "硼氢化钠", "lialh4", "lah", "氢化铝锂", "dibal", "bh3", "9-bbn", "smi2", "reductant", "h2", "zn", "sncl2", "还原", "氢化"))
    has_aq_workup = any(_match_word_or_cjk(norm, k) for k in ("workup", "quench", "nh4cl", "h2o", "水洗", "后处理", "淬灭", "aqueous"))
    is_anhydrous = any(_match_word_or_cjk(norm, k) for k in ("无水", "干燥", "dry", "anhydrous", "分子筛"))

    tags: list[str] = []
    tag_rules = [
        ("peroxyacid", ("mcpba", "m-cpba", "过氧酸", "ch3coooh", "rco3h", "peracid")),
        ("hydroboration", ("bh3", "9-bbn", "硼氢化")),
        ("nabh4", ("nabh4", "硼氢化钠")),
        ("lialh4", ("lialh4", "lah", "氢化铝锂")),
        ("pbr3", ("pbr3", "三溴化磷")),
        ("socl2", ("socl2", "二氯亚砜")),
        ("pcc", ("pcc",)),
        ("dmp", ("dmp", "dess-martin")),
        ("kmno4", ("kmno4", "高锰酸钾")),
        ("chromic", ("k2cr2o7", "重铬酸钾", "cro3")),
        ("ozonolysis", ("o3", "臭氧", "ozone")),
        ("nitration", ("hno3", "硝化", "混酸")),
        ("br2", ("br2", "溴水", "溴")),
        ("cl2", ("cl2", "氯气")),
        ("hbr", ("hbr", "氢溴酸")),
        ("hcl", ("hcl", "盐酸")),
        ("hi", ("hi", "氢碘酸")),
        ("cyanide", ("nacn", "kcn", "hcn", "cn-", "氰")),
        ("hydroxylamine", ("nh2oh", "羟胺")),
        ("hydrazine", ("nh2nh2", "肼", "wolff")),
        ("clemmensen", ("zn(hg)", "锌汞齐", "clemmensen")),
        ("wittig", ("ph3p=", "wittig", "叶立德")),
        ("chloroform", ("chcl3", "氯仿")),
        ("co2", ("co2", "二氧化碳")),
        ("ac2o", ("ac2o", "(ch3co)2o", "乙酸酐", "醋酐")),
        ("acyl_chloride", ("cocl", "酰氯", "ch3cocl")),
        ("diazotization", ("nano2", "亚硝酸钠", "hno2")),
        ("mitsunobu", ("dead", "diad", "mitsunobu")),
        ("amide_coupling", ("dcc", "edc", "edci", "hatu", "hobt", "amide_coupling")),
        ("tmsotf", ("tmsotf",)),
        ("smi2", ("smi2",)),
        ("diazomethane", ("diazomethane", "ch2n2", "methyl_esterification")),
        ("curtius", ("nan3", "curtius")),
        ("phsecl", ("phsecl", "selenoxide")),
        ("azo_coupling", ("phnme2", "azo_coupling")),
        ("metathesis", ("grubbs", "metathesis", "ring-closing", "[ru]")),
        ("desilylation", ("tbaf", "四丁基氟化铵")),
        ("boc_deprotection", ("tfa", "三氟乙酸")),
    ]
    for tname, kws in tag_rules:
        if any(_match_word_or_cjk(norm, k) for k in kws):
            tags.append(tname)
    if "br2" in tags and ("febr3" in norm or "fe" in norm):
        tags.append("sear_bromination")
        tags.remove("br2")
    if "h2" in norm and any(_match_word_or_cjk(norm, k) for k in ("pd", "pt", "ni", "lindlar", "催化", "氢化")):
        tags.append("hydrogenation")

    softness = 0.50
    if any(t in tags for t in ("cyanide", "br2", "hbr")) or "cu" in norm:
        softness = 0.78
    elif any(t in tags for t in ("lialh4", "co2")) or "mgbr" in norm or "oh-" in norm:
        softness = 0.28

    alpb = _normalize_alpb_solvent("", solv_smi, raw)
    switches = {
        "is_strong_acid": is_strong_acid,
        "is_weak_acid": is_weak_acid,
        "is_lewis_acid": is_lewis_acid,
        "is_strong_base": is_strong_base,
        "is_bulky_base": is_bulky_base,
        "is_radical_or_photo": is_rad,
        "has_peroxide": has_peroxide,
        "is_heated": is_heated,
        "is_cold": is_cold,
        "is_polar_protic": is_protic,
        "is_polar_aprotic": is_aprotic,
        "has_oxidant": has_oxidant,
        "has_reductant": has_reductant,
        "has_aqueous_workup": has_aq_workup,
        "is_anhydrous": is_anhydrous,
    }
    step_seq = _extract_step_sequence(raw)
    l5_str = _build_l5_reagent_smiles(active_smi, cat_smi, workup_smi)
    spectators = _extract_spectator_ions([active_smi, cat_smi, workup_smi])

    return ConditionParseResult(
        raw_conditions=raw,
        active_reagent_smiles=active_smi,
        catalyst_smiles=cat_smi,
        solvent_smiles=solv_smi,
        workup_smiles=workup_smi,
        spectator_ions=spectators,
        l5_reagent_smiles=l5_str,
        alpb_solvent=alpb,
        switches=switches,
        hsab_softness=softness,
        detected_reagent_tags=tags,
        mechanism_family_priors=[],
        step_sequence=step_seq,
        confidence=0.75 if (active_smi or cat_smi or tags or any(switches.values())) else 0.4,
        source="deterministic",
    )


def _heteroatom_map(smiles_list: list[str]) -> dict[int, list[str]]:
    """Map characteristic heteroatom atomic number -> list of SMILES containing it."""
    by_z: dict[int, list[str]] = {}
    pt = Chem.GetPeriodicTable()
    for smi in smiles_list:
        if not smi or smi in _SPECTATOR_ION_SMILES:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        seen_z = {a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() in _KEY_HETEROATOMS}
        for z in seen_z:
            by_z.setdefault(z, []).append(smi)
    _ = pt
    return by_z


def reconcile_llm_and_deterministic_parse(
    llm_res: ConditionParseResult,
    det_res: ConditionParseResult,
    raw_conditions: str = "",
) -> ConditionParseResult:
    """Detect element/hallucination/polarity conflicts between LLM and deterministic parses and repair safely."""
    raw = (raw_conditions or llm_res.raw_conditions or det_res.raw_conditions or "").strip()
    norm_raw = raw.translate(_SUBSCRIPT_MAP).lower()

    llm_act = [s for s in llm_res.active_reagent_smiles if s]
    llm_cat = [s for s in llm_res.catalyst_smiles if s]
    llm_solv = [s for s in llm_res.solvent_smiles if s]
    llm_work = [s for s in llm_res.workup_smiles if s]

    llm_non_spec = llm_res.non_spectator_active_smiles() + llm_cat
    det_non_spec = det_res.non_spectator_active_smiles() + det_res.catalyst_smiles

    det_z_map = _heteroatom_map(det_non_spec)
    llm_z_map = _heteroatom_map(llm_non_spec)
    pt = Chem.GetPeriodicTable()

    conflicts: list[str] = []
    severe_count = 0
    switch_count = 0

    missing_z: set[int] = set()
    for z in sorted(det_z_map.keys()):
        if z not in llm_z_map:
            missing_z.add(z)
            conflicts.append(f"missing_det_heteroatom:{pt.GetElementSymbol(z)}")
            severe_count += 1

    has_hallucinated_phosgene = False
    if "O=C(Cl)Cl" in (llm_act + llm_cat) and not any(
        _match_word_or_cjk(norm_raw, k) for k in ("cocl2", "phosgene", "triphosgene", "diphosgene", "光气")
    ):
        has_hallucinated_phosgene = True
        conflicts.append("hallucinated_phosgene")
        severe_count += 1

    dropped_all = False
    if det_non_spec and not llm_non_spec:
        dropped_all = True
        conflicts.append("dropped_all_det_reagents")
        severe_count += 1

    has_bare_anion = False
    if det_res.non_spectator_active_smiles() and any(s in ("[N-]", "[O-]", "[C-]") for s in (llm_act + llm_cat)):
        has_bare_anion = True
        conflicts.append("invalid_bare_anion")
        severe_count += 1

    switches = dict(llm_res.switches)
    for k in ("is_strong_acid", "is_strong_base", "is_radical_or_photo"):
        if det_res.switches.get(k, False) and not switches.get(k, False):
            conflicts.append(f"switch_polarity_conflict:{k}")
            switches[k] = True
            switch_count += 1
    if (
        not det_res.switches.get("is_strong_acid", False)
        and not det_res.switches.get("is_strong_base", False)
        and switches.get("is_strong_acid", False)
        and switches.get("is_strong_base", False)
        and len(llm_res.step_sequence or det_res.step_sequence) <= 1
    ):
        conflicts.append("switch_polarity_conflict:acid_base_contradiction")
        switch_count += 1

    conf = float(llm_res.confidence) - 0.30 * severe_count - 0.12 * switch_count
    conf = round(max(0.15, min(1.0, conf)), 4)

    if not conflicts:
        spectators = _extract_spectator_ions([llm_act, llm_cat, llm_work])
        return ConditionParseResult(
            schema=llm_res.schema,
            raw_conditions=raw,
            active_reagent_smiles=llm_act,
            catalyst_smiles=llm_cat,
            solvent_smiles=llm_solv,
            workup_smiles=llm_work,
            spectator_ions=spectators,
            l5_reagent_smiles=_build_l5_reagent_smiles(llm_act, llm_cat, llm_work),
            alpb_solvent=llm_res.alpb_solvent or det_res.alpb_solvent,
            switches=switches,
            hsab_softness=llm_res.hsab_softness,
            detected_reagent_tags=list(llm_res.detected_reagent_tags),
            mechanism_family_priors=list(llm_res.mechanism_family_priors),
            step_sequence=list(llm_res.step_sequence or det_res.step_sequence),
            confidence=conf,
            source=llm_res.source,
            conflicts=[],
        )

    # Remove clearly hallucinated LLM tokens before merging deterministic anchors
    if has_hallucinated_phosgene:
        llm_act = [s for s in llm_act if s != "O=C(Cl)Cl"]
        llm_cat = [s for s in llm_cat if s != "O=C(Cl)Cl"]

    if has_bare_anion:
        bad_ions = {"[N-]", "[O-]", "[C-]"}
        if not any(_match_word_or_cjk(norm_raw, k) for k in ("nh4", "ammonium", "氯化铵", "乙酸铵")):
            bad_ions.add("[NH4+]")
        llm_act = [s for s in llm_act if s not in bad_ions]
        llm_cat = [s for s in llm_cat if s not in bad_ions]

    if missing_z:
        # Collect non-missing characteristic atoms (e.g. halogens) present on the missing-heteroatom det reagents
        # so wrong-element substitutions like Me3SiI -> CC(C)(C)I are removed cleanly.
        mismatched_partner_z: set[int] = set()
        for mz in missing_z:
            for d_smi in det_z_map.get(mz, []):
                dm = Chem.MolFromSmiles(d_smi)
                if dm is not None:
                    for a in dm.GetAtoms():
                        az = a.GetAtomicNum()
                        if az in _KEY_HETEROATOMS and az != mz:
                            mismatched_partner_z.add(az)
        filtered_act: list[str] = []
        for s in llm_act:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            zs = {a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() in _KEY_HETEROATOMS}
            if zs and not (zs & missing_z) and (zs & mismatched_partner_z):
                continue
            filtered_act.append(s)
        llm_act = filtered_act

    full_fallback = (conf < 0.45 and severe_count > 0) or dropped_all
    if full_fallback:
        new_act = list(det_res.active_reagent_smiles)
        new_cat = list(det_res.catalyst_smiles)
        src_tag = f"{llm_res.source}_det_fallback" if not llm_res.source.endswith("_det_fallback") else llm_res.source
    else:
        new_act = list(llm_act)
        for s in det_res.active_reagent_smiles:
            if s and s not in new_act:
                new_act.append(s)
        new_cat = list(llm_cat)
        for s in det_res.catalyst_smiles:
            if s and s not in new_cat:
                new_cat.append(s)
        src_tag = f"{llm_res.source}_reconciled" if not llm_res.source.endswith("_reconciled") else llm_res.source

    new_solv = list(llm_solv)
    for s in det_res.solvent_smiles:
        if s and s not in new_solv:
            new_solv.append(s)
    new_work = list(llm_work)
    for s in det_res.workup_smiles:
        if s and s not in new_work:
            new_work.append(s)

    cat_set = set(new_cat)
    new_act = [s for s in new_act if s not in cat_set]

    for k in ("has_peroxide", "is_lewis_acid", "has_oxidant", "has_reductant", "has_aqueous_workup"):
        if det_res.switches.get(k, False):
            switches[k] = True
    if switches.get("is_bulky_base"):
        switches["is_strong_base"] = True

    tags = list(llm_res.detected_reagent_tags)
    for t in det_res.detected_reagent_tags:
        if t not in tags:
            tags.append(t)

    spectators = _extract_spectator_ions([new_act, new_cat, new_work])
    l5_str = _build_l5_reagent_smiles(new_act, new_cat, new_work)
    return ConditionParseResult(
        schema=llm_res.schema,
        raw_conditions=raw,
        active_reagent_smiles=new_act,
        catalyst_smiles=new_cat,
        solvent_smiles=new_solv,
        workup_smiles=new_work,
        spectator_ions=spectators,
        l5_reagent_smiles=l5_str,
        alpb_solvent=llm_res.alpb_solvent or det_res.alpb_solvent,
        switches=switches,
        hsab_softness=llm_res.hsab_softness if not full_fallback else det_res.hsab_softness,
        detected_reagent_tags=tags,
        mechanism_family_priors=list(llm_res.mechanism_family_priors),
        step_sequence=list(llm_res.step_sequence or det_res.step_sequence),
        confidence=conf,
        source=src_tag,
        conflicts=conflicts,
    )


def select_best_condition_parse(
    llm_res: ConditionParseResult,
    det_res: ConditionParseResult,
    raw_conditions: str = "",
    substrate_smiles: str = "",
    *,
    family_hint: str = "",
    candidate_consistency_scores: dict[str, float] | None = None,
) -> ConditionParseResult:
    """Arbitrate between LLM and deterministic condition parses using SMILES, family, and candidate consistency (#10)."""
    reconciled = reconcile_llm_and_deterministic_parse(llm_res, det_res, raw_conditions)
    if not reconciled.conflicts:
        return reconciled

    # Score both `reconciled` (LLM-anchored) and `det_res` (rule-anchored)
    def _score_parse(res: ConditionParseResult, key: str) -> float:
        sc = float(res.confidence)
        # 1. Reagent SMILES coverage & element consistency against det_res anchors
        det_z = set(_heteroatom_map(det_res.non_spectator_active_smiles() + det_res.catalyst_smiles).keys())
        res_z = set(_heteroatom_map(res.non_spectator_active_smiles() + res.catalyst_smiles).keys())
        if det_z:
            sc += 0.35 * (len(det_z & res_z) / float(len(det_z)))
        if res.non_spectator_active_smiles() or res.catalyst_smiles:
            sc += 0.20

        # 2. Reaction-family alignment
        hint = (family_hint or "").strip().lower()
        if hint:
            priors_low = [p.lower() for p in res.mechanism_family_priors]
            if any(hint in p or p in hint for p in priors_low):
                sc += 0.25
            if "redox" in hint and (res.switches.get("has_oxidant") or res.switches.get("has_reductant")):
                sc += 0.15
            if "deprotect" in hint and any(t in res.detected_reagent_tags for t in ("desilylation", "boc_deprotection")):
                sc += 0.15
            if "coupling" in hint and res.catalyst_smiles:
                sc += 0.15

        # 3. Candidate consistency signal from downstream beam/L5/L6
        if isinstance(candidate_consistency_scores, dict) and key in candidate_consistency_scores:
            sc += 0.50 * float(candidate_consistency_scores[key])
        return sc

    llm_score = _score_parse(reconciled, "llm")
    det_score = _score_parse(det_res, "det")
    if det_score > llm_score + 0.05:
        chosen = ConditionParseResult(
            schema=det_res.schema,
            raw_conditions=raw_conditions or det_res.raw_conditions,
            active_reagent_smiles=list(det_res.active_reagent_smiles),
            catalyst_smiles=list(det_res.catalyst_smiles),
            solvent_smiles=list(det_res.solvent_smiles or reconciled.solvent_smiles),
            workup_smiles=list(det_res.workup_smiles or reconciled.workup_smiles),
            spectator_ions=list(det_res.spectator_ions),
            l5_reagent_smiles=det_res.l5_reagent_smiles,
            alpb_solvent=det_res.alpb_solvent or reconciled.alpb_solvent,
            switches=dict(det_res.switches),
            hsab_softness=det_res.hsab_softness,
            detected_reagent_tags=list(det_res.detected_reagent_tags),
            mechanism_family_priors=list(reconciled.mechanism_family_priors or det_res.mechanism_family_priors),
            step_sequence=list(reconciled.step_sequence or det_res.step_sequence),
            confidence=round(min(float(reconciled.confidence), float(det_res.confidence)), 4),
            source=f"{llm_res.source}_arb_det",
            conflicts=list(reconciled.conflicts),
        )
        return chosen
    return reconciled


def validate_and_canonicalize_condition_json(
    raw_obj: dict[str, Any],
    raw_conditions: str,
    *,
    source: str = "qwen3_4b_zeroshot",
    merge_deterministic: bool = True,
    reconcile: bool = True,
) -> ConditionParseResult:
    """Validate and RDKit-canonicalize an LLM-emitted JSON dictionary."""
    det = deterministic_condition_parse(raw_conditions) if merge_deterministic else None

    act_smi = _split_smiles_tokens(raw_obj.get("active_reagent_smiles"))
    cat_smi = _split_smiles_tokens(raw_obj.get("catalyst_smiles"))
    solv_smi = _split_smiles_tokens(raw_obj.get("solvent_smiles"))
    workup_smi = _split_smiles_tokens(raw_obj.get("workup_smiles"))
    explicit_spec = _split_smiles_tokens(raw_obj.get("spectator_ions"))

    # Remove catalysts/solvents duplicated inside active_reagent_smiles if clearly redundant
    cat_set = set(cat_smi)
    act_smi = [s for s in act_smi if s not in cat_set]

    raw_sw = raw_obj.get("switches") if isinstance(raw_obj.get("switches"), dict) else {}
    switches: dict[str, bool] = {}
    for k in SWITCH_NAMES:
        val = raw_sw.get(k)
        if isinstance(val, bool):
            switches[k] = val
        elif det is not None:
            switches[k] = bool(det.switches.get(k, False))
        else:
            switches[k] = False
    if switches.get("is_bulky_base"):
        switches["is_strong_base"] = True

    alpb = _normalize_alpb_solvent(str(raw_obj.get("alpb_solvent") or ""), solv_smi, raw_conditions)

    try:
        softness = float(raw_obj.get("hsab_softness", det.hsab_softness if det else 0.5))
    except Exception:
        softness = det.hsab_softness if det else 0.5
    softness = max(0.0, min(1.0, softness))

    try:
        conf = float(raw_obj.get("confidence", 0.9))
    except Exception:
        conf = 0.85
    conf = max(0.0, min(1.0, conf))

    raw_tags = raw_obj.get("detected_reagent_tags") or []
    tags: list[str] = []
    if isinstance(raw_tags, list):
        for t in raw_tags:
            ts = str(t).strip().lower()
            if ts in _TAG_SET and ts not in tags:
                tags.append(ts)
    if det is not None:
        for t in det.detected_reagent_tags:
            if t not in tags:
                tags.append(t)

    raw_priors = raw_obj.get("mechanism_family_priors") or []
    priors: list[str] = []
    if isinstance(raw_priors, list):
        for m in raw_priors:
            ms = str(m).strip()
            if ms in _MECH_SET and ms not in priors:
                priors.append(ms)
                if len(priors) >= 3:
                    break

    raw_steps = raw_obj.get("step_sequence") or []
    step_seq = [str(s).strip() for s in raw_steps if str(s).strip()][:6] if isinstance(raw_steps, list) else []

    spectators = _extract_spectator_ions([act_smi, cat_smi, workup_smi, explicit_spec])
    for es in explicit_spec:
        if es in _SPECTATOR_ION_SMILES and es not in spectators:
            spectators.append(es)
    raw_conflicts = [str(c) for c in (raw_obj.get("conflicts") or []) if str(c).strip()]
    l5_str = _build_l5_reagent_smiles(act_smi, cat_smi, workup_smi)

    res = ConditionParseResult(
        schema=COND_JSON_SCHEMA,
        raw_conditions=raw_conditions,
        active_reagent_smiles=act_smi,
        catalyst_smiles=cat_smi,
        solvent_smiles=solv_smi,
        workup_smiles=workup_smi,
        spectator_ions=spectators,
        l5_reagent_smiles=l5_str,
        alpb_solvent=alpb,
        switches=switches,
        hsab_softness=softness,
        detected_reagent_tags=tags,
        mechanism_family_priors=priors,
        step_sequence=step_seq,
        confidence=conf,
        source=source,
        conflicts=raw_conflicts,
    )
    if merge_deterministic and reconcile and det is not None and not is_already_pure_smiles_condition(raw_conditions):
        return reconcile_llm_and_deterministic_parse(res, det, raw_conditions)
    return res


def condition_parse_to_vector(
    parsed: ConditionParseResult | dict[str, Any] | None,
    *,
    raw_conditions: str = "",
    reagent_smiles_str: str = "",
) -> np.ndarray:
    """Convert a `ConditionParseResult` (or raw text/SMILES fallback) into a 28-dim float32 vector."""
    if parsed is None:
        src_text = (raw_conditions or reagent_smiles_str or "").strip()
        parsed_obj = deterministic_condition_parse(src_text) if src_text else ConditionParseResult()
    elif isinstance(parsed, dict):
        parsed_obj = validate_and_canonicalize_condition_json(
            parsed,
            str(parsed.get("raw_conditions") or raw_conditions or ""),
            source=str(parsed.get("source") or "parsed_json"),
            merge_deterministic=False,
        )
    else:
        parsed_obj = parsed

    vec = np.zeros(28, dtype=np.float32)
    for i, k in enumerate(SWITCH_NAMES):
        vec[i] = 1.0 if parsed_obj.switches.get(k, False) else 0.0
    vec[15] = float(max(0.0, min(1.0, parsed_obj.hsab_softness)))

    priors = parsed_obj.mechanism_family_priors or []
    weights = (1.0, 0.7, 0.5)
    for rank_i, fam in enumerate(priors[:3]):
        if fam in _MECH_SET:
            idx = MECHANISM_FAMILY_ORDER.index(fam)
            vec[16 + idx] = max(vec[16 + idx], weights[rank_i])
    return vec


# ---------------------------------------------------------------------------
# Qwen3-4B (4-bit NF4 + Optional QLoRA Adapter) Condition Parser
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an organic chemistry condition-to-JSON normalizer. "
    "Given substrate SMILES (optional) and raw reaction conditions/reagents text (Chinese or English, "
    "single-step or multi-step), output ONLY a single compact valid JSON object matching schema "
    f"`{COND_JSON_SCHEMA}` with keys: "
    "active_reagent_smiles (list of canonical SMILES), catalyst_smiles (list), solvent_smiles (list), "
    "workup_smiles (list), alpb_solvent (string), switches (dict of 15 booleans: "
    "is_strong_acid, is_weak_acid, is_lewis_acid, is_strong_base, is_bulky_base, is_radical_or_photo, "
    "has_peroxide, is_heated, is_cold, is_polar_protic, is_polar_aprotic, has_oxidant, has_reductant, "
    "has_aqueous_workup, is_anhydrous), hsab_softness (0..1), detected_reagent_tags (list), "
    "mechanism_family_priors (top 1-3 from: proton_transfer_acid_base, nucleophilic_addition, "
    "nucleophilic_substitution, acyl_substitution_condensation, elimination_dehydration, "
    "aromatic_substitution_or_coupling, cyclization_or_pericyclic, ring_opening_or_cleavage, "
    "rearrangement_isomerization, redox_hydrogenation_oxidation, deprotection_or_hydrolysis, "
    "no_reaction_or_inert), step_sequence (list). Do not output markdown or commentary."
)


def build_condition_prompt(substrate_smiles: str, raw_conditions: str) -> list[dict[str, str]]:
    user_msg = (
        f"Substrate SMILES: {substrate_smiles.strip() or 'N/A'}\n"
        f"Raw Conditions: {raw_conditions.strip()}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(cleaned[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        return None
    return None


class Qwen3ConditionParser:
    """Lazy-loaded Qwen3-4B (4-bit NF4 + optional QLoRA adapter) condition parser."""

    def __init__(self, model_dir: str, adapter_dir: str | None = None) -> None:
        self.model_dir = model_dir
        self.adapter_dir = adapter_dir
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.RLock()
        self.source_tag = "qwen3_4b_lora" if adapter_dir else "qwen3_4b_zeroshot"

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_dir)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_dir,
                device_map="auto",
                dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            )
            if self.adapter_dir:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, self.adapter_dir)
                self.source_tag = "qwen3_4b_lora"
            else:
                self.source_tag = "qwen3_4b_zeroshot"
            model.eval()
            self._tokenizer = tok
            self._model = model

    def parse(
        self,
        raw_conditions: str,
        substrate_smiles: str = "",
        *,
        max_new_tokens: int = 320,
    ) -> ConditionParseResult:
        self._ensure_loaded()
        import torch

        msgs = build_condition_prompt(substrate_smiles, raw_conditions)
        prompt = self._tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self._model.device)
        with self._lock, torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        obj = _extract_json_object(gen)
        if obj is None:
            det = deterministic_condition_parse(raw_conditions, substrate_smiles)
            det.source = f"{self.source_tag}_fallback"
            det.confidence = 0.35
            return det
        llm_res = validate_and_canonicalize_condition_json(
            obj,
            raw_conditions,
            source=self.source_tag,
            merge_deterministic=False,
        )
        det_res = deterministic_condition_parse(raw_conditions, substrate_smiles)
        return reconcile_llm_and_deterministic_parse(llm_res, det_res, raw_conditions)

    def parse_batch(
        self,
        items: list[tuple[str, str]],
        *,
        batch_size: int = 8,
        max_new_tokens: int = 260,
    ) -> list[ConditionParseResult]:
        """Batched greedy generation over `(raw_conditions, substrate_smiles)` pairs."""
        if not items:
            return []
        self._ensure_loaded()
        import torch

        results: list[ConditionParseResult] = []
        orig_side = self._tokenizer.padding_side
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        self._tokenizer.padding_side = "left"
        try:
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                prompts = [
                    self._tokenizer.apply_chat_template(
                        build_condition_prompt(sub, raw),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for raw, sub in chunk
                ]
                inputs = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self._model.device)
                prompt_len = inputs["input_ids"].shape[1]
                with self._lock, torch.inference_mode():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self._tokenizer.pad_token_id,
                    )
                for row_i, (raw, sub) in enumerate(chunk):
                    gen = self._tokenizer.decode(out[row_i][prompt_len:], skip_special_tokens=True)
                    obj = _extract_json_object(gen)
                    if obj is None:
                        det = deterministic_condition_parse(raw, sub)
                        det.source = f"{self.source_tag}_fallback"
                        det.confidence = 0.35
                        results.append(det)
                    else:
                        llm_res = validate_and_canonicalize_condition_json(
                            obj,
                            raw,
                            source=self.source_tag,
                            merge_deterministic=False,
                        )
                        det_res = deterministic_condition_parse(raw, sub)
                        results.append(reconcile_llm_and_deterministic_parse(llm_res, det_res, raw))
        finally:
            self._tokenizer.padding_side = orig_side
        return results

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


_PARSER_SINGLETON: Qwen3ConditionParser | None = None
_PARSER_KEY: tuple[str, str] | None = None
_MEM_CACHE: OrderedDict[tuple[str, str, str], ConditionParseResult] = OrderedDict()
_MEM_CACHE_MAX = 2048
_DISK_CACHE: dict[tuple[str, str], ConditionParseResult] = {}
_DISK_CACHE_LOADED_PATH: str | None = None


def _resolve_model_and_adapter() -> tuple[str, str | None]:
    model_dir = os.environ.get("ORGCHEM_LLM_COND_MODEL", "").strip() or DEFAULT_QWEN3_MODEL_DIR
    adp_env = os.environ.get("ORGCHEM_LLM_COND_ADAPTER", "").strip()
    if adp_env.lower() in ("off", "none", "disable"):
        return model_dir, None
    if adp_env:
        p = Path(adp_env).expanduser()
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[3] / p
        return model_dir, str(p) if p.exists() else None
    default_adp = Path(__file__).resolve().parents[3] / "models" / "qwen3_4b_cond_lora"
    return model_dir, str(default_adp) if (default_adp.exists() and (default_adp / "adapter_config.json").exists()) else None


def get_llm_condition_parser() -> Qwen3ConditionParser | None:
    global _PARSER_SINGLETON, _PARSER_KEY
    model_dir, adapter_dir = _resolve_model_and_adapter()
    if not Path(model_dir).exists():
        return None
    key = (model_dir, adapter_dir or "")
    if _PARSER_SINGLETON is None or _PARSER_KEY != key:
        if _PARSER_SINGLETON is not None:
            _PARSER_SINGLETON.unload()
        _PARSER_SINGLETON = Qwen3ConditionParser(model_dir, adapter_dir)
        _PARSER_KEY = key
    return _PARSER_SINGLETON


def unload_llm_condition_parser() -> None:
    global _PARSER_SINGLETON, _PARSER_KEY
    if _PARSER_SINGLETON is not None:
        _PARSER_SINGLETON.unload()
        _PARSER_SINGLETON = None
        _PARSER_KEY = None


def load_condition_disk_cache(cache_path: str | Path) -> None:
    global _DISK_CACHE_LOADED_PATH
    p = Path(cache_path)
    if not p.exists():
        return
    sp = str(p.resolve())
    if _DISK_CACHE_LOADED_PATH == sp:
        return
    _DISK_CACHE.clear()
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sub = str(row.get("substrate_smiles") or "")
        raw = str(row.get("raw_conditions") or "")
        obj = row.get("parsed")
        if isinstance(obj, dict):
            res = validate_and_canonicalize_condition_json(
                obj,
                raw,
                source=str(obj.get("source") or "disk_cache"),
                merge_deterministic=False,
            )
            _DISK_CACHE[(sub, raw)] = res
    _DISK_CACHE_LOADED_PATH = sp


def parse_condition_to_json(
    conditions_text: str,
    substrate_smiles: str = "",
    *,
    mode: str | None = None,
    cache_path: str | Path | None = None,
) -> ConditionParseResult:
    """Parse reaction conditions into `ConditionParseResult` according to parser mode.

    Modes (`mode` arg or `ORGCHEM_LLM_COND_PARSER` env var):
      - `"off"` (default): pure-SMILES fast path or deterministic lexicon parser.
      - `"auto"`: pure-SMILES fast path when pure SMILES/empty; else Qwen3-4B.
      - `"always"`: always run Qwen3-4B on non-empty conditions.
    """
    raw = (conditions_text or "").strip()
    sub = (substrate_smiles or "").strip()
    eff_mode = (mode or os.environ.get("ORGCHEM_LLM_COND_PARSER", "off")).strip().lower()

    if not raw:
        return ConditionParseResult(raw_conditions="", source="fast_path_smiles", confidence=1.0)

    if eff_mode != "always" and is_already_pure_smiles_condition(raw):
        return deterministic_condition_parse(raw, sub)

    if cache_path:
        load_condition_disk_cache(cache_path)
    if (sub, raw) in _DISK_CACHE:
        return _DISK_CACHE[(sub, raw)]

    if eff_mode in ("off", "none", "disable", "deterministic"):
        return deterministic_condition_parse(raw, sub)

    model_dir, adapter_dir = _resolve_model_and_adapter()
    mkey = (sub, raw, f"{eff_mode}|{model_dir}|{adapter_dir or ''}")
    if mkey in _MEM_CACHE:
        _MEM_CACHE.move_to_end(mkey)
        return _MEM_CACHE[mkey]

    parser = get_llm_condition_parser()
    if parser is None:
        return deterministic_condition_parse(raw, sub)

    res = parser.parse(raw, sub)
    _MEM_CACHE[mkey] = res
    if len(_MEM_CACHE) > _MEM_CACHE_MAX:
        _MEM_CACHE.popitem(last=False)
    return res
