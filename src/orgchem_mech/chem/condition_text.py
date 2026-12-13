"""Shared lexical rules for condition prose. Never normalize case-sensitive SMILES here."""

from __future__ import annotations

from functools import lru_cache
import re


SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻−℃（），；、／：", "0123456789+--C(),;,/:")

# Both the physical-organic profile and the JSON parser consume these tokens.
# Match whole names once, before looking for shorter constituents (e.g. hydrogen in hydrogen chloride,
# 氢化钠 in 硼氢化钠, or 氧化 in 氢氧化钠). Keep chemical roles in the JSON lexicon.
_NAMES = {
    "hbr": ("溴化氢", "氢溴酸", "hydrogen bromide", "hydrobromic acid"),
    "hcl": ("氯化氢", "盐酸", "hydrogen chloride", "hydrochloric acid"),
    "hi": ("碘化氢", "氢碘酸", "hydrogen iodide", "hydroiodic acid"),
    "h2so4": ("sulfuric acid", "sulphuric acid"),
    "hno3": ("nitric acid",),
    "tfa": ("三氟乙酸", "trifluoroacetic acid"),
    "ac2o": ("乙酸酐", "acetic anhydride"),
    "etoac": ("乙酸乙酯", "ethyl acetate"),
    "bpo": ("过氧化苯甲酰", "过氧苯甲酰", "benzoyl peroxide", "dibenzoyl peroxide"),
    "h2o2": ("过氧化氢", "双氧水", "hydrogen peroxide"),
    "mcpba": ("间氯过氧苯甲酸", "meta-chloroperoxybenzoic acid", "m-chloroperoxybenzoic acid", "3-chloroperoxybenzoic acid"),
    "br2": ("液溴", "单质溴", "bromine"),
    "br2 h2o": ("溴水",),
    "cl2": ("chlorine",),
    "febr3": ("三溴化铁", "iron(iii) bromide"),
    "alcl3": ("三氯化铝", "aluminium chloride", "aluminum chloride"),
    "pbr3": ("三溴化磷", "phosphorus tribromide"),
    "socl2": ("thionyl chloride",),
    "kmno4": ("potassium permanganate",),
    "o3": ("ozone",),
    "nbs": ("n-bromosuccinimide", "n-溴代丁二酰亚胺"),
    "nabh4": ("硼氢化钠", "sodium borohydride"),
    "lialh4": ("氢化铝锂", "lithium aluminum hydride", "lithium aluminium hydride"),
    "bh3": ("硼烷", "borane"),
    "naoh": ("氢氧化钠", "sodium hydroxide"),
    "koh": ("氢氧化钾", "potassium hydroxide"),
    "lioh": ("氢氧化锂", "lithium hydroxide"),
    "nah": ("氢化钠", "sodium hydride"),
    "naome": ("甲醇钠", "sodium methoxide"),
    "naoet": ("乙醇钠", "sodium ethoxide"),
    "tbuok": ("叔丁醇钾", "potassium tert-butoxide", "potassium t-butoxide"),
    "tbuoh": ("tert-butanol", "叔丁醇"),
    "k2co3": ("potassium carbonate",),
    "cs2co3": ("cesium carbonate", "caesium carbonate"),
    "kcn": ("potassium cyanide",),
    "nacn": ("sodium cyanide",),
    "nh2oh": ("hydroxylamine",),
    "nh3": ("ammonia",),
    "mei": ("碘甲烷", "methyl iodide"),
    "pph3": ("triphenylphosphine",),
    "dcc": ("dicyclohexylcarbodiimide",),
    "tbaf": ("tetrabutylammonium fluoride",),
    "pd/c": ("palladium on carbon",),
    "ch2cl2": ("dichloromethane", "methylene chloride", "二氯甲烷"),
    "chcl3": ("chloroform",),
    "ccl4": ("carbon tetrachloride",),
    "thf": ("tetrahydrofuran",),
    "meoh": ("methanol",),
    "etoh": ("ethanol",),
    "et2o": ("diethyl ether",),
    "anhydrous": ("无水",),
    "dehydration": ("脱水",),
}
_ALIAS = {name: token for token, names in _NAMES.items() for name in names}


def _token_pattern(token: str) -> str:
    # CJK prose may be directly adjacent to a formula, as in “加入NaOH加热”.
    return re.escape(token) if not token.isascii() else rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"


_NAME_RE = re.compile("|".join(map(_token_pattern, sorted(_ALIAS, key=len, reverse=True))))
# Scope negation to one named cue. Later steps can introduce it explicitly.
_INITIATOR = r"(?:benzoyl peroxide|hydrogen peroxide|peroxides?|roor|h2o2|bpo|aibn|uv(?: light)?|light|hv)"
_NEGATED = re.compile(
    rf"(?<![a-z0-9])(?:(?:no|without|absence of|free of)\s+(?:any\s+)?{_INITIATOR}|{_INITIATOR}[- ]free)(?![a-z0-9])"
    rf"|(?:无|不含|未加|不加|不使用|未添加|不添加)\s*(?:过氧化物|过氧化苯甲酰|过氧苯甲酰|过氧化氢|双氧水|光照|紫外光?|{_INITIATOR}(?![a-z0-9]))"
)


def normalize_condition_text(raw: str) -> str:
    text = raw.translate(SUBSCRIPT_MAP).lower().replace("△", " 加热 ").replace("δ", " 加热 ").replace("hν", " hv ")
    text = _NEGATED.sub(" ", " ".join(text.split()))
    text = _NAME_RE.sub(lambda m: f" {_ALIAS[m[0]]} ", text)
    return " ".join(text.split())


@lru_cache(maxsize=1024)
def _compiled_token(token: str) -> re.Pattern[str]:
    return re.compile(_token_pattern(token))


def contains_token(text: str, token: str) -> bool:
    if not token or token not in text:
        return False
    if token == "溴":
        # A bromide or brominated compound is not elemental bromine.
        return bool(re.search(r"(?<![氢二三四])溴(?![化代酸离])", text))
    return _compiled_token(token).search(text) is not None


def radical_flags(text: str) -> tuple[bool, bool]:
    """Distinguish peroxide workup from radical initiation."""
    initiator = any(contains_token(text, k) for k in ("roor", "过氧化物", "bpo", "peroxide", "peroxides"))
    peroxide = initiator or contains_token(text, "h2o2")
    radical = initiator or (peroxide and contains_token(text, "hbr")) or any(
        contains_token(text, k)
        for k in ("hv", "光照", "紫外", "uv", "nbs", "aibn", "radical", "自由基", "500c", "500 c", "高温氯代", "light")
    )
    return peroxide, radical


_TEMP_C = re.compile(r"(?<![a-z0-9.])([+-]?\d+(?:\.\d+)?)\s*°?\s*c(?![a-z0-9])")
_TEMP_RANGE = re.compile(r"(?<![a-z0-9.])([+-]?\d+(?:\.\d+)?)\s*(?:-|–|~|至|to)\s*([+-]?\d+(?:\.\d+)?)(?=\s*°?\s*c(?![a-z0-9]))")


def temperature_flags(text: str) -> tuple[bool, bool]:
    """Return (heated, cold). Different steps can legitimately set both."""
    heated = any(contains_token(text, k) for k in ("加热", "回流", "高温", "heat", "heating", "heated", "hot", "reflux", "refluxing", "high temperature"))
    cold = any(contains_token(text, k) for k in ("冰浴", "低温", "冷", "cold", "ice bath"))
    text = _TEMP_RANGE.sub(r"\1 c to \2", text)
    for match in _TEMP_C.finditer(text):
        value = float(match[1])
        heated |= value >= 40
        cold |= value <= 5
    return heated, cold


_SWITCH_TERMS = {
    "is_strong_acid": (
        "h2so4", "硫酸", "浓硫酸", "hcl", "hbr", "hi", "hno3", "硝酸", "h3o+", "h+", "多聚磷酸", "ppa", "强酸",
        "tsoh", "ptsa", "对甲苯磺酸",
    ),
    "is_weak_acid": ("nh4cl", "ch3cooh", "acoh", "hoac", "乙酸", "醋酸", "ph 4", "ph4", "弱酸", "稀酸", "weak acid"),
    "is_lewis_acid": (
        "febr3", "fecl3", "alcl3", "bf3", "zncl2", "sncl4", "ticl4", "tmsotf", "路易斯酸", "lewis acid",
        "lewis",
    ),
    "is_bulky_base": ("t-buok", "tbuok", "kotbu", "lda", "二异丙基氨基锂", "lihmds"),
    "is_strong_base": (
        "naoh", "koh", "lioh", "naoet", "c2h5ona", "ch3ona", "naome", "nanh2", "氨基钠", "nah", "oh-", "强碱",
        "醇碱", "buli", "n-buli",
    ),
    "is_polar_protic": (
        "h2o", "water", "aqueous", "tbuoh", "水", "乙醇", "etoh", "c2h5oh", "ethanol", "甲醇", "meoh",
        "ch3oh", "methanol",
    ),
    "is_polar_aprotic": (
        "dmso", "dmf", "丙酮", "acetone", "乙腈", "mecn", "ch3cn", "thf", "四氢呋喃", "ch2cl2", "dcm", "ccl4",
    ),
    "has_oxidant": (
        "mcpba", "m-cpba", "过氧酸", "peracid", "oxidant", "kmno4", "pcc", "dmp", "cro3", "o3", "臭氧",
        "oso4", "br2", "cl2", "oxon", "氧化", "oxidation", "dess-martin",
    ),
    "has_reductant": (
        "nabh4", "lialh4", "lah", "dibal", "bh3", "9-bbn", "smi2", "reductant", "h2", "hydrogen", "氢气",
        "zn", "zinc", "sncl2", "还原", "氢化",
    ),
    "has_aqueous_workup": ("workup", "quench", "nh4cl", "h2o", "水洗", "后处理", "淬灭", "aqueous"),
    "is_anhydrous": ("干燥", "dry", "anhydrous", "分子筛"),
}


def condition_switches(norm: str) -> dict[str, bool]:
    """Read physical-organic switches from normalized prose and optional SMILES aliases."""
    switches = {
        key: any(contains_token(norm, word) for word in words)
        for key, words in _SWITCH_TERMS.items()
    }
    switches["has_peroxide"], switches["is_radical_or_photo"] = radical_flags(norm)
    switches["is_heated"], switches["is_cold"] = temperature_flags(norm)
    switches["is_strong_base"] |= switches["is_bulky_base"]
    switches["has_oxidant"] |= switches["has_peroxide"]
    return switches


_TAG_RULES = (
    ("peroxyacid", ("mcpba", "m-cpba", "过氧酸", "ch3coooh", "rco3h", "peracid", "c(=o)oo")),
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
)


def reagent_tags(norm: str) -> list[str]:
    """Return family tags in stable order for both predictor entry points."""
    tags = [name for name, words in _TAG_RULES if any(contains_token(norm, k) for k in words)]
    if "br2" in tags and any(contains_token(norm, k) for k in ("febr3", "fe")):
        tags.append("sear_bromination")
        tags.remove("br2")
    if any(contains_token(norm, k) for k in ("h2", "hydrogen", "氢气")) and any(contains_token(norm, k) for k in ("pd", "pt", "ni", "lindlar", "催化", "氢化")):
        tags.append("hydrogenation")
    return tags
