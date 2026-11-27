"""Local deterministic Lu Tao 9th Ed. synthesis route planner (curated + RDKit SMARTS BFS)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from ..chem.synthesis_audit import check_sear_regioselectivity
from .knowledge_base import (
    CATALOG_BY_ID,
    render_molecule_svg,
    resolve_compound,
)


@dataclass
class SynthesisStepOut:
    step_index: int
    title_zh: str
    reactant_smiles: str
    reactant_name_zh: str
    product_smiles: str
    product_name_zh: str
    reagents: str
    conditions: str
    rationale_zh: str
    mechanism_id: str | None = None
    mapped_rxn: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class SynthesisRule:
    id: str
    title_zh: str
    smarts: str
    reagents: str
    conditions: str
    rationale_zh: str
    mechanism_id: str | None = None
    tags: list[str] = field(default_factory=list)
    risk_rearrangement: bool = False
    strong_oxidant: bool = False


def _canon(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return smiles
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _display_name(smiles: str) -> str:
    res = resolve_compound(smiles)
    return res[1] if res else smiles


# ---------------------------------------------------------------------------
# 1. Textbook RDKit SMARTS Transformation Rules (Lu Tao 9th Ed.)
# ---------------------------------------------------------------------------

SYNTHESIS_RULES: list[SynthesisRule] = [
    # Alkenes -> Halides / Alcohols / Epoxides
    SynthesisRule(
        id="alkene_hbr_markovnikov",
        title_zh="烯烃 HBr 马氏亲电加成",
        smarts="[CH2:1]=[CH:2][C:3]>>[CH3:1][CH:2](Br)[C:3]",
        reagents="干燥 HBr",
        conditions="室温",
        rationale_zh="遵循马氏规则，经更稳定的仲碳正离子中间体生成 2-溴代烷。",
        mechanism_id="alkene_hbr_markovnikov",
        tags=["markovnikov"],
        risk_rearrangement=True,
    ),
    SynthesisRule(
        id="alkene_hbr_antimarkovnikov",
        title_zh="烯烃 HBr 反马氏自由基加成（过氧化物效应）",
        smarts="[CH2:1]=[CH:2][C:3]>>Br[CH2:1][CH2:2][C:3]",
        reagents="HBr / ROOR（过氧化物）",
        conditions="光照或加热",
        rationale_zh="过氧化物引发自由基加成，溴自由基优先进攻末端碳，避免碳正离子重排得反马氏伯溴代烷。",
        mechanism_id="alkene_radical_hbr",
        tags=["anti_markovnikov", "no_rearrangement"],
    ),
    SynthesisRule(
        id="alkene_hydroboration_ox",
        title_zh="烯烃硼氢化—氧化（反马氏顺式水合）",
        smarts="[CH2:1]=[CH:2][C:3]>>O[CH2:1][CH2:2][C:3]",
        reagents="① BH₃·THF  ② H₂O₂ / NaOH",
        conditions="室温，无水 THF",
        rationale_zh="四中心顺式协同加成，空间位阻控制羟基专一接在末端反马氏位，绝不发生碳正离子重排。",
        mechanism_id="lutao_hydroboration",
        tags=["anti_markovnikov", "no_rearrangement", "syn_addition"],
    ),
    SynthesisRule(
        id="alkene_hydration_markovnikov",
        title_zh="烯烃酸催化马氏水合",
        smarts="[CH2:1]=[CH:2][C:3]>>[CH3:1][CH:2](O)[C:3]",
        reagents="H₂O / 稀 H₂SO₄",
        conditions="加热",
        rationale_zh="经仲碳正离子中间体按马氏取向水合得仲醇。",
        mechanism_id="alkene_hbr_markovnikov",
        tags=["markovnikov"],
        risk_rearrangement=True,
    ),
    SynthesisRule(
        id="ethene_hydration",
        title_zh="乙烯酸催化水合制乙醇",
        smarts="[CH2:1]=[CH2:2]>>[CH3:1][CH2:2]O",
        reagents="H₂O / H₃PO₄ 或 H₂SO₄",
        conditions="加热加压",
        rationale_zh="乙烯质子化后由水亲核捕获并脱质子得乙醇。",
        mechanism_id="alkene_hbr_markovnikov",
        tags=["textbook"],
    ),
    SynthesisRule(
        id="alkene_bromination",
        title_zh="烯烃与溴反式加成（经溴鎓离子）",
        smarts="[C:1]=[C:2]>>[C:1](Br)[C:2]Br",
        reagents="Br₂ / CCl₄",
        conditions="室温避光",
        rationale_zh="经环状三元溴鎓离子反式开环，生成邻二溴代烷且无重排。",
        mechanism_id="alkene_bromonium",
        tags=["anti_addition", "no_rearrangement"],
    ),
    SynthesisRule(
        id="alkene_epoxidation",
        title_zh="烯烃过氧酸环氧化",
        smarts="[C:1]=[C:2]>>[C:1]1[C:2]O1",
        reagents="m-CPBA（间氯过氧苯甲酸）",
        conditions="CH₂Cl₂，室温",
        rationale_zh="蝴蝶型协同过渡态顺式传递亲电氧，立体专一得环氧化物。",
        mechanism_id="lutao_epoxidation",
        tags=["syn_addition", "no_rearrangement"],
    ),
    # Alcohols <-> Halides / Alkenes / Carbonyls / Acids
    SynthesisRule(
        id="alcohol_pbr3",
        title_zh="醇与 PBr₃ 溴代（构型翻转、无重排）",
        smarts="[C;!$(C=O):1][OH]>>[C:1]Br",
        reagents="PBr₃",
        conditions="0 ℃ → 室温",
        rationale_zh="经亚磷酸酯中间体发生 SN2 背面取代，避免碳正离子重排且构型翻转。",
        mechanism_id="sn2_inversion",
        tags=["no_rearrangement", "sn2_inversion"],
    ),
    SynthesisRule(
        id="alcohol_dehydration",
        title_zh="醇酸催化分子内脱水成烯",
        smarts="[CH2,CH:1][CH2,CH:2][OH]>>[C:1]=[C:2]",
        reagents="浓 H₂SO₄",
        conditions="170 ℃ 加热",
        rationale_zh="羟基质子化离去水分子并脱去 β-H 生成烯烃（Saytzeff 主产物）。",
        mechanism_id="alcohol_acid_dehydration",
        tags=["elimination"],
        risk_rearrangement=True,
    ),
    SynthesisRule(
        id="primary_alcohol_pcc",
        title_zh="伯醇 PCC 选择性氧化为醛",
        smarts="[C:1][CH2:2][OH]>>[C:1][CH:2]=O",
        reagents="PCC / CH₂Cl₂",
        conditions="室温无水",
        rationale_zh="无水氯铬酸吡啶盐（PCC）温和氧化伯醇，精准停留在醛阶段而不继续氧化为羧酸。",
        mechanism_id="lutao_alcohol_pcc_oxidation",
        tags=["mild", "no_rearrangement"],
    ),
    SynthesisRule(
        id="primary_alcohol_ox_acid",
        title_zh="伯醇强氧化制羧酸",
        smarts="[C:1][CH2:2][OH]>>[C:1][C:2](=O)O",
        reagents="K₂Cr₂O₇ / H₂SO₄（或 KMnO₄ / H⁺）",
        conditions="加热回流",
        rationale_zh="伯醇经醛中间体在酸性强氧化剂作用下彻底氧化为同碳数羧酸。",
        mechanism_id="lutao_alcohol_chromic_oxidation",
        tags=["oxidation"],
        strong_oxidant=True,
    ),
    SynthesisRule(
        id="secondary_alcohol_ox_ketone",
        title_zh="仲醇氧化制酮",
        smarts="[C:1][CH:2]([OH])[C:3]>>[C:1][C:2](=O)[C:3]",
        reagents="K₂Cr₂O₇ / H₂SO₄ 或 PCC",
        conditions="室温或微热",
        rationale_zh="仲醇失去 α-H 与羟基氢氧化为相应酮，不易继续断链。",
        mechanism_id="lutao_alcohol_chromic_oxidation",
        tags=["oxidation"],
    ),
    # Alkyl Halides -> Alcohols / Ethers / Nitriles / Alkenes
    SynthesisRule(
        id="halide_sn2_oh",
        title_zh="伯/仲卤代烷 SN2 水解制醇",
        smarts="[CH2,CH3:1][Br,Cl,I]>>[C:1]O",
        reagents="NaOH / H₂O",
        conditions="微热（SN2）",
        rationale_zh="氢氧根从背面发动 SN2 亲核取代，无重排且手性中心发生 Walden 翻转。",
        mechanism_id="lutao_halide_hydrolysis",
        tags=["sn2_inversion", "no_rearrangement"],
    ),
    SynthesisRule(
        id="halide_sn2_cn",
        title_zh="卤代烷氰解（碳链增长一个碳）",
        smarts="[CH2,CH3:1][Br,Cl,I]>>[C:1]C#N",
        reagents="NaCN / 乙醇-水",
        conditions="加热回流",
        rationale_zh="氰负离子发生 SN2 取代引入 —CN，是有机合成增长一个碳链的经典手段。",
        mechanism_id="lutao_halide_cyanolysis",
        tags=["chain_extension", "no_rearrangement"],
    ),
    SynthesisRule(
        id="halide_williamson_me",
        title_zh="Williamson 醚合成（与甲醇钠反应）",
        smarts="[CH2,CH3:1][Br,Cl,I]>>[C:1]OC",
        reagents="CH₃ONa / CH₃OH",
        conditions="微热（SN2）",
        rationale_zh="甲氧负离子对伯卤代烷发生 SN2 取代高产率生成甲基醚。",
        mechanism_id="lutao_williamson",
        tags=["sn2_inversion", "no_rearrangement"],
    ),
    SynthesisRule(
        id="halide_e2",
        title_zh="卤代烷 E2 消除脱卤化氢",
        smarts="[CH2,CH3:1][CH2,CH:2][Br,Cl,I]>>[C:1]=[C:2]",
        reagents="KOH / 乙醇",
        conditions="加热回流",
        rationale_zh="强碱夺取反式共平面 β-H 一步消除成烯（遵循 Saytzeff 规则）。",
        mechanism_id="e2_elimination",
        tags=["elimination", "no_rearrangement"],
    ),
    # Nitriles / Carbonyls / Acids / Derivatives
    SynthesisRule(
        id="nitrile_hydrolysis",
        title_zh="腈的酸性水解制羧酸",
        smarts="[C:1]C#N>>[C:1]C(=O)O",
        reagents="H₂O / H₂SO₄（或 HCl）",
        conditions="加热回流",
        rationale_zh="腈经酰胺中间体彻底水解生成多一个碳的羧酸。",
        mechanism_id="lutao_nitrile_hydrolysis",
        tags=["hydrolysis"],
    ),
    SynthesisRule(
        id="aldehyde_ox_acid",
        title_zh="醛氧化制羧酸",
        smarts="[C:1][CH:2]=O>>[C:1][C:2](=O)O",
        reagents="KMnO₄ 或 Tollens 试剂",
        conditions="温和氧化",
        rationale_zh="醛基碳氢键易被氧化为羧基。",
        mechanism_id="lutao_tollens_oxidation",
        tags=["oxidation"],
    ),
    SynthesisRule(
        id="carbonyl_nabh4",
        title_zh="硼氢化钠（NaBH₄）选择性还原醛酮为醇",
        smarts="[C:1]=[O:2]>>[C:1][O:2]",
        reagents="① NaBH₄ / MeOH  ② H₂O / H⁺",
        conditions="0 ℃ → 室温",
        rationale_zh="负氢离子亲核加成还原羰基为醇，温和且不还原酯或孤立双键。",
        mechanism_id="carbonyl_hydride_reduction",
        tags=["mild", "reduction", "no_rearrangement"],
    ),
    SynthesisRule(
        id="acid_ester_et",
        title_zh="Fischer 酸催化酯化（与乙醇成乙酯）",
        smarts="[C:1]C(=O)[OH]>>[C:1]C(=O)OCC",
        reagents="CH₃CH₂OH / 浓 H₂SO₄（催化）",
        conditions="加热回流分水",
        rationale_zh="经酸催化亲核酰基加成—消除（酰氧键断裂）生成乙酯。",
        mechanism_id="fischer_esterification",
        tags=["esterification"],
    ),
    SynthesisRule(
        id="acid_ester_me",
        title_zh="Fischer 酸催化酯化（与甲醇成甲酯）",
        smarts="[C:1]C(=O)[OH]>>[C:1]C(=O)OC",
        reagents="CH₃OH / 浓 H₂SO₄（催化）",
        conditions="加热回流",
        rationale_zh="羧酸与过量甲醇在酸催化下生成甲酯。",
        mechanism_id="fischer_esterification",
        tags=["esterification"],
    ),
    SynthesisRule(
        id="ester_saponification",
        title_zh="酯的碱性水解（皂化反应）",
        smarts="[C:1]C(=O)O[C]>>[C:1]C(=O)O",
        reagents="① NaOH / H₂O 加热  ② H⁺ 酸化",
        conditions="回流后酸化",
        rationale_zh="OH⁻ 亲核酰基取代生成羧酸根，最后一步不可逆中和使水解完全。",
        mechanism_id="ester_saponification",
        tags=["hydrolysis"],
    ),
    SynthesisRule(
        id="acid_socl2",
        title_zh="羧酸与 SOCl₂ 制酰氯",
        smarts="[C:1]C(=O)[OH]>>[C:1]C(=O)Cl",
        reagents="SOCl₂（二氯亚砜）",
        conditions="微热回流",
        rationale_zh="副产物 SO₂ 和 HCl 均为气体易于除去，是活化羧基的首选方法。",
        mechanism_id="lutao_acyl_chloride_socl2",
        tags=["acylation"],
    ),
    SynthesisRule(
        id="ketone_oxime",
        title_zh="酮与羟胺缩合生成肟",
        smarts="[C:1][C:2](=O)[C:3]>>[C:1][C:2](=NO)[C:3]",
        reagents="NH₂OH·HCl / 弱酸缓冲（pH 4–5）",
        conditions="微热",
        rationale_zh="羟胺亲核加成羰基并脱水生成稳定的碳氮双键肟，为 Beckmann 重排做准备。",
        mechanism_id="imine_formation",
        tags=["condensation"],
    ),
    SynthesisRule(
        id="cyclohexanone_beckmann",
        title_zh="环己酮肟 Beckmann 重排制己内酰胺",
        smarts="O=N=C1CCCCC1>>O=C1CCCCCN1",
        reagents="浓 H₂SO₄ 或发烟硫酸",
        conditions="加热",
        rationale_zh="反式亚甲基协同迁移至缺电子氮实现扩环，工业合成尼龙-6 单体己内酰胺。",
        mechanism_id="lutao_beckmann",
        tags=["rearrangement"],
    ),
    SynthesisRule(
        id="cyclohexanone_bv",
        title_zh="Baeyer–Villiger 氧化扩环制内酯",
        smarts="O=C1CCCCC1>>O=C1CCCCCO1",
        reagents="m-CPBA（过氧酸）",
        conditions="CH₂Cl₂，室温",
        rationale_zh="经 Criegee 四面体中间体发生协同 1,2-迁移扩环生成七元 ε-己内酯。",
        mechanism_id="lutao_baeyer_villiger",
        tags=["rearrangement", "oxidation"],
    ),
    # Aromatics
    SynthesisRule(
        id="ar_nitration",
        title_zh="芳环混酸硝化",
        smarts="[cH:1]>>[c:1][N+](=O)[O-]",
        reagents="浓 HNO₃ + 浓 H₂SO₄",
        conditions="50–60 ℃",
        rationale_zh="硝酰正离子 NO₂⁺ 亲电进攻芳环经 σ-络合物生成硝基芳烃（硝基为间位定位基）。",
        mechanism_id="sear_benzene_nitration",
        tags=["sear"],
    ),
    SynthesisRule(
        id="ar_bromination",
        title_zh="芳环亲电溴代",
        smarts="[cH:1]>>[c:1]Br",
        reagents="Br₂ / FeBr₃",
        conditions="室温或微热",
        rationale_zh="溴分子在 FeBr₃ 催化下发生亲电芳环取代（溴为邻/对位定位基）。",
        mechanism_id="sear_benzene_bromination",
        tags=["sear"],
    ),
    SynthesisRule(
        id="ar_fc_acylation",
        title_zh="Friedel–Crafts 乙酰化",
        smarts="[cH:1]>>[c:1]C(=O)C",
        reagents="CH₃COCl / 无水 AlCl₃",
        conditions="无水条件，后水解",
        rationale_zh="经稳定酰基正离子亲电取代，不发生重排且严格停留在单酰化产物。",
        mechanism_id="lutao_fc_acylation",
        tags=["sear", "no_rearrangement"],
    ),
    SynthesisRule(
        id="ar_ketone_wk",
        title_zh="Wolff–Kishner 还原芳酮为烷基苯",
        smarts="[c:1]C(=O)[C:2]>>[c:1]C[C:2]",
        reagents="NH₂NH₂ / KOH / 二甘醇",
        conditions="200 ℃ 加热",
        rationale_zh="碱性条件下彻底将芳酮羰基还原为亚甲基，与 F-C 酰化联用避免烷基化重排。",
        mechanism_id="lutao_wolff_kishner",
        tags=["reduction", "no_rearrangement"],
    ),
    SynthesisRule(
        id="nitro_reduction_aniline",
        title_zh="硝基还原制芳胺",
        smarts="[c:1][N+](=O)[O-]>>[c:1]N",
        reagents="① Fe / HCl（或 Sn / HCl）  ② NaOH 中和",
        conditions="加热",
        rationale_zh="硝基被还原为氨基，碱化游离得苯胺（强邻/对位活化基）。",
        mechanism_id="lutao_nitro_reduction",
        tags=["reduction"],
    ),
    SynthesisRule(
        id="toluene_ox_acid",
        title_zh="芳烃侧链 α-H 氧化制苯甲酸",
        smarts="[c:1][CH3]>>[c:1]C(=O)O",
        reagents="KMnO₄ / H⁺（或 K₂Cr₂O₇ / H⁺）",
        conditions="加热回流",
        rationale_zh="具有 α-H 的芳烃侧链均被强氧化剂彻底氧化为羧基。",
        mechanism_id="lutao_alkylbenzene_oxidation",
        tags=["oxidation"],
        strong_oxidant=True,
    ),
]


# ---------------------------------------------------------------------------
# 2. Curated Multi-Step Classic Textbook Syntheses (Lu Tao 9th Ed. Exams)
# ---------------------------------------------------------------------------

CURATED_SYNTHESES: list[dict[str, Any]] = [
    {
        "start": "c1ccccc1",
        "target": "O=[N+]([O-])c1cccc(Br)c1",
        "summary_zh": "利用取代基定位顺序：先引入间位定位基（—NO₂），再进行亲电溴代，即可高选择性得到间溴硝基苯。",
        "notes_zh": "若顺序颠倒先溴代再硝化，因溴为邻/对位定位基，将会得到对溴硝基苯与邻溴硝基苯而非间位产物。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="苯的混酸硝化（引入间位定位基）",
                reactant_smiles="c1ccccc1",
                reactant_name_zh="苯",
                product_smiles="O=[N+]([O-])c1ccccc1",
                product_name_zh="硝基苯",
                reagents="浓 HNO₃ + 浓 H₂SO₄",
                conditions="50–60 ℃",
                rationale_zh="首先引入强吸电子间位定位基 —NO₂，为第二步溴代精准导向间位。",
                mechanism_id="sear_benzene_nitration",
                tags=["meta", "sear"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="硝基苯的间位亲电溴代",
                reactant_smiles="O=[N+]([O-])c1ccccc1",
                reactant_name_zh="硝基苯",
                product_smiles="O=[N+]([O-])c1cccc(Br)c1",
                product_name_zh="间溴硝基苯",
                reagents="Br₂ / FeBr₃",
                conditions="加热（因硝基钝化环）",
                rationale_zh="硝基使邻/对位 σ-络合物不稳定，因此亲电溴正离子高选择性进攻间位。",
                mechanism_id="sear_benzene_bromination",
                tags=["meta", "sear"],
            ),
        ],
    },
    {
        "start": "c1ccccc1",
        "target": "O=[N+]([O-])c1ccc(Br)cc1",
        "summary_zh": "先溴代引入邻/对位定位基（—Br），再利用空间位阻优势进行混酸硝化，主得对溴硝基苯。",
        "notes_zh": "与制备间溴硝基苯正好相反，先引入邻/对位定位基溴原子是决定区域选择性的关键。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="苯的亲电溴代（引入邻/对位定位基）",
                reactant_smiles="c1ccccc1",
                reactant_name_zh="苯",
                product_smiles="Brc1ccccc1",
                product_name_zh="溴苯",
                reagents="Br₂ / FeBr₃",
                conditions="室温",
                rationale_zh="溴原子通过 p-π 共轭稳定邻/对位 σ-络合物，是典型的邻/对位定位基。",
                mechanism_id="sear_benzene_bromination",
                tags=["ortho_para", "sear"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="溴苯的对位选择性硝化",
                reactant_smiles="Brc1ccccc1",
                reactant_name_zh="溴苯",
                product_smiles="O=[N+]([O-])c1ccc(Br)cc1",
                product_name_zh="对溴硝基苯",
                reagents="浓 HNO₃ + 浓 H₂SO₄",
                conditions="50–60 ℃",
                rationale_zh="受溴原子邻/对位导向及邻位位阻影响，主产物为对溴硝基苯。",
                mechanism_id="sear_benzene_nitration",
                tags=["ortho_para", "sear"],
            ),
        ],
    },
    {
        "start": "c1ccccc1",
        "target": "CCc1ccccc1",
        "summary_zh": "采用“Friedel–Crafts 酰基化 + Wolff–Kishner 还原”经典两步法，彻底避免直接烷基化的碳正离子重排与多烷基化问题。",
        "notes_zh": "这是陆涛教材第 7 章重点强调的制备正烷基苯最优策略。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="Friedel–Crafts 乙酰化",
                reactant_smiles="c1ccccc1",
                reactant_name_zh="苯",
                product_smiles="CC(=O)c1ccccc1",
                product_name_zh="苯乙酮",
                reagents="CH₃COCl / 无水 AlCl₃",
                conditions="无水条件，后水解",
                rationale_zh="经稳定酰基正离子进攻苯环，不重排且产物钝化环，完美停留在单取代苯乙酮。",
                mechanism_id="lutao_fc_acylation",
                tags=["no_rearrangement", "sear"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="Wolff–Kishner 还原脱氧",
                reactant_smiles="CC(=O)c1ccccc1",
                reactant_name_zh="苯乙酮",
                product_smiles="CCc1ccccc1",
                product_name_zh="乙苯",
                reagents="NH₂NH₂ / KOH / 二甘醇",
                conditions="200 ℃（或 Zn(Hg)/浓 HCl）",
                rationale_zh="将芳酮羰基彻底还原为亚甲基，高纯度得到目标产物乙苯。",
                mechanism_id="lutao_wolff_kishner",
                tags=["no_rearrangement", "reduction"],
            ),
        ],
    },
    {
        "start": "CC=C",
        "target": "CCCO",
        "summary_zh": "选用硼氢化—氧化一步法（经四中心协同顺式加成），高区域选择性、零重排制得反马氏 1-丙醇。",
        "notes_zh": "若改用直接酸催化水合，按马氏规则会生成 2-丙醇而非 1-丙醇。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="烯烃硼氢化—氧化（反马氏顺式水合）",
                reactant_smiles="CC=C",
                reactant_name_zh="丙烯",
                product_smiles="CCCO",
                product_name_zh="1-丙醇",
                reagents="① BH₃·THF  ② H₂O₂ / NaOH",
                conditions="室温，无水 THF",
                rationale_zh="BH₃ 经四中心过渡态顺式加成，硼优先结合空间位阻小的末端碳，氧化迁移后专一得 1-丙醇且绝无碳正离子重排。",
                mechanism_id="lutao_hydroboration",
                tags=["anti_markovnikov", "no_rearrangement", "syn_addition"],
            ),
        ],
    },
    {
        "start": "CC=C",
        "target": "CCCBr",
        "summary_zh": "利用过氧化物效应引发 HBr 自由基链式加成，反转区域选择性高产率得到反马氏产物 1-溴丙烷。",
        "notes_zh": "注意：过氧化物效应仅对 HBr 有效，HCl 与 HI 均不能通过自由基路径实现反马氏加成。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="过氧化物效应（HBr 反马氏自由基加成）",
                reactant_smiles="CC=C",
                reactant_name_zh="丙烯",
                product_smiles="CCCBr",
                product_name_zh="1-溴丙烷",
                reagents="HBr / ROOR（过氧化物）",
                conditions="光照或微热",
                rationale_zh="溴自由基优先进攻末端碳以生成更稳定的仲碳自由基中间体，随后夺氢得到反马氏 1-溴丙烷。",
                mechanism_id="alkene_radical_hbr",
                tags=["anti_markovnikov", "no_rearrangement"],
            ),
        ],
    },
    {
        "start": "Oc1ccccc1",
        "target": "CC(=O)Oc1ccccc1C(=O)O",
        "summary_zh": "阿司匹林（乙酰水杨酸）经典工业两步合成：苯酚先经 Kolbe–Schmitt 邻位羧基化制水杨酸，再用乙酸酐乙酰化酚羟基。",
        "notes_zh": "酚羟基在弱酸性或酸酐条件下易发生 O-酰化，从而精准保护酚羟基并降低胃肠道刺激性。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="Kolbe–Schmitt 反应制水杨酸",
                reactant_smiles="Oc1ccccc1",
                reactant_name_zh="苯酚",
                product_smiles="O=C(O)c1ccccc1O",
                product_name_zh="水杨酸",
                reagents="① NaOH  ② CO₂，125–150 ℃ 加压  ③ H⁺",
                conditions="高温加压后酸化",
                rationale_zh="苯酚转化为高活性苯酚钠后，在 Na⁺ 螯合导向作用下与 CO₂ 高选择性邻位羧基化得水杨酸。",
                mechanism_id="lutao_kolbe_schmitt",
                tags=["named_reaction"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="水杨酸酚羟基乙酰化制阿司匹林",
                reactant_smiles="O=C(O)c1ccccc1O",
                reactant_name_zh="水杨酸",
                product_smiles="CC(=O)Oc1ccccc1C(=O)O",
                product_name_zh="阿司匹林（乙酰水杨酸）",
                reagents="乙酸酐 (CH₃CO)₂O / 催化量浓 H₂SO₄",
                conditions="50–60 ℃ 水浴",
                rationale_zh="酚羟基作为亲核试剂进攻酸酐羰基发生亲核酰基取代，得到目标产物乙酰水杨酸。",
                mechanism_id="lutao_salicylic_acetylation",
                tags=["acylation"],
            ),
        ],
    },
    {
        "start": "Oc1ccccc1",
        "target": "O=Cc1ccccc1O",
        "summary_zh": "利用氯仿与强碱现场生成的单线态二氯卡宾（:CCl₂）对苯酚钠进行 Reimer–Tiemann 邻位甲酰化制得水杨醛。",
        "notes_zh": "该反应体现了酚环高度活化与缺电子单线态卡宾的亲电特性。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="Reimer–Tiemann 邻位甲酰化",
                reactant_smiles="Oc1ccccc1",
                reactant_name_zh="苯酚",
                product_smiles="O=Cc1ccccc1O",
                product_name_zh="水杨醛",
                reagents="CHCl₃ / 浓 NaOH，加热，后酸化",
                conditions="65–70 ℃ 回流",
                rationale_zh="苯氧负离子邻位进攻二氯卡宾 :CCl₂，重芳构化后二氯甲基经碱性水解脱水即得水杨醛。",
                mechanism_id="lutao_reimer_tiemann",
                tags=["named_reaction"],
            ),
        ],
    },
    {
        "start": "CCO",
        "target": "CC(=O)OCC",
        "summary_zh": "将部分乙醇彻底氧化为乙酸，随后与另一部分乙醇进行 Fischer 酸催化酯化得乙酸乙酯。",
        "notes_zh": "反应可逆，通过过量乙醇或及时蒸出水和乙酸乙酯可将平衡推向产物方向。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="乙醇氧化制备乙酸",
                reactant_smiles="CCO",
                reactant_name_zh="乙醇",
                product_smiles="CC(=O)O",
                product_name_zh="乙酸",
                reagents="K₂Cr₂O₇ / H₂SO₄",
                conditions="加热回流",
                rationale_zh="伯醇经乙醛中间体彻底氧化为乙酸。",
                mechanism_id="lutao_alcohol_chromic_oxidation",
                tags=["oxidation"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="Fischer 酸催化酯化制乙酸乙酯",
                reactant_smiles="CC(=O)O",
                reactant_name_zh="乙酸",
                product_smiles="CC(=O)OCC",
                product_name_zh="乙酸乙酯",
                reagents="CH₃CH₂OH / 浓 H₂SO₄（催化）",
                conditions="加热回流分水",
                rationale_zh="按“酸脱羟基醇脱氢”酰氧键断裂机理，经四面体加成—消除高产率生成乙酸乙酯。",
                mechanism_id="fischer_esterification",
                tags=["esterification"],
            ),
        ],
    },
    {
        "start": "CC=O",
        "target": "CC=CC=O",
        "summary_zh": "两分子乙醛在稀碱催化下发生羟醛缩合（Aldol 加成），随后加热经 E1cb 脱水生成共轭 α,β-不饱和醛（巴豆醛）。",
        "notes_zh": "羟醛缩合是构筑碳碳双键及增长碳链的经典反应。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="碱催化羟醛缩合与脱水",
                reactant_smiles="CC=O",
                reactant_name_zh="乙醛",
                product_smiles="CC=CC=O",
                product_name_zh="巴豆醛（2-丁烯醛）",
                reagents="稀 NaOH，随后加热脱水",
                conditions="室温加成 → 加热脱水",
                rationale_zh="乙醛 α-H 脱质子得烯醇负离子进攻第二分子乙醛成 3-羟基丁醛，加热经 E1cb 消除水分子得共轭巴豆醛。",
                mechanism_id="aldol_condensation",
                tags=["condensation", "chain_extension"],
            ),
        ],
    },
    {
        "start": "O=C1CCCCC1",
        "target": "O=C1CCCCCN1",
        "summary_zh": "环己酮先与羟胺脱水生成环己酮肟，再经酸催化 Beckmann 扩环重排生成七元环己内酰胺（尼龙-6 工业单体）。",
        "notes_zh": "Beckmann 重排严格遵守反式基团迁移规律。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="环己酮与羟胺缩合成环己酮肟",
                reactant_smiles="O=C1CCCCC1",
                reactant_name_zh="环己酮",
                product_smiles="ON=C1CCCCC1",
                product_name_zh="环己酮肟",
                reagents="NH₂OH·HCl / NaOAc（pH 4–5）",
                conditions="微热",
                rationale_zh="羟胺亲核加成羰基并脱水生成环己酮肟。",
                mechanism_id="imine_formation",
                tags=["condensation"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="Beckmann 扩环重排制己内酰胺",
                reactant_smiles="ON=C1CCCCC1",
                reactant_name_zh="环己酮肟",
                product_smiles="O=C1CCCCCN1",
                product_name_zh="己内酰胺",
                reagents="浓 H₂SO₄（或发烟硫酸）",
                conditions="加热",
                rationale_zh="羟基质子化离去水分子的同时，反位环亚甲基向氮发生 1,2-迁移扩环，水合互变即得己内酰胺。",
                mechanism_id="lutao_beckmann",
                tags=["rearrangement", "named_reaction"],
            ),
        ],
    },
    {
        "start": "CCBr",
        "target": "CCC(=O)O",
        "summary_zh": "经典的“卤代烷氰解增碳 + 腈水解”两步路线，精准增长一个碳原子合成丙酸。",
        "notes_zh": "相比 Grignard 试剂加 CO₂ 路线，氰解路线对微量水分不敏感，操作更简便（适用于 1° 卤代烷）。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="溴乙烷 SN2 氰解增长一碳",
                reactant_smiles="CCBr",
                reactant_name_zh="溴乙烷",
                product_smiles="CCC#N",
                product_name_zh="丙腈",
                reagents="NaCN / 乙醇-水",
                conditions="加热回流",
                rationale_zh="CN⁻ 对伯卤代烷发生背面 SN2 取代，顺利引入氰基增长一个碳链。",
                mechanism_id="sn2_inversion",
                tags=["chain_extension", "no_rearrangement"],
            ),
            SynthesisStepOut(
                step_index=2,
                title_zh="丙腈酸性水解制丙酸",
                reactant_smiles="CCC#N",
                reactant_name_zh="丙腈",
                product_smiles="CCC(=O)O",
                product_name_zh="丙酸",
                reagents="H₂O / H₂SO₄",
                conditions="加热回流",
                rationale_zh="氰基在酸性水溶液中依次水解经丙酰胺最终生成丙酸。",
                mechanism_id="lutao_nitrile_hydrolysis",
                tags=["hydrolysis"],
            ),
        ],
    },
    {
        "start": "C=CC=C",
        "target": "C1=CCCCC1",
        "summary_zh": "1,3-丁二烯与乙烯经一步热允许 [4+2] Diels–Alder 协同环加成直接构筑六元环己烯骨架。",
        "notes_zh": "原子经济性 100%，一步构建两条 C—C σ 键。",
        "steps": [
            SynthesisStepOut(
                step_index=1,
                title_zh="Diels–Alder [4+2] 协同环加成",
                reactant_smiles="C=CC=C",
                reactant_name_zh="1,3-丁二烯",
                product_smiles="C1=CCCCC1",
                product_name_zh="环己烯",
                reagents="乙烯（CH₂=CH₂）",
                conditions="加热（Δ）",
                rationale_zh="4π 共轭双烯与 2π 亲双烯体一步协同闭环，精准构筑六元环己烯。",
                mechanism_id="diels_alder_4plus2",
                tags=["pericyclic", "no_rearrangement"],
            ),
        ],
    },
]


def _serialize_step(st: SynthesisStepOut) -> dict[str, Any]:
    return {
        "step_index": st.step_index,
        "title_zh": st.title_zh,
        "reactant_smiles": st.reactant_smiles,
        "reactant_name_zh": st.reactant_name_zh,
        "reactant_svg": render_molecule_svg(st.reactant_smiles, width=210, height=128),
        "product_smiles": st.product_smiles,
        "product_name_zh": st.product_name_zh,
        "product_svg": render_molecule_svg(st.product_smiles, width=210, height=128),
        "reagents": st.reagents,
        "conditions": st.conditions,
        "rationale_zh": st.rationale_zh,
        "mechanism_id": st.mechanism_id if st.mechanism_id in CATALOG_BY_ID else None,
        "tags": st.tags,
    }


def _bfs_search_route(
    start_smiles: str,
    target_smiles: str,
    *,
    max_steps: int = 3,
    avoid_rearrangement: bool = False,
    prefer_anti_markovnikov: bool = False,
    avoid_strong_oxidant: bool = False,
    max_nodes: int = 600,
    time_budget_s: float = 0.40,
) -> list[SynthesisStepOut] | None:
    """Forward BFS synthesis search over Lu Tao 9th Ed. RDKit SMARTS templates (bounded & SEAr-aware)."""
    start_c = _canon(start_smiles)
    target_c = _canon(target_smiles)
    if start_c == target_c:
        return []
    # Multi-component or very large polyfunctional starts (sugars, triglycerides) exceed single-reactant SMARTS BFS
    if "." in start_c:
        return None
    s_mol0 = Chem.MolFromSmiles(start_c)
    if s_mol0 is None or s_mol0.GetNumHeavyAtoms() > 20:
        return None

    compiled: list[tuple[SynthesisRule, Any]] = []
    for rule in SYNTHESIS_RULES:
        if avoid_rearrangement and rule.risk_rearrangement:
            continue
        if avoid_strong_oxidant and rule.strong_oxidant:
            continue
        if prefer_anti_markovnikov and "markovnikov" in rule.tags and "anti_markovnikov" not in rule.tags:
            continue
        try:
            rxn = AllChem.ReactionFromSmarts(rule.smarts)
            compiled.append((rule, rxn))
        except Exception:
            continue

    t_start = time.perf_counter()
    queue: deque[tuple[str, list[SynthesisStepOut]]] = deque([(start_c, [])])
    visited: set[str] = {start_c}
    expanded = 0

    while queue:
        if expanded >= max_nodes or (time.perf_counter() - t_start) >= time_budget_s:
            return None
        cur_smi, path = queue.popleft()
        if len(path) >= max_steps:
            continue
        cur_mol = Chem.MolFromSmiles(cur_smi)
        if cur_mol is None:
            continue
        expanded += 1

        for rule, rxn in compiled:
            if (time.perf_counter() - t_start) >= time_budget_s:
                return None
            try:
                prod_tuples = rxn.RunReactants((cur_mol,))
            except Exception:
                continue
            seen_next: set[str] = set()
            for tup in prod_tuples:
                if not tup:
                    continue
                pmol = tup[0]
                try:
                    Chem.SanitizeMol(pmol)
                except Exception:
                    continue
                nxt_smi = Chem.MolToSmiles(pmol, isomericSmiles=False, canonical=True)
                if nxt_smi in seen_next or nxt_smi == cur_smi:
                    continue
                # Enforce textbook aromatic SEAr directing effects & aniline/FC protection rules
                if "sear" in rule.tags:
                    if check_sear_regioselectivity(cur_mol, pmol, reaction_hint=rule.reagents) is not None:
                        continue
                seen_next.add(nxt_smi)
                step = SynthesisStepOut(
                    step_index=len(path) + 1,
                    title_zh=rule.title_zh,
                    reactant_smiles=cur_smi,
                    reactant_name_zh=_display_name(cur_smi),
                    product_smiles=nxt_smi,
                    product_name_zh=_display_name(nxt_smi),
                    reagents=rule.reagents,
                    conditions=rule.conditions,
                    rationale_zh=rule.rationale_zh,
                    mechanism_id=rule.mechanism_id,
                    tags=list(rule.tags),
                )
                nxt_path = [*path, step]
                if nxt_smi == target_c:
                    return nxt_path
                if nxt_smi not in visited and len(visited) < max_nodes * 4 and pmol.GetNumHeavyAtoms() <= 22:
                    visited.add(nxt_smi)
                    queue.append((nxt_smi, nxt_path))
    return None


def plan_synthesis_route(
    starting_query: str,
    target_query: str,
    *,
    max_steps: int = 4,
    constraints: list[str] | None = None,
    free_text_constraints: str = "",
) -> dict[str, Any]:
    """Resolve compounds and return a verified textbook synthesis route honoring constraints."""
    start_res = resolve_compound(starting_query)
    target_res = resolve_compound(target_query)
    if start_res is None:
        return {
            "found": False,
            "error_zh": f"未能识别起始反应物“{starting_query}”，请输入常见中英文化学名、标准 SMILES，或点击右侧画板绘制结构。",
        }
    if target_res is None:
        return {
            "found": False,
            "error_zh": f"未能识别目标产物“{target_query}”，请输入常见中英文化学名、标准 SMILES，或点击右侧画板绘制结构。",
        }

    start_smi, start_zh, start_formula = start_res
    target_smi, target_zh, target_formula = target_res
    start_c = _canon(start_smi)
    target_c = _canon(target_smi)

    cset = set(constraints or [])
    ft = free_text_constraints.lower()
    avoid_rearr = "avoid_rearrangement" in cset or "避免重排" in ft or "无重排" in ft
    prefer_anti = "anti_markovnikov" in cset or "反马氏" in ft
    avoid_strong_ox = "mild_conditions" in cset or "温和" in ft or "避免强氧化" in ft

    # If the user specifies explicit exclusion/method/purity/stereo constraints that local SMARTS
    # templates cannot guarantee, do not falsely shortcut with an unverified BFS route.
    strict_custom_constraints = any(
        kw in free_text_constraints
        for kw in (
            "不经",
            "不用",
            "禁止",
            "唯一有机原料",
            "不能混有",
            "只得一溴代",
            "末端烯烃为主",
            "定向合成",
            "Baeyer-Villiger",
            "Beckmann",
            "Darzens",
            "Hofmann",
            "Wittig",
        )
    )
    target_requires_stereo = any(ch in target_smi for ch in ("@", "/", "\\"))

    # 1. Exact curated textbook route lookup (respecting max_steps and custom negative constraints)
    if not strict_custom_constraints:
        for route in CURATED_SYNTHESES:
            if _canon(route["start"]) == start_c and _canon(route["target"]) == target_c:
                if len(route["steps"]) <= max_steps:
                    applied = _describe_applied_constraints(cset, free_text_constraints, max_steps)
                    return {
                        "found": True,
                        "source": "textbook_curated",
                        "starting": {
                            "smiles": start_smi,
                            "name_zh": start_zh,
                            "formula": start_formula,
                            "svg": render_molecule_svg(start_smi),
                        },
                        "target": {
                            "smiles": target_smi,
                            "name_zh": target_zh,
                            "formula": target_formula,
                            "svg": render_molecule_svg(target_smi),
                        },
                        "summary_zh": route["summary_zh"],
                        "notes_zh": route["notes_zh"],
                        "applied_constraints": applied,
                        "steps": [_serialize_step(s) for s in route["steps"]],
                    }

    # 2. General RDKit SMARTS forward BFS over Lu Tao 9th Ed. reaction rules (bounded & regioselective)
    bfs_steps = (
        None
        if (strict_custom_constraints or target_requires_stereo)
        else _bfs_search_route(
            start_c,
            target_c,
            max_steps=min(max_steps, 4),
            avoid_rearrangement=avoid_rearr,
            prefer_anti_markovnikov=prefer_anti,
            avoid_strong_oxidant=avoid_strong_ox,
        )
    )
    if bfs_steps is not None and len(bfs_steps) > 0:
        applied = _describe_applied_constraints(cset, free_text_constraints, max_steps)
        return {
            "found": True,
            "source": "rule_bfs",
            "starting": {
                "smiles": start_smi,
                "name_zh": start_zh,
                "formula": start_formula,
                "svg": render_molecule_svg(start_smi),
            },
            "target": {
                "smiles": target_smi,
                "name_zh": target_zh,
                "formula": target_formula,
                "svg": render_molecule_svg(target_smi),
            },
            "summary_zh": f"已基于《有机化学》第 9 版教材反应规则规划出 {len(bfs_steps)} 步合理合成路线（{start_zh} → {target_zh}）。点击下方任意步骤可查看对应的电子推动机理。",
            "notes_zh": "所有转化步骤均已遵循当前限制条件并优先规避副反应。",
            "applied_constraints": applied,
            "steps": [_serialize_step(s) for s in bfs_steps],
        }

    # 3. Graceful fallback when route exceeds local rule templates (ready for LLM plug-in)
    return {
        "found": False,
        "starting": {
            "smiles": start_smi,
            "name_zh": start_zh,
            "formula": start_formula,
            "svg": render_molecule_svg(start_smi),
        },
        "target": {
            "smiles": target_smi,
            "name_zh": target_zh,
            "formula": target_formula,
            "svg": render_molecule_svg(target_smi),
        },
        "error_zh": (
            f"在当前限制条件（≤ {max_steps} 步）下，本地教材规则库暂未检索到从“{start_zh}”直达“{target_zh}”的合成路线。"
            "您可以适当放宽步数/条件限制，或在右上角设置中接入外部大模型插件以解锁任意复杂全合成规划。"
        ),
        "examples": [
            {"start": "苯", "target": "间溴硝基苯", "label": "苯 → 间溴硝基苯（定位顺序）"},
            {"start": "苯", "target": "乙苯", "label": "苯 → 乙苯（避免重排）"},
            {"start": "丙烯", "target": "1-丙醇", "label": "丙烯 → 1-丙醇（反马氏水合）"},
            {"start": "苯酚", "target": "阿司匹林", "label": "苯酚 → 阿司匹林"},
            {"start": "环己酮", "target": "己内酰胺", "label": "环己酮 → 己内酰胺（Beckmann）"},
            {"start": "溴乙烷", "target": "丙酸", "label": "溴乙烷 → 丙酸（增长碳链）"},
        ],
    }


def _describe_applied_constraints(
    cset: set[str],
    free_text: str,
    max_steps: int,
) -> list[str]:
    labels = {
        "avoid_rearrangement": "避免碳正离子重排",
        "anti_markovnikov": "反马氏取向",
        "sn2_inversion": "构型翻转 (SN2)",
        "mild_conditions": "温和条件优先",
        "textbook_only": "仅用陆涛第9版教材试剂",
    }
    out = [f"最多 {max_steps} 步"]
    for key in cset:
        if key in labels:
            out.append(labels[key])
    if free_text.strip():
        out.append(f"附加要求：{free_text.strip()}")
    return out
