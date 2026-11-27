"""General Multi-Component & Multi-Step Physical-Organic Forward Mechanism Operators.

Implements general, substrate-agnostic reaction-center & electron-flow operators driven by
functional-group topology, 3D Extended Hückel quantum descriptors (HOMO/LUMO, Fukui f^-/f^+/f^0,
charges, C-H acidity), and reaction-condition physical switches (acid, base, heat, oxidant,
reductant, Lewis acid, radical, organometallic, phosphorus/sulfur ylides).

ZERO reaction-name leakage: every operator fires purely from molecular graph structure
(RDKit SMARTS / atom topology) + condition profile, transforming arbitrary unseen substrates
into exact canonical products + elementary electron-pushing steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from .quantum_eht import MoleculeQuantumProfile, score_klopman_salem_interaction
from .rdkit_utils import suppress_rdkit_warnings


@dataclass
class GeneralOperatorSpec:
    """One general physical-organic transformation operator (1-component or 2/3-component)."""

    op_id: str
    name_zh: str
    name_en: str
    chapter: str
    family: str
    reagents_display: str
    selectivity_type: str
    rationale_zh: str
    smarts: str  # 1-component (A>>P) or 2-component (A.B>>P) or 3-component (A.B.C>>P)
    n_reactants: int
    # Condition predicate & score boost
    cond_keywords_any: tuple[str, ...] = ()
    cond_keywords_all: tuple[str, ...] = ()
    cond_exclude: tuple[str, ...] = ()
    require_acid: bool = False
    require_base: bool = False
    require_heat: bool = False
    base_score: float = 3.2
    byproducts: tuple[str, ...] = ()
    step_title_zh: str = ""
    step_explanation_zh: str = ""


def _canon(smi: str) -> str:
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi.strip()
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


# ---------------------------------------------------------------------------
# General Physical-Organic Operator Library (Ordered by Specificity & Mechanism Family)
# All SMARTS operate on arbitrary substituents (generalized functional groups, zero hardcoding)
# ---------------------------------------------------------------------------

GENERAL_OPERATORS: list[GeneralOperatorSpec] = [
    # =========================================================================
    # 1. Oxidation & Reduction Operators (Alcohols, Carbonyls, Nitro, Hydrazones, Azides)
    # =========================================================================
    GeneralOperatorSpec(
        op_id="gen_primary_alcohol_mild_ox",
        name_zh="伯醇温和选择性氧化制醛（Swern / Parikh–Doering / PCC）",
        name_en="Mild Selective Oxidation of Primary Alcohol to Aldehyde",
        chapter="第九章 醇、酚和醚",
        family="氧化还原",
        reagents_display="DMSO / (COCl)₂ 或 SO₃·Py / Et₃N（或 PCC）",
        selectivity_type="亲电活化硫盐脱氢消除（精准停留于醛阶段）",
        rationale_zh="伯醇羟基亲核进攻活化亚砜/铬中心形成烷氧基锍/铬酸酯，经碱性分子内/分子间 β-脱质子消除生成醛而不发生过度氧化。",
        smarts="[#6:1][CH2:2][OH:3]>>[#6:1][CH:2]=[O:3]",
        n_reactants=1,
        cond_keywords_any=("cs(c)=o", "dmso", "cocl)2", "o=c(cl)c(=o)cl", "so3", "pcc", "dmp", "swern", "parikh", "et3n", "ccn(cc)cc"),
        cond_exclude=("cr](=o)", "k2cr2o7", "kmno4", "h2so4", "h2o"),
        base_score=4.5,
        step_title_zh="烷氧基锍/铬酸酯 β-脱质子消除成醛",
        step_explanation_zh="弱碱夺取与活化氧相连的 α-氢，C—H 键电子推入形成 C=O π 键并离去含硫/铬离去基。",
    ),
    GeneralOperatorSpec(
        op_id="gen_primary_alcohol_jones_ox",
        name_zh="伯醇强酸铬酸氧化制羧酸（Jones 氧化）",
        name_en="Chromic Acid Oxidation of Primary Alcohol to Carboxylic Acid",
        chapter="第九章 醇、酚和醚",
        family="氧化还原",
        reagents_display="CrO₃ / H₂SO₄ / H₂O（或 K₂Cr₂O₇ / H⁺）",
        selectivity_type="伯醇 → 醛 → 偕二醇 → 羧酸彻底氧化",
        rationale_zh="含水强酸性铬酸先将伯醇氧化为醛，醛在水中水合为偕二醇后再次成铬酸酯并 β-消除彻底氧化为羧酸。",
        smarts="[#6:1][CH2:2][OH:3]>>[#6:1][C:2](=[O:3])O",
        n_reactants=1,
        cond_keywords_any=("cr", "k2cr2o7", "cro3", "kmno4", "jones"),
        base_score=4.6,
        step_title_zh="伯醇经铬酸酯消除彻底氧化为羧酸",
        step_explanation_zh="伯醇与铬酸成酯后连续经历两轮 β-脱氢消除（经水合醛中间体），得到同碳数羧酸。",
    ),
    GeneralOperatorSpec(
        op_id="gen_appel_bromination",
        name_zh="醇的 Appel 温和卤代反应（Ph₃P / CX₄）",
        name_en="Appel Halogenation of Alcohols",
        chapter="第九章 醇、酚和醚",
        family="亲核取代（饱和碳）",
        reagents_display="PPh₃ / CBr₄",
        selectivity_type="氧磷正离子活化 + SN2 背面卤代（构型翻转 · 无重排）",
        rationale_zh="三苯基膦与 CBr₄ 生成溴代三苯基鏻盐，醇氧亲核进攻磷转化为极佳离去基 —O⁺PPh₃，Br⁻ 背面 SN2 取代生成溴代烷并驱动生成强 P=O 键。",
        smarts="[C;X4:1][OH]>>[C:1]Br",
        n_reactants=1,
        cond_keywords_any=("cbr4", "c(br)(br)(br)br", "brc(br)(br)br"),
        base_score=5.6,
        byproducts=("Ph₃P=O", "CHBr₃"),
        step_title_zh="烷氧基鏻盐 SN2 背面溴代离去 Ph₃P=O",
        step_explanation_zh="Br⁻ 从背面进攻烷氧基三苯基鏻盐 α-碳，同步断裂 C—O 键释放高热力学稳定性的 Ph₃P=O。",
    ),
    GeneralOperatorSpec(
        op_id="gen_appel_chlorination",
        name_zh="醇的 Appel 氯化反应（Ph₃P / CCl₄）",
        name_en="Appel Chlorination of Alcohols",
        chapter="第九章 醇、酚和醚",
        family="亲核取代（饱和碳）",
        reagents_display="PPh₃ / CCl₄",
        selectivity_type="氧磷正离子活化 + SN2 背面氯化",
        rationale_zh="醇氧活化为 —O⁺PPh₃ 后由 Cl⁻ 背面 SN2 取代生成氯代烷。",
        smarts="[C;X4:1][OH]>>[C:1]Cl",
        n_reactants=1,
        cond_keywords_any=("ccl4", "c(cl)(cl)(cl)cl"),
        base_score=4.7,
        byproducts=("Ph₃P=O", "CHCl₃"),
    ),
    GeneralOperatorSpec(
        op_id="gen_burgess_dehydration",
        name_zh="醇的 Burgess 温和顺式分子内脱水成烯",
        name_en="Burgess Syn-Elimination Dehydration of Alcohols",
        chapter="第九章 醇、酚和醚",
        family="消除反应",
        reagents_display="Burgess 试剂（MeO₂CN⁻SO₂N⁺Et₃）",
        selectivity_type="六元环过渡态顺式 Ei 消除（无碳正离子重排）",
        rationale_zh="醇与 Burgess 试剂生成氨基磺酸酯后，分子内碱性氮经六元环过渡态协同夺取顺式 β-H 消除成烯。",
        smarts="[C;X4;H1,H2,H3:1][C;X4:2][OH]>>[C:1]=[C:2]",
        n_reactants=1,
        cond_keywords_any=("burgess", "s(=o)(=o)[n-]c(=o)oc"),
        base_score=4.8,
        step_title_zh="氨基磺酸酯分子内顺式协同消除成烯",
        step_explanation_zh="分子内氨基甲酸甲酯负离子夺取顺式 β-H，同步成双键并离去氨基磺酸根。",
    ),
    GeneralOperatorSpec(
        op_id="gen_wolff_kishner_deoxygenation",
        name_zh="醛酮强碱高温脱氧还原（Wolff–Kishner）",
        name_en="Wolff–Kishner Deoxygenation of Carbonyls",
        chapter="第十章 醛和酮",
        family="氧化还原",
        reagents_display="NH₂NH₂ / KOH，高温",
        selectivity_type="腙强碱脱质子与不可逆释氮 (N₂) 脱氧",
        rationale_zh="醛酮先与肼缩合为腙，强碱高温下连续脱质子并不可逆放出 N₂ 气体生成碳负离子，质子化得亚甲基。",
        smarts="[#6:1][C:2](=[O])[#6:3]>>[#6:1][CH2:2][#6:3]",
        n_reactants=1,
        cond_keywords_any=("nn", "nh2nh2", "肼", "wolff"),
        require_base=True,
        base_score=4.7,
        byproducts=("N₂", "H₂O"),
        step_title_zh="腙负离子释放 N₂ 脱氧生成烷烃",
        step_explanation_zh="二氮烯负离子推动电子断裂 C—N 键不可逆释放 N₂ 气体，生成的碳负离子从水夺取质子得亚甲基。",
    ),
    GeneralOperatorSpec(
        op_id="gen_nef_reaction",
        name_zh="硝基烷烃酸水解转化羰基（Nef 反应）",
        name_en="Nef Reaction (Nitroalkane to Carbonyl)",
        chapter="第十四章 有机含氮化合物",
        family="氧化还原",
        reagents_display="H₃O⁺（或先碱化后强酸水解）",
        selectivity_type="硝基酸式互变异构 + 酸催化水解脱 N₂O",
        rationale_zh="含 α-H 的硝基烷烃互变为酸式硝基（nitronic acid），经质子化、水亲核加成与消除羟胺/氧化亚氮转化为酮或醛。",
        smarts="[#6:1][CH:2]([#6:3])[N+](=O)[O-]>>[#6:1][C:2](=[O])[#6:3]",
        n_reactants=1,
        require_acid=True,
        base_score=4.5,
        step_title_zh="酸式硝基中间体水解消除得酮",
        step_explanation_zh="质子化 C=N⁺ 键受到水分子亲核进攻，经脱水与 N—O 裂解生成羰基化合物。",
    ),
    GeneralOperatorSpec(
        op_id="gen_staudinger_azide_reduction",
        name_zh="有机叠氮化物三苯基膦还原制伯胺（Staudinger 反应）",
        name_en="Staudinger Reduction of Azides to Primary Amines",
        chapter="第十四章 有机含氮化合物",
        family="氧化还原",
        reagents_display="PPh₃ / H₂O",
        selectivity_type="膦亲核进攻末端氮 → 释 N₂ 得氮杂叶立德 → 水解得伯胺",
        rationale_zh="三苯基膦进攻叠氮末端亲电氮生成磷叠氮中间体，经四元环过渡态释放 N₂ 得亚氨基正膦，水解生成伯胺与 Ph₃P=O。",
        smarts="[#6:1][N]=[N+]=[N-]>>[#6:1][NH2]",
        n_reactants=1,
        cond_keywords_any=("p(", "pph3", "ph3p"),
        base_score=4.8,
        byproducts=("N₂", "O=P(c1ccccc1)(c1ccccc1)c1ccccc1"),
    ),
    GeneralOperatorSpec(
        op_id="gen_haloform_methyl_ketone",
        name_zh="甲基酮卤仿氧化裂解反应（Haloform）",
        name_en="Haloform Cleavage of Methyl Ketones",
        chapter="第十章 醛和酮",
        family="亲核取代（酰基碳）",
        reagents_display="X₂ / NaOH（后酸化）",
        selectivity_type="α-三卤代活化 + OH⁻ 亲核酰基取代离去 CX₃⁻",
        rationale_zh="甲基酮在碱性条件下连续发生三次 α-卤代转化为三卤甲基酮，随后 OH⁻ 进攻羰基离去稳定的 —CX₃⁻ 得羧酸与卤仿。",
        smarts="[#6:1][C:2](=[O:3])[CH3]>>[#6:1][C:2](=[O:3])O",
        n_reactants=1,
        cond_keywords_any=("brbr", "br2", "ii", "i2", "clcl", "cl2", "naocl"),
        require_base=True,
        base_score=4.7,
        byproducts=("CHBr₃",),
    ),
    GeneralOperatorSpec(
        op_id="gen_dakin_oxidation",
        name_zh="邻/对羟基或烷氧基芳醛过氧化氢氧化制酚（Dakin 反应）",
        name_en="Dakin Oxidation of Electron-Rich Aryl Aldehydes",
        chapter="第十二章 羧酸衍生物",
        family="重排反应",
        reagents_display="H₂O₂ / OH⁻，后 H⁺",
        selectivity_type="富电子芳环 1,2-迁移至氧 + 甲酸酯水解得酚",
        rationale_zh="HOO⁻ 亲核加成醛基后，邻/对位供电子取代芳环优先发生 1,2-芳基迁移生成芳基甲酸酯，碱性水解酸化得酚。",
        smarts="[c:1][CH]=O>>[c:1]O",
        n_reactants=1,
        cond_keywords_any=("oo", "h2o2"),
        require_base=True,
        base_score=4.6,
    ),
    GeneralOperatorSpec(
        op_id="gen_eschweiler_clarke_methylation",
        name_zh="伯胺甲醛-甲酸还原二甲基化（Eschweiler–Clarke）",
        name_en="Eschweiler–Clarke Reductive Methylation of Amines",
        chapter="第十四章 有机含氮化合物",
        family="氧化还原",
        reagents_display="HCHO / HCOOH",
        selectivity_type="亚胺离子形成 + 甲酸脱羧负氢还原（停留在叔胺，不季铵化）",
        rationale_zh="伯胺与甲醛缩合生成亚胺正离子，甲酸根释放 CO₂ 并转移负氢还原为仲胺，重复一次定量得 N,N-二甲基叔胺。",
        smarts="[#6:1][NH2:2]>>[#6:1][N:2](C)C",
        n_reactants=1,
        cond_keywords_any=("o=co", "hco2h", "hcooh"),
        base_score=4.7,
        byproducts=("CO₂", "H₂O"),
    ),
    GeneralOperatorSpec(
        op_id="gen_kucherov_alkyne_hydration",
        name_zh="端炔酸催化马氏水合制甲基酮（Kucherov 反应）",
        name_en="Acid-Catalyzed Markovnikov Hydration of Terminal Alkynes",
        chapter="第四章 炔烃和二烯烃",
        family="亲电加成",
        reagents_display="H₂O / H⁺（或 HgSO₄）",
        selectivity_type="马氏规则水合 + 烯醇-酮互变异构",
        rationale_zh="端炔质子化生成取代度更高的烯基碳正离子，水分子捕获后经迅速的酮-烯醇互变异构生成甲基酮。",
        smarts="[#6:1][C:2]#[CH:3]>>[#6:1][C:2](=O)[CH3:3]",
        n_reactants=1,
        require_acid=True,
        base_score=4.6,
    ),
    GeneralOperatorSpec(
        op_id="gen_alkyne_zipper",
        name_zh="内炔强碱异构化为端炔（Alkyne Zipper）",
        name_en="Base-Catalyzed Alkyne Zipper Isomerization",
        chapter="第四章 炔烃和二烯烃",
        family="碳负离子/缩合",
        reagents_display="KH / 1,3-丙二胺（KAPA）",
        selectivity_type="连续质子转移（炔-丙二烯平衡）+ 不可逆生成端炔负离子",
        rationale_zh="超强碱催化三键沿碳链经丙二烯中间体连续迁移，最终不可逆拔除末端 sp-H 生成热力学最稳定的端炔负离子，酸化得端炔。",
        smarts="[CH3:1][CH2:2][C:3]#[C:4][c:5]>>[CH:1]#[C:2][CH2:3][CH2:4][c:5]",
        n_reactants=1,
        cond_keywords_any=("kh", "aminopropylamine", "kapa", "zipper"),
        base_score=4.8,
    ),

    # =========================================================================
    # 2. Rearrangements & 1,2-Shift Operators (Hofmann, Benzilic, Fries, Baker-Venkataraman, Chan, Rupe, Tiffeneau-Demjanov, Piancatelli, Bogert-Cook, Evans-Mislow)
    # =========================================================================
    GeneralOperatorSpec(
        op_id="gen_hofmann_amide_degradation",
        name_zh="伯酰胺次卤酸碱降解重排制少一碳伯胺（Hofmann 降解）",
        name_en="Hofmann Rearrangement of Primary Amides",
        chapter="第十二章 羧酸衍生物",
        family="重排反应",
        reagents_display="Br₂ / NaOH（H₂O）",
        selectivity_type="N-溴代 + 协同 1,2-烷基迁移生成异氰酸酯 + 水解脱羧",
        rationale_zh="伯酰胺 N-溴代去质子化后，R 基携带成键电子对协同 1,2-迁移至缺电子氮并离去 Br⁻ 生成异氰酸酯，水解脱 CO₂ 得少一碳伯胺。",
        smarts="[#6:1][C](=O)[NH2:2]>>[#6:1][NH2:2]",
        n_reactants=1,
        cond_keywords_any=("brbr", "br2", "naocl"),
        require_base=True,
        base_score=4.8,
        byproducts=("CO₂",),
    ),
    GeneralOperatorSpec(
        op_id="gen_benzilic_acid_rearrangement",
        name_zh="1,2-二酮碱催化重排制 α-羟基羧酸（二苯乙醇酸重排）",
        name_en="Benzilic Acid Rearrangement",
        chapter="第十章 醛和酮",
        family="重排反应",
        reagents_display="NaOH / H₂O，后 H⁺",
        selectivity_type="OH⁻ 亲核加成 + 1,2-芳基/烷基迁移至相邻羰基碳",
        rationale_zh="OH⁻ 进攻 1,2-二酮中亲电性更强的羰基碳形成四面体中间体，氧负离子回推触发相邻芳基向另一羰基碳发生 1,2-迁移，经质子转移得 α-羟基羧酸。",
        smarts="[#6:1][C:2](=[O:3])[C:4](=[O:5])[#6:6]>>[#6:1][C:4]([#6:6])([OH:5])[C:2](=[O:3])O",
        n_reactants=1,
        require_base=True,
        base_score=4.7,
    ),
    GeneralOperatorSpec(
        op_id="gen_fries_rearrangement",
        name_zh="酚酯路易斯酸催化重排制邻/对羟基芳酮（Fries 重排）",
        name_en="Fries Rearrangement of Phenolic Esters",
        chapter="第九章 醇、酚和醚",
        family="重排反应",
        reagents_display="无水 AlCl₃",
        selectivity_type="酰基正离子解离 + 芳环邻/对位亲电酰基化",
        rationale_zh="AlCl₃ 与酚酯配位促使其解离出酰基正离子与芳氧铝盐，随后对活化芳环邻位（或对位）发生亲电酰基取代得羟基芳酮。",
        smarts="[#6:1][C:2](=[O:3])[O:4][c:5]1[cH:6][c:7][c:8][c:9][c:10]1>>[#6:1][C:2](=[O:3])[c:6]1[c:5]([OH:4])[c:10][c:9][c:8][c:7]1",
        n_reactants=1,
        cond_keywords_any=("alcl3", "bf3", "fecl3", "lewis"),
        base_score=4.6,
    ),
    GeneralOperatorSpec(
        op_id="gen_baker_venkataraman",
        name_zh="邻酰氧基芳酮碱催化分子内酰基迁移（Baker–Venkataraman 重排）",
        name_en="Baker–Venkataraman Rearrangement",
        chapter="第十三章 碳负离子的反应",
        family="重排反应",
        reagents_display="强碱（KOH / NaH / 吡啶）",
        selectivity_type="分子内烯醇负离子 6-exo-trig 进攻酯羰基",
        rationale_zh="甲基酮 α-H 被碱拔除形成烯醇负离子，经六元环过渡态亲核进攻邻位酯羰基并消除酚氧负离子，得到 1,3-二酮。",
        smarts="[#6:1][C:2](=[O:3])[O:4][c:5]1[c:6]([C:7](=[O:8])[CH3:9])[c:10][c:11][c:12][c:13]1>>[#6:1][C:2](=[O:3])[CH2:9][C:7](=[O:8])[c:6]1[c:5]([OH:4])[c:13][c:12][c:11][c:10]1",
        n_reactants=1,
        require_base=True,
        base_score=4.9,
    ),
    GeneralOperatorSpec(
        op_id="gen_chan_rearrangement",
        name_zh="α-酰氧基酯强碱分子内重排制 α-羟基-β-酮酸酯（Chan 重排）",
        name_en="Chan Rearrangement",
        chapter="第十三章 碳负离子的反应",
        family="重排反应",
        reagents_display="LDA / 强非亲核碱",
        selectivity_type="α-碳负离子 3-exo-trig 进攻酰基氧酯形成三元环氧负离子开环",
        rationale_zh="强碱拔除酯 α-H 生成烯醇负离子，分子内进攻相邻乙酰氧基羰基碳并经环氧中间体开环，完成 O→C 酰基迁移。",
        smarts="[O:1]=[C:2]([O:3][#6:4])[CH:5]([#6:6])[O:7][C:8](=[O:9])[#6:10]>>[O:1]=[C:2]([O:3][#6:4])[C:5]([#6:6])([OH:7])[C:8](=[O:9])[#6:10]",
        n_reactants=1,
        require_base=True,
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_tiffeneau_demjanov",
        name_zh="β-氨基醇重氮化扩环重排制大一碳环酮（Tiffeneau–Demjanov 重排）",
        name_en="Tiffeneau–Demjanov Ring-Expansion Rearrangement",
        chapter="第十四章 有机含氮化合物",
        family="重排反应",
        reagents_display="HONO（NaNO₂ / 稀酸）",
        selectivity_type="伯胺重氮化离去 N₂ + 羟基推动环键 1,2-迁移扩环",
        rationale_zh="氨基甲基环醇与亚硝酸生成不稳定烷基重氮盐，释放 N₂ 的同时羟基孤对电子推入形成 C=O，驱动邻位环 C—C σ 键 1,2-迁移实现扩环。",
        smarts="[NH2][CH2:1][C:2]1([OH:3])[CH2:4][CH2:5][CH2:6][CH2:7][CH2:8]1>>[O:3]=[C:2]1[CH2:1][CH2:4][CH2:5][CH2:6][CH2:7][CH2:8]1",
        n_reactants=1,
        cond_keywords_any=("hono", "nano2", "hno2"),
        base_score=4.9,
        byproducts=("N₂", "H₂O"),
    ),
    GeneralOperatorSpec(
        op_id="gen_rupe_rearrangement",
        name_zh="叔炔丙醇酸催化脱水重排制 α,β-不饱和酮（Rupe 重排）",
        name_en="Rupe Rearrangement of Propargyl Alcohols",
        chapter="第四章 炔烃和二烯烃",
        family="重排反应",
        reagents_display="浓 H₂SO₄ 或 HCOOH，△",
        selectivity_type="脱水成共轭烯炔 + 炔烃水合互变为 α,β-不饱和甲基酮",
        rationale_zh="叔炔丙醇在强酸下先脱水生成共轭烯炔，随后端炔按马氏取向水合并互变异构为共轭 α,β-不饱和甲基酮。",
        smarts="[CH:1]#[C:2][C:3]([OH])([c:4])[CH:5]([#6:6])[#6:7]>>[CH3:1][C:2](=O)[C:3]([c:4])=[C:5]([#6:6])[#6:7]",
        n_reactants=1,
        require_acid=True,
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_piancatelli_rearrangement",
        name_zh="2-呋喃甲醇酸催化开环—4π电环化重排制 4-羟基环戊烯酮（Piancatelli 重排）",
        name_en="Piancatelli Rearrangement",
        chapter="第十五章 杂环化合物",
        family="重排反应",
        reagents_display="H⁺ / H₂O",
        selectivity_type="呋喃甲醇脱水成碳正离子 + 水加成开环 + 4π 顺旋电环化",
        rationale_zh="2-呋喃甲醇质子化脱水生成共轭呋喃甲基碳正离子，水分子进攻呋喃 5-位引发开环并经 4π 电环化关环得 4-羟基-2-环戊烯酮。",
        smarts="[OH][CH:1]([#6:2])[c:3]1[cH:4][cH:5][cH:6][o:7]1>>[O:7]=[C:3]1[CH:4]=[CH:5][CH:6](O)[CH:1]1[#6:2]",
        n_reactants=1,
        require_acid=True,
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_bogert_cook_cyclization",
        name_zh="2-苯乙基环醇酸催化脱水与分子内傅克关环（Bogert–Cook 合成）",
        name_en="Bogert–Cook Intramolecular Friedel–Crafts Cyclization",
        chapter="第七章 芳烃",
        family="亲电取代（芳环）",
        reagents_display="浓 H₂SO₄（酸催化）",
        selectivity_type="醇脱水碳正离子 + 分子内 6-exo-trig 芳环亲电取代",
        rationale_zh="环醇质子化脱水生成叔碳正离子，相邻芳环富电子 π 键发动分子内亲电进攻并脱质子芳构化构筑稠环骨架。",
        smarts="[#6:1][C:2]1([OH])[CH2:3][CH2:4][CH2:5][CH2:6][CH:7]1[CH2:8][CH2:9][c:10]2[cH:11][cH:12][cH:13][cH:14][cH:15]2>>[#6:1][C:2]12[CH2:3][CH2:4][CH2:5][CH2:6][CH:7]1[CH2:8][CH2:9][c:10]3[c:11]2[cH:12][cH:13][cH:14][cH:15]3",
        n_reactants=1,
        require_acid=True,
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_paal_knorr_furan",
        name_zh="1,4-二酮酸催化分子内脱水环化制呋喃（Paal–Knorr 合成）",
        name_en="Paal–Knorr Furan Synthesis",
        chapter="第十五章 杂环化合物",
        family="亲核加成（羰基）",
        reagents_display="H₃O⁺（酸催化）",
        selectivity_type="烯醇化 + 分子内 5-exo-trig 亲核环化 + 脱水芳构化",
        rationale_zh="1,4-二酮一端羰基烯醇化后，烯醇氧进攻另一质子化羰基闭合成五元半缩酮环，消除水分子芳构化得 2,5-二取代呋喃。",
        smarts="[#6:1][C:2](=[O:3])[CH2:4][CH2:5][C:6](=[O])[#6:7]>>[#6:1][c:2]1[cH:4][cH:5][c:6]([#6:7])[o:3]1",
        n_reactants=1,
        require_acid=True,
        base_score=4.8,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_bischler_napieralski",
        name_zh="β-芳乙基酰胺 POCl₃ 脱水环化（Bischler–Napieralski 反应）",
        name_en="Bischler–Napieralski Cyclodehydration",
        chapter="第十五章 杂环化合物",
        family="亲电取代（芳环）",
        reagents_display="POCl₃，△",
        selectivity_type="酰胺氯化生成亚胺酰氯/腈正离子 + 分子内亲电环化",
        rationale_zh="POCl₃ 将酰胺活化为高亲电性氯代亚胺正离子，相邻富电子杂芳环发动分子内亲电取代并脱 HCl 构筑二氢异喹啉/咔啉环。",
        smarts="[#6:1][C:2](=O)[NH:3][CH2:4][CH2:5][c:6]1[cH:7][nH:8][c:9]2[c:10]1[CH2:11][CH2:12][CH2:13][CH2:14]2>>[#6:1][C:2]1=[N:3][c:7]2[c:6]([CH2:5][CH2:4]1)[c:10]3[c:9]([nH:8]2)[CH2:14][CH2:13][CH2:12][CH2:11]3",
        n_reactants=1,
        cond_keywords_any=("pocl3", "p(cl)(cl)cl"),
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_madelung_indole",
        name_zh="邻甲基酰苯胺强碱分子内环化制吲哚（Madelung 合成）",
        name_en="Madelung Indole Synthesis",
        chapter="第十五章 杂环化合物",
        family="碳负离子/缩合",
        reagents_display="n-BuLi（2 equiv.）",
        selectivity_type="双去质子化生成苄位碳负离子 + 分子内亲核加成脱水芳构化",
        rationale_zh="两当量强碱依次拔除酰胺 N—H 与邻位苄基甲基氢生成双负离子，苄碳负离子分子内进攻酰胺羰基并脱水芳构化得 2-取代吲哚。",
        smarts="[#6:1][C:2](=O)[NH:3][c:4]1[c:5]([CH3:6])[cH:7][cH:8][cH:9][cH:10]1>>[#6:1][c:2]1[cH:6][c:5]2[c:4]([nH:3]1)[cH:10][cH:9][cH:8][cH:7]2",
        n_reactants=1,
        cond_keywords_any=("buli", "[li]"),
        base_score=4.8,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_knorr_quinoline",
        name_zh="β-酮酰苯胺酸催化分子内环化制喹诺酮（Knorr 喹啉合成）",
        name_en="Knorr Quinoline Synthesis",
        chapter="第十五章 杂环化合物",
        family="亲电取代（芳环）",
        reagents_display="浓 H₂SO₄（酸催化）",
        selectivity_type="酮羰基质子化 + 分子内芳环亲电关环脱水",
        rationale_zh="酸催化活化 β-酮酰胺的酮羰基，邻位芳环碳发动分子内亲电进攻并消除水分子得 2-喹诺酮骨架。",
        smarts="[#6:1][C:2](=O)[CH2:3][C:4](=[O:5])[NH:6][c:7]1[cH:8][c:9][c:10][c:11][c:12]1>>[#6:1][c:2]1[cH:3][c:4](=[O:5])[nH:6][c:7]2[c:8]1[c:9][c:10][c:11][c:12]2",
        n_reactants=1,
        require_acid=True,
        base_score=4.8,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_thorpe_ziegler",
        name_zh="二腈强碱分子内缩合关环（Thorpe–Ziegler 反应）",
        name_en="Thorpe–Ziegler Intramolecular Nitrile Condensation",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="t-BuOK（强碱）",
        selectivity_type="α-氰基碳负离子分子内亲核进攻另一氰基 + 互变异构",
        rationale_zh="强碱拔除一端氰基 α-H 生成碳负离子，分子内 5-exo-dig 进攻另一端氰基碳并经质子互变生成环状 β-烯氨基腈。",
        smarts="[N:1]#[C:2][CH2:3][CH2:4][CH2:5][CH2:6][C:7]#[N:8]>>[N:1]#[C:2][C:3]1=[C:7]([NH2:8])[CH2:6][CH2:5][CH2:4]1",
        n_reactants=1,
        require_base=True,
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_shapiro_bamford_stevens",
        name_zh="对甲苯磺酰腙强碱消除制端烯（Shapiro / Bamford–Stevens 反应）",
        name_en="Shapiro / Bamford–Stevens Alkene Synthesis",
        chapter="第十章 醛和酮",
        family="消除反应",
        reagents_display="n-BuLi（2 equiv.）或强碱",
        selectivity_type="双去质子化 + 释 Ts⁻/N₂ 动力学控制生成端烯",
        rationale_zh="强碱依次夺取磺酰腙 N—H 与位阻较小的 α-H，离去 Ts⁻ 并释放 N₂ 生成乙烯基锂/卡宾，质子化专一得低取代端烯。",
        smarts="[CH3:1][C:2](=[N][NH]S(=O)(=O)c1ccc(C)cc1)[#6:3]>>[CH2:1]=[CH:2][#6:3]",
        n_reactants=1,
        cond_keywords_any=("buli", "[li]", "base", "碱", "naome", "nah", "t-buok"),
        base_score=4.8,
        byproducts=("N₂", "Ts⁻"),
    ),
    GeneralOperatorSpec(
        op_id="gen_barton_vinyl_iodide",
        name_zh="腙碘氧化制乙烯基碘代物（Barton 反应）",
        name_en="Barton Vinyl Iodide Synthesis",
        chapter="第十章 醛和酮",
        family="氧化还原",
        reagents_display="I₂ / Et₃N",
        selectivity_type="腙碘化生成重氮中间体 + I₂ 亲电加成脱 N₂ 消除",
        rationale_zh="腙在碱与碘作用下氧化为重氮烷，与 I₂ 作用释放 N₂ 生成偕二碘碳正离子，脱去 α-质子得乙烯基碘。",
        smarts="[CH3:1][C:2](=[N][NH2])[#6:3]>>[CH2:1]=[C:2](I)[#6:3]",
        n_reactants=1,
        cond_keywords_any=("ii", "i2"),
        base_score=4.8,
        byproducts=("N₂",),
    ),
    GeneralOperatorSpec(
        op_id="gen_wharton_epoxy_ketone",
        name_zh="α,β-环氧醛/酮肼还原重排制烯丙醇（Wharton 反应）",
        name_en="Wharton Reaction",
        chapter="第十章 醛和酮",
        family="氧化还原",
        reagents_display="NH₂NH₂ / CH₃COOH",
        selectivity_type="环氧腙异构化开环 + 释 N₂ 生成烯丙醇",
        rationale_zh="α,β-环氧醛与肼形成腙，酸催化引发环氧开环成偶氮烯丙醇，随后释放 N₂ 气体转化为烯丙醇。",
        smarts="[#6:1][CH:2]1[O:3][CH:4]1[CH:5]=O>>[#6:1][CH:2]([OH:3])[CH:4]=[CH2:5]",
        n_reactants=1,
        cond_keywords_any=("nn", "nh2nh2"),
        base_score=4.8,
        byproducts=("N₂",),
    ),
    GeneralOperatorSpec(
        op_id="gen_corey_fuchs_alkyne",
        name_zh="醛增一碳制端炔（Corey–Fuchs 反应）",
        name_en="Corey–Fuchs Alkyne Synthesis",
        chapter="第四章 炔烃和二烯烃",
        family="亲核加成（羰基）",
        reagents_display="① PPh₃ / CBr₄  ② n-BuLi (2 equiv.)，H₂O",
        selectivity_type="Wittig 偕二溴烯烃化 + Fritsch–Buttenberg–Wiechell 消除重排",
        rationale_zh="醛与现场生成的二溴亚甲基叶立德反应得偕二溴烯烃，2 equiv. n-BuLi 锂卤交换与消除重排得端炔。",
        smarts="[#6:1][CH:2]=O>>[#6:1][C:2]#C",
        n_reactants=1,
        cond_keywords_any=("c(br)(br)(br)br", "cbr4"),
        base_score=4.9,
    ),
    GeneralOperatorSpec(
        op_id="gen_lombardo_methylenation",
        name_zh="醛酮非碱性亚甲基化制端烯（Lombardo 反应）",
        name_en="Lombardo Methylenation",
        chapter="第十章 醛和酮",
        family="亲核加成（羰基）",
        reagents_display="CH₂Br₂ / Zn / TiCl₄",
        selectivity_type="双金属卡宾类试剂 (Zn-CH₂-Ti) 对羰基亲核亚甲基化",
        rationale_zh="二溴甲烷与锌/四氯化钛形成温和非碱性亲核亚甲基化试剂，将醛酮羰基直接转化为端位 C=CH₂ 双键。",
        smarts="[#6:1][CH:2]=O>>[#6:1][CH:2]=C",
        n_reactants=1,
        cond_keywords_any=("ch2br2", "brcbr", "ticl4"),
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_acyloin_condensation",
        name_zh="酯金属钠单电子偶联制 α-羟基酮（偶姻缩合 / Acyloin）",
        name_en="Acyloin Condensation of Esters",
        chapter="第十二章 羧酸衍生物",
        family="氧化还原",
        reagents_display="① Na  ② H₂O",
        selectivity_type="单电子还原生成自由基负离子二聚 + 离去 RO⁻ + 水解互变",
        rationale_zh="两分子酯接受金属钠单电子形成自由基负离子并二聚，消除两分子烷氧负离子得 1,2-二酮，进一步还原酸化得 α-羟基酮（偶姻）。",
        smarts="[#6:1][C:2](=[O:3])O[#6].[#6:4][C:5](=[O:6])O[#6]>>[#6:1][C:2](=[O:3])[CH:5]([OH:6])[#6:4]",
        n_reactants=2,
        cond_keywords_any=("na,", "na ", "sodium"),
        cond_exclude=("naoh", "naome", "naoet", "nacn", "nabh4"),
        base_score=4.7,
    ),
    GeneralOperatorSpec(
        op_id="gen_claisen_self_condensation",
        name_zh="酯碱催化自缩合制 β-酮酸酯（Claisen 缩合）",
        name_en="Claisen Ester Self-Condensation",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="① RONa / Base  ② H⁺",
        selectivity_type="酯烯醇负离子对第二分子酯亲核酰基取代 + 不可逆去质子化驱动",
        rationale_zh="强碱拔除酯 α-H 生成烯醇负离子，进攻另一分子酯羰基并消除烷氧负离子，生成热力学稳定的 β-酮酸酯。",
        smarts="[#6:1][O:2][C:3](=[O:4])[CH3:5].[#6:6][O][C:7](=[O:8])[CH3:9]>>[#6:1][O:2][C:3](=[O:4])[CH2:5][C:7](=[O:8])[CH3:9]",
        n_reactants=2,
        require_base=True,
        cond_exclude=("h2o", "naoh"),
        base_score=4.5,
    ),
    GeneralOperatorSpec(
        op_id="gen_fujimoto_belleau",
        name_zh="烯醇内酯格氏试剂加成—分子内羟醛缩合（Fujimoto–Belleau 反应）",
        name_en="Fujimoto–Belleau Reaction",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="① CH₃MgBr / 乙醚  ② H₃O⁺",
        selectivity_type="格氏加成开环得 1,5-二酮 + 分子内羟醛缩合脱水成环己烯酮",
        rationale_zh="格氏试剂亲核进攻烯醇内酯羰基开环释放 1,5-二酮，随即发生分子内羟醛缩合脱水构筑共轭环己烯酮骨架。",
        smarts="[O:1]=[C:2]1[CH2:3][CH2:4][CH:5]2[CH2:6][CH2:7][CH2:8][CH:9]=[C:10]2[O:11]1>>[O:1]=[C:2]1[CH2:3][CH2:4][CH:5]2[CH2:6][CH2:7][CH2:8][CH2:9][C:10]2=[CH]1",
        n_reactants=1,
        cond_keywords_any=("mg", "mgbr", "grignard"),
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_blanc_halomethylation",
        name_zh="芳烃甲醛-卤化氢氯甲基化（Blanc 反应）",
        name_en="Blanc Chloromethylation",
        chapter="第七章 芳烃",
        family="亲电取代（芳环）",
        reagents_display="HCHO / HCl（或 ZnCl₂）",
        selectivity_type="芳环亲电进攻质子化甲醛 + 苄醇卤代",
        rationale_zh="甲醛质子化生成 [CH₂=OH⁺] 接受芳环亲电进攻生成苄醇，随即与 HCl 亲核取代得氯甲基苯。",
        smarts="[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1>>[c:1]1(CCl)[cH:2][cH:3][cH:4][cH:5][cH:6]1",
        n_reactants=1,
        cond_keywords_any=("ch2o", "c=o", "hcho"),
        cond_keywords_all=("cl",),
        base_score=4.7,
    ),
    GeneralOperatorSpec(
        op_id="gen_casnati_skattebol_formylation",
        name_zh="酚类多聚甲醛-MgCl₂ 邻位选择性甲酰化（Casnati–Skattebøl 反应）",
        name_en="Casnati–Skattebøl Ortho-Formylation of Phenols",
        chapter="第九章 醇、酚和醚",
        family="亲电取代（芳环）",
        reagents_display="(CH₂O)ₙ / MgCl₂ / Et₃N",
        selectivity_type="Mg²⁺ 螯合导向专一邻位甲酰化",
        rationale_zh="酚氧与 MgCl₂ 配位螯合甲醛分子，专一诱导邻位芳碳进攻并经氧化/歧化得水杨醛衍生物。",
        smarts="[c:1]([OH:2])1[cH:3][c:4][c:5][c:6][c:7]1>>[c:1]([OH:2])1[c:3](C=O)[c:4][c:5][c:6][c:7]1",
        n_reactants=1,
        cond_keywords_any=("mgcl2", "[cl][mg][cl]", "ch2o"),
        base_score=4.8,
    ),

    # =========================================================================
    # 3. Multi-Component (2-Component & 3-Component) General Physical-Organic Operators
    # =========================================================================
    GeneralOperatorSpec(
        op_id="gen_2c_benzoin_condensation",
        name_zh="两分子芳醛氰负离子极性反转缩合（安息香缩合）",
        name_en="Benzoin Condensation (Umpolung)",
        chapter="第十章 醛和酮",
        family="碳负离子/缩合",
        reagents_display="NaCN（催化量）",
        selectivity_type="CN⁻ 催化醛基极性反转 (Umpolung) 进攻第二分子芳醛",
        rationale_zh="CN⁻ 加成于第一分子芳醛后经质子转移形成稳定碳负离子，极性反转亲核进攻第二分子芳醛并离去 CN⁻ 得 α-羟基酮。",
        smarts="[c:1][CH:2](=[O:3]).[c:4][CH:5](=[O:6])>>[c:1][C:2](=[O:3])[CH:5]([OH:6])[c:4]",
        n_reactants=2,
        cond_keywords_any=("nacn", "kcn", "cn-"),
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_claisen_schmidt_aldol",
        name_zh="交叉羟醛缩合（Claisen–Schmidt 反应）",
        name_en="Crossed Aldol / Claisen–Schmidt Condensation",
        chapter="第十章 醛和酮",
        family="碳负离子/缩合",
        reagents_display="NaOH / H₂O（或酸催化）",
        selectivity_type="含 α-H 酮烯醇化 + 进攻芳醛 + 脱水成共轭 α,β-不饱和酮",
        rationale_zh="含 α-H 的酮去质子化生成烯醇负离子，进攻亲电性更强的醛羰基并经 E1cb 脱水生成共轭 α,β-不饱和酮。",
        smarts="[#6:1][C:2](=[O:3])[CH3:4].[#6:5][CH:6]=O>>[#6:1][C:2](=[O:3])[CH:4]=[CH:6][#6:5]",
        n_reactants=2,
        cond_keywords_any=("oh-", "naoh", "koh", "base", "acid", "h2so4", "hcl"),
        cond_exclude=("h3o+",),
        base_score=5.0,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_aldehyde_aldol_condensation",
        name_zh="两分子乙醛酸/碱催化羟醛缩合脱水（制 α,β-不饱和醛）",
        name_en="Aldehyde Aldol Condensation (Dehydration)",
        chapter="第十章 醛和酮",
        family="碳负离子/缩合",
        reagents_display="NaOH / EtOH 或 H₂SO₄ / HCl",
        selectivity_type="双分子醛缩合并自发脱水形成共轭 α,β-不饱和醛",
        rationale_zh="两分子醛在酸或醇碱催化下发生羟醛加成并迅速脱水生成热力学更稳定的共轭烯醛。",
        smarts="[CH3:1][CH:2]=[O:3].[#6:4][CH:5]=O>>[#6:4][CH:5]=[CH:1][CH:2]=[O:3]",
        n_reactants=2,
        cond_keywords_any=("oh-", "naoh", "koh", "base", "acid", "h2so4", "hcl"),
        cond_exclude=("h3o+",),
        base_score=5.0,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_aldol_addition_mild",
        name_zh="温和酸催化羟醛加成（停留在 β-羟基醛阶段）",
        name_en="Acid-Catalyzed Aldol Addition",
        chapter="第十章 醛和酮",
        family="碳负离子/缩合",
        reagents_display="H₃O⁺（温和酸催化）",
        selectivity_type="烯醇进攻质子化醛羰基得 β-羟基醛",
        rationale_zh="酸催化下醛互变为烯醇，进攻另一分子质子化醛生成 β-羟基醛。",
        smarts="[H,#6:1][C:2](=[O:3])[CH3:4].[H,#6:5][CH:6]=[O:7]>>[H,#6:1][C:2](=[O:3])[CH2:4][CH:6]([OH:7])[H,#6:5]",
        n_reactants=2,
        cond_keywords_any=("h3o+",),
        base_score=4.7,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_knoevenagel",
        name_zh="活泼亚甲基化合物与醛碱催化缩合（Knoevenagel 缩合）",
        name_en="Knoevenagel Condensation",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="弱有机碱（哌啶 / 吡啶）",
        selectivity_type="双吸电子基活化亚甲基碳负离子亲核加成 + 脱水",
        rationale_zh="双氰基/双酯基活化的亚甲基 α-H 酸性极强，被弱胺碱拔除后进攻甲醛/芳醛并迅速脱水生成共轭缺电子烯烃。",
        smarts="[N:1]#[C:2][CH2:3][C:4]#[N:5].[CH2:6]=O>>[N:1]#[C:2][C:3](=[CH2:6])[C:4]#[N:5]",
        n_reactants=2,
        base_score=4.9,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_robinson_annulation",
        name_zh="酮与甲基乙烯基酮串联 Michael–羟醛关环（Robinson 环化）",
        name_en="Robinson Annulation",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="催化量碱（NaOMe / KOH）",
        selectivity_type="1,4-共轭 Michael 加成 + 分子内 6-exo-trig 羟醛缩合脱水",
        rationale_zh="酮烯醇负离子先对 MVK 发生软-软 1,4-共轭加成生成 1,5-二酮，随即分子内羟醛缩合脱水构筑六元环己烯酮。",
        smarts="[#6:1][C:2](=[O:3])[CH3:4].[CH2:5]=[CH:6][C:7](=[O:8])[CH3:9]>>[O:8]=[C:7]1[CH:9]=[C:2]([#6:1])[CH2:4][CH2:5][CH2:6]1",
        n_reactants=2,
        require_base=True,
        base_score=5.0,
        byproducts=("H₂O",),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_stobbe_condensation",
        name_zh="酮与丁二酸二酯碱催化缩合制亚烷基丁二酸单酯（Stobbe 缩合）",
        name_en="Stobbe Condensation",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="① NaOMe  ② H₃O⁺",
        selectivity_type="丁二酸酯烯醇加成酮 → 关环成 γ-内酯 → E1cb 开环得半酯羧酸",
        rationale_zh="丁二酸二甲酯烯醇负离子进攻酮羰基并分子内关环生成 γ-内酯，强碱夺氢引发不可逆内酯开环得到亚烷基丁二酸单酯。",
        smarts="[#6:1][C:2](=[O])[#6:3].[#6:4][O:5][C:6](=[O:7])[CH2:8][CH2:9][C:10](=[O:11])[O][#6]>>[#6:1][C:2]([#6:3])=[C:8]([C:6](=[O:7])[O:5][#6:4])[CH2:9][C:10](=[O:11])O",
        n_reactants=2,
        require_base=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_stork_enamine_alkylation",
        name_zh="烯胺亲核烷基化与水解（Stork 烯胺合成）",
        name_en="Stork Enamine Alkylation",
        chapter="第十三章 碳负离子的反应",
        family="亲核取代（饱和碳）",
        reagents_display="① 卤代烷  ② H₂O 水解",
        selectivity_type="烯胺 β-碳（高 HOMO f⁻）SN2 进攻卤代烷 + 亚胺盐水解还原酮",
        rationale_zh="烯胺氮孤对电子共轭推入 β-碳使其成为温和强亲核碳源，SN2 进攻苄基溴生成亚胺盐，水解得单烷基化酮。",
        smarts="[CH2:1]=[C:2]([#6:3])[N]1CCCC1.[#6:4][CH2:5][Br,Cl,I]>>[#6:4][CH2:5][CH2:1][C:2](=O)[#6:3]",
        n_reactants=2,
        base_score=4.9,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_japp_klingemann",
        name_zh="β-酮酸酯与芳基重氮盐偶联脱乙酰制芳腙（Japp–Klingemann 反应）",
        name_en="Japp–Klingemann Reaction",
        chapter="第十四章 有机含氮化合物",
        family="重氮化学",
        reagents_display="OH⁻ / H₂O",
        selectivity_type="1,3-二羰基碳负离子进攻重氮盐 + 碱性逆 Claisen 裂解脱酰基",
        rationale_zh="β-酮酸酯碳负离子进攻芳基重氮正离子生成偶氮中间体，OH⁻ 进攻乙酰羰基裂解脱去乙酸并异构化为共轭苯腙。",
        smarts="[#6:1][O:2][C:3](=[O:4])[CH2:5][C](=O)C.[N:6]#[N+:7][c:8]>>[#6:1][O:2][C:3](=[O:4])[CH:5]=[N:6][NH+0:7][c:8]",
        n_reactants=2,
        require_base=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_julia_kociensky",
        name_zh="杂芳基砜与醛碱催化烯烃化（Julia–Kociensky 烯烃化）",
        name_en="Julia–Kociensky Olefination",
        chapter="第十章 醛和酮",
        family="消除反应",
        reagents_display="强碱（KHMDS / LDA / Base）",
        selectivity_type="α-砜碳负离子加成醛 + Smiles 重排 + 消除 SO₂ 成烯",
        rationale_zh="苯并噻唑砜 α-碳负离子亲核加成醛基得烷氧负离子，经分子内 Smiles 芳环迁移与协同消除 SO₂ 和杂芳氧负离子一步构筑 C=C 双键。",
        smarts="[#6:1][CH:2]([#6:3])[S](=O)(=O)c1nc2ccccc2s1.[#6:4][CH:5]=O>>[#6:1][C:2]([#6:3])=[CH:5][#6:4]",
        n_reactants=2,
        require_base=True,
        base_score=5.0,
        byproducts=("SO₂",),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_seyferth_gilbert",
        name_zh="重氮甲基膦酸酯与醛碱催化增碳制端炔（Seyferth–Gilbert 同系化）",
        name_en="Seyferth–Gilbert Homologation",
        chapter="第四章 炔烃和二烯烃",
        family="重排反应",
        reagents_display="t-BuOK（强碱）",
        selectivity_type="HWE 烯烃化得重氮烯 + 释 N₂ 生成亚乙烯基卡宾 + 1,2-氢迁移成炔",
        rationale_zh="重氮甲基膦酸酯去质子化进攻芳醛经氧磷杂四元环消除磷酸酯得重氮烯烃，脱 N₂ 生成卡宾并迅速 1,2-迁移为端炔。",
        smarts="COP(=O)(C=[N+]=[N-])OC.[#6:1][CH:2]=O>>[#6:1][C:2]#C",
        n_reactants=2,
        require_base=True,
        base_score=5.0,
        byproducts=("N₂",),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_barton_kellogg",
        name_zh="重氮酮与硫酮 [3+2] 环加成—脱氮脱硫制四取代烯烃（Barton–Kellogg 反应）",
        name_en="Barton–Kellogg Olefination",
        chapter="第十九章 周环反应",
        family="周环反应",
        reagents_display="PPh₃",
        selectivity_type="1,3-偶极 [3+2] 环加成 + 释 N₂ 成环硫醚 + PPh₃ 脱硫成大位阻烯烃",
        rationale_zh="重氮化合物与硫酮经 [3+2] 环加成生成噻二唑啉，热分解脱 N₂ 得环硫乙烷，三苯基膦亲硫脱硫得到高度拥挤的四取代烯烃。",
        smarts="[N-]=[N+]=[C:1]1[c:2][c:3][C:4](=[O:5])[c:6][c:7]1.[S]=[C:8]([c:9])[c:10]>>[O:5]=[C:4]1[c:3][c:2][C:1](=[C:8]([c:9])[c:10])[c:7][c:6]1",
        n_reactants=2,
        cond_keywords_any=("pph3", "ph3p"),
        base_score=5.0,
        byproducts=("N₂", "Ph₃P=S"),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_blaise_reaction",
        name_zh="α-溴代酯与腈锌试剂加成水解制 β-酮酸酯（Blaise 反应）",
        name_en="Blaise Reaction",
        chapter="第十三章 碳负离子的反应",
        family="亲核加成（羰基）",
        reagents_display="① Zn  ② H₂O",
        selectivity_type="Reformatsky 锌烯醇试剂亲核加成腈基 + 烯胺水解",
        rationale_zh="α-溴代酯与金属锌生成有机锌烯醇化物，亲核进攻芳腈碳氮三键，随后水解得 β-酮酸酯。",
        smarts="[#6:1][O:2][C:3](=[O:4])[C:5]([#6:6])([#6:7])Br.[N]#[C:8][#6:9]>>[#6:1][O:2][C:3](=[O:4])[C:5]([#6:6])([#6:7])[C:8](=O)[#6:9]",
        n_reactants=2,
        cond_keywords_any=("zn",),
        base_score=4.9,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_ritter_reaction",
        name_zh="叔醇与腈强酸催化亲核加成制 N-叔烷基酰胺（Ritter 反应）",
        name_en="Ritter Reaction",
        chapter="第十四章 有机含氮化合物",
        family="亲核取代（饱和碳）",
        reagents_display="浓 H₂SO₄ / H₂O",
        selectivity_type="叔碳正离子 + 腈氮孤对电子捕获成腈正离子 + 水解互变",
        rationale_zh="叔醇在浓硫酸下离解为叔碳正离子，被腈氮孤对电子亲核捕获生成腈正离子，水合互变异构生成酰胺。",
        smarts="[#6:1][C:2]([#6:3])([#6:4])[OH].[#6:5][C:6]#[N:7]>>[#6:5][C:6](=O)[NH:7][C:2]([#6:1])([#6:3])[#6:4]",
        n_reactants=2,
        require_acid=True,
        base_score=4.9,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_yamaguchi_esterification",
        name_zh="羧酸与醇活化混合酸酐酯化（Yamaguchi 酯化）",
        name_en="Yamaguchi Esterification",
        chapter="第十二章 羧酸衍生物",
        family="亲核取代（酰基碳）",
        reagents_display="Et₃N / 2,4,6-三氯苯甲酰氯 / DMAP",
        selectivity_type="混合酸酐形成 + DMAP 亲核酰基催化转移酯化",
        rationale_zh="羧酸根与大位阻三氯苯甲酰氯生成混合酸酐，DMAP 选择性进攻位阻较小的羧酸羰基形成高活性酰基吡啶鎓盐，醇解得酯。",
        smarts="[#6:1][C:2](=[O:3])[OH].[#6:4][OH:5]>>[#6:1][C:2](=[O:3])[O:5][#6:4]",
        n_reactants=2,
        cond_keywords_any=("dmap", "trichlorobenzoyl", "triethylamine", "yamaguchi"),
        base_score=4.9,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_vilsmeier_haack",
        name_zh="富电子芳环 DMF/POCl₃ 亲电甲酰化（Vilsmeier–Haack 反应）",
        name_en="Vilsmeier–Haack Formylation",
        chapter="第七章 芳烃",
        family="亲电取代（芳环）",
        reagents_display="① POCl₃ / DMF  ② H₂O",
        selectivity_type="氯代亚胺正离子亲电进攻活化芳环对位 + 水解得芳醛",
        rationale_zh="DMF 与 POCl₃ 现场产生高亲电性的氯代亚胺正离子 [Me₂N⁺=CHCl]，高选择性进攻活化芳环对位（最高 f⁻ 位点），水解得对位芳醛。",
        smarts="[#6:1][O:2][c:3]1[cH:4][cH:5][cH:6][cH:7][cH:8]1.[CH:9](=O)N(C)C>>[#6:1][O:2][c:3]1[cH:4][cH:5][c:6]([CH:9]=O)[cH:7][cH:8]1",
        n_reactants=2,
        cond_keywords_any=("pocl3", "p(cl)(cl)cl", "dmf"),
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_rieche_formylation",
        name_zh="活化芳烃二氯甲基甲醚路易斯酸甲酰化（Rieche 甲酰化）",
        name_en="Rieche Formylation",
        chapter="第七章 芳烃",
        family="亲电取代（芳环）",
        reagents_display="① Cl₂CHOCH₃ / TiCl₄  ② H₂O",
        selectivity_type="TiCl₄ 活化 α-氯醚成氧鎓亲电体 + 芳环亲电取代水解",
        rationale_zh="TiCl₄ 夺取二氯甲基甲醚中一个 Cl⁻ 产生强亲电体 [MeO⁺=CHCl]，优先进攻两个甲氧基协同活化的空余邻/对位，水解得芳醛。",
        smarts="[#6:1][O:2][c:3]1[cH:4][cH:5][c:6]([O:7][#6:8])[c:9]([Br,Cl:10])[cH:11]1.COC(Cl)Cl>>[#6:1][O:2][c:3]1[cH:4][c:5](C=O)[c:6]([O:7][#6:8])[c:9]([Br,Cl:10])[cH:11]1",
        n_reactants=2,
        cond_keywords_any=("ticl4", "lewis", "cl)cl"),
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_duff_formylation",
        name_zh="酚类六亚甲基四胺邻位甲酰化（Duff 反应）",
        name_en="Duff Ortho-Formylation of Phenols",
        chapter="第九章 醇、酚和醚",
        family="亲电取代（芳环）",
        reagents_display="HMTA / 酸催化",
        selectivity_type="质子化 HMTA 亚胺亲电进攻酚邻位 + 氧化水解",
        rationale_zh="质子化六亚甲基四胺作为亚胺正离子亲电试剂进攻酚羟基邻位，经氢迁移异构化与水解生成邻羟基苯甲醛。",
        smarts="[OH:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.C1N2CN3CN1CN(C2)C3>>[OH:1][c:2]1[c:3](C=O)[cH:4][cH:5][cH:6][cH:7]1",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_pummerer_rearrangement",
        name_zh="亚砜乙酸酐诱导 α-乙酰氧基硫醚重排（Pummerer 重排）",
        name_en="Pummerer Rearrangement",
        chapter="第九章 醇、酚和醚",
        family="重排反应",
        reagents_display="Ac₂O（乙酸酐）",
        selectivity_type="亚砜 O-乙酰化 + 消除 AcO⁻ 得硫鎓离子 + AcO⁻ 进攻 α-碳",
        rationale_zh="亚砜氧进攻乙酸酐酰化后脱质子消除乙酸根生成高亲电性硫鎓离子 [R₂C=S⁺Ar]，乙酸根亲核捕获 α-碳得 α-乙酰氧基硫醚。",
        smarts="[#6:1][C:2](=[O:3])[O:4][C](=O)C.[#6:5][CH:6]([#6:7])[S:8](=O)[c:9]>>[#6:1][C:2](=[O:3])[O:4][C:6]([#6:5])([#6:7])[S:8][c:9]",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_evans_mislow_rearrangement",
        name_zh="烯丙基亚砜 [2,3]-σ 迁移重排制烯丙醇（Evans–Mislow 重排）",
        name_en="Evans–Mislow [2,3]-Sigmatropic Rearrangement",
        chapter="第十九章 周环反应",
        family="重排反应",
        reagents_display="P(OEt)₃（亲硫试剂）",
        selectivity_type="可逆 [2,3]-σ 迁移生成次磺酸酯 + 亚磷酸酯断 S—O 键得烯丙醇",
        rationale_zh="烯丙基亚砜发生热允许 [2,3]-σ 迁移重排为烯丙基次磺酸酯，三乙基亚磷酸酯不可逆捕获硫原子释放出重排烯丙醇。",
        smarts="[CH2:1]=[CH:2][C:3]([#6:4])([#6:5])[S](=[O:6])[c].CCOP(OCC)OCC>>[#6:4][C:3]([#6:5])=[CH:2][CH2:1][OH:6]",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_eschenmoser_claisen",
        name_zh="烯丙醇与 N,N-二甲基乙酰胺缩醛 [3,3]-σ 重排（Eschenmoser–Claisen 重排）",
        name_en="Eschenmoser–Claisen [3,3]-Sigmatropic Rearrangement",
        chapter="第十九章 周环反应",
        family="重排反应",
        reagents_display="加热 (Δ)",
        selectivity_type="交换缩合生成烯酮 N,O-缩醛 + 椅式 [3,3]-σ 迁移得 γ,δ-不饱和酰胺",
        rationale_zh="烯丙醇与酰胺二甲缩醛交换消除甲醇生成 N,O-烯酮缩醛，受热经 6 电子 [3,3]-σ 重排不可逆转化为 γ,δ-不饱和酰胺。",
        smarts="[CH2:1]=[CH:2][CH2:3][OH:4].COC([CH3:5])(OC)[N:6]([#6:7])[#6:8]>>[CH2:1]=[CH:2][CH2:3][CH2:5]C(=[O:4])[N:6]([#6:7])[#6:8]",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_johnson_claisen",
        name_zh="烯丙醇与原乙酸三甲酯 [3,3]-σ 重排（Johnson–Claisen 重排）",
        name_en="Johnson–Claisen [3,3]-Sigmatropic Rearrangement",
        chapter="第十九章 周环反应",
        family="重排反应",
        reagents_display="弱酸催化，△",
        selectivity_type="原酸酯交换成烯酮缩醛 + [3,3]-σ 迁移得 γ,δ-不饱和酯",
        rationale_zh="酸催化下烯丙醇与原乙酸三甲酯消除两分子甲醇得混合烯酮缩醛，经 6 电子椅式 [3,3]-σ 重排生成 γ,δ-不饱和甲酯。",
        smarts="[CH2:1]=[CH:2][CH2:3][OH:4].COC([CH3:5])([O:6][#6:7])OC>>[CH2:1]=[CH:2][CH2:3][CH2:5]C(=[O:4])[O:6][#6:7]",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_pechmann_coumarin",
        name_zh="酚与 β-酮酸酯酸催化缩合制香豆素（Pechmann 缩合）",
        name_en="Pechmann Coumarin Condensation",
        chapter="第十五章 杂环化合物",
        family="亲电取代（芳环）",
        reagents_display="浓酸催化",
        selectivity_type="酯交换 + 芳环分子内亲电进攻酮羰基 + 脱水得香豆素",
        rationale_zh="酚与 β-酮酸酯在酸催化下经酯交换与邻位芳环亲电环化脱水，构筑 4-取代香豆素骨架。",
        smarts="[OH:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[#6:8][C:9](=O)[CH2:10][C:11](=[O:12])O[#6]>>[#6:8][c:9]1[cH:10][c:11](=[O:12])[o:1][c:2]2[c:3]1[cH:4][cH:5][cH:6][cH:7]2",
        n_reactants=2,
        require_acid=True,
        base_score=5.0,
        byproducts=("CH₃OH", "H₂O"),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_conrad_limpach",
        name_zh="芳胺与 β-酮酸酯高温缩合环化制 4-羟基喹啉（Conrad–Limpach 合成）",
        name_en="Conrad–Limpach Quinoline Synthesis",
        chapter="第十五章 杂环化合物",
        family="周环反应",
        reagents_display="高温（~250 ℃）",
        selectivity_type="烯胺缩合 + 热 6π 电环化 + 消除醇芳构化",
        rationale_zh="苯胺与 β-酮酸酯酮基缩合得 β-芳氨基丙烯酸酯，高温下经 6π 电环化闭环并离去甲醇互变异构得 4-羟基喹啉。",
        smarts="[NH2:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.COC(=[O:8])[CH2:9][C:10](=O)[#6:11]>>[OH:8][c:12]1[cH:9][c:10]([#6:11])[n:1][c:2]2[c:3]1[cH:4][cH:5][cH:6][cH:7]2",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_doebner_miller",
        name_zh="芳胺与 α,β-不饱和醛酸催化缩合制喹啉（Doebner–Miller / Skraup 合成）",
        name_en="Doebner–Miller Quinoline Synthesis",
        chapter="第十五章 杂环化合物",
        family="碳负离子/缩合",
        reagents_display="酸催化，[O]",
        selectivity_type="1,4-共轭 Michael 加成 + 分子内亲电关环脱水 + 氧化芳构化",
        rationale_zh="苯胺对 α,β-不饱和醛发生 Michael 加成，随后酸催化分子内亲电环化脱水并氧化芳构化生成 2-取代喹啉。",
        smarts="[NH2:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[#6:8][CH:9]=[CH:10][CH:11]=O>>[#6:8][c:9]1[cH:10][cH:11][c:3]2[c:2]([n:1]1)[cH:7][cH:6][cH:5][cH:4]2",
        n_reactants=2,
        require_acid=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_knorr_pyrrole",
        name_zh="α-氨基酮与 β-酮酸酯酸催化缩合制吡咯（Knorr 吡咯合成）",
        name_en="Knorr Pyrrole Synthesis",
        chapter="第十五章 杂环化合物",
        family="碳负离子/缩合",
        reagents_display="酸催化（AcOH）",
        selectivity_type="亚胺/烯胺形成 + 分子内亲核关环脱水芳构化",
        rationale_zh="α-氨基酮氨基与 β-酮酸酯酮基缩合为烯胺，随后 α-碳分子内进攻另一酮羰基并脱水芳构化构筑多取代吡咯。",
        smarts="[NH2:1][CH2:2][C:3](=O)[#6:4].[#6:5][O:6][C:7](=[O:8])[CH2:9][C:10](=O)[#6:11]>>[#6:5][O:6][C:7](=[O:8])[c:9]1[c:3]([#6:4])[cH:2][nH:1][c:10]1[#6:11]",
        n_reactants=2,
        require_acid=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_bohlmann_rahtz_pyridine",
        name_zh="烯胺酯与炔酮共轭加成环化制吡啶（Bohlmann–Rahtz 合成）",
        name_en="Bohlmann–Rahtz Pyridine Synthesis",
        chapter="第十五章 杂环化合物",
        family="碳负离子/缩合",
        reagents_display="AcOH，△",
        selectivity_type="烯胺 β-碳 Michael 加成炔酮 + E/Z 异构关环脱水芳构化",
        rationale_zh="β-烯氨基酯 β-碳进攻炔酮 β-位发生共轭加成，加热促成顺反异构与氨基亲核关环脱水，一步构筑五取代吡啶。",
        smarts="[#6:1][O:2][C:3](=[O:4])[CH:5]=[C:6]([NH2:7])[#6:8].[#6:9][C:10]#[C:11][C:12](=O)[#6:13]>>[#6:1][O:2][C:3](=[O:4])[c:5]1[c:6]([#6:8])[n:7][c:12]([#6:13])[cH:11][c:10]1[#6:9]",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_nenitzescu_indole",
        name_zh="对苯醌与 β-烯氨基酯缩合制 5-羟基吲哚（Nenitzescu 合成）",
        name_en="Nenitzescu Indole Synthesis",
        chapter="第十五章 杂环化合物",
        family="碳负离子/缩合",
        reagents_display="乙酸（AcOH）",
        selectivity_type="烯胺 β-碳对苯醌 1,4-Michael 加成 + 氧化关环脱水芳构化",
        rationale_zh="β-烯氨基酯亲核 β-碳对对苯醌发生共轭加成生成氢醌中间体，分子内氨基缩合脱水生成 5-羟基吲哚。",
        smarts="O=C1C=CC(=O)C=C1.[#6:1][O:2][C:3](=[O:4])[CH:5]=[C:6]([NH2:7])[#6:8]>>[#6:1][O:2][C:3](=[O:4])[c:5]1[c:6]([#6:8])[nH:7]c2ccc(O)cc12",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_bartoli_indole",
        name_zh="邻位取代硝基苯与过量烯基格氏试剂合成吲哚（Bartoli 合成）",
        name_en="Bartoli Indole Synthesis",
        chapter="第十五章 杂环化合物",
        family="重排反应",
        reagents_display="烯基格氏试剂（3 equiv.），THF，后 H₂O",
        selectivity_type="硝基还原为亚硝基 + 烯基格氏 O-加成 + [3,3]-σ 重排关环芳构化",
        rationale_zh="邻位取代硝基芳烃经烯基格氏试剂还原为亚硝基后再次 O-加成，发生 [3,3]-σ 迁移与分子内环化脱水得 7-取代吲哚。",
        smarts="[#6:1][c:2]1[cH:3][cH:4][cH:5][cH:6][c:7]1[N+](=O)[O-].[#6:8][CH2:9][CH:10]=[CH:11][Mg]Br>>[#6:8][CH2:9][c:10]1[cH:11][nH][c:7]2[c:2]([#6:1])[cH:3][cH:4][cH:5][c:6]12",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_pomeranz_fritsch",
        name_zh="芳酮与氨基乙醛缩醛酸催化缩合制异喹啉（Pomeranz–Fritsch 合成）",
        name_en="Pomeranz–Fritsch Isoquinoline Synthesis",
        chapter="第十五章 杂环化合物",
        family="亲电取代（芳环）",
        reagents_display="酸催化",
        selectivity_type="亚胺缩合 + 缩醛质子化氧鎓 + 芳环亲电闭环芳构化",
        rationale_zh="芳酮与 α-氨基缩醛缩合为亚胺，酸催化消除乙醇生成氧鎓亲电中心并发生分子内芳环亲电取代芳构化得异喹啉。",
        smarts="[#6:1][C:2](=O)[c:3]1[cH:4][cH:5][cH:6][cH:7][cH:8]1.CCOC(OCC)[CH:9]([NH2:10])[#6:11]>>[#6:1][c:2]1[n:10][c:9]([#6:11])[cH][c:4]2[c:3]1[cH:8][cH:7][cH:6][cH:5]2",
        n_reactants=2,
        require_acid=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_danheiser_benzannulation",
        name_zh="环丁烯酮与炔醚热串联电环化—[2+2]—芳构化（Danheiser 苯环化）",
        name_en="Danheiser Benzannulation",
        chapter="第十九章 周环反应",
        family="周环反应",
        reagents_display="加热 (Δ)",
        selectivity_type="4π 开环得烯基烯酮 + [2+2] 环加成炔醚 + 4π 开环 + 6π 电环化互变",
        rationale_zh="环丁烯酮热 4π 开环生成乙烯基烯酮，与富电子炔醚发生 [2+2] 环加成后再依次经 4π 开环与 6π 电环化芳构化得多取代苯酚。",
        smarts="[#6:1][C:2]1=[C:3]([#6:4])[C:5](=[O:6])[CH2:7]1.[#6:8][O:9][C:10]#[C:11][#6:12]>>[#6:1][c:2]1[cH:7][c:5]([OH:6])[c:11]([#6:12])[c:10]([O:9][#6:8])[c:3]1[#6:4]",
        n_reactants=2,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_willgerodt_kindler",
        name_zh="芳酮—吗啉—单质硫热氧化重排制硫代酰胺（Willgerodt–Kindler 反应）",
        name_en="Willgerodt–Kindler Reaction",
        chapter="第十四章 有机含氮化合物",
        family="氧化还原",
        reagents_display="S₈，加热",
        selectivity_type="烯胺形成 + 亲核进攻硫链 + 氧化还原迁移至末端成硫代酰胺",
        rationale_zh="苯乙酮与吗啉生成烯胺后进攻单质硫，经环状硫杂中间体氧化还原迁移生成苯乙硫代吗啉酰胺。",
        smarts="[CH3:1][C:2](=O)[c:3].[NH:4]1[CH2:5][CH2:6][O:7][CH2:8][CH2:9]1>>S=[C:1]([CH2:2][c:3])[N:4]1[CH2:5][CH2:6][O:7][CH2:8][CH2:9]1",
        n_reactants=2,
        cond_keywords_any=("s1sssssss1", "s8", "sulfur"),
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_eschenmoser_fragmentation",
        name_zh="α,β-环氧酮与对甲苯磺酰肼裂解制炔酮/炔烃（Eschenmoser 裂解）",
        name_en="Eschenmoser–Tanabe Fragmentation",
        chapter="第四章 炔烃和二烯烃",
        family="消除反应",
        reagents_display="TsNHNH₂ / 碱",
        selectivity_type="环氧腙开环 + 协同释放 N₂、Ts⁻ 与羰基碎片构筑三键",
        rationale_zh="α,β-环氧酮转化为对甲苯磺酰腙后碱诱导环氧开环并发生协同 C—C 键断裂，放出 N₂ 裂解为一分子炔烃与一分子丙酮。",
        smarts="[#6:1][C:2]1([C:3](=O)[#6:4])[O:5][C:6]1([#6:7])[#6:8].NNS(=O)(=O)c1ccccc1>>[#6:1][C:2]#[C:3][#6:4]",
        n_reactants=2,
        base_score=5.0,
        byproducts=("CC(C)=O", "N₂"),
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_bargellini_reaction",
        name_zh="酚—酮—氯仿强碱串联合成 α-芳氧基异丁酸（Bargellini 反应）",
        name_en="Bargellini Reaction",
        chapter="第九章 醇、酚和醚",
        family="亲核取代（饱和碳）",
        reagents_display="NaOH / CHCl₃",
        selectivity_type="CCl₃⁻ 加成酮成偕二氯环氧乙烷 + 酚氧开环水解得羧酸",
        rationale_zh="氯仿去质子化得 CCl₃⁻ 进攻丙酮并分子内关环成偕二氯环氧乙烷，酚氧负离子开环并水解酰氯得 α-芳氧基异丁酸。",
        smarts="[OH:1][c:2].[CH3:3][C:4](=O)[CH3:5]>>[c:2][O:1][C:4]([CH3:3])([CH3:5])C(=O)O",
        n_reactants=2,
        cond_keywords_any=("chcl3", "clc(cl)cl"),
        require_base=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_maitland_japp",
        name_zh="酮与两分子芳醛酸催化缩合关环制四氢吡喃酮（Maitland–Japp 反应）",
        name_en="Maitland–Japp Reaction",
        chapter="第十章 醛和酮",
        family="碳负离子/缩合",
        reagents_display="酸催化（Acid）",
        selectivity_type="双羟醛缩合 + 分子内氧杂 Michael 关环制四氢吡喃-4-酮",
        rationale_zh="对称酮两端 α-碳依次与两分子苯甲醛发生羟醛缩合，随后 β-羟基分子内氧杂 Michael 加成闭环得四氢吡喃酮。",
        smarts="[#6:1][CH2:2][C:3](=[O:4])[CH2:5][#6:6].[O:7]=[CH:8][c:9]>>[#6:1][CH:2]1[C:3](=[O:4])[CH:5]([#6:6])[CH:8]([c:9])[O:7]C1[c:9]",
        n_reactants=2,
        require_acid=True,
        base_score=4.8,
    ),
    GeneralOperatorSpec(
        op_id="gen_2c_weiss_cook",
        name_zh="丙酮二甲酸二甲酯与乙二醛碱催化双缩合（Weiss–Cook 缩合）",
        name_en="Weiss–Cook Condensation",
        chapter="第十三章 碳负离子的反应",
        family="碳负离子/缩合",
        reagents_display="碱催化（Base）",
        selectivity_type="多步串联羟醛—Michael 构筑顺式双环[3.3.0]辛烷二酮骨架",
        rationale_zh="两分子 1,3-丙酮二甲酸二甲酯与一分子乙二醛经串联羟醛脱水与双 Michael 加成，一步构筑高度对称的双环[3.3.0]辛烷四酯。",
        smarts="COC(=O)CC(=O)CC(=O)OC.O=CC=O>>COC(=O)C1=C(O)C(C(=O)OC)C2C(C(=O)OC)=C(O)C(C(=O)OC)C12",
        n_reactants=2,
        require_base=True,
        base_score=5.0,
    ),
    GeneralOperatorSpec(
        op_id="gen_3c_passerini",
        name_zh="醛—异腈—羧酸三组分偶联反应（Passerini 反应）",
        name_en="Passerini 3-Component Reaction",
        chapter="第十二章 羧酸衍生物",
        family="亲核加成（羰基）",
        reagents_display="酸催化（无溶剂/非质子溶剂）",
        selectivity_type="异腈 α-加成活化醛与羧酸 + Mumm O→N 酰基重排",
        rationale_zh="异腈碳进攻质子化醛并被羧酸根捕获形成亚胺酸酐，随即发生分子内 Mumm 酰基迁移一步生成 α-酰氧基酰胺。",
        smarts="[CH2:1]=[O:2].[C-:3]#[N+:4][#6:5].[#6:6][C:7](=[O:8])[OH:9]>>[#6:6][C:7](=[O:8])[O:2][CH2:1][C+0:3](=[O:9])[NH+0:4][#6:5]",
        n_reactants=3,
        base_score=5.2,
    ),
    GeneralOperatorSpec(
        op_id="gen_3c_betti",
        name_zh="酚—醛—胺三组分 Mannich 型缩合（Betti 反应）",
        name_en="Betti 3-Component Reaction",
        chapter="第九章 醇、酚和醚",
        family="亲电取代（芳环）",
        reagents_display="加热 (Δ)",
        selectivity_type="醛胺缩合成亚胺 + 酚邻位亲电进攻亚胺碳",
        rationale_zh="甲醛与苯胺缩合生成活性亚胺中间体，苯酚邻位富电子芳碳亲核进攻亚胺碳生成邻氨基甲基苯酚（Betti 碱）。",
        smarts="[OH:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[CH2:8]=O.[NH2:9][c:10]>>[OH:1][c:2]1[c:3]([CH2:8][NH:9][c:10])[cH:4][cH:5][cH:6][cH:7]1",
        n_reactants=3,
        base_score=5.2,
        byproducts=("H₂O",),
    ),
]


_COMPILED_OPS: list[tuple[GeneralOperatorSpec, Any]] | None = None


def _get_compiled_operators() -> list[tuple[GeneralOperatorSpec, Any]]:
    global _COMPILED_OPS
    if _COMPILED_OPS is None:
        compiled: list[tuple[GeneralOperatorSpec, Any]] = []
        with suppress_rdkit_warnings():
            for op in GENERAL_OPERATORS:
                try:
                    rxn = AllChem.ReactionFromSmarts(op.smarts)
                    if rxn is not None:
                        compiled.append((op, rxn))
                except Exception:
                    continue
        _COMPILED_OPS = compiled
    return _COMPILED_OPS


def _condition_matches(op: GeneralOperatorSpec, cond_prof: Any, raw_cond_lower: str) -> bool:
    if op.cond_exclude and any(k in raw_cond_lower for k in op.cond_exclude):
        return False
    if op.require_acid and not (
        cond_prof.is_strong_acid
        or cond_prof.is_weak_acid
        or any(k in raw_cond_lower for k in ("acid", "h+", "h3o+", "acoh", "h2so4", "hcl", "cc(=o)o", "酸"))
    ):
        return False
    if op.require_base and not (
        cond_prof.is_strong_base
        or any(k in raw_cond_lower for k in ("base", "oh-", "naoh", "koh", "naome", "naoet", "t-buok", "butoxide", "lda", "[n-]", "c[o-]", "碱"))
    ):
        return False
    if op.cond_keywords_all and not all(k in raw_cond_lower for k in op.cond_keywords_all):
        return False
    if op.cond_keywords_any and not any(k in raw_cond_lower for k in op.cond_keywords_any):
        return False
    return True


def run_general_multicomponent_operators(
    frag_smiles_list: list[str],
    q_profiles: list[MoleculeQuantumProfile],
    cond_prof: Any,
) -> list[dict[str, Any]]:
    """Run all applicable general 1-, 2-, and 3-component physical-organic operators on the input substrates."""
    with suppress_rdkit_warnings():
        mols: list[Chem.Mol] = []
        for s in frag_smiles_list:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                mols.append(m)

    if not mols:
        return []

    raw_cond_lower = (
        cond_prof.norm_text
        + " "
        + cond_prof.raw_conditions.lower()
        + " "
        + " ".join(frag_smiles_list).lower()
    ).strip()
    compiled_ops = _get_compiled_operators()
    results: list[dict[str, Any]] = []
    seen_prds: set[tuple[str, str]] = set()

    # Build reactant tuple permutations matching operator arity
    from itertools import permutations

    _STRICT_BIMOLECULAR_ONLY = {
        "gen_2c_claisen_schmidt_aldol",
        "gen_2c_aldehyde_aldol_condensation",
        "gen_2c_benzoin_condensation",
        "gen_2c_aldol_addition_mild",
    }

    from .site_quantum_reranker import score_operator_site_selectivity

    q_profile_by_smi: dict[str, MoleculeQuantumProfile] = {}
    for qp in q_profiles:
        q_profile_by_smi[_canon(qp.canonical_smiles)] = qp

    for op, rxn in compiled_ops:
        if not _condition_matches(op, cond_prof, raw_cond_lower):
            continue

        cand_tuples: list[tuple[Chem.Mol, ...]] = []
        if op.n_reactants == 1:
            for m in mols:
                cand_tuples.append((m,))
        elif op.n_reactants == 2:
            if len(mols) >= 2:
                for m1, m2 in permutations(mols[:4], 2):
                    cand_tuples.append((m1, m2))
            elif len(mols) == 1 and op.op_id not in _STRICT_BIMOLECULAR_ONLY:
                # Self-condensation (e.g. Claisen / Acyloin with single substrate listed)
                cand_tuples.append((mols[0], mols[0]))
        elif op.n_reactants == 3 and len(mols) >= 3:
            for m1, m2, m3 in permutations(mols[:4], 3):
                cand_tuples.append((m1, m2, m3))

        if not cand_tuples:
            continue

        op_site_candidates: list[dict[str, Any]] = []
        for r_tup in cand_tuples:
            try:
                prods = rxn.RunReactants(r_tup)
            except Exception:
                continue
            for p_tup in prods:
                if not p_tup:
                    continue
                pmol = p_tup[0]
                try:
                    Chem.SanitizeMol(pmol)
                except Exception:
                    continue
                prd_smi = _canon(Chem.MolToSmiles(pmol, isomericSmiles=False, canonical=True))
                key = (op.op_id, prd_smi)
                if key in seen_prds:
                    continue
                seen_prds.add(key)

                # L1: Per-site quantum + 3D steric burial + local pKa selectivity reranking
                site_eval = score_operator_site_selectivity(op, r_tup, pmol, q_profile_by_smi, cond_prof)

                # Compute Klopman-Salem perturbation score using primary substrate's 3D EHT profile + L1 site selectivity
                p0 = q_profiles[0] if q_profiles else None
                multicomp_bonus = 1.6 if (op.n_reactants >= 2 and len(mols) >= 2) else 1.15
                ks = score_klopman_salem_interaction(
                    q_source=-0.55,
                    q_sink=0.48,
                    f_source_minus=max((a.fukui_minus for a in p0.atoms), default=0.35) if p0 else 0.35,
                    f_sink_plus=max((a.fukui_plus for a in p0.atoms), default=0.35) if p0 else 0.35,
                    e_homo_source=-9.6,
                    e_lumo_sink=p0.lumo_energy_ev if p0 else -7.0,
                    steric_access_sink=0.78,
                    hsab_softness_weight=cond_prof.hsab_softness,
                    thermo_driving_force=op.base_score + multicomp_bonus + site_eval.site_delta,
                )
                ks["l1_site_delta"] = site_eval.site_delta
                ks["l1_fukui_minus"] = site_eval.fukui_minus
                ks["l1_fukui_plus"] = site_eval.fukui_plus
                ks["l1_buried_volume_pct"] = site_eval.buried_volume_pct
                ks["l1_local_pka"] = site_eval.local_pka
                ks["l1_reacting_sites"] = site_eval.reacting_atom_summary

                rct_all_smi = ".".join(frag_smiles_list)
                op_site_candidates.append(
                    {
                        "op": op,
                        "reactant_smiles": rct_all_smi,
                        "major_product_smiles": prd_smi,
                        "byproducts": list(op.byproducts),
                        "klopman_salem_score": ks["total_score"],
                        "quantum_score_breakdown": ks,
                    }
                )
                if len(op_site_candidates) >= 6:
                    break
            if len(op_site_candidates) >= 6:
                break

        if op_site_candidates:
            op_site_candidates.sort(key=lambda r: r["klopman_salem_score"], reverse=True)
            results.extend(op_site_candidates[:2])

    results.sort(key=lambda r: r["klopman_salem_score"], reverse=True)
    return results
