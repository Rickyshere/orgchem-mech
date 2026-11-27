"""Lu Tao 9th Edition textbook knowledge base, compound resolver, and mechanism renderer."""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape as _xml_escape
import re
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from ..chem.arrow_infer import infer_arrows_from_mapped_rxn
from ..presets.undergrad_library import UNDERGRAD_PRESETS, get_preset
from ..renderer.svg_composer import (
    _strip_svg_wrapper,
    render_mechanism_svg,
    render_step_panels,
)
from ..schema import MechanismSpec, StepSpec
from ..validator.gates import validate_mechanism


# ---------------------------------------------------------------------------
# 1. Chinese / English Organic Compound Dictionary <-> SMILES
# ---------------------------------------------------------------------------

COMPOUND_LIBRARY: list[tuple[str, str, str, list[str]]] = [
    # (zh_name, en_name, smiles, aliases)
    ("甲烷", "Methane", "C", ["CH4"]),
    ("乙烷", "Ethane", "CC", ["C2H6"]),
    ("丙烷", "Propane", "CCC", ["C3H8"]),
    ("乙烯", "Ethene", "C=C", ["CH2=CH2", "ethylene"]),
    ("丙烯", "Propene", "CC=C", ["propylene", "CH3CH=CH2"]),
    ("1-丁烯", "1-Butene", "CCC=C", ["but-1-ene"]),
    ("2-丁烯", "2-Butene", "CC=CC", ["but-2-ene"]),
    ("异丁烯", "Isobutene", "CC(C)=C", ["2-甲基丙烯", "2-methylpropene"]),
    ("1,3-丁二烯", "1,3-Butadiene", "C=CC=C", ["丁二烯", "butadiene"]),
    ("环己烯", "Cyclohexene", "C1=CCCCC1", ["cyclohexene"]),
    ("环戊二烯", "Cyclopentadiene", "C1=CCC=C1", ["1,3-环戊二烯"]),
    ("乙炔", "Ethyne", "C#C", ["acetylene", "HC#CH"]),
    ("丙炔", "Propyne", "CC#C", ["甲基乙炔"]),
    ("2-丁炔", "2-Butyne", "CC#CC", ["丁-2-炔"]),
    ("苯", "Benzene", "c1ccccc1", ["PhH", "C6H6"]),
    ("甲苯", "Toluene", "Cc1ccccc1", ["PhCH3", "甲基苯"]),
    ("乙苯", "Ethylbenzene", "CCc1ccccc1", ["PhEt"]),
    ("苯乙烯", "Styrene", "C=Cc1ccccc1", ["乙烯基苯"]),
    ("溴苯", "Bromobenzene", "Brc1ccccc1", ["PhBr"]),
    ("氯苯", "Chlorobenzene", "Clc1ccccc1", ["PhCl"]),
    ("硝基苯", "Nitrobenzene", "O=[N+]([O-])c1ccccc1", ["PhNO2"]),
    ("苯磺酸", "Benzenesulfonic acid", "O=S(=O)(O)c1ccccc1", ["PhSO3H"]),
    ("间溴硝基苯", "m-Bromonitrobenzene", "O=[N+]([O-])c1cccc(Br)c1", ["3-溴硝基苯", "1-溴-3-硝基苯"]),
    ("对溴硝基苯", "p-Bromonitrobenzene", "O=[N+]([O-])c1ccc(Br)cc1", ["4-溴硝基苯", "1-溴-4-硝基苯"]),
    ("对硝基氯苯", "p-Chloronitrobenzene", "O=[N+]([O-])c1ccc(Cl)cc1", ["4-硝基氯苯"]),
    ("对硝基甲苯", "p-Nitrotoluene", "Cc1ccc([N+](=O)[O-])cc1", ["4-硝基甲苯"]),
    ("间硝基苯甲酸", "m-Nitrobenzoic acid", "O=C(O)c1cccc([N+](=O)[O-])c1", ["3-硝基苯甲酸"]),
    ("对硝基苯甲酸", "p-Nitrobenzoic acid", "O=C(O)c1ccc([N+](=O)[O-])cc1", ["4-硝基苯甲酸"]),
    ("溴甲烷", "Bromomethane", "CBr", ["甲基溴", "CH3Br"]),
    ("碘甲烷", "Iodomethane", "CI", ["甲基碘", "CH3I"]),
    ("溴乙烷", "Bromoethane", "CCBr", ["乙基溴", "EtBr", "CH3CH2Br"]),
    ("氯乙烷", "Chloroethane", "CCCl", ["EtCl"]),
    ("1-溴丙烷", "1-Bromopropane", "CCCBr", ["正丙基溴", "n-PrBr"]),
    ("2-溴丙烷", "2-Bromopropane", "CC(C)Br", ["异丙基溴", "i-PrBr"]),
    ("1,2-二溴乙烷", "1,2-Dibromoethane", "BrCCBr", ["邻二溴乙烷"]),
    ("1,2-二溴丙烷", "1,2-Dibromopropane", "CC(Br)CBr", []),
    ("叔丁基溴", "tert-Butyl bromide", "CC(C)(C)Br", ["2-溴-2-甲基丙烷", "t-BuBr"]),
    ("氯仿", "Chloroform", "ClC(Cl)Cl", ["三氯甲烷", "CHCl3"]),
    ("苄基溴", "Benzyl bromide", "BrCc1ccccc1", ["溴甲苯", "BnBr"]),
    ("甲醇", "Methanol", "CO", ["CH3OH", "MeOH"]),
    ("乙醇", "Ethanol", "CCO", ["酒精", "CH3CH2OH", "EtOH"]),
    ("1-丙醇", "1-Propanol", "CCCO", ["正丙醇", "n-PrOH"]),
    ("2-丙醇", "2-Propanol", "CC(C)O", ["异丙醇", "i-PrOH"]),
    ("叔丁醇", "tert-Butanol", "CC(C)(C)O", ["2-甲基-2-丙醇", "t-BuOH"]),
    ("环己醇", "Cyclohexanol", "OC1CCCCC1", []),
    ("苯甲醇", "Benzyl alcohol", "OCc1ccccc1", ["苄醇", "BnOH"]),
    ("苯酚", "Phenol", "Oc1ccccc1", ["PhOH"]),
    ("水杨酸", "Salicylic acid", "O=C(O)c1ccccc1O", ["邻羟基苯甲酸"]),
    ("水杨醛", "Salicylaldehyde", "O=Cc1ccccc1O", ["邻羟基苯甲醛"]),
    ("阿司匹林", "Aspirin", "CC(=O)Oc1ccccc1C(=O)O", ["乙酰水杨酸"]),
    ("乙醚", "Diethyl ether", "CCOCC", ["Et2O"]),
    ("甲乙醚", "Ethyl methyl ether", "CCOC", ["甲氧基乙烷"]),
    ("苯甲醚", "Anisole", "COc1ccccc1", ["茴香醚", "PhOMe"]),
    ("环氧乙烷", "Ethylene oxide", "C1CO1", ["氧杂环丙烷"]),
    ("环氧丙烷", "Propylene oxide", "CC1CO1", ["甲基环氧乙烷"]),
    ("甲醛", "Formaldehyde", "C=O", ["HCHO"]),
    ("乙醛", "Acetaldehyde", "CC=O", ["CH3CHO"]),
    ("丙醛", "Propanal", "CCC=O", ["CH3CH2CHO"]),
    ("巴豆醛", "Crotonaldehyde", "CC=CC=O", ["2-丁烯醛", "丁-2-烯醛"]),
    ("苯甲醛", "Benzaldehyde", "O=Cc1ccccc1", ["PhCHO"]),
    ("丙酮", "Acetone", "CC(=O)C", ["CH3COCH3"]),
    ("丁酮", "Butanone", "CCC(=O)C", ["甲乙酮"]),
    ("环己酮", "Cyclohexanone", "O=C1CCCCC1", []),
    ("苯乙酮", "Acetophenone", "CC(=O)c1ccccc1", ["PhCOCH3"]),
    ("甲酸", "Formic acid", "O=CO", ["HCOOH"]),
    ("乙酸", "Acetic acid", "CC(=O)O", ["醋酸", "CH3COOH", "AcOH"]),
    ("丙酸", "Propanoic acid", "CCC(=O)O", ["CH3CH2COOH"]),
    ("苯甲酸", "Benzoic acid", "O=C(O)c1ccccc1", ["PhCOOH"]),
    ("肉桂酸", "Cinnamic acid", "O=C(O)C=Cc1ccccc1", ["3-苯基丙烯酸"]),
    ("乙酰氯", "Acetyl chloride", "CC(=O)Cl", ["CH3COCl", "AcCl"]),
    ("苯甲酰氯", "Benzoyl chloride", "O=C(Cl)c1ccccc1", ["PhCOCl"]),
    ("乙酸酐", "Acetic anhydride", "CC(=O)OC(=O)C", ["醋酐", "Ac2O"]),
    ("乙酸甲酯", "Methyl acetate", "CC(=O)OC", ["CH3COOCH3"]),
    ("乙酸乙酯", "Ethyl acetate", "CC(=O)OCC", ["CH3COOEt", "EtOAc"]),
    ("苯甲酸乙酯", "Ethyl benzoate", "CCOC(=O)c1ccccc1", []),
    ("乙酰胺", "Acetamide", "CC(=O)N", ["CH3CONH2"]),
    ("N-甲基乙酰胺", "N-Methylacetamide", "CC(=O)NC", []),
    ("己内酰胺", "Caprolactam", "O=C1CCCCCN1", ["ε-己内酰胺"]),
    ("ε-己内酯", "epsilon-Caprolactone", "O=C1CCCCCO1", ["己内酯"]),
    ("乙腈", "Acetonitrile", "CC#N", ["CH3CN", "MeCN"]),
    ("丙腈", "Propanenitrile", "CCC#N", ["CH3CH2CN"]),
    ("苯甲腈", "Benzonitrile", "N#Cc1ccccc1", ["PhCN"]),
    ("乙酰乙酸乙酯", "Ethyl acetoacetate", "CCOC(=O)CC(=O)C", ["三乙"]),
    ("丙二酸二乙酯", "Diethyl malonate", "CCOC(=O)CC(=O)OCC", []),
    ("甲胺", "Methylamine", "CN", ["CH3NH2"]),
    ("乙胺", "Ethylamine", "CCN", ["CH3CH2NH2"]),
    ("苯胺", "Aniline", "Nc1ccccc1", ["PhNH2"]),
    ("乙酰苯胺", "Acetanilide", "CC(=O)Nc1ccccc1", []),
    ("对溴苯胺", "p-Bromoaniline", "Nc1ccc(Br)cc1", ["4-溴苯胺"]),
    ("吡啶", "Pyridine", "c1ccncc1", []),
    ("2-氨基吡啶", "2-Aminopyridine", "Nc1ccccn1", []),
    ("吡咯", "Pyrrole", "c1cc[nH]c1", []),
    ("呋喃", "Furan", "c1ccoc1", []),
    ("噻吩", "Thiophene", "c1ccsc1", []),
    ("吲哚", "Indole", "c1ccc2[nH]ccc2c1", []),
    ("喹啉", "Quinoline", "c1ccc2ncccc2c1", []),
    ("甘氨酸", "Glycine", "NCC(=O)O", []),
    ("环己酮肟", "Cyclohexanone oxime", "ON=C1CCCCC1", []),
    ("丙酮肟", "Acetone oxime", "CC(C)=NO", []),
    ("乙二醇", "Ethylene glycol", "OCCO", ["1,2-乙二醇"]),
    ("甘油", "Glycerol", "OCC(O)CO", ["丙三醇", "1,2,3-丙三醇", "glycerin"]),
    ("丙烯醛", "Acrolein", "C=CC=O", ["2-丙烯醛", "烯丙醛"]),
    ("环己烷", "Cyclohexane", "C1CCCCC1", []),
    ("环戊酮", "Cyclopentanone", "O=C1CCCC1", []),
    ("对甲氧基苯甲醛", "p-Methoxybenzaldehyde", "COc1ccc(C=O)cc1", ["茴香醛", "4-甲氧基苯甲醛"]),
    ("苯肼", "Phenylhydrazine", "NNc1ccccc1", []),
    ("丙二酸", "Malonic acid", "O=C(O)CC(=O)O", []),
    ("丁二酸", "Succinic acid", "O=C(O)CCC(=O)O", ["琥珀酸"]),
    ("2-溴乙醇", "2-Bromoethanol", "OCCBr", ["溴代乙醇"]),
    ("2-羟基丙腈", "Lactonitrile", "CC(O)C#N", ["乙醛氰醇"]),
    ("3-羟基丁醛", "3-Hydroxybutanal", "CC(O)CC=O", ["羟醛"]),
    # Extended Lu Tao 9th Ed. synthesis benchmark compounds
    ("异丁烷", "Isobutane", "CC(C)C", ["2-甲基丙烷"]),
    ("3-甲基丁酸", "3-Methylbutanoic acid", "CC(C)CC(=O)O", ["异戊酸"]),
    ("丁酸", "Butanoic acid", "CCCC(=O)O", ["正丁酸"]),
    ("丁醛", "Butanal", "CCCC=O", ["正丁醛"]),
    ("1-丁醇", "1-Butanol", "CCCCO", ["正丁醇"]),
    ("1-溴丁烷", "1-Bromobutane", "CCCCBr", ["正丁基溴"]),
    ("异丁醇", "Isobutanol", "CC(C)CO", ["2-甲基-1-丙醇"]),
    ("2-甲基-2-戊醇", "2-Methylpentan-2-ol", "CCCC(C)(C)O", []),
    ("内消旋-2,3-二溴丁烷", "meso-2,3-Dibromobutane", "C[C@H](Br)[C@H](Br)C", ["meso-2,3-二溴丁烷"]),
    ("内消旋-2,3-丁二醇", "meso-2,3-Butanediol", "C[C@H](O)[C@H](O)C", ["meso-2,3-丁二醇"]),
    ("1,6-己二醇", "1,6-Hexanediol", "OCCCCCCO", []),
    ("1,4-丁二醇", "1,4-Butanediol", "OCCCCO", []),
    ("1,3-二溴丙烷", "1,3-Dibromopropane", "BrCCCBr", []),
    ("戊二酸酐", "Glutaric anhydride", "O=C1CCCC(=O)O1", []),
    ("顺丁烯二酸酐", "Maleic anhydride", "O=C1C=CC(=O)O1", ["马来酸酐"]),
    ("己二酸", "Adipic acid", "O=C(O)CCCCC(=O)O", []),
    ("2-甲基环己酮", "2-Methylcyclohexanone", "CC1CCCCC1=O", []),
    ("2-甲基环戊酮", "2-Methylcyclopentanone", "CC1CCCC1=O", []),
    ("1-甲基环己烯", "1-Methylcyclohexene", "CC1=CCCCC1", []),
    ("环戊-1-烯甲酸", "Cyclopent-1-enecarboxylic acid", "O=C(O)C1=CCCC1", []),
    ("环己烷甲酸", "Cyclohexanecarboxylic acid", "O=C(O)C1CCCCC1", []),
    ("环己烷甲醛", "Cyclohexanecarbaldehyde", "O=CC1CCCCC1", []),
    ("环戊烷甲酸", "Cyclopentanecarboxylic acid", "O=C(O)C1CCCC1", []),
    ("顺-1,2-环己二醇", "cis-1,2-Cyclohexanediol", "O[C@H]1CCCC[C@H]1O", []),
    ("7,7-二氯双环[4.1.0]庚烷", "7,7-Dichloronorcarane", "ClC1(Cl)C2CCCCC21", ["7,7-二氯降蒈烷"]),
    ("双环[2.2.2]辛-5-烯-2,3-二甲酸酐", "Bicyclo[2.2.2]oct-5-ene-2,3-dicarboxylic anhydride", "O=C1OC(=O)C2C1C1CCC2C=C1", []),
    ("萘", "Naphthalene", "c1ccc2ccccc2c1", []),
    ("1,2,3,4-四氢萘", "Tetralin", "c1ccc2c(c1)CCCC2", ["四氢萘"]),
    ("9,10-蒽醌", "9,10-Anthraquinone", "O=C1c2ccccc2C(=O)c2ccccc12", ["蒽醌"]),
    ("1-萘甲酸", "1-Naphthoic acid", "O=C(O)c1cccc2ccccc12", []),
    ("间溴苯甲酸", "m-Bromobenzoic acid", "O=C(O)c1cccc(Br)c1", ["3-溴苯甲酸"]),
    ("对羟基苯甲酸", "p-Hydroxybenzoic acid", "O=C(O)c1ccc(O)cc1", ["4-羟基苯甲酸"]),
    ("邻氨基苯甲酸", "Anthranilic acid", "Nc1ccccc1C(=O)O", ["2-氨基苯甲酸"]),
    ("苯佐卡因", "Benzocaine", "CCOC(=O)c1ccc(N)cc1", ["对氨基苯甲酸乙酯"]),
    ("1,3,5-三溴苯", "1,3,5-Tribromobenzene", "Brc1cc(Br)cc(Br)c1", []),
    ("间溴苯酚", "m-Bromophenol", "Oc1cccc(Br)c1", ["3-溴苯酚"]),
    ("间溴甲苯", "m-Bromotoluene", "Cc1cccc(Br)c1", ["3-溴甲苯"]),
    ("邻溴甲苯", "o-Bromotoluene", "Cc1ccccc1Br", ["2-溴甲苯"]),
    ("对硝基苯胺", "p-Nitroaniline", "Nc1ccc([N+](=O)[O-])cc1", ["4-硝基苯胺"]),
    ("苯乙酸乙酯", "Ethyl phenylacetate", "CCOC(=O)Cc1ccccc1", []),
    ("(E)-1-苯基丙烯", "(E)-1-Phenylpropene", "C/C=C/c1ccccc1", ["反-1-苯基丙烯"]),
    ("2-苯基丙酸", "2-Phenylpropanoic acid", "CC(C(=O)O)c1ccccc1", []),
    ("3-苯基丙酸", "3-Phenylpropanoic acid", "O=C(O)CCc1ccccc1", []),
    ("三苯甲醇", "Triphenylmethanol", "OC(c1ccccc1)(c1ccccc1)c1ccccc1", ["Ph3COH"]),
    ("对乙酰氨基酚", "Paracetamol", "CC(=O)Nc1ccc(O)cc1", ["扑热息痛"]),
    ("非那西丁", "Phenacetin", "CCOc1ccc(NC(C)=O)cc1", []),
    ("香豆素", "Coumarin", "O=c1ccc2ccccc2o1", []),
    ("2-烯丙基苯酚", "2-Allylphenol", "C=CCc1ccccc1O", ["邻烯丙基苯酚"]),
    ("甲硫醇", "Methanethiol", "CS", ["CH3SH"]),
    ("丁基甲基砜", "Butyl methyl sulfone", "CCCCS(C)(=O)=O", []),
    ("巴豆醇", "Crotyl alcohol", "CC=CCO", ["2-丁烯-1-醇"]),
    ("巴豆酸乙酯", "Ethyl crotonate", "CCOC(=O)C=CC", []),
    ("季戊四醇", "Pentaerythritol", "OCC(CO)(CO)CO", []),
    ("2,3-二苯基-2,3-丁二醇", "2,3-Diphenylbutane-2,3-diol", "CC(O)(c1ccccc1)C(C)(O)c1ccccc1", []),
    ("扁桃酸", "Mandelic acid", "O=C(O)C(O)c1ccccc1", ["苯乙醇酸"]),
    ("甲基乙烯基酮", "Methyl vinyl ketone", "C=CC(C)=O", ["MVK"]),
    ("八氢萘酮", "Octalone", "O=C1CCC2=CCCCC2C1", ["4,4a,5,6,7,8-六氢萘-2(3H)-酮"]),
    ("正丙胺", "Propylamine", "CCCN", ["1-丙胺"]),
    ("正戊胺", "Pentylamine", "CCCCCN", ["1-戊胺"]),
    ("丙交酯", "Lactide", "CC1OC(=O)C(C)OC1=O", []),
    ("DL-缬氨酸", "DL-Valine", "CC(C)C(N)C(=O)O", ["缬氨酸"]),
    ("1-十八醇", "1-Octadecanol", "CCCCCCCCCCCCCCCCCCO", ["硬脂醇"]),
    ("2-己酮", "2-Hexanone", "CCCCC(C)=O", []),
    ("2-甲基丁酸", "2-Methylbutanoic acid", "CCC(C)C(=O)O", []),
    ("γ-戊内酯", "gamma-Valerolactone", "CC1CCC(=O)O1", []),
    ("环己-2-烯酮", "Cyclohex-2-enone", "O=C1C=CCCC1", ["环己烯酮"]),
    ("(3-氧代环己基)乙酸", "(3-Oxocyclohexyl)acetic acid", "O=C(O)CC1CCCC(=O)C1", []),
    ("1-茚酮", "1-Indanone", "O=C1CCc2ccccc21", []),
    ("苯丙炔酸", "Phenylpropiolic acid", "O=C(O)C#Cc1ccccc1", []),
    ("甲基橙", "Methyl orange", "CN(C)c1ccc(/N=N/c2ccc(S(=O)(=O)[O-])cc2)cc1", []),
    ("1,2,3,4-四氢咔唑", "1,2,3,4-Tetrahydrocarbazole", "c1ccc2c(c1)[nH]c1c2CCCC1", ["四氢咔唑"]),
    ("2,4,6-三甲基吡啶", "2,4,6-Collidine", "Cc1cc(C)nc(C)c1", ["2,4,6-可力丁"]),
    ("N,N-二甲基-4-戊烯-1-胺", "N,N-Dimethylpent-4-en-1-amine", "C=CCCCN(C)C", []),
    ("3-(四氢呋喃-2-基)丙酸", "3-(Tetrahydrofuran-2-yl)propanoic acid", "O=C(O)CCC1CCCO1", []),
    ("噻吩-2-甲酸乙酯", "Ethyl thiophene-2-carboxylate", "CCOC(=O)c1cccs1", []),
    ("4-羟基偶氮苯", "4-Hydroxyazobenzene", "Oc1ccc(/N=N/c2ccccc2)cc1", []),
    ("D-葡萄糖", "D-Glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", ["葡萄糖"]),
    ("2,3,4,6-四-O-甲基-D-葡萄糖", "2,3,4,6-Tetra-O-methyl-D-glucose", "COC[C@H]1OC(O)[C@H](OC)[C@@H](OC)[C@@H]1OC", []),
    ("蔗糖", "Sucrose", "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", []),
    ("D-葡萄糖酸-δ-内酯", "D-Glucono-delta-lactone", "O=C1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O", []),
    ("丙氨酸", "Alanine", "CC(N)C(=O)O", []),
    ("甘氨酰丙氨酸", "Glycylalanine", "CC(NC(=O)CN)C(=O)O", ["Gly-Ala"]),
    ("内消旋-1,2,3,4-丁烷四甲酸", "meso-1,2,3,4-Butanetetracarboxylic acid", "O=C(O)C[C@H](C(=O)O)[C@H](C(=O)O)CC(=O)O", []),
    ("(2E,4Z,6E)-2,4,6-辛三烯", "(2E,4Z,6E)-Octa-2,4,6-triene", "C/C=C/C=C\\C=C\\C", ["辛三烯"]),
    ("三油酸甘油酯", "Triolein", "CCCCCCCC/C=C\\CCCCCCCC(=O)OCC(COC(=O)CCCCCCC/C=C\\CCCCCCCC)OC(=O)CCCCCCC/C=C\\CCCCCCCC", ["植物油"]),
    ("戊聚糖", "Pentosan (D-Xylose unit)", "OC1COC(O)C(O)C1O", ["玉米芯", "D-木糖", "木糖"]),
    ("7,8-二甲基双环[2.2.2]辛烷-2,3-二甲酸酐", "7,8-Dimethylbicyclo[2.2.2]octane-2,3-dicarboxylic anhydride", "CC1C(C)C2CCC1C1C(=O)OC(=O)C21", ["饱和桥环酸酐"]),
    ("2-甲氧基-1-苯乙醇", "2-Methoxy-1-phenylethanol", "COCC(O)c1ccccc1", ["PhCH(OH)CH2OCH3", "PhCH(OH)CH₂OCH₃"]),
    ("2-甲氧基-2-苯乙醇", "2-Methoxy-2-phenylethanol", "COC(CO)c1ccccc1", ["PhCH(OCH3)CH2OH", "PhCH(OCH₃)CH₂OH"]),
    ("氧化苯乙烯", "Styrene oxide", "C1OC1c1ccccc1", ["苯基环氧乙烷", "styrene oxide"]),
    ("1-甲基-1-溴环己烷", "1-Bromo-1-methylcyclohexane", "CC1(Br)CCCCC1", ["1-溴-1-甲基环己烷"]),
    ("2-溴-1-甲基环己烷", "1-Bromo-2-methylcyclohexane", "CC1CCCCC1Br", ["1-溴-2-甲基环己烷"]),
    ("1,2-二溴-1-甲基环己烷", "1,2-Dibromo-1-methylcyclohexane", "CC1(Br)CCCCC1Br", []),
    ("1-甲基环己醇", "1-Methylcyclohexanol", "CC1(O)CCCCC1", []),
    ("2-甲基环己醇", "2-Methylcyclohexanol", "CC1CCCCC1O", []),
    ("1,2-环氧-1-甲基环己烷", "1-Methylcyclohexene oxide", "CC12CCCCC1O2", []),
    ("3-甲基-1-丁烯", "3-Methyl-1-butene", "CC(C)C=C", ["3-甲基丁-1-烯"]),
    ("2-溴-2-甲基丁烷", "2-Bromo-2-methylbutane", "CCC(C)(C)Br", ["叔戊基溴"]),
    ("2-溴-3-甲基丁烷", "2-Bromo-3-methylbutane", "CC(C)C(C)Br", []),
    ("1-溴-3-甲基丁烷", "1-Bromo-3-methylbutane", "CC(C)CCBr", ["异戊基溴"]),
    ("3-甲基-1-丁醇", "3-Methyl-1-butanol", "CC(C)CCO", ["异戊醇"]),
    ("2-甲基-2-丁醇", "2-Methyl-2-butanol", "CCC(C)(C)O", ["叔戊醇"]),
    ("1-甲氧基-2-丙醇", "1-Methoxy-2-propanol", "COCC(C)O", []),
    ("2-甲氧基-1-丙醇", "2-Methoxy-1-propanol", "COC(C)CO", []),
    ("2-溴丁烷", "2-Bromobutane", "CCC(C)Br", ["仲丁基溴"]),
    ("2-丁醇", "2-Butanol", "CCC(C)O", ["仲丁醇"]),
    ("6-甲基-ε-己内酯", "6-Methyl-epsilon-caprolactone", "CC1CCCCC(=O)O1", ["7-甲基氧杂环庚-2-酮"]),
    ("3-甲基-ε-己内酯", "3-Methyl-epsilon-caprolactone", "CC1CCCCOC1=O", []),
    ("乙酸苯酯", "Phenyl acetate", "CC(=O)Oc1ccccc1", ["PhOAc"]),
    ("苯甲酸甲酯", "Methyl benzoate", "COC(=O)c1ccccc1", ["PhCOOCH3"]),
    ("邻硝基甲苯", "o-Nitrotoluene", "Cc1ccccc1[N+](=O)[O-]", ["2-硝基甲苯"]),
    ("对溴甲苯", "p-Bromotoluene", "Cc1ccc(Br)cc1", ["4-溴甲苯"]),
    ("4-甲基苯乙酮", "4-Methylacetophenone", "CC(=O)c1ccc(C)cc1", ["对甲基苯乙酮"]),
    ("δ-戊内酰胺", "delta-Valerolactone / Piperidin-2-one", "O=C1CCCCN1", ["2-哌啶酮", "戊内酰胺"]),
    ("环戊酮肟", "Cyclopentanone oxime", "ON=C1CCCC1", []),
    ("2-甲基-2-戊烯醛", "2-Methyl-2-pentenal", "CCC=C(C)C=O", []),
    ("3-羟基-2-甲基戊醛", "3-Hydroxy-2-methylpentanal", "CCC(O)C(C)C=O", []),
    ("2-羟基丁腈", "2-Hydroxybutanenitrile", "CCC(O)C#N", ["丙醛氰醇"]),
]

_CANON_TO_ZH: dict[str, str] = {}
_LOOKUP_MAP: dict[str, tuple[str, str]] = {}

for _zh, _en, _smi, _aliases in COMPOUND_LIBRARY:
    _m = Chem.MolFromSmiles(_smi)
    if _m is None:
        continue
    _canon = Chem.MolToSmiles(_m, isomericSmiles=True, canonical=True)
    _CANON_TO_ZH.setdefault(_canon, _zh)
    for _key in [_zh, _en, _smi, _canon, *_aliases]:
        _LOOKUP_MAP[_key.strip().lower()] = (_canon, _zh)


def resolve_compound(query: str) -> tuple[str, str, str] | None:
    """Resolve Chinese name, English name, alias, or SMILES to (canonical_smiles, display_name_zh, formula)."""
    q = query.strip()
    if not q:
        return None

    hit = _LOOKUP_MAP.get(q.lower())
    if hit is not None:
        canon, zh = hit
        mol = Chem.MolFromSmiles(canon)
        formula = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
        return canon, zh, formula

    # Multi-component starting material syntax: "乙烯 + 乙炔" -> "C=C.C#C"
    if " + " in q or "＋" in q:
        parts = [p.strip() for p in re.split(r"\s*\+\s*|＋", q) if p.strip()]
        if len(parts) >= 2:
            resolved_parts = [resolve_compound(p) for p in parts]
            if all(r is not None for r in resolved_parts):
                smis = [r[0] for r in resolved_parts if r is not None]
                zhs = [r[1] for r in resolved_parts if r is not None]
                forms = [r[2] for r in resolved_parts if r is not None]
                return ".".join(smis), " + ".join(zhs), " + ".join(forms)

    # Try parsing directly as SMILES
    mol = Chem.MolFromSmiles(q)
    if mol is not None:
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        zh = _CANON_TO_ZH.get(canon, canon)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        return canon, zh, formula

    # Fuzzy substring match on Chinese / English names
    ql = q.lower()
    for zh, en, smi, aliases in COMPOUND_LIBRARY:
        if ql in zh.lower() or ql in en.lower() or any(ql == a.lower() for a in aliases):
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                canon = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
                return canon, zh, rdMolDescriptors.CalcMolFormula(m)
    return None


def suggest_compounds(query: str, limit: int = 8) -> list[dict[str, str]]:
    """Return autocomplete suggestions matching Chinese/English names or SMILES."""
    q = query.strip().lower()
    results: list[dict[str, str]] = []
    for zh, en, smi, aliases in COMPOUND_LIBRARY:
        if (
            not q
            or q in zh.lower()
            or q in en.lower()
            or q in smi.lower()
            or any(q in a.lower() for a in aliases)
        ):
            results.append({"name_zh": zh, "name_en": en, "smiles": smi})
            if len(results) >= limit:
                break
    return results


def render_molecule_svg(smiles: str, width: int = 240, height: int = 148) -> str:
    """Render a crisp publication-style 2D SVG preview for a single molecule SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    work = Chem.Mol(mol)
    for atom in work.GetAtoms():
        atom.SetAtomMapNum(0)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(work)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.7
    opts.padding = 0.14
    opts.clearBackground = False
    opts.minFontSize = 11
    opts.maxFontSize = 14
    drawer.DrawMolecule(work)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


# ---------------------------------------------------------------------------
# 2. Lu Tao 9th Edition Curriculum Catalog (Chapters 2-19 + Appendix A/B)
# ---------------------------------------------------------------------------

CHAPTER_METADATA: list[dict[str, Any]] = [
    {"chapter_num": 2, "title": "第二章 烷烃", "subtitle": "自由基取代与碳自由基稳定性"},
    {"chapter_num": 3, "title": "第三章 烯烃", "subtitle": "亲电加成、马氏规则、环氧化与硼氢化"},
    {"chapter_num": 4, "title": "第四章 炔烃和二烯烃", "subtitle": "炔烃加成、端炔酸性与共轭 1,4-加成"},
    {"chapter_num": 5, "title": "第五章 脂环烃", "subtitle": "小环开环与卡宾环丙烷化"},
    {"chapter_num": 6, "title": "第六章 对映异构", "subtitle": "立体专一加成与构型翻转"},
    {"chapter_num": 7, "title": "第七章 芳烃", "subtitle": "亲电芳环取代与定位效应"},
    {"chapter_num": 8, "title": "第八章 卤代烃", "subtitle": "SN1/SN2 亲核取代与 E1/E2 消除"},
    {"chapter_num": 9, "title": "第九章 醇、酚和醚", "subtitle": "醇脱水、酚的亲电取代与环氧化物开环"},
    {"chapter_num": 10, "title": "第十章 醛和酮", "subtitle": "亲核加成、缩醛、亚胺、羟醛与命名还原"},
    {"chapter_num": 11, "title": "第十一章 羧酸和取代羧酸", "subtitle": "Fischer 酯化、α-卤代与 β-酮酸脱羧"},
    {"chapter_num": 12, "title": "第十二章 羧酸衍生物", "subtitle": "亲核酰基取代与 Hofmann/Beckmann/BV 重排"},
    {"chapter_num": 13, "title": "第十三章 碳负离子的反应", "subtitle": "Claisen、Dieckmann、Michael 与缩合反应"},
    {"chapter_num": 14, "title": "第十四章 有机含氮化合物", "subtitle": "SNAr、Hinsberg、Hofmann 消除与重氮/卡宾化学"},
    {"chapter_num": 15, "title": "第十五章 杂环化合物", "subtitle": "吡啶与五元杂环取代、Skraup/Fischer/Hantzsch 合成"},
    {"chapter_num": 16, "title": "第十六章 糖类", "subtitle": "成苷、变旋、烯二醇异构与高碘酸断链"},
    {"chapter_num": 17, "title": "第十七章 氨基酸、多肽、蛋白质和核酸", "subtitle": "两性离子、肽键缩合与二硫键交换"},
    {"chapter_num": 19, "title": "第十九章 周环反应", "subtitle": "电环化、Diels-Alder、[2+2] 与 σ-迁移重排"},
]


@dataclass
class CatalogReaction:
    id: str
    code: str  # e.g. "8-01", "12-11"
    chapter_num: int
    chapter_title: str
    family: str  # Appendix A mechanism family
    name_zh: str
    name_en: str
    reagents: str
    summary_zh: str
    key_points: list[str]
    aliases: list[str] = field(default_factory=list)
    preset_id: str | None = None
    mapped_steps: list[tuple[str, str, str, str]] = field(default_factory=list)
    # mapped_steps: list of (step_title_zh, conditions, mapped_rxn, explanation_zh)
    step_explanations_zh: list[str] = field(default_factory=list)
    step_titles_zh: list[str] = field(default_factory=list)
    is_named: bool = False


def _build_catalog() -> list[CatalogReaction]:
    """Build unified Lu Tao 9th Edition catalog combining all 24 multi-step presets + 34 named/core reactions."""
    items: list[CatalogReaction] = [
        # --- Chapter 2 ---
        CatalogReaction(
            id="alkane_radical_chlorination",
            code="2-03",
            chapter_num=2,
            chapter_title="第二章 烷烃",
            family="自由基取代",
            name_zh="烷烃自由基氯化",
            name_en="Free-Radical Chlorination of Alkanes",
            reagents="Cl₂ / hν 或加热",
            summary_zh="典型的自由基链式取代反应，经链引发、链增长与链终止三阶段完成 C—H 键向 C—Cl 键的转化。",
            key_points=["光照使 Cl—Cl 键均裂生成氯自由基（链引发）", "卤代活性 F₂ > Cl₂ > Br₂ > I₂；选择性 3° > 2° > 1° > CH₃", "手性碳处经平面自由基中间体发生外消旋化"],
            aliases=["烷烃卤代", "甲烷氯化", "自由基取代", "光氯化"],
            preset_id="alkane_radical_chlorination",
            step_titles_zh=["链引发：氯气均裂", "链增长 I：氯自由基夺氢", "链增长 II：甲基自由基夺氯"],
            step_explanations_zh=[
                "在紫外光或加热条件下，Cl—Cl 共价键发生均裂（单电子鱼钩箭头），生成两个高活性氯自由基 Cl·。",
                "氯自由基进攻甲烷的 C—H 键，夺取一个氢原子生成 HCl，同时留下平面型的甲基自由基 CH₃·（决速步）。",
                "甲基自由基进攻另一分子 Cl₂，形成目标产物一氯甲烷 CH₃Cl，并再生新的氯自由基维持链式循环。",
            ],
        ),
        # --- Chapter 3 ---
        CatalogReaction(
            id="alkene_bromonium",
            code="3-02",
            chapter_num=3,
            chapter_title="第三章 烯烃",
            family="亲电加成",
            name_zh="烯烃与溴的反式加成（溴鎓离子机理）",
            name_en="Alkene Bromination via Cyclic Bromonium Ion",
            reagents="Br₂ / CCl₄",
            summary_zh="烯烃 π 电子进攻溴分子形成环状三元溴鎓离子，随后溴负离子从背面反式开环，得到立体专一的反式邻二溴代烷。",
            key_points=["经历环状三元溴鎓离子中间体，不发生碳正离子重排", "立体专一的反式加成（anti-addition）", "溴的四氯化碳溶液褪色常用于鉴别碳碳双键"],
            aliases=["烯烃加溴", "溴鎓离子", "反式加成", "bromination"],
            preset_id="alkene_bromonium",
            step_titles_zh=["环状溴鎓离子生成", "溴负离子背面反式开环"],
            step_explanations_zh=[
                "烯烃富电子的 π 键进攻极化的 Br—Br 键，同时溴原子的一对孤对电子回馈配位，协同形成稳定的环状三元溴鎓离子并离去 Br⁻。",
                "溴负离子只能从溴鎓离子三元环的背面发动类似 SN2 的亲核进攻并打开环，因此两个溴原子严格位于双键异侧（反式加成）。",
            ],
        ),
        CatalogReaction(
            id="alkene_hbr_markovnikov",
            code="3-03",
            chapter_num=3,
            chapter_title="第三章 烯烃",
            family="亲电加成",
            name_zh="烯烃与卤化氢的马氏加成",
            name_en="Markovnikov Electrophilic Addition of HBr",
            reagents="干燥 HBr / HCl",
            summary_zh="质子优先加到含氢较多的双键碳上，生成更稳定的高取代度碳正离子，再由卤素负离子捕获。",
            key_points=["遵循马氏规则（Markovnikov 规则）：氢加在含氢较多的不饱和碳上", "本质由碳正离子稳定性决定（3° > 2° > 1° > CH₃⁺）", "若邻位存在支链，可能伴随碳正离子重排"],
            aliases=["马氏加成", "马氏规则", "烯烃加HBr", "亲电加成"],
            preset_id="alkene_hbr_markovnikov",
            step_titles_zh=["质子化生成更稳定的仲碳正离子", "溴负离子亲核捕获碳正离子"],
            step_explanations_zh=[
                "丙烯的 π 键作为亲核试剂进攻 H—Br 质子，氢优先加在末端 CH₂ 上，从而在中间碳形成更稳定的仲碳正离子（受两个甲基超共轭稳定）。",
                "Br⁻ 利用孤对电子快速进攻平面型仲碳正离子的空 p 轨道，生成马氏加成产物 2-溴丙烷。",
            ],
        ),
        CatalogReaction(
            id="carbocation_12_hydride_shift",
            code="3-03b",
            chapter_num=3,
            chapter_title="第三章 烯烃",
            family="重排反应",
            name_zh="碳正离子 1,2-负氢迁移重排",
            name_en="Carbocation Rearrangement via 1,2-Hydride Shift",
            reagents="HBr / 酸催化",
            summary_zh="亲电加成初步生成的仲碳正离子，通过邻位氢带成键电子对（H⁻）的 1,2-迁移重排为更稳定的叔碳正离子。",
            key_points=["驱动力：由较不稳定的 2° 碳正离子转化为更稳定的 3° 碳正离子", "迁移基团携带一对成键电子（负氢 H⁻ 或烷基）转移至相邻缺电子碳", "常导致烯烃亲电加成、SN1 及 E1 反应出现重排主产物"],
            aliases=["碳正离子重排", "1,2-氢迁移", "氢负离子迁移", "Wagner-Meerwein"],
            preset_id="carbocation_12_hydride_shift",
            step_titles_zh=["双键质子化得仲碳正离子", "1,2-负氢迁移生成叔碳正离子", "溴负离子捕获叔碳正离子"],
            step_explanations_zh=[
                "烯烃双键夺取 HBr 的质子，首先在取代度较高的双键碳上形成仲碳正离子。",
                "邻位叔碳上的 C—H 键携带一对电子向缺电子的仲碳正离子发生 1,2-迁移，立刻转化为能量更低的叔碳正离子。",
                "体系中的溴负离子进攻重排后的叔碳正离子，最终得到重排型叔卤代烷产物。",
            ],
        ),
        CatalogReaction(
            id="alkene_radical_hbr",
            code="3-07",
            chapter_num=3,
            chapter_title="第三章 烯烃",
            family="自由基加成",
            name_zh="过氧化物效应（HBr 反马氏自由基加成）",
            name_en="Radical Anti-Markovnikov HBr Addition",
            reagents="HBr / ROOR，光照或加热",
            summary_zh="在过氧化物引发下，溴自由基优先加到末端碳形成更稳定的仲碳自由基，最终得到反马氏取向的伯溴代烷。",
            key_points=["过氧化物效应仅对 HBr 有效（HCl、HI 热力学不利）", "溴自由基进攻末端碳以生成更稳定的 2°/3° 碳自由基", "不经过碳正离子，因此不会发生骨架重排"],
            aliases=["过氧化物效应", "反马氏加成", "自由基加成", "Kharasch"],
            preset_id="alkene_radical_hbr",
            step_titles_zh=["溴自由基进攻末端碳生成仲自由基", "仲自由基从 HBr 夺氢得反马氏产物"],
            step_explanations_zh=[
                "引发阶段生成的溴自由基 Br· 与丙烯末端碳形成 C—Br 键，同时 π 键均裂在中间碳形成更稳定的仲碳自由基。",
                "仲碳自由基从 H—Br 夺取氢原子，得到反马氏产物 1-溴丙烷并再生溴自由基进入下一轮循环。",
            ],
        ),
        CatalogReaction(
            id="lutao_hydroboration",
            code="3-08",
            chapter_num=3,
            chapter_title="第三章 烯烃",
            family="亲电加成",
            name_zh="烯烃硼氢化—氧化（反马氏顺式水合）",
            name_en="Hydroboration–Oxidation of Alkenes",
            reagents="① BH₃·THF  ② H₂O₂ / NaOH",
            summary_zh="经四中心协同顺式硼氢化生成烷基硼，随后在碱性过氧化氢条件下发生硼至氧的 1,2-烷基迁移，得反马氏顺式醇。",
            key_points=["四中心过渡态协同顺式加成（syn-addition），无碳正离子重排", "硼优先接在空间位阻更小的末端碳上，最终羟基位于反马氏位", "氧化迁移步骤保持手性碳构型不变"],
            aliases=["硼氢化", "硼氢化氧化", "反马氏水合", "hydroboration", "BH3"],
            mapped_steps=[
                (
                    "四中心协同顺式硼氢化",
                    "BH₃·THF",
                    "[CH3:1][CH:2]=[CH2:3].[BH3:4]>>[CH3:1][CH2:2][CH2:3][BH2:4]",
                    "BH₃ 缺电子硼原子与烯烃 π 键在四中心过渡态中协同加成：硼接在位阻更小的末端碳，氢加到取代度更高的碳，严格顺式加成且不重排。",
                ),
                (
                    "过氧氢负离子进攻硼原子",
                    "H₂O₂ / OH⁻",
                    "[CH3:1][CH2:2][CH2:3][BH2:4].[O-:5][OH:6]>>[CH3:1][CH2:2][CH2:3][BH2-:4][O:5][OH:6]",
                    "碱性条件下生成的 HOO⁻ 进攻烷基硼的空 p 轨道，形成四配位硼酸根负离子中间体。",
                ),
                (
                    "1,2-烷基由硼向氧迁移（脱去 OH⁻）",
                    "H₂O₂ / OH⁻",
                    "[CH3:1][CH2:2][CH2:3][BH2-:4][O:5][OH:6]>>[CH3:1][CH2:2][CH2:3][O:5][BH2:4].[OH-:6]",
                    "烷基携带成键电子对从硼迁移到相邻氧原子，同时断裂较弱的 O—O 键离去 OH⁻，生成硼酸酯（随后水解得反马氏伯醇）。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_epoxidation",
            code="3-12",
            chapter_num=3,
            chapter_title="第三章 烯烃",
            family="氧化还原",
            name_zh="烯烃过氧酸环氧化（Prilezhaev 反应）",
            name_en="Alkene Epoxidation with Peroxyacid",
            reagents="m-CPBA 或 CH₃COOOH",
            summary_zh="烯烃与过氧酸经“蝴蝶型”协同过渡态一步传递一个亲电氧原子，立体专一地顺式生成环氧化物。",
            key_points=["一步协同机理，无碳正离子中间体，立体专一（顺式烯 → 顺式环氧）", "过氧酸的远端氧具亲电性，富电子（多取代）双键反应更快", "副产物为相应的羧酸"],
            aliases=["环氧化", "过氧酸", "m-CPBA", "epoxidation", "Prilezhaev"],
            mapped_steps=[
                (
                    "协同环氧化（蝴蝶型过渡态）",
                    "CH₃COOOH",
                    "[CH2:1]=[CH2:2].[CH3:3][C:4](=[O:5])[O:6][O:7][H:8]>>[CH2:1]1[CH2:2][O:7]1.[CH3:3][C:4]([O:5][H:8])=[O:6]",
                    "烯烃 π 键进攻过氧酸远端氧并同步断裂弱 O—O 键，同时过氧酸内部完成质子转移释放乙酸，一步顺式构筑三元环氧乙烷环。",
                ),
            ],
        ),
        # --- Chapter 4 ---
        CatalogReaction(
            id="lutao_diene_14",
            code="4-10",
            chapter_num=4,
            chapter_title="第四章 炔烃和二烯烃",
            family="亲电加成",
            name_zh="共轭二烯烃的 1,2- 与 1,4-亲电加成",
            name_en="1,2- and 1,4-Addition to Conjugated Dienes",
            reagents="HBr（低温动力学 / 高温热力学）",
            summary_zh="1,3-丁二烯质子化生成共轭烯丙基碳正离子，正电荷离域在 C2 和 C4 位，高温下优先得热力学更稳定的 1,4-加成产物。",
            key_points=["低温（如 -80 ℃）动力学控制主得 1,2-加成产物", "高温（如 40 ℃）热力学控制主得双键取代度更高的 1,4-加成产物", "关键中间体为共轭稳定的烯丙基碳正离子"],
            aliases=["共轭二烯", "1,4-加成", "1,2-加成", "丁二烯加成", "烯丙基碳正离子"],
            mapped_steps=[
                (
                    "末端双键质子化生成烯丙基碳正离子",
                    "HBr",
                    "[CH2:1]=[CH:2][CH:3]=[CH2:4].[H:5][Br:6]>>[CH2:1]([H:5])[CH+:2][CH:3]=[CH2:4].[Br-:6]",
                    "质子加到 1,3-丁二烯的 1 位碳上，生成可共轭离域的烯丙基碳正离子（正电荷分布在 2 位和 4 位）。",
                ),
                (
                    "溴负离子 1,4-共轭捕获",
                    "40 ℃（热力学控制）",
                    "[CH3:1][CH+:2][CH:3]=[CH2:4].[Br-:5]>>[CH3:1][CH:2]=[CH:3][CH2:4][Br:5]",
                    "Br⁻ 进攻 4 位末端碳并推动双键移至分子内部 2,3-位，得到内烯型热力学最稳定的 1,4-加成产物。",
                ),
            ],
        ),
        # --- Chapter 5 & 14 (Carbene) ---
        CatalogReaction(
            id="lutao_carbene_cyclopropanation",
            code="5-08 / 14-20",
            chapter_num=5,
            chapter_title="第五章 脂环烃",
            family="重氮化学",
            name_zh="二氯卡宾的生成与烯烃环丙烷化",
            name_en="Dichlorocarbene Generation & [2+1] Cyclopropanation",
            reagents="CHCl₃ / KOH（相转移催化）",
            summary_zh="氯仿在强碱作用下先脱质子再 α-消除氯离子生成单线态二氯卡宾 (:CCl₂)，随后与烯烃协同 [2+1] 顺式加成得二氯环丙烷。",
            key_points=["α-消除是卡宾制备的经典路径（强碱拔氢 + 离去 Cl⁻）", "单线态卡宾具六电子缺电子结构（1 对孤对电子 + 1 个空 p 轨道）", "对烯烃呈立体专一的顺式 [2+1] 环加成"],
            aliases=["卡宾", "二氯卡宾", "环丙烷化", "α-消除", "carbene"],
            mapped_steps=[
                (
                    "氯仿 α-脱质子生成三氯甲基负离子",
                    "KOH",
                    "[OH-:1].[H:2][C:3]([Cl:4])([Cl:5])[Cl:6]>>[OH:1][H:2].[C-:3]([Cl:4])([Cl:5])[Cl:6]",
                    "三个强吸电子氯原子使氯仿的 C—H 具有明显酸性，OH⁻ 夺取质子生成三氯甲基碳负离子 CCl₃⁻。",
                ),
                (
                    "α-消除离去氯离子生成单线态二氯卡宾",
                    "α-消除",
                    "[C-:3]([Cl:4])([Cl:5])[Cl:6]>>[C:3]([Cl:4])[Cl:5].[Cl-:6]",
                    "CCl₃⁻ 失去一个氯负离子，生成中性的六电子单线态二氯卡宾 (:CCl₂)。",
                ),
                (
                    "单线态卡宾与烯烃协同 [2+1] 环加成",
                    "顺式立体专一",
                    "[CH2:1]=[CH2:2].[Cl:3][C:4][Cl:5]>>[CH2:1]1[CH2:2][C:4]1([Cl:3])[Cl:5]",
                    "烯烃 π 电子填补卡宾空轨道，同时卡宾孤对电子回馈成键，一步顺式构筑三元二氯环丙烷。",
                ),
            ],
        ),
        # --- Chapter 7 ---
        CatalogReaction(
            id="sear_benzene_bromination",
            code="7-01",
            chapter_num=7,
            chapter_title="第七章 芳烃",
            family="亲电取代（芳环）",
            name_zh="苯的亲电溴代反应（SEAr）",
            name_en="Electrophilic Aromatic Bromination",
            reagents="Br₂ / FeBr₃",
            summary_zh="苯环 π 电子进攻路易斯酸活化的溴亲电体生成芳正离子（σ-络合物），随后脱去质子恢复芳香性。",
            key_points=["亲电芳环取代（SEAr）分两步：进攻成 σ-络合物（慢）+ 脱质子恢复芳香性（快）", "FeBr₃ 极化 Br—Br 键增强其亲电性", "取代反应保留苯环芳香体系，而非发生加成"],
            aliases=["苯的溴代", "芳烃卤代", "亲电取代", "SEAr", "σ-络合物"],
            preset_id="sear_benzene_bromination",
            step_titles_zh=["亲电进攻形成 σ-络合物", "脱质子恢复苯环芳香性"],
            step_explanations_zh=[
                "苯环 π 键进攻高亲电性的溴正离子（由 Br₂/FeBr₃ 活化产生），打破芳香性形成共振稳定的环己二烯基正离子（Wheland σ-络合物）。",
                "碱（Br⁻ / FeBr₄⁻）夺取 sp³ 碳上的质子，C—H 成键电子回流重建 6π 芳香共轭体系，得溴苯。",
            ],
        ),
        CatalogReaction(
            id="sear_benzene_nitration",
            code="7-02",
            chapter_num=7,
            chapter_title="第七章 芳烃",
            family="亲电取代（芳环）",
            name_zh="苯的硝化反应",
            name_en="Electrophilic Aromatic Nitration",
            reagents="浓 HNO₃ + 浓 H₂SO₄，50–60 ℃",
            summary_zh="混酸产生强亲电试剂硝酰正离子 NO₂⁺，进攻苯环形成 σ-络合物，脱质子后得到硝基苯。",
            key_points=["真正亲电试剂为直线型硝酰正离子（NO₂⁺）", "硝基为强钝化、间位定位基，产物不易继续二硝化", "常作为后续还原制苯胺及芳环定位控制的关键第一步"],
            aliases=["硝化", "苯的硝化", "硝基苯", "混酸硝化", "nitration"],
            preset_id="sear_benzene_nitration",
            step_titles_zh=["硝酰正离子进攻苯环", "脱质子恢复芳香性得硝基苯"],
            step_explanations_zh=[
                "苯环 π 电子亲核进攻硝酰正离子 NO₂⁺ 的中心氮原子，推动一条 N=O π 键电子转移至氧，形成带正电荷的 σ-络合物。",
                "硫酸氢根离子或水分子夺去取代位质子，碳氢键电子回归环内恢复芳香性，生成硝基苯。",
            ],
        ),
        CatalogReaction(
            id="lutao_fc_acylation",
            code="7-05",
            chapter_num=7,
            chapter_title="第七章 芳烃",
            family="亲电取代（芳环）",
            name_zh="Friedel–Crafts 酰基化反应",
            name_en="Friedel–Crafts Acylation",
            reagents="RCOCl / 无水 AlCl₃",
            summary_zh="酰氯与无水三氯化铝形成共振稳定的酰基正离子，进攻苯环并脱质子得芳酮，完全避免了碳正离子重排与多取代。",
            key_points=["亲电试剂为酰基正离子 [R—C≡O⁺]，不发生骨架重排", "生成的酰基钝化苯环，反应停留在单酰化阶段", "酰化后配合 Clemmensen 或 Wolff-Kishner 还原是制正烷基苯的首选路线"],
            aliases=["傅克酰基化", "傅-克酰化", "Friedel-Crafts", "酰基化", "芳酮合成"],
            is_named=True,
            mapped_steps=[
                (
                    "酰氯-AlCl₃ 络合物解离生成酰基正离子",
                    "无水 AlCl₃",
                    "[CH3:1][C:2](=[O:3])[Cl+:4][Al-:5]([Cl:6])([Cl:7])[Cl:8]>>[CH3:1][C:2]#[O+:3].[Cl:4][Al-:5]([Cl:6])([Cl:7])[Cl:8]",
                    "羰基氧孤对电子协助推离 Cl—AlCl₃⁻，生成受共振高度稳定的线性酰基正离子 [CH₃—C≡O⁺] 和 AlCl₄⁻。",
                ),
                (
                    "苯环进攻酰基正离子生成 σ-络合物",
                    "SEAr 亲电进攻",
                    "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[CH3:7][C:8]#[O+:9]>>[CH:1]1([C:8](=[O:9])[CH3:7])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1",
                    "苯环 π 电子进攻酰基正离子羰基碳，形成芳正离子 σ-络合物。",
                ),
                (
                    "脱质子恢复芳香性生成苯乙酮",
                    "恢复芳香性",
                    "[CH:1]1([C:8](=[O:9])[CH3:7])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1.[Cl-:10]>>[c:1]1([C:8](=[O:9])[CH3:7])[cH:2][cH:3][cH:4][cH:5][cH:6]1.[ClH:10]",
                    "氯离子夺取质子使环重新芳构化，得到单取代产物苯乙酮。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_fc_alkylation",
            code="7-04",
            chapter_num=7,
            chapter_title="第七章 芳烃",
            family="亲电取代（芳环）",
            name_zh="Friedel–Crafts 烷基化反应",
            name_en="Friedel–Crafts Alkylation",
            reagents="RX / 无水 AlCl₃",
            summary_zh="卤代烷在路易斯酸催化下形成碳正离子亲电体，对苯环发生亲电取代引入烷基。",
            key_points=["经历碳正离子中间体，伯卤代烷（≥3碳）易发生重排", "引入的烷基活化苯环，容易发生多烷基化副反应", "苯环上有强吸电子基（如 —NO₂）时反应不发生"],
            aliases=["傅克烷基化", "傅-克烷基化", "F-C烷基化"],
            is_named=True,
            mapped_steps=[
                (
                    "碳正离子亲电进攻苯环",
                    "RX / AlCl₃",
                    "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[CH3:7][CH+:8][CH3:9]>>[CH:1]1([CH:8]([CH3:7])[CH3:9])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1",
                    "异丙基碳正离子受到苯环 π 电子的亲核进攻，形成 σ-络合物。",
                ),
                (
                    "脱质子恢复芳香性得异丙苯",
                    "脱质子",
                    "[CH:1]1([CH:8]([CH3:7])[CH3:9])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1.[Cl-:10]>>[c:1]1([CH:8]([CH3:7])[CH3:9])[cH:2][cH:3][cH:4][cH:5][cH:6]1.[ClH:10]",
                    "氯负离子夺去质子释放 HCl，芳环恢复共轭得异丙苯。",
                ),
            ],
        ),
        # --- Chapter 8 ---
        CatalogReaction(
            id="sn2_inversion",
            code="8-01a",
            chapter_num=8,
            chapter_title="第八章 卤代烃",
            family="亲核取代（饱和碳）",
            name_zh="双分子亲核取代反应（SN2 · Walden 翻转）",
            name_en="SN2 Bimolecular Nucleophilic Substitution",
            reagents="NaOH / H₂O 或强亲核试剂（极性非质子溶剂）",
            summary_zh="亲核试剂从离去基背面一步协同进攻饱和碳，形成五配位过渡态并伴随构型完全翻转（Walden 翻转）。",
            key_points=["一步协同机理，速率 v = k[RX][Nu⁻]，无碳正离子重排", "底物活性由位阻主导：CH₃X > 1° > 2° >> 3°", "手性中心发生 100% 构型翻转（瓦尔登翻转）"],
            aliases=["SN2", "双分子亲核取代", "瓦尔登翻转", "Walden翻转", "卤代烃水解"],
            preset_id="sn2_inversion",
            step_titles_zh=["亲核试剂背面进攻与离去基协同解离"],
            step_explanations_zh=[
                "氢氧根离子从 C—Br 键的背面 180° 方向发起亲核进攻，同时 C—Br 键异裂离去溴负离子，手性碳如雨伞翻转般发生 Walden 构型翻转。",
            ],
        ),
        CatalogReaction(
            id="sn1_hydrolysis",
            code="8-01b",
            chapter_num=8,
            chapter_title="第八章 卤代烃",
            family="亲核取代（饱和碳）",
            name_zh="单分子亲核取代反应（SN1）",
            name_en="SN1 Unimolecular Solvolysis",
            reagents="H₂O / 极性质子溶剂（3° 卤代烷）",
            summary_zh="叔卤代烷先慢速异裂生成平面型叔碳正离子，随后水分子快速捕获并脱质子得叔醇。",
            key_points=["分步机理，决速步仅与底物浓度有关：v = k[RX]", "底物活性 3° > 烯丙/苄基 > 2° >> 1°", "经平面型碳正离子中间体，手性底物发生外消旋化且易伴随重排"],
            aliases=["SN1", "单分子亲核取代", "叔丁基溴水解", "溶剂解"],
            preset_id="sn1_hydrolysis",
            step_titles_zh=["异裂离去溴离子生成叔碳正离子（决速步）", "水分子亲核捕获叔碳正离子", "脱质子生成叔丁醇"],
            step_explanations_zh=[
                "在极性质子溶剂稳定作用下，叔丁基溴的 C—Br 键缓慢异裂，生成平面 sp² 杂化的叔丁基碳正离子（决速步）。",
                "水分子的氧孤对电子从平面两侧等概率进攻叔碳正离子，生成质子化叔丁醇（钅羊盐）。",
                "另一分子水（或 Br⁻）夺取钅羊盐质子，得到中性产物叔丁醇。",
            ],
        ),
        CatalogReaction(
            id="lutao_williamson",
            code="8-02",
            chapter_num=8,
            chapter_title="第八章 卤代烃",
            family="亲核取代（饱和碳）",
            name_zh="Williamson 醚合成（卤代烷醇解）",
            name_en="Williamson Ether Synthesis",
            reagents="RONa + R′X（1° 卤代烷）",
            summary_zh="醇钠或酚钠作为强亲核试剂与伯卤代烷发生 SN2 取代反应，是制备不对称醚的经典方法。",
            key_points=["必须选用空间位阻小的伯卤代烷（1° RX），若用 3° RX 则主要走 E2 消除得烯烃", "醇钠可来自位阻较大的叔醇，与伯卤代烷搭配制备叔丁基醚"],
            aliases=["威廉姆逊", "Williamson", "制醚", "卤代烷醇解"],
            is_named=True,
            mapped_steps=[
                (
                    "烷氧负离子对伯卤代烷的 SN2 背面进攻",
                    "SN2",
                    "[CH3:1][O-:2].[CH3:3][CH2:4][Br:5]>>[CH3:1][O:2][CH2:4][CH3:3].[Br-:5]",
                    "甲氧负离子从溴乙烷 α-碳的背面发动亲核进攻并推离 Br⁻，一步高产率生成甲乙醚。",
                ),
            ],
        ),
        CatalogReaction(
            id="e2_elimination",
            code="8-06",
            chapter_num=8,
            chapter_title="第八章 卤代烃",
            family="消除反应",
            name_zh="双分子消除反应（E2 · Saytzeff 规则）",
            name_en="E2 Concerted Beta-Elimination",
            reagents="KOH / 乙醇，加热",
            summary_zh="强碱夺取 β-质子、形成碳碳双键与离去卤素负离子一步协同完成，优先生成双键取代基较多的 Saytzeff 烯烃。",
            key_points=["严格要求 β-H 与离去基 X 处于反式共平面（anti-periplanar）构象", "通常遵循 Saytzeff 规则（扎伊采夫规则）：得取代度更高、更稳定的烯烃", "使用大位阻碱（如 t-BuOK）时可转向反 Saytzeff 端烯"],
            aliases=["E2", "双分子消除", "脱卤化氢", "扎伊采夫", "Saytzeff"],
            preset_id="e2_elimination",
            step_titles_zh=["强碱夺取反式 β-H 协同消除成烯"],
            step_explanations_zh=[
                "强碱夺取与离去基处于反式共平面的 β-H，C—H 键电子立即倾入形成 C=C π 键，同时推动 C—Br 键异裂离去 Br⁻。",
            ],
        ),
        CatalogReaction(
            id="e1_elimination",
            code="8-06b",
            chapter_num=8,
            chapter_title="第八章 卤代烃",
            family="消除反应",
            name_zh="单分子消除反应（E1）",
            name_en="E1 Stepwise Carbocation Elimination",
            reagents="弱碱 / 极性质子溶剂，加热",
            summary_zh="底物先慢速离解为碳正离子，再由弱碱脱去 β-质子生成取代度更高的烯烃，常与 SN1 竞争伴生。",
            key_points=["分两步进行，速率仅取决于底物浓度 v = k[RX]", "经碳正离子中间体，可伴随骨架重排", "主产物遵循 Saytzeff 规则"],
            aliases=["E1", "单分子消除"],
            preset_id="e1_elimination",
            step_titles_zh=["异裂生成碳正离子（决速步）", "弱碱脱去 β-质子成双键"],
            step_explanations_zh=[
                "叔卤代烷 C—Br 键缓慢异裂生成稳定的叔碳正离子。",
                "弱碱夺去邻位 β-质子，C—H 键电子转化为 C=C π 键形成烯烃。",
            ],
        ),
        # --- Chapter 9 ---
        CatalogReaction(
            id="alcohol_acid_dehydration",
            code="9-06",
            chapter_num=9,
            chapter_title="第九章 醇、酚和醚",
            family="消除反应",
            name_zh="醇的酸催化分子内脱水成烯",
            name_en="Acid-Catalyzed Alcohol Dehydration",
            reagents="浓 H₂SO₄，170 ℃（或 Al₂O₃ 加热）",
            summary_zh="醇羟基先质子化转化为优良离去基 H₂O，离去得碳正离子后脱去 β-质子成烯烃。",
            key_points=["羟基本身难离去，酸催化质子化使其变成易离去的 H₂O", "脱水难易：3° > 2° > 1°；仲、伯醇易发生碳正离子重排", "温度是反应开关：170 ℃ 分子内脱水得烯，140 ℃ 分子间脱水得醚"],
            aliases=["醇脱水", "乙醇脱水", "酸催化脱水", "分子内脱水"],
            preset_id="alcohol_acid_dehydration",
            step_titles_zh=["醇羟基质子化", "离去水分子生成碳正离子", "脱去 β-质子生成烯烃"],
            step_explanations_zh=[
                "强酸使醇羟基质子化，把极差的离去基 —OH 转化为优良离去基 —OH₂⁺。",
                "C—O 键异裂脱去中性水分子，形成碳正离子中间体。",
                "体系中的弱碱夺去 β-质子，电子回流形成 C=C 双键并再生酸催化剂 H⁺。",
            ],
        ),
        CatalogReaction(
            id="lutao_kolbe_schmitt",
            code="9-18",
            chapter_num=9,
            chapter_title="第九章 醇、酚和醚",
            family="亲电取代（芳环）",
            name_zh="Kolbe–Schmitt 反应（酚钠邻位羧基化）",
            name_en="Kolbe–Schmitt Carboxylation",
            reagents="苯酚钠 + CO₂，125–150 ℃，加压，后酸化",
            summary_zh="高活性的苯氧负离子以邻位 π 电子亲核进攻弱亲电体二氧化碳，经质子转移重芳构化得到水杨酸盐。",
            key_points=["苯酚需先转为苯酚钠（—O⁻ 给电子能力远强于 —OH）才能与弱亲电体 CO₂ 反应", "Na⁺ 螯合导向使羧基高选择性进入邻位（生成水杨酸，阿司匹林原料）"],
            aliases=["科尔贝施密特", "科尔贝-施密特", "Kolbe-Schmitt", "水杨酸合成", "苯酚钠和CO2"],
            is_named=True,
            mapped_steps=[
                (
                    "苯氧负离子邻位进攻二氧化碳",
                    "CO₂，125–150 ℃",
                    "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[O:8]=[C:9]=[O:10]>>[O:1]=[C:2]1[CH:3]([C:9](=[O:8])[O-:10])[CH:4]=[CH:5][CH:6]=[CH:7]1",
                    "氧负离子孤对电子回推形成 C=O，同步推动邻位环 π 电子进攻 CO₂ 中心碳原子，生成非芳香性的环己二烯酮羧酸根中间体。",
                ),
                (
                    "质子转移重芳构化得水杨酸根",
                    "互变异构",
                    "[O:1]=[C:2]1[CH:3]([C:9](=[O:8])[O-:10])[CH:4]=[CH:5][CH:6]=[CH:7]1>>[OH:1][c:2]1[c:3]([C:9](=[O:8])[O-:10])[cH:4][cH:5][cH:6][cH:7]1",
                    "邻位 sp³ 碳上的氢转移至羰基氧，环内双键重新共轭恢复苯环芳香性，得到水杨酸根（酸化即得水杨酸）。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_reimer_tiemann",
            code="9-19",
            chapter_num=9,
            chapter_title="第九章 醇、酚和醚",
            family="重氮化学",
            name_zh="Reimer–Tiemann 反应（酚邻位甲酰化）",
            name_en="Reimer–Tiemann Formylation",
            reagents="CHCl₃ / NaOH，加热，后酸化",
            summary_zh="氯仿在强碱中生成缺电子二氯卡宾 (:CCl₂)，受苯氧负离子邻位进攻并经重芳构化与水解得水杨醛。",
            key_points=["亲电试剂为单线态二氯卡宾 :CCl₂", "主要在酚羟基的邻位引入甲酰基（—CHO），合成水杨醛"],
            aliases=["雷默梯曼", "Reimer-Tiemann", "水杨醛合成", "邻位甲酰化"],
            is_named=True,
            mapped_steps=[
                (
                    "苯氧负离子邻位进攻二氯卡宾",
                    "CHCl₃ / NaOH",
                    "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[Cl:8][C:9][Cl:10]>>[O:1]=[C:2]1[CH:3]([C-:9]([Cl:8])[Cl:10])[CH:4]=[CH:5][CH:6]=[CH:7]1",
                    "强给电子的苯氧负离子推动邻位 π 电子填补二氯卡宾空轨道，形成二氯甲基碳负离子环己二烯酮中间体。",
                ),
                (
                    "分子内质子转移恢复芳香性",
                    "NaOH / H₂O",
                    "[O:1]=[C:2]1[CH:3]([C-:9]([Cl:8])[Cl:10])[CH:4]=[CH:5][CH:6]=[CH:7]1>>[O-:1][c:2]1[c:3]([CH:9]([Cl:8])[Cl:10])[cH:4][cH:5][cH:6][cH:7]1",
                    "碳负离子夺取邻位质子使苯环重芳构化，得到邻二氯甲基苯酚钠（随后经碱性水解与脱水即生成水杨醛）。",
                ),
            ],
        ),
        CatalogReaction(
            id="epoxide_base_opening",
            code="9-22",
            chapter_num=9,
            chapter_title="第九章 醇、酚和醚",
            family="亲核取代（饱和碳）",
            name_zh="环氧化合物的碱性开环反应",
            name_en="Base-Catalyzed Epoxide Ring Opening",
            reagents="NaOH 或 NaOR / ROH",
            summary_zh="在碱性条件下，强亲核试剂经 SN2 机理优先进攻空间位阻较小（取代较少）的环氧碳原子实现反式开环。",
            key_points=["碱性开环由空间位阻主导：亲核试剂进攻取代较少的碳", "与酸性开环（电子效应主导，进攻取代较多的碳）取向正好相反", "三元环角张力大，开环动力学极快"],
            aliases=["环氧化物开环", "环氧碱性开环", "epoxide opening"],
            preset_id="epoxide_base_opening",
            step_titles_zh=["烷氧负离子进攻位阻较小碳开环", "醇氧负离子质子化得 β-烷氧基醇"],
            step_explanations_zh=[
                "强亲核性的烷氧负离子从背面进攻环氧环上空间位阻较小的末端碳，迅速释放三元环张力形成醇氧负离子。",
                "开环所得醇氧负离子从溶剂醇分子夺取质子，得到最终的开环醇产物。",
            ],
        ),
        # --- Chapter 10 ---
        CatalogReaction(
            id="hemiacetal_acid_catalyzed",
            code="10-03",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="亲核加成（羰基）",
            name_zh="酸催化半缩醛生成",
            name_en="Acid-Catalyzed Hemiacetal Formation",
            reagents="无水醇 / 干燥 HCl（催化量）",
            summary_zh="羰基氧质子化显著增强羰基碳的亲电性，使弱亲核性的醇分子得以加成并脱质子生成半缩醛（继续反应可得缩醛）。",
            key_points=["缩醛对碱与氧化剂稳定、在稀酸中可逆水解，是极佳的羰基保护基", "酸催化第一步必先质子化羰基氧，降低 LUMO 能级"],
            aliases=["半缩醛", "缩醛", "羰基保护", "hemiacetal", "acetal"],
            preset_id="hemiacetal_acid_catalyzed",
            step_titles_zh=["羰基氧质子化活化", "醇分子亲核进攻羰基碳", "脱质子生成中性半缩醛"],
            step_explanations_zh=[
                "酸催化剂先质子化醛羰基氧，显著增加羰基碳的正电性与亲电活性。",
                "中性醇分子利用氧孤对电子进攻被活化的羰基碳，推动 C=O π 键电子回到氧原子上。",
                "脱去钅羊盐质子再生酸催化剂，得到半缩醛。",
            ],
        ),
        CatalogReaction(
            id="imine_formation",
            code="10-04",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="亲核加成（羰基）",
            name_zh="醛酮与伯胺生成亚胺（Schiff 碱）",
            name_en="Imine Formation (Schiff Base)",
            reagents="RNH₂ / 弱酸催化（pH 4–5）",
            summary_zh="伯胺对羰基发生亲核加成生成半缩胺醇中间体，经质子转移与脱水消除得到碳氮双键亚胺。",
            key_points=["最佳反应条件为弱酸性（pH ≈ 4.5）：过酸使胺完全质子化失去亲核性，过碱则难以脱水", "与羟胺得肟、与肼得腙，遵循同一加成—消除机理"],
            aliases=["亚胺", "席夫碱", "Schiff碱", "肟", "腙", "imine"],
            preset_id="imine_formation",
            step_titles_zh=["伯胺亲核加成羰基", "质子转移得中性半缩胺醇", "羟基质子化", "氮孤对电子推离水分子成亚胺正离子", "脱质子生成亚胺"],
            step_explanations_zh=[
                "伯胺氮的孤对电子亲核进攻醛羰基碳，生成偶极四面体中间体。",
                "质子由铵氮转移至氧负离子，生成中性的半缩胺醇（carbinolamine）中间体。",
                "酸催化质子化半缩胺醇的羟基，将其转化为易离去的 —OH₂⁺。",
                "氮原子孤对电子推入形成 C=N⁺ 双键，同时挤出中性水分子，得到质子化亚胺离子。",
                "脱去氮上质子再生催化剂，得到最终亚胺产物。",
            ],
        ),
        CatalogReaction(
            id="carbonyl_hydride_reduction",
            code="10-07",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="氧化还原",
            name_zh="硼氢化钠（NaBH₄）还原羰基为醇",
            name_en="Ketone/Aldehyde Reduction by NaBH4",
            reagents="① NaBH₄ / MeOH  ② H₂O / H⁺",
            summary_zh="硼氢负离子向缺电子羰基碳传递一个负氢离子（H⁻），随后质子化生成醇；化学选择性高。",
            key_points=["NaBH₄ 温和且选择性高，可只还原醛酮而不影响酯、酰胺及孤立 C=C 双键", "本质为负氢离子对极化 C=O 键的亲核加成"],
            aliases=["硼氢化钠还原", "NaBH4", "羰基还原", "氢化物还原"],
            preset_id="carbonyl_hydride_reduction",
            step_titles_zh=["负氢离子亲核进攻羰基碳", "烷氧负离子质子化得醇"],
            step_explanations_zh=[
                "BH₄⁻ 的 B—H 键携带成键电子对（负氢）亲核进攻羰基碳，打开 C=O π 键形成醇氧负离子。",
                "醇氧负离子从质子溶剂夺取质子，生成相应的仲醇（或伯醇）。",
            ],
        ),
        CatalogReaction(
            id="lutao_wittig",
            code="10-08",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="亲核加成（羰基）",
            name_zh="Wittig 反应（磷叶立德制烯烃）",
            name_en="Wittig Olefination",
            reagents="Ph₃P⁺—C⁻HR（磷叶立德）",
            summary_zh="磷叶立德碳负离子亲核进攻醛酮羰基，关环生成四元氧杂磷杂环丁烷，随后经 [2+2] 环裂解定量生成位置专一的烯烃与三苯基氧膦。",
            key_points=["双键位置严格锁定在原 C=O 处，绝不发生异构化或重排", "强大热力学驱动力来自极强的 P=O 双键生成", "不稳定叶立德主得 Z-烯烃，稳定叶立德主得 E-烯烃"],
            aliases=["维蒂希", "Wittig", "磷叶立德", "氧杂磷杂环丁烷"],
            is_named=True,
            mapped_steps=[
                (
                    "磷叶立德亲核进攻醛羰基生成甜菜碱",
                    "亲核加成",
                    "[CH3:1][P+:2]([CH3:3])([CH3:4])[CH2-:5].[CH3:6][CH:7]=[O:8]>>[CH3:1][P+:2]([CH3:3])([CH3:4])[CH2:5][CH:7]([O-:8])[CH3:6]",
                    "叶立德带负电荷的碳原子亲核进攻醛羰基碳，形成偶极中间体（betaine）。",
                ),
                (
                    "氧负离子关环形成四元氧杂磷杂环丁烷",
                    "成环",
                    "[CH3:1][P+:2]([CH3:3])([CH3:4])[CH2:5][CH:7]([O-:8])[CH3:6]>>[CH3:1][P:2]1([CH3:3])([CH3:4])[CH2:5][CH:7]([CH3:6])[O:8]1",
                    "氧负离子进攻亲氧的带正电磷原子，闭合形成四元环氧杂磷杂环丁烷（oxaphosphetane）。",
                ),
                (
                    "[2+2] 协同裂解生成烯烃与氧膦",
                    "顺式消除",
                    "[CH3:1][P:2]1([CH3:3])([CH3:4])[CH2:5][CH:7]([CH3:6])[O:8]1>>[CH3:1][P:2]([CH3:3])([CH3:4])=[O:8].[CH2:5]=[CH:7][CH3:6]",
                    "四元环发生顺式 [2+2] 环反转，形成极稳定的 P=O 键与位置专一的 C=C 烯烃。",
                ),
            ],
        ),
        CatalogReaction(
            id="aldol_condensation",
            code="10-10",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="碳负离子/缩合",
            name_zh="羟醛缩合反应（Aldol 加成与脱水）",
            name_en="Base-Catalyzed Aldol Condensation",
            reagents="稀 NaOH（室温加成 / 加热脱水）",
            summary_zh="含 α-H 的醛在稀碱作用下生成烯醇负离子，对另一分子醛发生亲核加成得 β-羟基醛，受热经 E1cb 脱水生成 α,β-不饱和醛。",
            key_points=["要求亲核组分至少含有一个 α-H", "是构筑新 C—C 键增长碳链的核心反应之一", "脱水步经 E1cb 机理：先脱 α-H 成烯醇负离子，再消除 OH⁻ 形成共轭双键"],
            aliases=["羟醛缩合", "Aldol", "醇醛缩合", "巴豆醛"],
            preset_id="aldol_condensation",
            is_named=True,
            step_titles_zh=["碱夺取 α-H 生成烯醇负离子", "烯醇负离子亲核进攻第二分子醛", "质子化得 β-羟基醛", "再次脱去 α-H（E1cb 第一步）", "消除氢氧根得 α,β-不饱和醛"],
            step_explanations_zh=[
                "氢氧根离子夺取乙醛的酸性 α-H，生成共振稳定的烯醇负离子。",
                "烯醇负离子的 α-碳作为亲核中心进攻另一分子乙醛的羰基碳，形成新的 C—C 键。",
                "烷氧负离子从水分子夺取质子，得到羟醛加成产物 3-羟基丁醛。",
                "加热时碱再次夺去 β-羟基醛残留的酸性 α-H，生成共轭烯醇负离子。",
                "负离子电子回推并挤出 OH⁻，生成高度共轭稳定的 α,β-不饱和醛（巴豆醛）。",
            ],
        ),
        CatalogReaction(
            id="lutao_benzoin",
            code="10-11",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="碳负离子/缩合",
            name_zh="安息香缩合反应（氰基极性翻转）",
            name_en="Benzoin Condensation",
            reagents="芳香醛 + NaCN / 乙醇-水（或维生素 B₁）",
            summary_zh="CN⁻ 对苯甲醛加成后通过强吸电子效应实现羰基碳“极性翻转（Umpolung）”，进攻另一分子苯甲醛并离去 CN⁻ 得 α-羟基酮。",
            key_points=["CN⁻ 兼具三大角色：优良亲核试剂、强吸电子稳定碳负离子基团、优良离去基", "经典的极性翻转（Umpolung）反应，无需 α-H 即可缩合"],
            aliases=["安息香缩合", "Benzoin", "极性翻转", "Umpolung"],
            is_named=True,
            mapped_steps=[
                (
                    "氰负离子亲核加成至苯甲醛",
                    "NaCN",
                    "[C-:1]#[N:2].[cH:3]1[cH:4][cH:5][c:6]([CH:9]=[O:10])[cH:7][cH:8]1>>[cH:3]1[cH:4][cH:5][c:6]([CH:9]([C:1]#[N:2])[O-:10])[cH:7][cH:8]1",
                    "CN⁻ 亲核进攻苯甲醛羰基碳，生成氰醇氧负离子中间体。",
                ),
                (
                    "极性翻转碳负离子进攻第二分子苯甲醛",
                    "Umpolung C—C 成键",
                    "[cH:3]1[cH:4][cH:5][c:6]([C-:9]([C:1]#[N:2])[OH:10])[cH:7][cH:8]1.[CH:11](=[O:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2>>[cH:3]1[cH:4][cH:5][c:6]([C:9]([C:1]#[N:2])([OH:10])[CH:11]([O-:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2)[cH:7][cH:8]1",
                    "质子转移后形成的 α-氰基碳负离子（受氰基与苯环双共轭稳定）反向进攻第二分子苯甲醛，实现 C—C 偶联。",
                ),
                (
                    "离去 CN⁻ 再生催化剂得安息香",
                    "消除 CN⁻",
                    "[cH:3]1[cH:4][cH:5][c:6]([C:9]([C:1]#[N:2])([O-:10])[CH:11]([OH:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2)[cH:7][cH:8]1>>[C-:1]#[N:2].[cH:3]1[cH:4][cH:5][c:6]([C:9](=[O:10])[CH:11]([OH:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2)[cH:7][cH:8]1",
                    "经质子交换后氧负离子回推形成 C=O 双键并离去催化剂 CN⁻，得到安息香（α-羟基苯乙酮）。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_wolff_kishner",
            code="10-18",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="氧化还原",
            name_zh="Wolff–Kishner–黄鸣龙还原",
            name_en="Wolff–Kishner Reduction",
            reagents="NH₂NH₂ / KOH / 二甘醇，200 ℃",
            summary_zh="醛酮先转化为腙，在高温强碱下经反复去质子/异构化转化为烷基偶氮负离子，放氮气 N₂ 得碳负离子并质子化为亚甲基。",
            key_points=["强碱性条件将 C=O 彻底还原为 CH₂，与酸性 Clemmensen 还原完美互补", "适用于分子中含有酸敏感基团（如缩醛、羟基）的底物", "放氮气 N₂ 是不可逆的热力学驱动力"],
            aliases=["沃尔夫凯惜纳", "沃尔夫-凯惜纳", "黄鸣龙", "Wolff-Kishner"],
            is_named=True,
            mapped_steps=[
                (
                    "烷基二氮烯强碱脱质子",
                    "KOH，200 ℃",
                    "[CH3:1][CH2:2][N:3]=[NH:4].[OH-:5]>>[CH3:1][CH2:2][N:3]=[N-:4].[OH2:5]",
                    "由腙互变异构得到的烷基二氮烯末端 N—H 在高温强碱下被夺取质子，生成偶氮负离子。",
                ),
                (
                    "放出氮气 N₂ 生成碳负离子",
                    "脱氮气",
                    "[CH3:1][CH2:2][N:3]=[N-:4]>>[CH3:1][CH2-:2].[N:3]#[N:4]",
                    "偶氮负离子电子推入形成极稳定的 N≡N 三键，同时断裂 C—N 键放出氮气并留下碳负离子（随即从溶剂夺取质子得烷烃）。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_cannizzaro",
            code="10-20",
            chapter_num=10,
            chapter_title="第十章 醛和酮",
            family="氧化还原",
            name_zh="Cannizzaro 歧化反应",
            name_en="Cannizzaro Disproportionation",
            reagents="浓 NaOH（50%），无 α-H 的醛",
            summary_zh="不含 α-H 的醛在浓碱中发生分子间负氢转移歧化：一分子被氧化成羧酸盐，另一分子被还原成伯醇。",
            key_points=["仅适用于不含 α-H 的醛（如甲醛、苯甲醛、三甲基乙醛）", "决速步为四面体负离子向另一分子醛的分子间负氢（H⁻）转移", "交叉 Cannizzaro 中甲醛更易加成 OH⁻，总是作为还原剂被氧化为甲酸盐"],
            aliases=["康尼查罗", "Cannizzaro", "歧化反应", "无α-H醛"],
            is_named=True,
            mapped_steps=[
                (
                    "氢氧根亲核加成至醛羰基",
                    "浓 NaOH",
                    "[OH-:1].[CH2:2]=[O:3]>>[OH:1][CH2:2][O-:3]",
                    "氢氧根离子进攻无 α-H 的甲醛羰基碳，生成四面体烷氧负离子中间体。",
                ),
                (
                    "分子间负氢离子转移（歧化决速步）",
                    "H⁻ 转移",
                    "[OH:1][CH2:2][O-:3].[CH2:4]=[O:5]>>[OH:1][CH:2]=[O:3].[CH3:4][O-:5]",
                    "四面体氧负离子回推形成 C=O 双键，同时推动 C—H 键携带一对电子（负氢）进攻第二分子醛，一步完成氧化（得甲酸）与还原（得甲氧负离子）。",
                ),
            ],
        ),
        CatalogReaction(
            id="michael_14_addition",
            code="10-22 / 13-13",
            chapter_num=13,
            chapter_title="第十三章 碳负离子的反应",
            family="碳负离子/缩合",
            name_zh="Michael 1,4-共轭加成反应",
            name_en="Michael 1,4-Conjugate Addition",
            reagents="活性亚甲基碳负离子 + α,β-不饱和羰基，碱催化",
            summary_zh="共振稳定的软碳负离子优先进攻 α,β-不饱和羰基的 β-碳形成共轭烯醇负离子，质子化后得 1,5-二羰基化合物。",
            key_points=["弱/软亲核试剂（双羰基碳负离子、胺、硫醇）倾向 1,4-共轭加成", "产物为 1,5-二羰基结构，常与分子内羟醛缩合串联成 Robinson 环化"],
            aliases=["迈克尔加成", "Michael", "1,4-共轭加成", "共轭加成"],
            preset_id="michael_14_addition",
            is_named=True,
            step_titles_zh=["稳定碳负离子进攻 β-不饱和碳", "烯醇负离子质子化得 1,5-二羰基产物"],
            step_explanations_zh=[
                "软亲核试剂烯醇负离子进攻 α,β-不饱和羰基化合物的共轭 β-碳，推动电子依次移向羰基氧，形成新的共振稳定烯醇负离子。",
                "体系质子化烯醇负离子的 α-碳（经烯醇互变），最终生成 1,5-二羰基共轭加成产物。",
            ],
        ),
        # --- Chapter 11 ---
        CatalogReaction(
            id="fischer_esterification",
            code="11-04",
            chapter_num=11,
            chapter_title="第十一章 羧酸和取代羧酸",
            family="亲核取代（酰基碳）",
            name_zh="Fischer 酸催化酯化反应",
            name_en="Fischer Acid-Catalyzed Esterification",
            reagents="RCOOH + R′OH / 浓 H₂SO₄，加热回流",
            summary_zh="典型的酸催化亲核酰基加成—消除可逆反应，同位素 ¹⁸O 标记证明断裂的是羧酸的酰氧键与醇的氢氧键。",
            key_points=["遵循“酸脱羟基醇脱氢”（酰氧键断裂）机理", "反应可逆，工业与实验常通过过量醇或共沸分水提高产率", "空间位阻越大，酯化速率越慢"],
            aliases=["酯化", "费歇尔酯化", "Fischer", "羧酸酯化"],
            preset_id="fischer_esterification",
            is_named=True,
            step_titles_zh=["羧酸羰基质子化活化", "醇亲核进攻羰基碳", "质子由烷氧基转移至羟基", "形成 —OH₂⁺ 离去基", "羰基重建挤出水分子", "脱质子生成中性酯"],
            step_explanations_zh=[
                "强酸先质子化羧酸的羰基氧（而非羟基氧），显著增强羰基碳的亲电性。",
                "中性醇分子进攻被活化的羰基碳，生成四面体加成中间体。",
                "醇氧上的质子脱除并转移至原羧酸的羟基之一。",
                "羟基质子化变成优良离去基 —OH₂⁺。",
                "另一羟基氧的孤对电子回推形成 C=O⁺ 双键，同时挤出中性水分子。",
                "脱去质子化酯的质子再生酸催化剂，得到最终酯产物。",
            ],
        ),
        CatalogReaction(
            id="lutao_beta_keto_decarboxylation",
            code="11-08 / 13-12",
            chapter_num=11,
            chapter_title="第十一章 羧酸和取代羧酸",
            family="周环反应",
            name_zh="β-酮酸 / 丙二酸的六元环协同脱羧",
            name_en="Cyclic Decarboxylation of β-Keto Acids",
            reagents="温和加热（100–150 ℃）",
            summary_zh="β-酮酸借助分子内氢键形成六元环过渡态，经 6π 协同电子重排温和脱去 CO₂ 并先生成烯醇，再互变为酮。",
            key_points=["普通一元羧酸难脱羧，但 β-酮酸和丙二酸衍生物受热极易脱羧", "经六元环周环过渡态生成烯醇 + CO₂，再迅速互变异构为酮", "是乙酰乙酸乙酯酮式分解和丙二酸二乙酯合成一元酸的核心步骤"],
            aliases=["脱羧", "β-酮酸脱羧", "丙二酸脱羧", "酮式分解"],
            mapped_steps=[
                (
                    "六元环协同电子转移脱去 CO₂",
                    "加热",
                    "[CH3:1][C:2](=[O:3])[CH2:4][C:5](=[O:6])[O:7][H:8]>>[CH3:1][C:2]([O:3][H:8])=[CH2:4].[O:6]=[C:5]=[O:7]",
                    "β-羰基氧夺取羧基质子，同时 O—H 电子形成 C=O 放出 CO₂，C—C σ 键电子滑入构成烯醇双键（随后快速互变异构为丙酮）。",
                ),
            ],
        ),
        # --- Chapter 12 ---
        CatalogReaction(
            id="ester_saponification",
            code="12-01 / 12-15",
            chapter_num=12,
            chapter_title="第十二章 羧酸衍生物",
            family="亲核取代（酰基碳）",
            name_zh="酯的碱性水解（皂化反应 · BAC2）",
            name_en="Alkaline Ester Hydrolysis (Saponification)",
            reagents="NaOH / H₂O，加热",
            summary_zh="氢氧根对酯羰基发生亲核加成—消除得到羧酸和醇氧负离子，随后一步不可逆的酸碱中和将反应彻底推向完全。",
            key_points=["不可逆反应（最后一步羧酸被醇氧负离子完全中和为稳定的羧酸根）", "羧酸衍生物亲核酰基取代活性：酰卤 > 酸酐 > 酯 > 酰胺"],
            aliases=["皂化", "酯水解", "碱性水解", "saponification"],
            preset_id="ester_saponification",
            step_titles_zh=["OH⁻ 亲核进攻酯羰基形成四面体中间体", "四面体坍塌离去烷氧负离子", "不可逆酸碱中和生成羧酸根与醇"],
            step_explanations_zh=[
                "强亲核的氢氧根离子进攻酯羰基碳，打开 C=O π 键生成带负电的四面体中间体。",
                "氧负离子电子回推重建羰基双键，挤出烷氧负离子 RO⁻，初步生成羧酸。",
                "强碱性的 RO⁻ 迅速不可逆地夺取羧酸的酸性氢，生成共振稳定的羧酸根与醇，驱动皂化反应彻底完成。",
            ],
        ),
        CatalogReaction(
            id="lutao_hofmann_degradation",
            code="12-08",
            chapter_num=12,
            chapter_title="第十二章 羧酸衍生物",
            family="重排反应",
            name_zh="Hofmann 酰胺降级重排",
            name_en="Hofmann Rearrangement",
            reagents="Br₂ / NaOH，H₂O",
            summary_zh="伯酰胺经 N-溴代与去质子后，发生烷基向缺电子氮的协同 1,2-迁移并离去 Br⁻ 生成异氰酸酯，水解脱羧得少一个碳的纯伯胺。",
            key_points=["碳链缩短一个碳原子，专一生成纯伯胺（无仲、叔胺副产物）", "手性迁移基团的立体构型 100% 保持（分子内协同迁移）"],
            aliases=["霍夫曼降级", "霍夫曼重排", "Hofmann降级", "Hofmann重排"],
            is_named=True,
            mapped_steps=[
                (
                    "酰胺负离子 N-溴代生成 N-溴代酰胺",
                    "Br₂ / NaOH",
                    "[CH3:1][C:2](=[O:3])[NH-:4].[Br:5][Br:6]>>[CH3:1][C:2](=[O:3])[NH:4][Br:5].[Br-:6]",
                    "碱性条件下生成的酰胺负离子亲核进攻 Br₂，生成 N-溴代酰胺。",
                ),
                (
                    "协同 1,2-烷基迁移生成异氰酸酯",
                    "重排（构型保持）",
                    "[CH3:1][C:2](=[O:3])[N-:4][Br:5]>>[CH3:1][N:4]=[C:2]=[O:3].[Br-:5]",
                    "再次去质子后的 N-溴代酰胺负离子发生协同重排：烷基携成键电子对迁移至氮，同时挤出 Br⁻ 并形成直线型异氰酸酯 R—N=C=O（随后水解脱羧即得少一碳伯胺）。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_beckmann",
            code="12-11",
            chapter_num=12,
            chapter_title="第十二章 羧酸衍生物",
            family="重排反应",
            name_zh="Beckmann 重排反应（肟转取代酰胺）",
            name_en="Beckmann Rearrangement",
            reagents="浓 H₂SO₄ / PCl₅ / 多聚磷酸",
            summary_zh="酮肟羟基质子化后，与羟基处于反式（anti）的烃基协同迁移至氮原子并离去水分子生成腈鎓离子，经水合互变得到取代酰胺。",
            key_points=["高度立体专一：永远是与 —OH 处于反式（anti）位置的基团迁移", "工业上用于将环己酮肟重排为己内酰胺（尼龙-6 单体）", "迁移基团的手性构型完全保持"],
            aliases=["贝克曼重排", "Beckmann", "肟重排", "己内酰胺"],
            is_named=True,
            mapped_steps=[
                (
                    "反式烃基协同 1,2-迁移生成腈鎓离子",
                    "H⁺ 催化",
                    "[CH3:1][C:2](=[N:3][OH2+:4])[CH3:5]>>[CH3:1][C+:2]=[N:3][CH3:5].[OH2:4]",
                    "肟羟基质子化转化为易离去水分子，与离去基反位的甲基携电子对协同迁移至氮原子，脱去 H₂O 得直线型腈鎓离子。",
                ),
                (
                    "水分子亲核捕获腈鎓离子",
                    "H₂O",
                    "[CH3:1][C+:2]=[N:3][CH3:5].[OH2:4]>>[CH3:1][C:2]([OH2+:4])=[N:3][CH3:5]",
                    "水分子进攻缺电子的腈鎓碳原子，随后经脱质子与亚胺醇—酰胺互变异构，最终生成 N-甲基乙酰胺。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_baeyer_villiger",
            code="12-12",
            chapter_num=12,
            chapter_title="第十二章 羧酸衍生物",
            family="重排反应",
            name_zh="Baeyer–Villiger 氧化重排",
            name_en="Baeyer–Villiger Oxidation",
            reagents="过氧酸（m-CPBA、CF₃COOOH）",
            summary_zh="过氧酸对酮羰基亲核加成形成 Criegee 四面体中间体，随后电子云密度更高的基团向缺电子过氧原子协同 1,2-迁移，酮转化为酯（环酮转内酯）。",
            key_points=["基团迁移能力：H > 3° > 2° ≈ 芳基 > 1° > CH₃（富电子基团优先迁移）", "环酮发生扩环氧化生成内酯（如环己酮 → ε-己内酯）", "迁移手性中心的立体构型 100% 保持"],
            aliases=["拜耳维立格", "拜耳-维立格", "Baeyer-Villiger", "BV氧化", "Criegee"],
            is_named=True,
            mapped_steps=[
                (
                    "过氧酸亲核加成生成 Criegee 中间体",
                    "过氧酸",
                    "[CH3:1][C:2](=[O:3])[CH3:4].[CH3:5][C:6](=[O:7])[O:8][O-:9]>>[CH3:1][C:2]([O-:3])([CH3:4])[O:9][O:8][C:6](=[O:7])[CH3:5]",
                    "过氧酸远端氧亲核进攻酮羰基碳，形成关键的四面体过氧半缩酮中间体（Criegee 中间体）。",
                ),
                (
                    "协同 1,2-烃基迁移至氧原子得酯",
                    " Criegee 重排",
                    "[CH3:1][C:2]([O-:3])([CH3:4])[O:5][O:6][C:7](=[O:8])[CH3:9]>>[CH3:1][C:2](=[O:3])[O:5][CH3:4].[O-:6][C:7](=[O:8])[CH3:9]",
                    "四面体氧负离子回推重建羰基，同时迁移能力更强的烷基携电子对移至相邻过氧原子并推离羧酸根，一步得到酯产物。",
                ),
            ],
        ),
        # --- Chapter 13 ---
        CatalogReaction(
            id="claisen_condensation",
            code="13-05",
            chapter_num=13,
            chapter_title="第十三章 碳负离子的反应",
            family="碳负离子/缩合",
            name_zh="Claisen 酯缩合反应",
            name_en="Claisen Ester Condensation",
            reagents="① NaOEt / EtOH  ② H₃O⁺ 酸化",
            summary_zh="含至少两个 α-H 的酯在醇钠作用下生成酯烯醇负离子，对另一分子酯进行亲核酰基取代，生成 β-酮酸酯。",
            key_points=["反应需用化学计量（≥1 eq）醇钠：最后脱去 β-酮酸酯活性亚甲基质子是驱动平衡向右的关键", "醇钠的烷氧基应与酯一致，避免酯交换副反应", "二元酸酯的分子内 Claisen 缩合即 Dieckmann 缩合"],
            aliases=["克莱森酯缩合", "Claisen酯缩合", "酯缩合", "乙酰乙酸乙酯合成"],
            preset_id="claisen_condensation",
            is_named=True,
            step_titles_zh=["醇钠夺取酯 α-H 生成酯烯醇负离子", "酯烯醇负离子亲核进攻另一分子酯", "四面体中间体离去烷氧负离子得 β-酮酸酯"],
            step_explanations_zh=[
                "醇钠可逆夺取酯的 α-H，生成少量高亲核性的酯烯醇负离子。",
                "酯烯醇负离子进攻第二分子酯的羰基碳，形成四面体加成中间体。",
                "氧负离子电子回推重建羰基双键并挤出烷氧负离子，生成 β-酮酸酯（随即在体系中被拔除中间亚甲基氢驱动反应完全）。",
            ],
        ),
        CatalogReaction(
            id="lutao_darzens",
            code="13-04",
            chapter_num=13,
            chapter_title="第十三章 碳负离子的反应",
            family="碳负离子/缩合",
            name_zh="Darzens 缩合反应（α,β-环氧酸酯合成）",
            name_en="Darzens Glycidic Ester Condensation",
            reagents="醛/酮 + α-卤代酯 / NaOEt",
            summary_zh="α-卤代酯在强碱下形成烯醇负离子加成到醛酮上，随后醇氧负离子分子内 SN2 取代卤素闭环得 α,β-环氧酸酯。",
            key_points=["两步串联：羟醛型 C—C 加成 + 分子内 SN2 关三元环氧环", "产物环氧酸酯水解脱羧可得增长一个碳的醛或酮"],
            aliases=["达琴反应", "Darzens", "环氧酸酯"],
            is_named=True,
            mapped_steps=[
                (
                    "α-氯代酯碳负离子进攻醛羰基",
                    "NaOEt",
                    "[CH3:1][CH:2]=[O:3].[Cl:4][CH-:5][C:6](=[O:7])[O:8][CH3:9]>>[CH3:1][CH:2]([O-:3])[CH:5]([Cl:4])[C:6](=[O:7])[O:8][CH3:9]",
                    "α-氯代酯负离子亲核进攻乙醛羰基碳，形成 β-氯代醇氧负离子中间体。",
                ),
                (
                    "分子内 SN2 关环形成环氧酸酯",
                    "分子内 SN2",
                    "[CH3:1][CH:2]([O-:3])[CH:5]([Cl:4])[C:6](=[O:7])[O:8][CH3:9]>>[CH3:1][CH:2]1[O:3][CH:5]1[C:6](=[O:7])[O:8][CH3:9].[Cl-:4]",
                    "氧负离子从背面进攻邻位带氯碳原子，挤出 Cl⁻ 闭环得到 α,β-环氧酸酯。",
                ),
            ],
        ),
        # --- Chapter 14 ---
        CatalogReaction(
            id="lutao_snar",
            code="14-03",
            chapter_num=14,
            chapter_title="第十四章 有机含氮化合物",
            family="亲核取代（饱和碳）",
            name_zh="硝基活化芳环亲核取代（SNAr · 加成-消除）",
            name_en="Nucleophilic Aromatic Substitution (SNAr)",
            reagents="NaOH / 亲核试剂，邻/对位强吸电子基活化",
            summary_zh="邻/对位硝基强烈稳定负电荷，使亲核试剂可直接进攻芳环形成 Meisenheimer 阴离子络合物，随后消除离去基恢复芳香性。",
            key_points=["必须有邻位或对位强吸电子基（—NO₂、—CN）稳定负电荷", "活性顺序与 SN2 相反：Ar—F > Ar—Cl > Ar—Br > Ar—I（加成步决速）"],
            aliases=["SNAr", "芳环亲核取代", "Meisenheimer", "对硝基氯苯水解"],
            mapped_steps=[
                (
                    "亲核试剂进攻缺电子芳环生成 Meisenheimer 络合物",
                    "SNAr 加成步（慢）",
                    "[OH-:1].[Cl:2][c:3]1[cH:4][cH:5][c:6]([N+:7](=[O:8])[O-:9])[cH:10][cH:11]1>>[OH:1][C:3]1([Cl:2])[CH:4]=[CH:5][C:6](=[N+:7]([O-:8])[O-:9])[CH:10]=[CH:11]1",
                    "OH⁻ 进攻连氯碳原子，负电荷通过共轭体系离域至对位硝基氧上，形成稳定的 Meisenheimer 阴离子络合物。",
                ),
                (
                    "离去氯离子恢复苯环芳香性",
                    "SNAr 消除步（快）",
                    "[OH:1][C:3]1([Cl:2])[CH:4]=[CH:5][C:6](=[N+:7]([O-:8])[O-:9])[CH:10]=[CH:11]1>>[OH:1][c:3]1[cH:4][cH:5][c:6]([N+:7](=[O:8])[O-:9])[cH:10][cH:11]1.[Cl-:2]",
                    "硝基负电荷回流推动环双键重建，挤出 Cl⁻ 恢复芳香性得到对硝基苯酚。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_hofmann_elim",
            code="14-12",
            chapter_num=14,
            chapter_title="第十四章 有机含氮化合物",
            family="消除反应",
            name_zh="季铵碱 Hofmann 消除（反 Saytzeff 规则）",
            name_en="Hofmann Elimination of Quaternary Ammonium Hydroxides",
            reagents="① 过量 CH₃I  ② Ag₂O / H₂O  ③ 加热",
            summary_zh="季铵碱受热经 E2 消除脱去三甲胺，受大体积离去基位阻及过渡态碳负离子特征控制，优先生成取代基最少的端烯。",
            key_points=["遵循 Hofmann 规则（反 Saytzeff 规则）：优先脱去含氢较多的 β-碳上的质子", "常用于测定含氮杂环或生物碱的结构"],
            aliases=["霍夫曼消除", "季铵碱消除", "Hofmann消除", "反扎伊采夫"],
            is_named=True,
            mapped_steps=[
                (
                    "反式共平面 E2 消除脱去三甲胺",
                    "加热（Hofmann 规则）",
                    "[OH-:1].[CH3:2][CH2:3][N+:4]([CH3:5])([CH3:6])[CH3:7]>>[OH2:1].[CH2:2]=[CH2:3].[N:4]([CH3:5])([CH3:6])[CH3:7]",
                    "OH⁻ 优先夺取空间位阻最小、酸性相对更强的末端 β-H，协同成双键并离去中性三甲胺分子。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_azo_coupling",
            code="14-14",
            chapter_num=14,
            chapter_title="第十四章 有机含氮化合物",
            family="重氮化学",
            name_zh="重氮盐的偶合反应（偶氮染料合成）",
            name_en="Diazonium Azo Coupling",
            reagents="ArN₂⁺Cl⁻ + 酚（弱碱 pH 8–10）或芳胺（弱酸 pH 5–7）",
            summary_zh="弱亲电试剂芳基重氮正离子专一进攻强活化芳环（苯酚负离子或芳胺）的对位，保留两个氮原子生成共轭偶氮化合物。",
            key_points=["重氮正离子亲电性弱，只能与酚、芳胺等强活化芳环偶合", "严格控制 pH：酚在弱碱中变为更活泼的酚负离子；强碱中重氮盐会失活成重氮酸盐", "优先在对位偶合，对位被占则进入邻位"],
            aliases=["偶合反应", "偶氮偶合", "重氮盐偶合", "偶氮染料"],
            mapped_steps=[
                (
                    "苯氧负离子对位进攻重氮正离子末端氮",
                    "弱碱 pH 8–10",
                    "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[N:8]#[N+:9][CH3:10]>>[O:1]=[C:2]1[CH:3]=[CH:4][CH:5]([N:8]=[N:9][CH3:10])[CH:6]=[CH:7]1",
                    "苯氧负离子电子沿共轭环推至对位，亲核进攻重氮正离子末端氮原子，构建 —N=N— 偶氮桥（随后迅速互变恢复芳香性）。",
                ),
            ],
        ),
        # --- Chapter 15 ---
        CatalogReaction(
            id="pyridine_n_alkylation",
            code="15-01",
            chapter_num=15,
            chapter_title="第十五章 杂环化合物",
            family="亲核取代（饱和碳）",
            name_zh="吡啶氮的亲核烷基化",
            name_en="Pyridine N-Alkylation",
            reagents="CH₃I 或 RX",
            summary_zh="吡啶环氮原子的孤对电子位于环平面内垂直于芳香 π 体系的 sp² 轨道，不参与芳香共轭，因而兼具碱性与亲核性。",
            key_points=["吡啶 N 孤对电子不参与 6π 芳环，可直接进攻质子或卤代烷", "吡啶环是缺 π 杂环，亲电取代极难（仅发生于 3-位），亲核取代较易（2/4-位）"],
            aliases=["吡啶", "吡啶烷基化", "吡啶碱性", "pyridine"],
            preset_id="pyridine_n_alkylation",
            step_titles_zh=["吡啶 sp² 孤对电子对碘甲烷的 SN2 进攻"],
            step_explanations_zh=[
                "吡啶氮原子环外 sp² 孤对电子直接发动背面 SN2 进攻，取代碘离子生成 N-甲基吡啶鎓盐，环芳香性丝毫不受破坏。",
            ],
        ),
        CatalogReaction(
            id="pyrrole_c2_electrophilic_sub",
            code="15-06",
            chapter_num=15,
            chapter_title="第十五章 杂环化合物",
            family="亲电取代（芳环）",
            name_zh="吡咯 α-位（C2）亲电取代反应",
            name_en="Pyrrole C2 Electrophilic Substitution",
            reagents="温和亲电试剂（如 Br₂ / 硝化 / 偶合）",
            summary_zh="吡咯氮孤对电子已参与构建 6π 芳香环不可直接进攻，环高度富电子，亲电取代优先在共振式更多的 α-位（C2）发生。",
            key_points=["吡咯 N 孤对电子参与芳香共轭，碱性极弱，不能像脂肪胺那样直接亲核进攻", "α-位进攻形成的正离子有 3 个共振极限式，比 β-位（2 个）更稳定"],
            aliases=["吡咯", "五元杂环亲电取代", "呋喃", "噻吩", "pyrrole"],
            preset_id="pyrrole_c2_electrophilic_sub",
            step_titles_zh=["吡咯 C2=C3 π 键亲电进攻", "脱质子恢复五元杂环芳香性"],
            step_explanations_zh=[
                "吡咯利用氮孤对电子辅助推电子，以 α-碳（C2）亲核进攻亲电试剂，生成高度离域稳定的亚胺正离子中间体。",
                "碱夺去 C2 位质子，重建 6π 芳香吡咯环，得到 2-取代吡咯。",
            ],
        ),
        CatalogReaction(
            id="lutao_chichibabin",
            code="15-03",
            chapter_num=15,
            chapter_title="第十五章 杂环化合物",
            family="亲核加成（羰基）",
            name_zh="Chichibabin 反应（吡啶 2-位亲核氨化）",
            name_en="Chichibabin Amination of Pyridine",
            reagents="NaNH₂ / 加热，后水解",
            summary_zh="氨基负离子选择性进攻缺电子吡啶的 2-位碳，随后消除负氢重新芳构化得到 2-氨基吡啶。",
            key_points=["吡啶 2-位和 4-位电子云密度最低，受强亲核试剂进攻时负电荷可落到电负性更强的环氮原子上"],
            aliases=["齐齐巴宾", "Chichibabin", "吡啶亲核取代", "2-氨基吡啶"],
            is_named=True,
            mapped_steps=[
                (
                    "氨基负离子进攻吡啶 C2 位",
                    "NaNH₂，加热",
                    "[NH2-:7].[n:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1>>[NH2:7][CH:2]1[N-:1][CH:6]=[CH:5][CH:4]=[CH:3]1",
                    "NH₂⁻ 亲核进攻吡啶缺电子的 α-碳（C2），将负电荷推至电负性较大的环氮原子上形成 Meisenheimer 型中间体。",
                ),
                (
                    "消除负氢恢复吡啶芳香性",
                    "芳构化",
                    "[NH2:7][C:2]1([H:8])[N-:1][CH:6]=[CH:5][CH:4]=[CH:3]1>>[NH2:7][c:2]1[n:1][cH:6][cH:5][cH:4][cH:3]1.[H-:8]",
                    "氮负离子回推双键并挤出负氢（随即与氨基质子化放 H₂ 驱动反应完成），得到 2-氨基吡啶。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_fischer_indole",
            code="15-12",
            chapter_num=15,
            chapter_title="第十五章 杂环化合物",
            family="周环反应",
            name_zh="Fischer 吲哚合成关键步（[3,3]-σ 重排）",
            name_en="Fischer Indole Synthesis ([3,3]-Sigmatropic Shift)",
            reagents="苯肼 + 醛/酮，酸催化加热",
            summary_zh="苯腙在酸催化下互变为烯肼，经决定性的 [3,3]-σ 迁移断裂 N—N 键并构建关键芳环邻位 C—C 键，随后环化脱氨得吲哚。",
            key_points=["核心步骤是类 Cope 的 [3,3]-σ 重排：断裂弱 N—N 键，同时形成强 C—C 键", "是合成吲哚杂环最重要、应用最广的方法"],
            aliases=["费歇尔吲哚", "Fischer吲哚", "吲哚合成"],
            is_named=True,
            mapped_steps=[
                (
                    "烯肼 [3,3]-σ 迁移断裂 N—N 键",
                    "H⁺ 催化，加热",
                    "[cH:1]1[cH:2][cH:3][c:4]([NH:7][NH:8][CH:9]=[CH2:10])[cH:5][cH:6]1>>[CH:1]1=[CH:6][CH:5]([CH2:10][CH:9]=[NH:8])[C:4](=[NH:7])[CH:3]=[CH:2]1",
                    "烯肼体系发生六电子协同 [3,3]-σ 重排，断裂较弱的 N—N 键并在芳环邻位形成新的 C—C 键，随后迅速重芳构化并关环脱氨生成吲哚。",
                ),
            ],
        ),
        # --- Chapter 16 ---
        CatalogReaction(
            id="lutao_glycoside",
            code="16-01",
            chapter_num=16,
            chapter_title="第十六章 糖类",
            family="亲核加成（羰基）",
            name_zh="单糖成苷反应（糖苷键形成）",
            name_en="Glycoside Formation via Oxocarbenium Ion",
            reagents="无水甲醇 / 干燥 HCl",
            summary_zh="单糖环状半缩醛羟基在酸催化下离去水分子生成共振稳定的环状氧碳鎓离子，再由醇亲核捕获生成 α/β-糖苷。",
            key_points=["仅异头碳（C1）半缩醛羟基被取代成缩醛（糖苷）", "成苷后对碱稳定，不再发生变旋现象，也失去还原性"],
            aliases=["成苷", "糖苷", "单糖成苷", "变旋"],
            mapped_steps=[
                (
                    "异头碳羟基脱水生成环状氧碳鎓离子",
                    "干燥 HCl",
                    "[O:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH:6]1[OH2+:7]>>[O+:1]1=[CH:6][CH2:5][CH2:4][CH2:3][CH2:2]1.[OH2:7]",
                    "环氧原子的孤对电子协助推离质子化的异头羟基，生成受共振高度稳定的平面环状氧碳鎓离子。",
                ),
                (
                    "甲醇亲核捕获氧碳鎓离子",
                    "CH₃OH",
                    "[O+:1]1=[CH:6][CH2:5][CH2:4][CH2:3][CH2:2]1.[CH3:7][OH:8]>>[O:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH:6]1[OH+:8][CH3:7]",
                    "甲醇分子从平面上下两面进攻氧碳鎓碳，脱质子后生成 α- 与 β-甲基糖苷。",
                ),
            ],
        ),
        # --- Chapter 19 ---
        CatalogReaction(
            id="lutao_electrocyclization",
            code="19-01",
            chapter_num=19,
            chapter_title="第十九章 周环反应",
            family="周环反应",
            name_zh="共轭多烯电环化反应（4π 与 6π）",
            name_en="Electrocyclic Ring Closure (4π / 6π)",
            reagents="加热（Δ）或光照（hν）",
            summary_zh="共轭多烯末端在分子轨道对称性守恒控制下协同成环（1 条 π 键转化为 1 条 σ 键），遵循 Woodward–Hoffmann 选律。",
            key_points=["4n 体系（如 1,3-丁二烯）：热顺旋、光对旋", "4n+2 体系（如 1,3,5-己三烯）：热对旋、光顺旋", "一步协同周环机理，高度立体专一"],
            aliases=["电环化", "4π电环化", "6π电环化", "顺旋", "对旋"],
            mapped_steps=[
                (
                    "6π 体系（1,3,5-己三烯）协同电环化闭环",
                    "Δ（热对旋）或 hν（光顺旋）",
                    "[CH2:1]=[CH:2][CH:3]=[CH:4][CH:5]=[CH2:6]>>[CH2:1]1[CH:2]=[CH:3][CH:4]=[CH:5][CH2:6]1",
                    "三条共轭 π 键的 6 个电子同步环状流动，末端两个碳原子闭合成 σ 键生成 1,3-环己二烯。",
                ),
            ],
        ),
        CatalogReaction(
            id="diels_alder_4plus2",
            code="19-02",
            chapter_num=19,
            chapter_title="第十九章 周环反应",
            family="周环反应",
            name_zh="Diels–Alder [4+2] 环加成反应",
            name_en="Diels–Alder [4+2] Cycloaddition",
            reagents="s-cis 共轭双烯 + 亲双烯体，加热",
            summary_zh="共轭双烯（4π）与亲双烯体（2π）一步协同构筑六元环己烯骨架，是有机合成中构建六元环最有力的反应。",
            key_points=["严格顺式加成，双烯体须采取 s-cis 构象", "给电子基连在双烯体、吸电子基连在亲双烯体时反应最快", "动力学控制优先生成内型（endo）加成产物"],
            aliases=["狄尔斯阿尔德", "狄尔斯-阿尔德", "Diels-Alder", "双烯合成", "[4+2]"],
            preset_id="diels_alder_4plus2",
            is_named=True,
            step_titles_zh=["[4+2] 协同六电子环加成"],
            step_explanations_zh=[
                "共轭双烯的 4 个 π 电子与亲双烯体的 2 个 π 电子经芳香性六元环过渡态一步协同流动，同时构建两条新 C—C σ 键并在双烯 C2–C3 间生成新双键。",
            ],
        ),
        CatalogReaction(
            id="lutao_cope",
            code="19-06",
            chapter_num=19,
            chapter_title="第十九章 周环反应",
            family="重排反应",
            name_zh="Cope [3,3]-σ 迁移重排",
            name_en="Cope [3,3]-Sigmatropic Rearrangement",
            reagents="1,5-二烯，加热（150–200 ℃）",
            summary_zh="1,5-二烯经椅式六元环过渡态发生 6 电子协同 [3,3]-σ 重排，平衡向双键取代度更高、更共轭的异构体方向移动。",
            key_points=["无需催化剂，纯热允许的六电子周环反应", "优先经能量更低的椅式六元环过渡态，高度立体专一"],
            aliases=["科普重排", "Cope", "[3,3]-σ迁移"],
            is_named=True,
            mapped_steps=[
                (
                    "1,5-二烯椅式过渡态 [3,3]-σ 迁移",
                    "加热",
                    "[CH2:1]=[CH:2][CH:3]([CH3:7])[CH2:4][CH:5]=[CH2:6]>>[CH2:1]([CH:2]=[CH:3][CH3:7])[CH2:6][CH:5]=[CH2:4]",
                    "C3—C4 单键与两端双键发生 6 电子协同周环流动，在 C1–C6 间形成新 σ 键并得到取代度更高的 1,5-庚二烯。",
                ),
            ],
        ),
        CatalogReaction(
            id="lutao_claisen_rearr",
            code="19-07",
            chapter_num=19,
            chapter_title="第十九章 周环反应",
            family="重排反应",
            name_zh="Claisen [3,3]-σ 迁移重排",
            name_en="Claisen [3,3]-Sigmatropic Rearrangement",
            reagents="烯丙基乙烯基醚（或烯丙基苯基醚），加热",
            summary_zh="烯丙基乙烯基醚受热经椅式六元环过渡态协同重排，高放热地转化为 γ,δ-不饱和羰基化合物。",
            key_points=["本质为氧杂 Cope 重排，因生成强 C=O 双键而几乎不可逆", "烯丙基苯基醚重排得邻烯丙基苯酚（邻位被占则继续 Cope 重排到对位）"],
            aliases=["克莱森重排", "Claisen重排", "烯丙基醚重排"],
            is_named=True,
            mapped_steps=[
                (
                    "烯丙基乙烯基醚协同 [3,3]-σ 重排",
                    "加热",
                    "[CH2:1]=[CH:2][O:3][CH2:4][CH:5]=[CH2:6]>>[O:3]=[CH:2][CH2:1][CH2:6][CH:5]=[CH2:4]",
                    "6 个电子经椅式过渡态环状迁移，断裂 C—O σ 键的同时构筑强 C=O 键与新 C—C 键，生成 γ,δ-不饱和醛。",
                ),
            ],
        ),
    ]
    from .lutao_complete_catalog import build_complete_lutao_reactions
    from .lutao_extended_catalog import build_extended_lutao_reactions

    items.extend(build_extended_lutao_reactions(CatalogReaction))
    existing_ids = {r.id for r in items}
    for r in build_complete_lutao_reactions(CatalogReaction):
        if r.id not in existing_ids:
            items.append(r)
            existing_ids.add(r.id)
    items.sort(key=lambda r: (r.chapter_num, r.code))
    return items


CATALOG_REACTIONS: list[CatalogReaction] = _build_catalog()
CATALOG_BY_ID: dict[str, CatalogReaction] = {r.id: r for r in CATALOG_REACTIONS}


def get_mechanism_spec_for_entry(entry: CatalogReaction) -> MechanismSpec:
    """Build or load the verified MechanismSpec for a CatalogReaction."""
    if entry.preset_id is not None and entry.preset_id in UNDERGRAD_PRESETS:
        spec = get_preset(entry.preset_id)
        # Apply Chinese titles & explanations seamlessly while preserving verified chemistry
        new_steps: list[StepSpec] = []
        for idx, st in enumerate(spec.steps):
            zh_title = (
                entry.step_titles_zh[idx]
                if idx < len(entry.step_titles_zh)
                else st.title
            )
            zh_desc = (
                entry.step_explanations_zh[idx]
                if idx < len(entry.step_explanations_zh)
                else st.description
            )
            new_steps.append(st.model_copy(update={"title": zh_title, "description": zh_desc}))
        return spec.model_copy(
            update={
                "name": entry.name_zh,
                "chapter": entry.chapter_title,
                "summary": entry.summary_zh,
                "steps": new_steps,
            }
        )

    steps: list[StepSpec] = []
    for idx, (st_title, cond, rxn, expl) in enumerate(entry.mapped_steps, start=1):
        inferred = infer_arrows_from_mapped_rxn(rxn, step_index=idx, title=st_title)
        if inferred.status != "IN_SCOPE" or inferred.step_spec is None:
            raise ValueError(f"Failed to infer step {idx} for {entry.id}: {inferred.reason}")
        steps.append(
            inferred.step_spec.model_copy(
                update={
                    "title": st_title,
                    "conditions": cond,
                    "description": expl,
                }
            )
        )
    return MechanismSpec(
        id=entry.id,
        name=entry.name_zh,
        chapter=entry.chapter_title,
        summary=entry.summary_zh,
        balance_mode="strict",
        steps=steps,
    )


def _compose_single_step_svg(
    step_panel: Any,
    *,
    conditions: str = "",
) -> str:
    """Compose a clean standalone publication SVG for a single elementary step (Reactants + Arrows -> Products)."""
    r_pan = step_panel.reactant_panel
    p_pan = step_panel.product_panel
    arrow_col_w = 108.0
    pad_x = 18.0
    pad_y = 14.0
    body_h = max(r_pan.height, p_pan.height, 190.0)
    total_w = int(round(pad_x * 2 + r_pan.width + arrow_col_w + p_pan.width))
    total_h = int(round(pad_y * 2 + body_h))

    r_y = pad_y + 0.5 * (body_h - r_pan.height)
    p_x = pad_x + r_pan.width + arrow_col_w
    p_y = pad_y + 0.5 * (body_h - p_pan.height)

    ax1 = pad_x + r_pan.width + 16.0
    ax2 = p_x - 16.0
    ay = pad_y + 0.5 * body_h

    r_inner = _strip_svg_wrapper(r_pan.rdkit_svg)
    p_inner = _strip_svg_wrapper(p_pan.rdkit_svg)

    cond_svg = ""
    if conditions.strip():
        cond_svg = (
            f'<text x="{(ax1 + ax2) / 2:.1f}" y="{ay - 12:.1f}" text-anchor="middle" '
            f'font-family="Noto Sans SC, Inter, Arial, sans-serif" font-size="11.5" font-weight="500" '
            f'fill="#475569">{_xml_escape(conditions.strip())}</text>'
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" width="{total_w}" height="{total_h}">',
        f'<g transform="translate({pad_x:.2f}, {r_y:.2f})">{r_inner}{r_pan.overlay_svg}</g>',
        f'<line x1="{ax1:.1f}" y1="{ay:.1f}" x2="{ax2 - 9:.1f}" y2="{ay:.1f}" stroke="#1E293B" stroke-width="2" stroke-linecap="round"/>',
        f'<polygon points="{ax2:.1f},{ay:.1f} {ax2 - 10:.1f},{ay - 4.8:.1f} {ax2 - 10:.1f},{ay + 4.8:.1f}" fill="#1E293B"/>',
        cond_svg,
        f'<g transform="translate({p_x:.2f}, {p_y:.2f})">{p_inner}</g>',
        "</svg>",
    ]
    return "\n".join(parts)


_RENDER_CACHE: dict[str, dict[str, Any]] = {}


def render_verified_mechanism_response(
    spec: MechanismSpec,
    *,
    entry: CatalogReaction | None = None,
    cache_key: str | None = None,
) -> dict[str, Any]:
    """Silently run all 6 validation gates server-side and return clean presentation payload for frontend."""
    if cache_key and cache_key in _RENDER_CACHE:
        return _RENDER_CACHE[cache_key]

    # Silent server-side quality guarantee (6-Gate deterministic verification)
    trace = validate_mechanism(spec, run_visual_gate=True)

    # Render full overview SVG for export & overview mode
    overview_svg, _ = render_mechanism_svg(spec, trace=trace)

    # Render aligned per-step SVGs for smooth step-by-step playback
    ordered_steps = sorted(spec.steps, key=lambda s: s.step_index)
    prev_coords: dict[int, Any] | None = None
    steps_payload: list[dict[str, Any]] = []

    for st in ordered_steps:
        panel, prev_coords = render_step_panels(
            st,
            lone_pair_display=spec.lone_pair_display,
            prev_coords_by_map=prev_coords,
            show_atom_maps=False,
        )
        step_svg = _compose_single_step_svg(panel, conditions=st.conditions)
        steps_payload.append(
            {
                "step_index": st.step_index,
                "title": st.title,
                "conditions": st.conditions,
                "explanation_zh": st.description or f"执行第 {st.step_index} 步电子推动转化。",
                "svg": step_svg,
            }
        )

    result = {
        "id": spec.id,
        "code": entry.code if entry else "",
        "name_zh": entry.name_zh if entry else spec.name,
        "name_en": entry.name_en if entry else "",
        "chapter": entry.chapter_title if entry else spec.chapter,
        "family": entry.family if entry else "自定义反应",
        "reagents": entry.reagents if entry else (ordered_steps[0].conditions if ordered_steps else ""),
        "summary_zh": entry.summary_zh if entry else (spec.summary or "分步电子推动反应机理演示。"),
        "key_points": entry.key_points if entry else [],
        "steps": steps_payload,
        "overview_svg": overview_svg,
        "verified": bool(trace.valid and not trace.blocked_for_publication),
    }
    if cache_key:
        _RENDER_CACHE[cache_key] = result
    return result


_CHEM_SUBSCRIPT_MAP = str.maketrans(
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
        "→": "->",
        "⟶": "->",
        "，": ",",
        "（": "(",
        "）": ")",
        "、": ",",
        "　": " ",
        "≡": "#",
    }
)


def _normalize_chem_text(raw: str) -> str:
    s = raw.translate(_CHEM_SUBSCRIPT_MAP).lower()
    s = s.replace("△", " 加热 ").replace("hν", " hv ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _score_chemical_signatures(norm: str) -> dict[str, int]:
    """Deterministic chemical substrate+reagent+product signature classifier for textbook reaction queries."""
    boost: dict[str, int] = {}

    def _add(code: str, pts: int = 160) -> None:
        if pts > boost.get(code, 0):
            boost[code] = pts

    # Split optional 'reactant + reagents -> product' parts for sharper disambiguation
    if "->" in norm:
        lhs_part, rhs_part = norm.split("->", 1)
    elif "生成" in norm:
        lhs_part, rhs_part = norm.split("生成", 1)
    else:
        lhs_part, rhs_part = norm, norm

    # Explicit textbook code in query (e.g. "13-02", "9-22")
    for m in re.finditer(r"\b(\d{1,2}-\d{2})\b", norm):
        _add(m.group(1), 500)

    # Pericyclic
    if "顺丁烯二酸酐" in norm or ("丁二烯" in norm and "丙烯醛" in norm):
        _add("19-02", 220)
    if "辛三烯" in norm or "电环化" in norm or "6π" in norm:
        _add("19-01", 220)
    if "烯丙基苯基醚" in lhs_part or "claisen重排" in norm or "2-烯丙基苯酚" in rhs_part:
        _add("19-07", 220)

    # Carbohydrates & Peptides
    if "dcc" in norm or ("gly" in lhs_part and "ala" in lhs_part and "dcc" in norm):
        _add("17-07", 240)
    if "cbz" in norm and ("h2 /" in norm or "h2/" in norm or "氢解" in norm):
        _add("3-01", 235)
    if "cbz-cl" in norm or "phch2ococl" in norm:
        _add("14-06", 240)
    if "hio4" in norm or "高碘酸" in norm:
        _add("16-08", 230)
    if "蔗糖" in norm and ("h3o+" in norm or "转化酶" in norm):
        _add("16-13", 230)
    if "戊聚糖" in norm or "糠醛" in rhs_part:
        _add("15-09", 230)
    if "ag2o" in norm and "ch3i" in norm:
        _add("16-10", 235)
    if "葡萄糖" in lhs_part and "ch3oh" in norm and "hcl" in norm:
        _add("16-01", 235)
    if "全甲基化苷" in norm or ("甲基化苷" in norm and "hcl" in norm):
        _add("10-03", 235)
    if "葡萄糖酸" in rhs_part and "br2" in norm:
        _add("16-05", 235)

    # Nitrogen & Heterocycles
    if ("fe" in norm or "sn " in norm or "sn/" in norm) and "hcl" in norm and "sncl2" not in norm:
        _add("14-01", 230)
    if "sncl2" in norm:
        _add("14-18", 235)
    if "nano2" in norm:
        _add("14-13", 235)
    if "h3po2" in norm or "次磷酸" in norm:
        _add("14-16", 235)
    if "cucn" in norm:
        _add("14-17", 235)
    if "重氮盐" in lhs_part and ("偶合" in norm or "甲基橙" in norm or "偶氮" in norm or "phn(ch3)2" in norm):
        _add("14-14", 240)
    if "重氮盐" in lhs_part and "h2so4" in norm:
        _add("14-15", 235)
    if "ag2o" in norm and "h2o" in norm:
        _add("14-12", 235)
    if "过量 ch3i" in norm or "过量ch3i" in norm:
        _add("14-11", 230)
    if ("甘油" in lhs_part and "喹啉" in rhs_part) or any(
        k in norm for k in ("喹啉", "二氢喹啉", "苯氨基丙醛", "skraup")
    ):
        _add("15-11", 240)
    if "甘油" in norm and ("丙烯醛" in norm or "脱水" in norm) and "喹啉" not in norm:
        _add("9-06", 235)
    if "苯肼" in lhs_part and ("环己酮" in lhs_part or "四氢咔唑" in rhs_part):
        _add("15-12", 240)
    if "二氢吡啶" in norm or "hantzsch" in norm:
        _add("15-13", 240)
    if "噻吩" in lhs_part and "(ch3co)2o" in norm:
        _add("15-06", 235)

    # Carbanion Condensations
    if "ch3coona" in norm and "(ch3co)2o" in norm:
        _add("13-02", 240)
    if ("吡啶" in lhs_part and "哌啶" in lhs_part) or ("phcho" in lhs_part and "ch2(cooh)2" in lhs_part):
        _add("13-03", 240)
    if "clch2cooet" in norm or "缩水甘油" in norm:
        _add("13-04", 240)
    if "己二酸二乙酯" in lhs_part and "naoet" in norm:
        _add("13-06", 240)
    if "ch3cooet" in lhs_part and "naoet" in norm:
        _add("13-05", 235)
    if "40% naoh" in norm or "40%naoh" in norm:
        _add("13-10", 240)
    if ("乙酰乙酸乙酯" in lhs_part or "β-酮酸酯" in lhs_part or "一取代物" in lhs_part) and "naoet" in norm:
        _add("13-08", 235)
    if ("丙二酸二乙酯" in lhs_part or "br(ch2)4ch(cooet)2" in lhs_part or ("上步产物" in lhs_part and "分子内烷基化" in norm)) and "naoet" in norm:
        _add("13-11", 238)
    if ("mvk" in norm or "环己烯酮" in lhs_part) and "naoet" in norm:
        _add("13-13", 240)
    if ("丙二酸" in lhs_part and "co2" in rhs_part) or ("环状二酯" in lhs_part and "环戊烷甲酸" in rhs_part):
        _add("13-12", 235)
    if ("乙酰乙酸乙酯" in lhs_part or "苯甲酰乙酸乙酯" in lhs_part or "乙酰丙酸" in rhs_part or "2-甲基环戊酮" in rhs_part) and ("稀 naoh" in norm or "稀 h2so4" in norm or "水解,脱羧" in norm):
        _add("13-09", 235)

    # Rearrangements & Oxidation/Reduction
    if "m-cpba" in norm or "过氧酸" in norm:
        if "酮" in lhs_part or "内酯" in rhs_part or "乙酸苯酯" in rhs_part:
            _add("12-12", 240)
        else:
            _add("3-12", 235)
    if "肟" in lhs_part and ("多聚磷酸" in norm or "h2so4" in norm):
        _add("12-11", 240)
    if "nh2oh" in norm:
        _add("10-04", 235)
    if "br2" in norm and "naoh" in norm and ("酰胺" in lhs_part or "酰亚胺" in lhs_part):
        _add("12-08", 240)
    if ("i2" in norm or "naocl" in norm) and "naoh" in norm:
        _add("10-12", 235)
    if "ag(nh3)2oh" in norm:
        _add("10-13", 235)
    if "fehling" in norm or ("cu2+" in norm and "安息香" in lhs_part):
        _add("10-14", 235)
    if "zn(hg)" in norm or "clemmensen" in norm:
        _add("10-17", 235)
    if "nabh4" in norm:
        if "巴豆醛" in lhs_part or "ch=ch" in rhs_part:
            _add("10-23", 235)
        else:
            _add("10-07", 230)
    if "lialh4" in norm or "bouveault" in norm or ("na / c2h5oh" in norm and "酯" in lhs_part):
        _add("12-06", 235)
    if "pd-baso4" in norm or "rosenmund" in norm:
        _add("12-05", 240)
    if "ph3p=ch2" in norm or "wittig" in norm:
        _add("10-08", 240)
    if "hcn" in norm:
        _add("10-01", 230)
    if "安息香" in rhs_part and ("nacn" in norm or "维生素" in norm):
        _add("10-11", 240)
    if "cannizzaro" in norm or ("浓 naoh" in norm and "hcho" in lhs_part):
        _add("10-20", 240)
    if ("稀 naoh" in norm or "ca(oh)2" in norm or "分子内羟醛" in norm or "羟基酮" in lhs_part) and (
        "醛" in lhs_part or "酮" in lhs_part or "phcho" in lhs_part or "ch3coch3" in lhs_part
    ):
        _add("10-10", 225)

    # Hydrogenation
    if "h2 / lindlar" in norm or "lindlar" in norm:
        _add("4-01", 240)
    elif "na / 液 nh3" in norm or "na/液nh3" in norm:
        _add("4-02", 240)
    elif "h2 /" in norm or "h2/" in norm:
        if "苯酚" in lhs_part:
            _add("5-09", 235)
        elif "吡啶" in lhs_part:
            _add("15-04", 235)
        elif "呋喃" in lhs_part:
            _add("15-08", 235)
        elif "三油酸甘油酯" in lhs_part:
            _add("12-16", 235)
        elif "pd-baso4" not in norm:
            _add("3-01", 220)

    # Alkenes, Alkynes, Grignard, Halides
    if "nanh2" in norm or "hc#c-na+" in lhs_part:
        _add("4-07", 235)
    if "hgso4" in norm:
        _add("4-05", 235)
    if "bh3" in norm or "9-bbn" in norm:
        if "炔" in lhs_part or "#" in lhs_part:
            _add("4-08", 238)
        else:
            _add("3-08", 235)
    if "o3" in norm and "zn" in norm:
        _add("3-11", 235)
    if "kmno4" in norm:
        if "稀冷" in norm or "naoh" in norm:
            _add("3-09", 235)
        elif any(k in lhs_part for k in ("甲苯", "乙苯", "对硝基甲苯")):
            _add("7-09", 235)
        else:
            _add("3-10", 225)
    if "hbr" in norm:
        if "roor" in norm or "过氧化物" in norm:
            _add("3-07", 235)
        else:
            _add("3-03", 220)
    if "nbs" in norm or ("500" in norm and "cl2" in norm):
        _add("3-13", 235)
    if "chcl3" in norm:
        if "苯酚" in lhs_part or "水杨醛" in rhs_part:
            _add("9-19", 240)
        else:
            _add("5-08", 235)
    if "br2 / ccl4" in norm or "br2/ccl4" in norm:
        if "羧酸银" in lhs_part:
            _add("11-08", 240)
        elif "meso" in rhs_part or "反-2-丁烯" in lhs_part:
            _add("6-02", 235)
        else:
            _add("3-02", 230)
    if ("cl2 + h2o" in norm or "hocl" in norm) and ("二氯丙醇" in rhs_part or "ch2=chch2cl" in lhs_part):
        _add("3-06", 235)
    if "mg" in norm and ("乙醚" in norm or "thf" in norm) and ("mgbr" in rhs_part or "mgi" in rhs_part):
        _add("8-07", 235)
    if ("mgbr" in lhs_part or "mgi" in lhs_part) and "co2" in norm:
        _add("11-12", 240)
    if ("mgbr" in lhs_part or "mgi" in lhs_part) and ("酯" in lhs_part):
        _add("12-04", 238)
    if ("mgbr" in lhs_part or "mgi" in lhs_part or "ch3mgi" in norm) and "co2" not in norm and "酯" not in lhs_part:
        _add("10-06", 230)

    # Aromatics
    if "alcl3" in norm:
        if any(k in norm for k in ("cocl", "酸酐", "酰氯", "分子内")):
            _add("7-05", 235)
        else:
            _add("7-04", 230)
    if "浓 hno3" in norm and "浓 h2so4" in norm:
        if "萘" in lhs_part:
            _add("7-12", 235)
        else:
            _add("7-02", 230)
    if "稀 hno3" in norm and "苯酚" in lhs_part:
        _add("9-15", 235)
    if "o2" in norm and "v2o5" in norm:
        _add("7-13", 235)
    if "o2" in norm and "co 盐" in norm:
        _add("5-05", 235)
    if "hcho" in norm and "zncl2" in norm:
        _add("7-06", 240)
    if "br2 / febr3" in norm or "br2 / ch3cooh" in norm:
        _add("7-01", 230)
    if "溴水" in norm and ("苯胺" in lhs_part or "苯酚" in lhs_part):
        _add("9-14", 235)
    if "h2so4" in norm and ("磺酸" in rhs_part or "磺酸" in lhs_part or "通水蒸气" in norm):
        if "苯胺" in lhs_part:
            _add("9-16", 235)
        else:
            _add("7-03", 230)
    if "邻苯甲酰基苯甲酸" in lhs_part and "浓 h2so4" in norm:
        _add("7-05", 238)

    # Photochemical halogenation
    if ("br2" in norm or "cl2" in norm) and " hv " in f" {norm} ":
        if any(k in lhs_part for k in ("甲苯", "乙苯", "正丙苯")):
            _add("7-10", 235)
        elif "环己烷" in lhs_part:
            _add("5-04", 235)
        else:
            _add("2-03", 230)

    # Alcohols, Phenols, Ethers, Thiols
    if "k2cr2o7" in norm:
        _add("9-08", 230)
    if "pcc" in norm:
        _add("9-09", 235)
    if "cu" in norm and "300" in norm and "k2cr2o7" not in norm:
        _add("9-10", 235)
    if "pbr3" in norm:
        _add("9-04", 235)
    if "socl2" in norm:
        _add("11-02", 230)
    if "浓 hi" in norm:
        _add("9-21", 235)
    if "苯酚钠" in rhs_part and "naoh" in norm:
        _add("9-12", 235)
    if "苯酚钠" in lhs_part and "co2" in norm:
        _add("9-18", 240)
    if ("苯酚钠" in lhs_part or "ch3sna" in lhs_part or "二氯丙醇" in lhs_part) and (
        any(k in norm for k in ("br", "cl", "ch3i", "溴", "氯", "碘", "ca(oh)2", "naoh"))
    ):
        _add("8-02", 240)
    if "ch3sh" in lhs_part and "naoh" in norm:
        _add("9-24", 235)
    if "h2o2" in norm and ("硫" in norm or "亚砜" in norm or "ch3sc4h9" in lhs_part):
        _add("9-26", 235)
    if ("环氧" in lhs_part or "氧化苯乙烯" in lhs_part) and "环氧酸酯" not in lhs_part and "环氧羧酸" not in lhs_part:
        if "h+" in norm or "h3o+" in norm:
            _add("9-23", 240)
        else:
            _add("9-22", 240)
    if "浓 h2so4" in norm and ("环己醇" in lhs_part or "甲基环己醇" in lhs_part) and "环己烯" in rhs_part:
        _add("9-06", 235)
    if "h2o / h2so4" in norm and "丙烯" in lhs_part:
        _add("3-04", 235)

    # Carboxylic acids & Derivatives
    if "br2 / p" in norm or "br2/p" in norm:
        _add("11-07", 235)
    if "c2h5oh" in norm or "ch3oh" in norm:
        if ("h2so4" in norm or "干燥 hcl" in norm) and ("酸" in lhs_part or "cooh" in lhs_part):
            _add("11-04", 225)
    if "水杨酸" in lhs_part and "(ch3co)2o" in norm:
        _add("11-18", 240)
    if "(ch3co)2o" in norm and any(k in lhs_part for k in ("苯胺", "苯酚", "甲苯胺")):
        _add("14-06", 235)
    if "过量 nh3" in norm:
        if "溴代酸" in lhs_part:
            _add("11-14", 238)
        else:
            _add("12-03", 230)
    if "邻苯二甲酸酐" in lhs_part and "nh3" in norm:
        _add("12-03", 235)
    if "戊酸" in lhs_part and "nh3" in norm:
        _add("11-05", 235)
    if any(k in lhs_part for k in ("丁二酸", "戊二酸", "己二酸")) and "加热" in norm and "c2h5oh" not in norm:
        _add("11-09", 235)
    if any(k in lhs_part for k in ("乳酸", "羟基酸", "葡萄糖酸", "邻羟基肉桂酸")) and ("加热" in norm or "内酯" in rhs_part or "丙交酯" in rhs_part or "香豆素" in rhs_part):
        _add("11-17", 235)
    if ("cn" in lhs_part or "腈" in lhs_part) and "h3o+" in norm:
        _add("11-11", 235)
    if "nacn" in norm and "安息香" not in rhs_part:
        _add("8-04", 230)
    if "koh / 乙醇" in norm or "koh/乙醇" in norm:
        if "二溴" in lhs_part or "炔" in rhs_part or "#" in rhs_part:
            _add("4-12", 235)
        elif "溴丁酸" in lhs_part or "丁烯酸" in rhs_part:
            _add("11-15", 235)
        else:
            _add("8-06", 225)
    if "2-溴丙酸" in lhs_part and "naoh" in norm:
        _add("11-13", 238)
    if "三硬脂酸甘油酯" in lhs_part and "naoh" in norm:
        _add("12-15", 240)
    if ("水杨酸钠" in lhs_part or "硬脂酸钠" in lhs_part) and "h3o+" in norm:
        _add("11-01", 235)
    if "环己烷甲酸" in lhs_part and "agno3" in norm:
        _add("11-01", 235)
    if "环氧羧酸" in lhs_part and "脱羧" in norm:
        _add("11-08", 238)
    if "吡啶二酯" in lhs_part and "脱羧" in norm:
        _add("12-01", 238)
    if any(k in lhs_part for k in ("乙酰苯胺", "乙酸苯酯", "环氧酸酯", "加成物", "保护二肽", "酸酐", "苄基丙二酸二乙酯", "上步产物")) and (
        "h3o+" in norm or "naoh" in norm or "koh" in norm or "h2o" in norm
    ):
        _add("12-01", 220)
    if "phch2cl" in lhs_part and "naoh" in norm:
        _add("8-01", 235)

    return boost


def search_catalog_mechanism(query: str) -> tuple[CatalogReaction | None, list[CatalogReaction]]:
    """Match a natural-language or reaction-step query against the Lu Tao 9th Edition mechanism catalog."""
    raw = query.strip()
    if not raw:
        return None, CATALOG_REACTIONS[:6]

    norm = _normalize_chem_text(raw)
    sig_boost = _score_chemical_signatures(norm)

    # Strip common Chinese question filler words for cleaner matching
    cleaned = re.sub(
        r"(请问|请解释|帮我画|展示|查看|什么是|的反应机理|反应机理|机理过程|机理|反应|怎么样|如何进行|\?|？)",
        " ",
        raw,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    raw_l = raw.lower()

    scored: list[tuple[int, CatalogReaction]] = []
    for item in CATALOG_REACTIONS:
        score = sig_boost.get(item.code, 0)
        fields = [
            (item.code.lower(), 120),
            (item.id.lower(), 110),
            (item.name_zh.lower(), 100),
            (item.name_en.lower(), 95),
            *[(a.lower(), 90) for a in item.aliases],
            (item.family.lower(), 40),
            (item.reagents.lower(), 35),
            (item.summary_zh.lower(), 20),
        ]
        for text, weight in fields:
            if not text:
                continue
            if cleaned and cleaned == text:
                score = max(score, weight + 60 + len(text) * 2)
            elif cleaned and cleaned in text:
                score = max(score, weight + len(cleaned) * 2)
            elif (text in raw_l or text in norm) and len(text) >= 2:
                score = max(score, weight + len(text) * 3)
            else:
                # Token overlap for multi-word queries
                tokens = [t for t in re.split(r"[\s,，、/+]+", cleaned) if len(t) >= 2]
                hits = sum(len(t) for t in tokens if t in text)
                if hits:
                    score = max(score, int(weight * 0.65) + hits * 4)
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return None, CATALOG_REACTIONS[:6]
    best = scored[0][1] if scored[0][0] >= 50 else None
    suggestions = [it for _, it in scored[:6]]
    return best, suggestions
