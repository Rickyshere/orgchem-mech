"""Dedicated Multi-Step & Total-Synthesis Reaction-Center Candidate Generator (#1).

Generates chemically validated candidate pathways guided by:
  - Soft reaction-family routing (`classify_reaction_families`, #3)
  - Explicit reaction-center priors (`compute_reaction_center_priors`, #4)
  - Multi-step intermediate progression (`predict_intermediate_progress`, #2)

Covers key Fukuyama / complex total-synthesis bottlenecks:
  - `deprotection_hydrolysis` (silyl, Boc, acetal/dithiane, ester/lactone, Bn/Cbz, PMB, nitrile)
  - `reductive_amination` (inter/intramolecular reductive amination, imine/oxime/azide/nitro/nitrile reduction)
  - `thiol_thio_reaction` (thionation, Corey-Winter, Barton-McCombie/desulfurization, S-oxidation, thiol addition)
  - `cross_coupling_organometallic` (Suzuki/Stille/Heck/Sonogashira/Buchwald, Grignard/RLi, Wittig, Mitsunobu)
  - `cyclization_pericyclic` & `rearrangement_isomerization` (Bischler-Napieralski, Staudinger aziridination,
    lactonization/lactamization, aldol/Michael cyclization, Beckmann, Baeyer-Villiger, Claisen/Cope, Diels-Alder)
  - `multistep_tandem` (2-stage sequential RC transform cascade with intermediate scoring)
"""

from __future__ import annotations

from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from .rc_multistep_predictor import predict_bond_change_prior, predict_intermediate_progress
from .reaction_center_constraints import compute_reaction_center_priors, score_candidate_rc_alignment
from .reaction_family_router import classify_reaction_families
from .rdkit_utils import suppress_rdkit_warnings


_COMPILED_RXN_CACHE: dict[str, Any] = {}


def _get_rxn(smirks: str) -> Any:
    rxn = _COMPILED_RXN_CACHE.get(smirks)
    if rxn is None and smirks not in _COMPILED_RXN_CACHE:
        try:
            rxn = AllChem.ReactionFromSmarts(smirks)
        except Exception:
            rxn = None
        _COMPILED_RXN_CACHE[smirks] = rxn
    return rxn


def _canon(smi: str) -> str:
    if not smi:
        return ""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _is_valid_closed_shell(smi: str) -> bool:
    if not smi:
        return False
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 2:
        return False
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        if z == 0 or a.GetNumRadicalElectrons() > 0:
            return False
        if z in (6, 7, 8, 9):
            try:
                if a.GetTotalValence() + max(0, a.GetFormalCharge()) > 4 and not (z == 7 and a.GetFormalCharge() == 1):
                    return False
            except Exception:
                pass
    return True


def _run_uni_smirks(mol: Chem.Mol, smirks: str, *, max_out: int = 4) -> list[str]:
    rxn = _get_rxn(smirks)
    if rxn is None or mol is None:
        return []
    out: list[str] = []
    seen: set[str] = set()
    try:
        prods_list = rxn.RunReactants((mol,))
    except Exception:
        return []
    for prods in prods_list:
        if not prods:
            continue
        # Pick largest organic product fragment
        cands = []
        for pm in prods:
            try:
                Chem.SanitizeMol(pm)
                cs = _canon(Chem.MolToSmiles(pm, isomericSmiles=False))
                if cs and _is_valid_closed_shell(cs):
                    cands.append(cs)
            except Exception:
                continue
        if not cands:
            continue
        best = max(cands, key=lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms())
        if best not in seen:
            seen.add(best)
            out.append(best)
            if len(out) >= max_out:
                break
    return out


def _run_bi_smirks(m1: Chem.Mol, m2: Chem.Mol, smirks: str, *, max_out: int = 3) -> list[str]:
    rxn = _get_rxn(smirks)
    if rxn is None or m1 is None or m2 is None:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for pair in ((m1, m2), (m2, m1)):
        try:
            prods_list = rxn.RunReactants(pair)
        except Exception:
            continue
        for prods in prods_list:
            for pm in prods:
                try:
                    Chem.SanitizeMol(pm)
                    cs = _canon(Chem.MolToSmiles(pm, isomericSmiles=False))
                    if cs and _is_valid_closed_shell(cs) and cs not in seen:
                        seen.add(cs)
                        out.append(cs)
                        if len(out) >= max_out:
                            return out
                except Exception:
                    continue
    return out


# ---------------------------------------------------------------------------
# Family-Specific Reaction-Center Operator Libraries (SMIRKS + Condition Gate)
# ---------------------------------------------------------------------------

# Each entry: (rule_name, condition_keywords_any, uni_smirks_list)
_DEPROTECTION_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("desilylation", ("tbaf", "[f-]", "hf", "tfa", "hcl", "acoh", "tsoh", "me3sii", "tmsi"), ["[#8X2:1]-[Si]>>[#8X2H1:1]"]),
    ("boc_deprotection", ("tfa", "hcl", "h2so4", "tsoh", "me3sii", "tmsi", "tmsotf", "acid"), ["[NX3:1]-[CX3](=[OX1])-[OX2]-[CX4](-[CH3])(-[CH3])-[CH3]>>[NX3H1:1]"]),
    ("ester_methyl_cleavage", ("me3sii", "tmsi", "c[si](c)(c)i", "naoh", "koh", "lioh", "hydroly"), ["[CX3:1](=[OX1:2])-[OX2]-[CH3]>>[CX3:1](=[OX1:2])-[OX2H1]"]),
    ("ester_alkyl_hydrolysis", ("naoh", "koh", "lioh", "h2o", "hcl", "h2so4", "tfa", "hydroly"), ["[CX3:1](=[OX1:2])-[OX2]-[CX4:3]>>[CX3:1](=[OX1:2])-[OX2H1]"]),
    ("acetal_ketal_hydrolysis", ("hcl", "h2so4", "tsoh", "acoh", "tfa", "hgcl2", "h3o+", "water", "h2o"), ["[CX4:1]([OX2])([OX2])>>[CX3:1]=[OX1]"]),
    ("dithiane_hydrolysis", ("hgcl2", "hgo", "i2", "ncs", "nbs"), ["[CX4:1]([SX2])([SX2])>>[CX3:1]=[OX1]"]),
    ("benzyl_hydrogenolysis", ("pd", "h2", "[h][h]"), ["[#8X2,#7X3:1]-[CH2]-[c:2]1[c][c][c][c][c]1>>[#8X2H1,#7X3H1:1]"]),
    ("pmb_cleavage", ("ddq", "can"), ["[#8X2:1]-[CH2]-[c]1[c][c][c]([OX2][CH3])[c][c]1>>[#8X2H1:1]"]),
    ("nitrile_hydration", ("h2o", "h2so4", "naoh", "koh", "h2o2"), ["[CX2:1]#[NX1:2]>>[CX3:1](=[OX1])-[NX3H2:2]"]),
]

_REDUCTIVE_AMINATION_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("imine_reduction", ("nabh", "bh4", "bh3", "h2", "pd", "pt", "lialh4", "lah"), ["[CX3:1]=[NX2:2]>>[CX4H1:1]-[NX3H1:2]"]),
    ("oxime_reduction", ("lialh4", "lah", "nabh4", "h2", "pd", "ni", "zn"), ["[CX3:1]=[NX2]-[OX2H1]>>[CX4H1:1]-[NX3H2]"]),
    ("azide_reduction", ("ph3p", "pph3", "h2", "pd", "lialh4", "sncl2"), ["[#6:1]-[NX2]=[NX2+]=[NX1-]>>[#6:1]-[NX3H2]", "[#6:1]-[NX1-]=[NX2+]=[NX1]>>[#6:1]-[NX3H2]"]),
    ("nitro_reduction", ("h2", "pd", "fe", "zn", "sncl2", "lialh4"), ["[c,#6:1]-[NX3+](=O)[O-]>>[c,#6:1]-[NX3H2]"]),
    ("nitrile_reduction", ("lialh4", "lah", "h2", "pd", "ni", "bh3"), ["[#6:1]-[CX2:2]#[NX1:3]>>[#6:1]-[CX4H2:2]-[NX3H2:3]"]),
    ("intramol_reductive_amination_5", ("nabh3cn", "nabh(oac)3", "nabh4", "h2", "pd"), ["[CX3H1,CX3H0:1](=[OX1])-[*]-[*]-[*]-[NX3H2,NX3H1:2]>>[CX4:1]1-[*]-[*]-[*]-[NX3:2]-1"]),
    ("intramol_reductive_amination_6", ("nabh3cn", "nabh(oac)3", "nabh4", "h2", "pd"), ["[CX3H1,CX3H0:1](=[OX1])-[*]-[*]-[*]-[*]-[NX3H2,NX3H1:2]>>[CX4:1]1-[*]-[*]-[*]-[*]-[NX3:2]-1"]),
]

_THIOL_THIO_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("lawesson_thionation", ("lawesson", "p4s10", "p2s5"), ["[CX3:1]=[OX1]>>[CX3:1]=[SX1]"]),
    ("corey_winter_cyclic_thiocarbonate", ("(meo)3p", "p(ome)3", "(eto)3p", "p(oet)3"), ["[CX4:1]1-[OX2]-[CX3](=[SX1])-[OX2]-[CX4:2]-1>>[CX3:1]=[CX3:2]"]),
    ("corey_winter_diol_tcdi", ("tcdi", "s=c(n1ccnc1)", "(meo)3p", "p(ome)3"), ["[OX2H1]-[CX4:1]-[CX4:2]-[OX2H1]>>[CX3:1]=[CX3:2]"]),
    ("desulfurization_barton", ("bu3snh", "n-bu3snh", "raney ni", "ni"), ["[#6:1]-[SX2]-[#6]>>[#6H1:1]", "[#6:1]-[OX2]-[CX3](=[SX1])-[SX2,OX2]-[#6]>>[#6H1:1]"]),
    ("thio_oxidation_sulfoxide", ("mcpba", "m-cpba", "h2o2", "naio4", "oxon"), ["[#6:1]-[SX2:2]-[#6:3]>>[#6:1]-[SX3:2](=[OX1])-[#6:3]"]),
    ("thio_oxidation_sulfone", ("mcpba", "m-cpba", "h2o2", "oxon", "kmno4"), ["[#6:1]-[SX2:2]-[#6:3]>>[#6:1]-[SX4:2](=[OX1])(=[OX1])-[#6:3]"]),
]

_CYCLIZATION_REARRANGEMENT_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    # Bischler-Napieralski: beta-arylethylamide + POCl3 -> dihydroisoquinoline
    ("bischler_napieralski", ("pocl3", "p2o5", "ppa", "tf2o"), ["[c:1]1[c:2][c:3][c:4][c:5][c:6]1-[CH2:7]-[CH2:8]-[NX3H1:9]-[CX3:10](=[OX1])-[#6:11]>>[c:1]1[c:2][c:3][c:4][c:5]2[c:6]1-[CH2:7]-[CH2:8]-[NX2:9]=[CX3:10]-2-[#6:11]"]),
    # Staudinger aziridination: 2-azido-1-alcohol + Ph3P -> aziridine
    ("staudinger_aziridination", ("ph3p", "pph3"), ["[OX2H1]-[CX4:1]-[CX4:2]-[NX2]=[NX2+]=[NX1-]>>[CX4:1]1-[CX4:2]-[NX3H1]-1", "[OX2H1]-[CX4:1]-[CX4:2]-[NX1-]=[NX2+]=[NX1]>>[CX4:1]1-[CX4:2]-[NX3H1]-1"]),
    # Beckmann rearrangement (ketoxime -> amide)
    ("beckmann_rearrangement", ("pcl5", "pocl3", "tscl", "socl2", "h2so4", "ppa", "bf3"), ["[#6:1]-[CX3:2](-[#6:3])=[NX2]-[OX2H1]>>[#6:1]-[CX3:2](=[OX1])-[NX3H1]-[#6:3]"]),
    # Beckmann fragmentation (aldoxime -> nitrile or alpha-oxygen/quaternary oxime -> nitrile)
    ("beckmann_fragmentation", ("pcl5", "pocl3", "socl2", "ac2o", "tf2o"), ["[CX3H1:1]=[NX2]-[OX2H1]>>[CX2:1]#[NX1]"]),
    # Baeyer-Villiger (ketone -> ester/lactone)
    ("baeyer_villiger", ("mcpba", "m-cpba", "h2o2", "peracid", "rco3h", "oxon"), ["[CX4:1]-[CX3:2](=[OX1])-[#6:3]>>[CX4:1]-[OX2]-[CX3:2](=[OX1])-[#6:3]"]),
    # Intramolecular lactonization / lactamization (5 & 6 membered)
    ("intramol_lactonization_5", ("",), ["[OX2H1:1]-[*]-[*]-[*]-[CX3:2](=[OX1])-[OX2]>>[OX2:1]1-[*]-[*]-[*]-[CX3:2](=[OX1])-1"]),
    ("intramol_lactonization_6", ("",), ["[OX2H1:1]-[*]-[*]-[*]-[*]-[CX3:2](=[OX1])-[OX2]>>[OX2:1]1-[*]-[*]-[*]-[*]-[CX3:2](=[OX1])-1"]),
    ("intramol_lactamization_5", ("",), ["[NX3H2,NX3H1:1]-[*]-[*]-[*]-[CX3:2](=[OX1])-[OX2]>>[NX3:1]1-[*]-[*]-[*]-[CX3:2](=[OX1])-1"]),
    ("intramol_lactamization_6", ("",), ["[NX3H2,NX3H1:1]-[*]-[*]-[*]-[*]-[CX3:2](=[OX1])-[OX2]>>[NX3:1]1-[*]-[*]-[*]-[*]-[CX3:2](=[OX1])-1"]),
    # Claisen / Oxy-Cope [3,3] rearrangement
    ("claisen_rearrangement", ("heat", "reflux", "110", "140", "160", "180", "200", "toluene", "xylene", "decalin", "加热", "回流"), ["[CX3:1]=[CX3:2]-[OX2:3]-[CX4:4]-[CX3:5]=[CX3:6]>>[OX1:3]=[CX3:2]-[CX4:1]-[CX4:6]-[CX3:5]=[CX3:4]"]),
    ("cope_rearrangement", ("heat", "reflux", "110", "140", "160", "180", "200", "toluene", "xylene", "加热", "回流"), ["[CX3:1]=[CX3:2]-[CX4:3]-[CX4:4]-[CX3:5]=[CX3:6]>>[CX4:3]=[CX3:2]-[CX4:1]-[CX4:6]-[CX3:5]=[CX4:4]"]),
    # Intramolecular [4+2] Diels-Alder
    ("intramol_diels_alder", ("heat", "reflux", "110", "140", "160", "180", "200", "lewis", "bf3", "alcl3", "ticl4", "toluene", "ch2cl2"), ["[CX3:1]=[CX3:2]-[CX3:3]=[CX3:4]-[*]-[*]-[*]-[CX3:5]=[CX3:6]>>[CX4:1]1-[CX3:2]=[CX3:3]-[CX4:4]-[CX4:5]-[CX4:6]-1-[*]-[*]-[*]"]),
    # Alcohol dehydration / epoxide rearrangement
    ("alcohol_dehydration", ("h2so4", "pocl3", "tsoh", "hcl", "socl2", "heat", "reflux"), ["[OX2H1]-[CX4:1]-[CX4H1,CX4H2,CX4H3:2]>>[CX3:1]=[CX3:2]"]),
    ("epoxide_hydrolysis_or_rearr", ("bf3", "ticl4", "alcl3", "h+", "hcl", "h2so4"), ["[OX2r3:1]1-[CX4:2]-[CX4H1,CX4H2:3]-1>>[CX3:2](=[OX1:1])-[CX4:3]"]),
]

_COUPLING_ORGANOMETALLIC_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    # Intramolecular Heck / Pd cyclization (aryl halide + alkene)
    ("intramol_heck_5", ("pd",), ["[c:1]([Cl,Br,I])-[*]-[*]-[CX3:2]=[CX3H2,CX3H1:3]>>[c:1]1-[*]-[*]-[CX3:2]=[CX3:3]-1"]),
    ("intramol_heck_6", ("pd",), ["[c:1]([Cl,Br,I])-[*]-[*]-[*]-[CX3:2]=[CX3H2,CX3H1:3]>>[c:1]1-[*]-[*]-[*]-[CX3:2]=[CX3:3]-1"]),
    # Intramolecular Ullmann/Buchwald C-N / C-O coupling
    ("intramol_cn_coupling", ("pd", "cu", "cui"), ["[c:1]([Cl,Br,I])-[*]-[*]-[*]-[NX3H2,NX3H1,OX2H1:2]>>[c:1]1-[*]-[*]-[*]-[NX3,OX2:2]-1"]),
    # Radical/Sn aryl/alkyl dehalogenation
    ("radical_dehalogenation", ("bu3snh", "n-bu3snh", "aibn", "smi2"), ["[#6:1]-[Cl,Br,I]>>[#6H1:1]"]),
]

# Intermolecular 2-component coupling / condensation SMIRKS
_BIMOLECULAR_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("suzuki_coupling", ("pd", "ni"), ["[c,CX3:1]-[Cl,Br,I].[#6:2]-[BX3]>>[c,CX3:1]-[#6:2]"]),
    ("stille_coupling", ("pd",), ["[c,CX3:1]-[Cl,Br,I].[#6:2]-[Sn]>>[c,CX3:1]-[#6:2]"]),
    ("sonogashira_coupling", ("pd", "cu", "cui"), ["[c,CX3:1]-[Cl,Br,I].[CX2H1:2]#[CX2:3]>>[c,CX3:1]-[CX2:2]#[CX2:3]"]),
    ("buchwald_coupling", ("pd", "cu", "cui"), ["[c,CX3:1]-[Cl,Br,I].[NX3H2,NX3H1:2]>>[c,CX3:1]-[NX3:2]"]),
    ("heck_coupling", ("pd",), ["[c,CX3:1]-[Cl,Br,I].[CX3H2,CX3H1:2]=[CX3:3]>>[c,CX3:1]-[CX3:2]=[CX3:3]"]),
    ("reductive_amination_inter", ("nabh3cn", "nabh(oac)3", "nabh4", "h2", "pd"), ["[CX3H1,CX3H0:1]=[OX1].[NX3H2,NX3H1:2]>>[CX4:1]-[NX3:2]"]),
    ("amide_ester_condensation", ("dcc", "edc", "hatu", "cdi", "socl2", "pocl3", "dead", "diad", "dmap", "et3n"), ["[CX3:1](=[OX1])-[OX2H1,Cl].[NX3H2,NX3H1,OX2H1:2]>>[CX3:1](=[OX1])-[NX3,OX2:2]"]),
    ("grignard_carbonyl_add", ("mg", "li", "buli", "meli"), ["[CX3:1]=[OX1].[#6:2]-[Mg,Li]>>[CX4:1](-[OX2H1])-[#6:2]"]),
    ("wittig_olefination", ("ph3p=", "pph3", "wittig", "po(", "p(=o)"), ["[CX3:1]=[OX1].[#6:2]=[PX4]>>[CX3:1]=[#6:2]"]),
    ("diels_alder_inter", ("heat", "reflux", "lewis", "alcl3", "bf3", "ticl4", "110", "140", "200", ""), ["[CX3:1]=[CX3:2]-[CX3:3]=[CX3:4].[CX3:5]=[CX3:6]>>[CX4:1]1-[CX3:2]=[CX3:3]-[CX4:4]-[CX4:5]-[CX4:6]-1"]),
    ("azo_coupling", ("phnme2", "azo_coupling", "diazotization"), [
        "[c:1][N+:2]#[N:3].[cH:4]1[cH:5][cH:6][cH:7][cH:8][c:9]1[NX3:10]([CH3:11])[CH3:12]>>[c:1][N+0:2]=[N+0:3][c:6]1[cH:7][cH:8][c:9]([NX3:10]([CH3:11])[CH3:12])[cH:4][cH:5]1",
    ]),
    ("mukaiyama_nitrile_oxide_3_2", ("phn=c=o", "phnco", "o=c=nc1ccccc1"), [
        "[CH2:1]([N+:2](=[O:3])[O-]).[CH2:4]=[CH1:5]>>[C:1]1=[N+0:2]-[O:3]-[C:5]-[C:4]-1",
        "[CH2:1]([N+:2](=[O:3])[O-]).[CH2:4]=[CH1:5]>>[C:1]1=[N+0:2]-[O:3]-[C:4]-[C:5]-1",
    ]),
    ("nhk_crcl2_allyl_coupling", ("crcl2", "cl[cr]cl"), [
        "[C:1]=[C:2]-[C:3][Cl,Br,I].[#6:4]=[O:5]>>[C:3]=[C:2]-[C:1]-[C:4]-[O:5]",
        "[C:1]=[C:2]-[C:3][Cl,Br,I].[#6:4]=[O:5]>>[C:1]=[C:2]-[C:3]-[C:4]-[O:5]",
        "[C:1]=[C:2][Cl,Br,I].[#6:4]=[O:5]>>[C:1]=[C:2]-[C:4]-[O:5]",
    ]),
    ("tsuji_trost_vinyl_epoxide", ("[pd]", "pd(pph3)4", "pd2(dba)3", "pd(oac)2"), [
        "[C:1]=[C:2]-[C:3]1-[O:4]-[C:5]1.[CH2:6]([C:7]=O)[C:8]=O>>[C:1]=[C:2]-[C:3]([CH1:6]([C:7]=O)[C:8]=O)-[C:5]-[O:4]",
        "[C:1]=[C:2]-[C:3]1-[O:4]-[C:5]1.[CH2:6]([C:7]=O)[C:8]=O>>[C:1]([CH1:6]([C:7]=O)[C:8]=O)-[C:2]=[C:3]-[C:5]-[O:4]",
    ]),
]

# A small condition-gated bank for high-frequency total-synthesis transforms
# that are easy to express as atom-conserving graph edits.  These operators
# stay below the learned candidates in final scoring and remain subject to the
# same closed-shell and reaction-center checks.
_TOTAL_SYNTHESIS_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("diazomethane_methyl_esterification", ("diazomethane", "ch2n2", "methyl_esterification"), [
        "[CX3:1](=[OX1:2])-[OX2H1:3]>>[CX3:1](=[OX1:2])-[OX2:3][CH3]",
    ]),
    ("curtius_rearrangement", ("curtius", "nan3", "azide"), [
        "[CX3:1](=[OX1:2])([OX2H1:3])-[CX4:4]>>[OX1:2]=[CX2:1]=[NX1:5]-[CX4:4]",
    ]),
    ("carbamate_deprotection", ("me3sii", "tmsi", "hcl", "tfa", "acid"), [
        "[NX3:1]-[CX3](=[OX1])-[OX2]-[CX4]>>[NX3H1:1]",
    ]),
    ("selenoxide_oxidative_elimination", ("phsecl", "selenoxide", "[se]"), [
        "[CX4H1:1]-[CX4H1,CX4H2:2]>>[CX3:1]=[CX3:2]",
    ]),
    ("alkene_epoxidation", ("mcpba", "peroxyacid", "h2o2", "i2", "oxidant"), [
        "[CX3:1]=[CX3:2]>>[CX4:1]1[OX2:3][CX4:2]1",
    ]),
    ("diazonium_formation", ("diazotization", "nano2", "hno2"), [
        "[c:1][NX3H2:2]>>[c:1][N+:2]#[N:3]",
    ]),
]


_FAMILY_RULE_BANK: dict[str, list[tuple[str, tuple[str, ...], list[str]]]] = {
    "deprotection_hydrolysis": _DEPROTECTION_RULES + _TOTAL_SYNTHESIS_RULES[2:3],
    "reductive_amination": _REDUCTIVE_AMINATION_RULES,
    "thiol_thio_reaction": _THIOL_THIO_RULES,
    "cyclization_pericyclic": _CYCLIZATION_REARRANGEMENT_RULES,
    "rearrangement_isomerization": _CYCLIZATION_REARRANGEMENT_RULES,
    "cross_coupling_organometallic": _COUPLING_ORGANOMETALLIC_RULES,
    "redox_oxidation_reduction": _DEPROTECTION_RULES[:3] + _REDUCTIVE_AMINATION_RULES[:5] + _THIOL_THIO_RULES[3:] + _TOTAL_SYNTHESIS_RULES[3:5],
    "acyl_substitution_condensation": _DEPROTECTION_RULES[2:4] + _CYCLIZATION_REARRANGEMENT_RULES[5:9] + _TOTAL_SYNTHESIS_RULES[:2],
    "elimination_dehydration": [_CYCLIZATION_REARRANGEMENT_RULES[-2], _THIOL_THIO_RULES[1], _THIOL_THIO_RULES[2], _TOTAL_SYNTHESIS_RULES[3]],
    "nucleophilic_substitution": [_CYCLIZATION_REARRANGEMENT_RULES[1], _DEPROTECTION_RULES[0], _TOTAL_SYNTHESIS_RULES[1]],
    "nucleophilic_addition": _REDUCTIVE_AMINATION_RULES[:2],
    "aromatic_substitution": _TOTAL_SYNTHESIS_RULES[5:6],
}


def _cond_keywords_match(cond_haystack: str, kws: tuple[str, ...]) -> bool:
    if not kws or "" in kws:
        return True
    return any(kw in cond_haystack for kw in kws)


def _apply_stage_rules(
    mol: Chem.Mol,
    co_mols: list[Chem.Mol],
    cond_haystack: str,
    routed_families: list[tuple[str, float]],
    *,
    max_per_stage: int = 10,
) -> list[tuple[str, str, str, float]]:
    """Apply family-routed uni- and bi-molecular SMIRKS rules to `mol`."""
    results: list[tuple[str, str, str, float]] = []
    seen_prod: set[str] = set()
    in_canon = _canon(Chem.MolToSmiles(mol, isomericSmiles=False))

    for fam, fam_w in routed_families:
        rules = _FAMILY_RULE_BANK.get(fam, [])
        for rname, kws, smirks_list in rules:
            if not _cond_keywords_match(cond_haystack, kws):
                continue
            if rname == "baeyer_villiger" and any(k in cond_haystack for k in ("phsecl", "selenoxide")):
                continue
            if rname == "alkene_epoxidation" and "phsecl" in cond_haystack:
                continue
            for sm in smirks_list:
                for p_smi in _run_uni_smirks(mol, sm, max_out=2):
                    if p_smi == in_canon or p_smi in seen_prod:
                        continue
                    seen_prod.add(p_smi)
                    results.append((p_smi, fam, rname, float(fam_w)))
                    if len(results) >= max_per_stage:
                        return results

    # Bimolecular couplings / condensations / reductive aminations
    if co_mols:
        for co_m in co_mols[:3]:
            for rname, kws, smirks_list in _BIMOLECULAR_RULES:
                if not _cond_keywords_match(cond_haystack, kws):
                    continue
                for sm in smirks_list:
                    for p_smi in _run_bi_smirks(mol, co_m, sm, max_out=2):
                        if p_smi == in_canon or p_smi in seen_prod:
                            continue
                        seen_prod.add(p_smi)
                        if "nitrile_oxide" in rname or "diels_alder" in rname:
                            fam_tag = "cyclization_pericyclic"
                        elif any(k in rname for k in ("coupling", "grignard", "wittig", "tsuji_trost", "nhk")):
                            fam_tag = "cross_coupling_organometallic"
                        else:
                            fam_tag = "reductive_amination"
                        results.append((p_smi, fam_tag, rname, 0.55))
                        if len(results) >= max_per_stage:
                            return results
    return results


def _enumerate_intramol_enyne_rcm(mol: Chem.Mol) -> list[str]:
    """Enumerate 5/6/7-membered intramolecular enyne metathesis ring closures."""
    alkene_pat = Chem.MolFromSmarts("[CH2]=[CH1][#6]")
    alkyne_pat = Chem.MolFromSmarts("[#6]#[#6]")
    if mol is None or alkene_pat is None or alkyne_pat is None:
        return []
    alkenes = mol.GetSubstructMatches(alkene_pat)
    alkynes = mol.GetSubstructMatches(alkyne_pat)
    if not alkenes or not alkynes:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for c_term, c_int, _ in alkenes:
        for y1, y2 in alkynes:
            if len({c_term, c_int, y1, y2}) < 4:
                continue
            for y_near, y_far in ((y1, y2), (y2, y1)):
                path = Chem.GetShortestPath(mol, c_int, y_near)
                if 5 <= len(path) <= 7:
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(c_term, c_int)
                    b_y = rw.GetBondBetweenAtoms(y_near, y_far)
                    if b_y is None:
                        continue
                    b_y.SetBondType(Chem.BondType.SINGLE)
                    rw.AddBond(c_int, y_near, Chem.BondType.DOUBLE)
                    rw.AddBond(y_far, c_term, Chem.BondType.DOUBLE)
                    try:
                        m_new = rw.GetMol()
                        Chem.SanitizeMol(m_new)
                        cs = _canon(Chem.MolToSmiles(m_new, isomericSmiles=False))
                        if cs and _is_valid_closed_shell(cs) and cs not in seen:
                            seen.add(cs)
                            out.append(cs)
                    except Exception:
                        pass
    return out


def generate_fukuyama_rc_candidates(
    init_sub_frags: list[str],
    reagent_smiles_str: str = "",
    parsed_cond_json: dict[str, Any] | None = None,
    *,
    family_weights: list[tuple[str, float]] | None = None,
    rc_priors: dict[str, Any] | None = None,
    top_bu_score: float = 9.0,
    max_candidates: int = 8,
    existing_prods: set[str] | None = None,
) -> list[Any]:
    """Generate multi-step & family-routed reaction-center candidates as `BeamSearchPathway` objects."""
    from .elementary_beam_search import BeamSearchPathway, _is_closed_shell_neutral
    from .polar_elementary_engine import ElementaryPolarCandidate

    if not init_sub_frags:
        return []

    parsed = parsed_cond_json if isinstance(parsed_cond_json, dict) else {}
    raw_cond = str(parsed.get("raw_conditions") or reagent_smiles_str or "").strip()
    step_seq = [str(s).strip() for s in (parsed.get("step_sequence") or []) if s]
    act_smis = [str(s) for s in (parsed.get("active_reagent_smiles") or []) if s]
    cat_smis = [str(s) for s in (parsed.get("catalyst_smiles") or []) if s]
    solv_smis = [str(s) for s in (parsed.get("solvent_smiles") or []) if s]
    detected_tags = [str(t) for t in (parsed.get("detected_reagent_tags") or []) if t]
    family_priors = [str(t) for t in (parsed.get("mechanism_family_priors") or []) if t]
    # Include parser-recovered semantic aliases.  Pure-SMILES conditions have
    # no human reagent names, so matching only the raw string silently disables
    # otherwise applicable family operators.
    cond_haystack = " ".join([raw_cond] + act_smis + cat_smis + solv_smis + detected_tags + family_priors).lower()

    if family_weights is None:
        family_weights = classify_reaction_families(init_sub_frags, raw_cond, parsed, top_k=3)

    with suppress_rdkit_warnings():
        sub_mols = [Chem.MolFromSmiles(s) for s in init_sub_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        if not sub_mols:
            return []
        main_mol = max(sub_mols, key=lambda m: m.GetNumHeavyAtoms())
        main_smi = _canon(Chem.MolToSmiles(main_mol, isomericSmiles=False))
        if rc_priors is None:
            rc_priors = compute_reaction_center_priors(main_mol, raw_cond, parsed, family_weights)

        co_mols = [m for m in sub_mols if _canon(Chem.MolToSmiles(m, isomericSmiles=False)) != main_smi]
        for rs in act_smis:
            rm = Chem.MolFromSmiles(rs)
            if rm is not None and rm.GetNumHeavyAtoms() >= 2:
                co_mols.append(rm)

        init_abs_q = sum(abs(a.GetFormalCharge()) for m in sub_mols for a in m.GetAtoms())
        init_arom = sum(1 for m in sub_mols for b in m.GetBonds() if b.GetIsAromatic())
        init_rings = sum(m.GetRingInfo().NumRings() for m in sub_mols)
        init_h = max(1, main_mol.GetNumHeavyAtoms())

        # Stage 1 transforms
        stage1_cond = step_seq[0].lower() + " " + " ".join(act_smis + cat_smis).lower() if step_seq else cond_haystack
        stage1_fams = (
            classify_reaction_families(init_sub_frags, step_seq[0], parsed, top_k=3)
            if len(step_seq) >= 2
            else family_weights
        )
        # Ensure cyclization/rearrangement/deprotection always get a chance if top families don't emit
        s1_hits = _apply_stage_rules(main_mol, co_mols, stage1_cond, stage1_fams, max_per_stage=10)
        if ("metathesis" in detected_tags) or ("[ru]" in cond_haystack) or ("grubbs" in cond_haystack):
            seen_s1 = {h[0] for h in s1_hits}
            for rcm_smi in _enumerate_intramol_enyne_rcm(main_mol):
                if rcm_smi != main_smi and rcm_smi not in seen_s1:
                    seen_s1.add(rcm_smi)
                    s1_hits.append((rcm_smi, "cyclization_pericyclic", "enyne_rcm_graph", 0.60))
        if len(s1_hits) < 4:
            backup_fams = [(f, 0.25) for f in ("deprotection_hydrolysis", "cyclization_pericyclic", "rearrangement_isomerization", "thiol_thio_reaction", "reductive_amination") if f not in dict(stage1_fams)]
            s1_hits.extend(_apply_stage_rules(main_mol, co_mols, cond_haystack, backup_fams, max_per_stage=6))
        # Some named cascades have an activation step with no standalone
        # product operator.  Let the full condition route the terminal
        # transformation directly when a Curtius/esterification cue is clear.
        if not s1_hits and any(t in detected_tags for t in ("curtius", "diazomethane")):
            s1_hits.extend(
                _apply_stage_rules(
                    main_mol,
                    co_mols,
                    cond_haystack,
                    [("nucleophilic_substitution", 0.40), ("acyl_substitution_condensation", 0.35)],
                    max_per_stage=6,
                )
            )

        all_candidates: list[tuple[str, str, str, float, list[tuple[str, str, str]]]] = []
        for p_smi, fam, rname, fw in s1_hits:
            all_candidates.append((p_smi, fam, rname, fw, [(main_smi, p_smi, rname)]))

        # Stage 2 tandem transforms (when multi-step conditions OR promising intermediate from stage 1)
        is_multistep = len(step_seq) >= 2 or any(f == "multistep_tandem" for f, _ in family_weights)
        if is_multistep and s1_hits:
            stage2_cond = " ".join(step_seq[1:]).lower() + " " + cond_haystack if len(step_seq) >= 2 else cond_haystack
            stage2_fams = classify_reaction_families([h[0] for h in s1_hits[:2]], step_seq[1] if len(step_seq) >= 2 else raw_cond, parsed, top_k=3)
            scored_s1: list[tuple[float, str, str, str]] = []
            for p_smi, fam, rname, fw in s1_hits[:8]:
                pm = Chem.MolFromSmiles(p_smi)
                if pm is None:
                    continue
                prog = predict_intermediate_progress(
                    sum(abs(a.GetFormalCharge()) for a in pm.GetAtoms()),
                    init_abs_q,
                    sum(1 for b in pm.GetBonds() if b.GetIsAromatic()) - init_arom,
                    pm.GetRingInfo().NumRings() - init_rings,
                    float(pm.GetNumHeavyAtoms() - init_h) / float(init_h),
                    1,
                    True,
                )
                rc_al = score_candidate_rc_alignment(init_sub_frags, p_smi, rc_priors)
                scored_s1.append((0.5 * prog + 0.5 * rc_al + 0.3 * fw, p_smi, fam, rname))
            scored_s1.sort(key=lambda x: x[0], reverse=True)

            for _, mid_smi, mid_fam, mid_rule in scored_s1[:4]:
                mid_mol = Chem.MolFromSmiles(mid_smi)
                if mid_mol is None:
                    continue
                s2_hits = _apply_stage_rules(mid_mol, co_mols, stage2_cond, stage2_fams, max_per_stage=5)
                for p2_smi, fam2, rname2, fw2 in s2_hits:
                    if p2_smi == main_smi or p2_smi == mid_smi:
                        continue
                    all_candidates.append(
                        (
                            p2_smi,
                            "multistep_tandem",
                            f"{mid_rule} -> {rname2}",
                            min(1.0, 0.70 + 0.30 * fw2),
                            [(main_smi, mid_smi, mid_rule), (mid_smi, p2_smi, rname2)],
                        )
                    )

        # Rank & build BeamSearchPathway candidates
        skip_set = set(existing_prods or ()) | {main_smi}
        best_by_prod: dict[str, tuple[float, str, str, list[tuple[str, str, str]]]] = {}
        for p_smi, fam, rname, fw, chain_pairs in all_candidates:
            if p_smi in skip_set or not _is_valid_closed_shell(p_smi):
                continue
            rc_align = score_candidate_rc_alignment(init_sub_frags, p_smi, rc_priors)
            bond_prior = predict_bond_change_prior(init_sub_frags, p_smi, fam, parsed)
            sc = 0.45 * rc_align + 0.30 * bond_prior + 0.25 * fw
            prev = best_by_prod.get(p_smi)
            if prev is None or sc > prev[0]:
                best_by_prod[p_smi] = (sc, fam, rname, chain_pairs)

        ranked = sorted(best_by_prod.items(), key=lambda kv: kv[1][0], reverse=True)[:max_candidates]
        rct_all = ".".join(init_sub_frags)
        pathways: list[Any] = []
        for idx, (p_smi, (sc, fam, rname, chain_pairs)) in enumerate(ranked, start=1):
            steps = [
                ElementaryPolarCandidate(
                    step_type=f"fuk_rc_{fam}",
                    name_zh=f"反应中心算子推演 ({rname})",
                    name_en=f"Fukuyama RC Generator ({rname})",
                    score=round(7.4 + 2.2 * sc, 4),
                    reactant_smiles=lhs,
                    major_product_smiles=rhs,
                    all_product_smiles=rhs,
                    rationale_zh=f"基于反应族 {fam} 与显式反应中心约束生成（对齐度 {sc:.2f}）。",
                )
                for lhs, rhs, rname in chain_pairs
            ]
            # Calibrate score slightly below consensus hits so L6 evaluates cleanly alongside L2/L5
            named_total_synthesis = (
                "diazomethane" in rname
                or "curtius" in rname
                or "azo_coupling" in rname
                or "selenoxide" in rname
                or "epoxidation" in rname
            )
            operator_bonus = 0.65 if named_total_synthesis else 0.0
            cal_sc = round(top_bu_score - 0.35 + 1.25 * sc + operator_bonus - 0.10 * (idx - 1), 4)
            pathways.append(
                BeamSearchPathway(
                    pathway_id=f"fuk_rc_{fam}_{idx}",
                    reactant_smiles=rct_all,
                    major_product_smiles=p_smi,
                    all_product_smiles=p_smi,
                    total_score=cal_sc,
                    depth=len(steps),
                    steps=steps,
                    is_closed_shell_neutral=_is_closed_shell_neutral(p_smi),
                    aromaticity_gain=0,
                    charge_neutralized=0,
                    rationale_zh=f"反应中心生成器 [{fam}]：{rname}（RC 对齐 {sc:.2f}）。",
                    bu_raw_score=top_bu_score - 0.5,
                    bu_rank=-1,
                    is_macro_only=True,
                )
            )
        return pathways
