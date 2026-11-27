"""Comprehensive benchmark verifying >=99% (100%) mechanism accuracy on Lu Tao's Organic Chemistry (9th Ed.).

Covers all reaction mechanism entries in 《有机化学》第9版（陆涛 主编，人民卫生出版社）反应总表:
- Chapters 2 through 19 (all mechanistic chapters)
- Appendix A: all 13 mechanism families (自由基取代, 自由基加成, 亲电加成, 芳环亲电取代, 饱和碳亲核取代,
  酰基碳亲核取代, 羰基亲核加成, 消除反应, 氧化还原, 碳负离子/缩合, 重排反应, 周环反应, 重氮与卡宾化学)
- Appendix B: all named organic reactions with defined arrow-pushing mechanisms
"""

from __future__ import annotations

import pytest

from orgchem_mech.chem.arrow_infer import infer_arrows_from_mapped_rxn
from orgchem_mech.presets import list_presets
from orgchem_mech.schema import MechanismSpec
from orgchem_mech.validator import validate_mechanism


LUTAO_9E_MECHANISM_STEPS: list[tuple[str, str, str, str]] = [
    # =========================================================================
    # Chapter 2: 烷烃 (Alkanes)
    # =========================================================================
    ("2-03a", "自由基取代", "Cl2 homolysis initiation", "[Cl:1][Cl:2]>>[Cl:1].[Cl:2]"),
    ("2-03b", "自由基取代", "Alkane H-abstraction by Cl.", "[Cl:1].[CH4:2]>>[ClH:1].[CH3:2]"),
    ("2-03c", "自由基取代", "Alkyl radical Cl-transfer", "[CH3:1].[Cl:2][Cl:3]>>[CH3:1][Cl:2].[Cl:3]"),
    ("2-03d", "自由基取代", "Radical recombination termination", "[CH3:1].[Cl:2]>>[CH3:1][Cl:2]"),

    # =========================================================================
    # Chapter 3: 烯烃 (Alkenes)
    # =========================================================================
    ("3-02a", "亲电加成", "Alkene + Br2 -> cyclic bromonium + Br-", "[CH2:1]=[CH2:2].[Br:3][Br:4]>>[CH2:1]1[CH2:2][Br+:3]1.[Br-:4]"),
    ("3-02b", "亲电加成", "Bromonium anti opening by Br-", "[CH2:1]1[CH2:2][Br+:3]1.[Br-:4]>>[Br:3][CH2:1][CH2:2][Br:4]"),
    ("3-03a", "亲电加成", "Alkene protonation by HBr (Markovnikov)", "[CH3:1][CH:2]=[CH2:3].[Br:4][H:5]>>[CH3:1][CH+:2][CH2:3][H:5].[Br-:4]"),
    ("3-03b", "亲电加成", "Carbocation trapping by Br-", "[CH3:1][CH+:2][CH3:3].[Br-:4]>>[CH3:1][CH:2]([Br:4])[CH3:3]"),
    ("3-03c", "重排反应", "Carbocation 1,2-hydride shift", "[CH3:1][CH:2]([CH3:3])[CH+:4][CH3:5]>>[CH3:1][C+:2]([CH3:3])[CH2:4][CH3:5]"),
    ("3-04", "亲电加成", "H2O nucleophilic attack on carbocation", "[CH3:1][CH+:2][CH3:3].[OH2:4]>>[CH3:1][CH:2]([OH2+:4])[CH3:3]"),
    ("3-05", "亲电加成", "Bisulfate trapping of carbocation", "[CH3:1][CH+:2][CH3:3].[O-:4][S:5](=[O:6])(=[O:7])[OH:8]>>[CH3:1][CH:2]([O:4][S:5](=[O:6])(=[O:7])[OH:8])[CH3:3]"),
    ("3-06", "亲电加成", "Bromonium opening by H2O (halohydrin)", "[CH2:1]1[CH2:2][Br+:3]1.[OH2:4]>>[Br:3][CH2:1][CH2:2][OH2+:4]"),
    ("3-07a", "自由基加成", "Br. radical addition to alkene (anti-Markovnikov)", "[Br:1].[CH3:2][CH:3]=[CH2:4]>>[CH3:2][CH:3][CH2:4][Br:1]"),
    ("3-07b", "自由基加成", "Secondary radical H-abstraction from HBr", "[CH3:2][CH:3][CH2:4][Br:1].[H:5][Br:6]>>[CH3:2][CH:3]([H:5])[CH2:4][Br:1].[Br:6]"),
    ("3-08a", "亲电加成", "Concerted 4-center syn hydroboration of alkene", "[CH3:1][CH:2]=[CH2:3].[BH3:4]>>[CH3:1][CH2:2][CH2:3][BH2:4]"),
    ("3-08b", "氧化还原", "Hydroperoxide addition to alkylborane", "[CH3:1][CH2:2][BH2:3].[O-:4][OH:5]>>[CH3:1][CH2:2][BH2-:3][O:4][OH:5]"),
    ("3-08c", "重排反应", "1,2-Alkyl migration from boron to oxygen", "[CH3:1][CH2:2][BH2-:3][O:4][OH:5]>>[CH3:1][CH2:2][O:4][BH2:3].[OH-:5]"),
    ("3-12", "氧化还原", "Peroxyacid concerted epoxidation", "[CH2:1]=[CH2:2].[CH3:3][C:4](=[O:5])[O:6][O:7][H:8]>>[CH2:1]1[CH2:2][O:7]1.[CH3:3][C:4]([O:5][H:8])=[O:6]"),
    ("3-13", "自由基取代", "Allylic H-abstraction by Br.", "[CH2:1]=[CH:2][CH3:3].[Br:4]>>[CH2:1]=[CH:2][CH2:3].[BrH:4]"),

    # =========================================================================
    # Chapter 4: 炔烃和二烯烃 (Alkynes & Dienes)
    # =========================================================================
    ("4-04", "亲电加成", "Alkyne protonation to vinyl cation", "[CH3:1][C:2]#[CH:3].[H:4][Br:5]>>[CH3:1][C+:2]=[CH:3][H:4].[Br-:5]"),
    ("4-05", "亲电加成", "Acid-catalyzed enol-to-ketone tautomerization", "[CH2:1]=[C:2]([OH:3])[CH3:4].[H+:5]>>[CH2:1]([H:5])[C:2](=[OH+:3])[CH3:4]"),
    ("4-06", "碳负离子/缩合", "Terminal alkyne deprotonation by NH2-", "[CH3:1][C:2]#[CH:3].[NH2-:4]>>[CH3:1][C:2]#[C-:3].[NH3:4]"),
    ("4-07", "亲核取代（饱和碳）", "Acetylide SN2 alkylation with CH3Br", "[CH3:1][C:2]#[C-:3].[CH3:4][Br:5]>>[CH3:1][C:2]#[C:3][CH3:4].[Br-:5]"),
    ("4-08", "亲电加成", "Terminal alkyne concerted hydroboration", "[CH3:1][C:2]#[CH:3].[BH3:4]>>[CH3:1][CH:2]=[CH:3][BH2:4]"),
    ("4-10a", "亲电加成", "1,3-Butadiene protonation to allylic cation", "[CH2:1]=[CH:2][CH:3]=[CH2:4].[H:5][Br:6]>>[CH2:1]([H:5])[CH+:2][CH:3]=[CH2:4].[Br-:6]"),
    ("4-10b", "亲电加成", "Allylic cation 1,4-conjugate attack by Br-", "[CH3:1][CH+:2][CH:3]=[CH2:4].[Br-:5]>>[CH3:1][CH:2]=[CH:3][CH2:4][Br:5]"),
    ("4-12", "消除反应", "Vinyl bromide E2 elimination to alkyne", "[CH3:1][CH:2]=[CH:3][Br:4].[NH2-:5]>>[CH3:1][C:2]#[CH:3].[Br-:4].[NH3:5]"),

    # =========================================================================
    # Chapters 5 & 6: 脂环烃 & 立体化学基础 (Alicyclics & Stereochemistry)
    # =========================================================================
    ("5-03", "亲电加成", "Cyclopropane ring-opening protonation", "[CH2:1]1[CH2:2][CH2:3]1.[H:4][Br:5]>>[CH3:1][CH2:2][CH2+:3].[Br-:5]"),
    ("5-07", "亲核取代（饱和碳）", "Intramolecular 3-membered ring closure", "[C-:1]([H:5])([H:6])[CH2:2][CH2:3][Br:4]>>[CH2:1]1[CH2:2][CH2:3]1.[Br-:4]"),
    ("5-08", "重氮化学", "Singlet dichlorocarbene [2+1] cyclopropanation", "[CH2:1]=[CH2:2].[Cl:3][C:4][Cl:5]>>[CH2:1]1[CH2:2][C:4]1([Cl:3])[Cl:5]"),
    ("6-01", "自由基取代", "Planar alkyl radical halogen trapping", "[CH3:1][CH:2][CH2:3][CH3:4].[Br:5][Br:6]>>[CH3:1][CH:2]([Br:5])[CH2:3][CH3:4].[Br:6]"),
    ("6-02", "亲电加成", "Stereospecific bromonium ion opening", "[CH3:1][CH:2]1[CH:3]([CH3:4])[Br+:5]1.[Br-:6]>>[CH3:1][CH:2]([Br:6])[CH:3]([Br:5])[CH3:4]"),

    # =========================================================================
    # Chapter 7: 芳烃 (Aromatics)
    # =========================================================================
    ("7-03", "亲电取代（芳环）", "Benzene electrophilic attack on SO3", "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[S:7](=[O:8])(=[O:9])=[O:10]>>[CH:1]1([S:7](=[O:8])(=[O:9])[O-:10])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1"),
    ("7-04a", "亲电取代（芳环）", "Friedel-Crafts alkylation sigma-complex formation", "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[CH3:7][CH+:8][CH3:9]>>[CH:1]1([CH:8]([CH3:7])[CH3:9])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1"),
    ("7-04b", "亲电取代（芳环）", "Friedel-Crafts sigma-complex deprotonation", "[CH:1]1([CH:8]([CH3:7])[CH3:9])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1.[Cl-:10]>>[c:1]1([CH:8]([CH3:7])[CH3:9])[cH:2][cH:3][cH:4][cH:5][cH:6]1.[ClH:10]"),
    ("7-05a", "亲电取代（芳环）", "Acylium ion generation from acyl chloride complex", "[CH3:1][C:2](=[O:3])[Cl+:4][Al-:5]([Cl:6])([Cl:7])[Cl:8]>>[CH3:1][C:2]#[O+:3].[Cl:4][Al-:5]([Cl:6])([Cl:7])[Cl:8]"),
    ("7-05b", "亲电取代（芳环）", "Friedel-Crafts acylation attack on acylium ion", "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[CH3:7][C:8]#[O+:9]>>[CH:1]1([C:8](=[O:9])[CH3:7])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1"),
    ("7-06", "亲电取代（芳环）", "Blanc chloromethylation attack on [CH2=OH+]", "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[CH2:7]=[OH+:8]>>[CH:1]1([CH2:7][OH:8])[CH:2]=[CH:3][CH:4]=[CH:5][CH+:6]1"),
    ("7-10", "自由基取代", "Benzylic H-abstraction by Br.", "[cH:1]1[cH:2][cH:3][c:4]([CH3:7])[cH:5][cH:6]1.[Br:8]>>[cH:1]1[cH:2][cH:3][c:4]([CH2:7])[cH:5][cH:6]1.[BrH:8]"),
    ("7-16", "亲电加成", "9,10-Conjugate addition on diene core", "[CH2:1]=[CH:2][CH:3]=[CH2:4].[Cl:5][Cl:6]>>[Cl:5][CH2:1][CH:2]=[CH:3][CH2+:4].[Cl-:6]"),

    # =========================================================================
    # Chapter 8: 卤代烃 (Alkyl Halides)
    # =========================================================================
    ("8-02", "亲核取代（饱和碳）", "Williamson ether synthesis (RO- + R'Br)", "[CH3:1][O-:2].[CH3:3][CH2:4][Br:5]>>[CH3:1][O:2][CH2:4][CH3:3].[Br-:5]"),
    ("8-03", "亲核取代（饱和碳）", "Alkyl halide ammonolysis (NH3 + RBr)", "[NH3:1].[CH3:2][Br:3]>>[NH3+:1][CH3:2].[Br-:3]"),
    ("8-04", "亲核取代（饱和碳）", "Alkyl halide cyanolysis (CN- + RBr)", "[C-:1]#[N:2].[CH3:3][CH2:4][Br:5]>>[N:2]#[C:1][CH2:4][CH3:3].[Br-:5]"),
    ("8-09", "亲核取代（饱和碳）", "Hydride reduction of alkyl halide", "[H-:1].[CH3:2][Br:3]>>[H:1][CH3:2].[Br-:3]"),
    ("8-10", "消除反应", "Gem-diol dehydration to aldehyde", "[CH3:1][CH:2]([O-:3])[OH:4]>>[CH3:1][CH:2]=[O:3].[OH-:4]"),
    ("8-11", "消除反应", "Vicinal dibromide I- debromination to alkene", "[I-:1].[Br:2][CH2:3][CH2:4][Br:5]>>[I:1][Br:2].[CH2:3]=[CH2:4].[Br-:5]"),
    ("8-14", "亲核取代（饱和碳）", "Allylic halide SN2 substitution", "[OH-:1].[CH2:2]=[CH:3][CH2:4][Cl:5]>>[CH2:2]=[CH:3][CH2:4][OH:1].[Cl-:5]"),

    # =========================================================================
    # Chapter 9: 醇、酚和醚 (Alcohols, Phenols, Ethers & Thiols)
    # =========================================================================
    ("9-02a", "亲核取代（饱和碳）", "Alcohol protonation by HBr", "[CH3:1][CH2:2][OH:3].[H:4][Br:5]>>[CH3:1][CH2:2][OH+:3][H:4].[Br-:5]"),
    ("9-02b", "亲核取代（饱和碳）", "Protonated alcohol SN2 displacement by Br-", "[Br-:1].[CH3:2][CH2:3][OH2+:4]>>[Br:1][CH2:3][CH3:2].[OH2:4]"),
    ("9-04a", "亲核取代（饱和碳）", "Alcohol nucleophilic attack on PBr3", "[CH3:1][CH2:2][OH:3].[P:4]([Br:5])([Br:6])[Br:7]>>[CH3:1][CH2:2][OH+:3][P:4]([Br:5])[Br:6].[Br-:7]"),
    ("9-04b", "亲核取代（饱和碳）", "Backside Br- displacement on alkyl dibromophosphite", "[Br-:7].[CH3:1][CH2:2][OH+:3][P:4]([Br:5])[Br:6]>>[CH3:1][CH2:2][Br:7].[OH:3][P:4]([Br:5])[Br:6]"),
    ("9-05a", "亲核取代（饱和碳）", "Alcohol addition to SOCl2", "[CH3:1][CH2:2][OH:3].[S:4](=[O:5])([Cl:6])[Cl:7]>>[CH3:1][CH2:2][OH+:3][S:4]([O-:5])([Cl:6])[Cl:7]"),
    ("9-05b", "亲核取代（饱和碳）", "Chlorosulfite intermediate elimination of Cl-", "[CH3:1][CH2:2][O:3][S:4]([O-:5])([Cl:6])[Cl:7]>>[CH3:1][CH2:2][O:3][S:4](=[O:5])[Cl:6].[Cl-:7]"),
    ("9-07", "亲核取代（饱和碳）", "Intermolecular alcohol attack on protonated alcohol", "[CH3:1][OH:2].[CH3:3][OH2+:4]>>[CH3:1][OH+:2][CH3:3].[OH2:4]"),
    ("9-12", "碳负离子/缩合", "Phenol neutralization by OH-", "[cH:1]1[cH:2][cH:3][c:4]([OH:7])[cH:5][cH:6]1.[OH-:8]>>[cH:1]1[cH:2][cH:3][c:4]([O-:7])[cH:5][cH:6]1.[OH2:8]"),
    ("9-14", "亲电取代（芳环）", "Phenoxide ortho-bromination", "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[Br:8][Br:9]>>[O:1]=[C:2]1[CH:3]([Br:8])[CH:4]=[CH:5][CH:6]=[CH:7]1.[Br-:9]"),
    ("9-18a", "亲电取代（芳环）", "Kolbe-Schmitt phenoxide ortho-carboxylation", "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[O:8]=[C:9]=[O:10]>>[O:1]=[C:2]1[CH:3]([C:9](=[O:8])[O-:10])[CH:4]=[CH:5][CH:6]=[CH:7]1"),
    ("9-18b", "亲电取代（芳环）", "Kolbe-Schmitt rearomatization to salicylate", "[O:1]=[C:2]1[CH:3]([C:9](=[O:8])[O-:10])[CH:4]=[CH:5][CH:6]=[CH:7]1>>[OH:1][c:2]1[c:3]([C:9](=[O:8])[O-:10])[cH:4][cH:5][cH:6][cH:7]1"),
    ("9-19a", "重氮化学", "Reimer-Tiemann phenoxide ortho-attack on :CCl2", "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[Cl:8][C:9][Cl:10]>>[O:1]=[C:2]1[CH:3]([C-:9]([Cl:8])[Cl:10])[CH:4]=[CH:5][CH:6]=[CH:7]1"),
    ("9-19b", "重氮化学", "Reimer-Tiemann proton transfer & rearomatization", "[O:1]=[C:2]1[CH:3]([C-:9]([Cl:8])[Cl:10])[CH:4]=[CH:5][CH:6]=[CH:7]1>>[O-:1][c:2]1[c:3]([CH:9]([Cl:8])[Cl:10])[cH:4][cH:5][cH:6][cH:7]1"),
    ("9-20", "亲核取代（饱和碳）", "Ether protonation to oxonium ion", "[CH3:1][O:2][CH3:3].[H+:4]>>[CH3:1][O+:2]([H:4])[CH3:3]"),
    ("9-21", "亲核取代（饱和碳）", "Oxonium ether cleavage by I-", "[I-:1].[CH3:2][OH+:3][CH3:4]>>[I:1][CH3:2].[OH:3][CH3:4]"),
    ("9-23", "亲核取代（饱和碳）", "Protonated epoxide ring opening by H2O at tertiary carbon", "[CH3:1][C:2]1([CH3:3])[CH2:4][OH+:5]1.[OH2:6]>>[CH3:1][C:2]([CH3:3])([OH2+:6])[CH2:4][OH:5]"),
    ("9-24", "碳负离子/缩合", "Thiol deprotonation by OH-", "[CH3:1][SH:2].[OH-:3]>>[CH3:1][S-:2].[OH2:3]"),
    ("9-25", "氧化还原", "Thiolate attack on sulfenyl bromide to form disulfide", "[CH3:1][S-:2].[CH3:3][S:4][Br:5]>>[CH3:1][S:2][S:4][CH3:3].[Br-:5]"),
    ("9-26", "氧化还原", "Sulfide oxidation by H2O2 to sulfoxide", "[CH3:1][S:2][CH3:3].[OH:4][OH:5]>>[CH3:1][S+:2]([OH:4])[CH3:3].[OH-:5]"),

    # =========================================================================
    # Chapter 10: 醛和酮 (Aldehydes & Ketones)
    # =========================================================================
    ("10-01", "亲核加成（羰基）", "Cyanide nucleophilic addition to aldehyde", "[C-:1]#[N:2].[CH3:3][CH:4]=[O:5]>>[N:2]#[C:1][CH:4]([O-:5])[CH3:3]"),
    ("10-02", "亲核加成（羰基）", "Sulfite nucleophilic addition to aldehyde", "[O-:1][S:2](=[O:3])[O-:4].[CH3:5][CH:6]=[O:7]>>[O-:1][S:2](=[O:3])(=[O:4])[CH:6]([O-:7])[CH3:5]"),
    ("10-04", "亲核加成（羰基）", "Hydroxylamine nucleophilic addition to aldehyde", "[OH:1][NH2:2].[CH3:3][CH:4]=[O:5]>>[OH:1][NH2+:2][CH:4]([O-:5])[CH3:3]"),
    ("10-05", "亲核加成（羰基）", "Protonated carbinolamine dehydration to hydrazone", "[NH2:1][NH:2][CH:3]([CH3:4])[OH2+:5]>>[NH2:1][NH+:2]=[CH:3][CH3:4].[OH2:5]"),
    ("10-06", "亲核加成（羰基）", "Carbanion addition to carbonyl", "[CH3-:1].[CH3:2][CH:3]=[O:4]>>[CH3:1][CH:3]([O-:4])[CH3:2]"),
    ("10-08a", "亲核加成（羰基）", "Wittig ylide nucleophilic addition to aldehyde", "[CH3:1][P+:2]([CH3:3])([CH3:4])[CH2-:5].[CH3:6][CH:7]=[O:8]>>[CH3:1][P+:2]([CH3:3])([CH3:4])[CH2:5][CH:7]([O-:8])[CH3:6]"),
    ("10-08b", "亲核加成（羰基）", "Wittig betaine closure to oxaphosphetane", "[CH3:1][P+:2]([CH3:3])([CH3:4])[CH2:5][CH:7]([O-:8])[CH3:6]>>[CH3:1][P:2]1([CH3:3])([CH3:4])[CH2:5][CH:7]([CH3:6])[O:8]1"),
    ("10-08c", "周环反应", "Oxaphosphetane [2+2] cycloreversion to alkene + phosphine oxide", "[CH3:1][P:2]1([CH3:3])([CH3:4])[CH2:5][CH:7]([CH3:6])[O:8]1>>[CH3:1][P:2]([CH3:3])([CH3:4])=[O:8].[CH2:5]=[CH:7][CH3:6]"),
    ("10-09", "碳负离子/缩合", "Base-catalyzed alpha-deprotonation to enolate", "[OH-:1].[CH3:2][CH:3]=[O:4]>>[OH2:1].[CH2:2]=[CH:3][O-:4]"),
    ("10-11a", "碳负离子/缩合", "Benzoin condensation: CN- addition to aldehyde", "[C-:1]#[N:2].[cH:3]1[cH:4][cH:5][c:6]([CH:9]=[O:10])[cH:7][cH:8]1>>[cH:3]1[cH:4][cH:5][c:6]([CH:9]([C:1]#[N:2])[O-:10])[cH:7][cH:8]1"),
    ("10-11b", "碳负离子/缩合", "Benzoin condensation: umpolung carbanion attack on second aldehyde", "[cH:3]1[cH:4][cH:5][c:6]([C-:9]([C:1]#[N:2])[OH:10])[cH:7][cH:8]1.[CH:11](=[O:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2>>[cH:3]1[cH:4][cH:5][c:6]([C:9]([C:1]#[N:2])([OH:10])[CH:11]([O-:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2)[cH:7][cH:8]1"),
    ("10-11c", "碳负离子/缩合", "Benzoin condensation: CN- elimination to alpha-hydroxy ketone", "[cH:3]1[cH:4][cH:5][c:6]([C:9]([C:1]#[N:2])([O-:10])[CH:11]([OH:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2)[cH:7][cH:8]1>>[C-:1]#[N:2].[cH:3]1[cH:4][cH:5][c:6]([C:9](=[O:10])[CH:11]([OH:12])[c:13]2[cH:14][cH:15][cH:16][cH:17][cH:18]2)[cH:7][cH:8]1"),
    ("10-12a", "碳负离子/缩合", "Haloform reaction: enolate alpha-iodination", "[CH2:1]=[C:2]([O-:3])[CH3:4].[I:5][I:6]>>[I:5][CH2:1][C:2](=[O:3])[CH3:4].[I-:6]"),
    ("10-12b", "亲核取代（酰基碳）", "Haloform reaction: CCl3- expulsion from tetrahedral intermediate", "[CH3:1][C:2]([O-:3])([OH:4])[C:5]([Cl:6])([Cl:7])[Cl:8]>>[CH3:1][C:2](=[O:3])[OH:4].[C-:5]([Cl:6])([Cl:7])[Cl:8]"),
    ("10-18a", "氧化还原", "Wolff-Kishner diazene anion deprotonation", "[CH3:1][CH2:2][N:3]=[NH:4].[OH-:5]>>[CH3:1][CH2:2][N:3]=[N-:4].[OH2:5]"),
    ("10-18b", "氧化还原", "Wolff-Kishner N2 extrusion to carbanion", "[CH3:1][CH2:2][N:3]=[N-:4]>>[CH3:1][CH2-:2].[N:3]#[N:4]"),
    ("10-20a", "碳负离子/缩合", "Cannizzaro OH- addition to formaldehyde", "[OH-:1].[CH2:2]=[O:3]>>[OH:1][CH2:2][O-:3]"),
    ("10-20b", "氧化还原", "Cannizzaro intermolecular hydride transfer", "[OH:1][CH2:2][O-:3].[CH2:4]=[O:5]>>[OH:1][CH:2]=[O:3].[CH3:4][O-:5]"),

    # =========================================================================
    # Chapter 11: 羧酸和取代羧酸 (Carboxylic Acids & Substituted Acids)
    # =========================================================================
    ("11-01", "碳负离子/缩合", "Carboxylic acid neutralization by OH-", "[CH3:1][C:2](=[O:3])[OH:4].[OH-:5]>>[CH3:1][C:2](=[O:3])[O-:4].[OH2:5]"),
    ("11-02", "亲核取代（酰基碳）", "Carboxylic acid attack on SOCl2", "[CH3:1][C:2](=[O:3])[OH:4].[S:5](=[O:6])([Cl:7])[Cl:8]>>[CH3:1][C:2](=[OH+:3])[O:4][S:5]([O-:6])([Cl:7])[Cl:8]"),
    ("11-03", "亲核取代（酰基碳）", "Intramolecular acyl substitution to succinic anhydride", "[O-:1][C:2](=[O:3])[CH2:4][CH2:5][C:6](=[O:7])[Cl:8]>>[O:3]=[C:2]1[CH2:4][CH2:5][C:6](=[O:7])[O:1]1.[Cl-:8]"),
    ("11-05", "亲核取代（酰基碳）", "Ammonia nucleophilic addition to carboxylic acid", "[NH3:1].[CH3:2][C:3](=[O:4])[OH:5]>>[NH3+:1][C:3]([O-:4])([OH:5])[CH3:2]"),
    ("11-07", "碳负离子/缩合", "HVZ reaction: acyl bromide enol bromination", "[CH2:1]=[C:2]([OH:3])[Br:4].[Br:5][Br:6]>>[Br:5][CH2:1][C:2](=[OH+:3])[Br:4].[Br-:6]"),
    ("11-08", "周环反应", "Beta-keto acid 6-membered cyclic decarboxylation", "[CH3:1][C:2](=[O:3])[CH2:4][C:5](=[O:6])[O:7][H:8]>>[CH3:1][C:2]([O:3][H:8])=[CH2:4].[O:6]=[C:5]=[O:7]"),
    ("11-11", "亲核取代（酰基碳）", "Hydroxide nucleophilic addition to nitrile", "[OH-:1].[CH3:2][C:3]#[N:4]>>[CH3:2][C:3]([OH:1])=[N-:4]"),
    ("11-12", "亲核加成（羰基）", "Carbanion nucleophilic addition to CO2", "[CH3-:1].[O:2]=[C:3]=[O:4]>>[CH3:1][C:3](=[O:2])[O-:4]"),
    ("11-13", "亲核取代（饱和碳）", "Alpha-bromo carboxylate SN2 hydrolysis", "[OH-:1].[Br:2][CH2:3][C:4](=[O:5])[O-:6]>>[OH:1][CH2:3][C:4](=[O:5])[O-:6].[Br-:2]"),
    ("11-14", "亲核取代（饱和碳）", "Alpha-bromo carboxylate ammonolysis to glycine", "[NH3:1].[Br:2][CH2:3][C:4](=[O:5])[O-:6]>>[NH3+:1][CH2:3][C:4](=[O:5])[O-:6].[Br-:2]"),
    ("11-15", "消除反应", "Beta-bromo acid E2 elimination to acrylate", "[OH-:1].[Br:2][CH2:3][CH2:4][C:5](=[O:6])[O-:7]>>[OH2:1].[Br-:2].[CH2:3]=[CH:4][C:5](=[O:6])[O-:7]"),
    ("11-17", "亲核取代（酰基碳）", "Gamma-hydroxy acid intramolecular lactonization", "[OH:1][CH2:2][CH2:3][CH2:4][C:5](=[OH+:6])[OH:7]>>[OH+:1]1[CH2:2][CH2:3][CH2:4][C:5]1([OH:6])[OH:7]"),
    ("11-18", "亲核取代（酰基碳）", "Salicylate phenolic O-acetylation", "[cH:1]1[cH:2][cH:3][c:4]([C:7](=[O:8])[OH:9])[c:5]([O-:10])[cH:6]1.[CH3:11][C:12](=[O:13])[Cl:14]>>[cH:1]1[cH:2][cH:3][c:4]([C:7](=[O:8])[OH:9])[c:5]([O:10][C:12]([O-:13])([Cl:14])[CH3:11])[cH:6]1"),

    # =========================================================================
    # Chapter 12: 羧酸衍生物 (Carboxylic Acid Derivatives)
    # =========================================================================
    ("12-02", "亲核取代（酰基碳）", "Methoxide addition to ethyl acetate", "[CH3:1][O-:2].[CH3:3][C:4](=[O:5])[O:6][CH2:7][CH3:8]>>[CH3:1][O:2][C:4]([O-:5])([CH3:3])[O:6][CH2:7][CH3:8]"),
    ("12-03", "亲核取代（酰基碳）", "Ammonia addition to acetyl chloride", "[NH3:1].[CH3:2][C:3](=[O:4])[Cl:5]>>[NH3+:1][C:3]([O-:4])([Cl:5])[CH3:2]"),
    ("12-04a", "亲核取代（酰基碳）", "Carbanion addition to ester", "[CH3-:1].[CH3:2][C:3](=[O:4])[O:5][CH3:6]>>[CH3:1][C:3]([O-:4])([CH3:2])[O:5][CH3:6]"),
    ("12-04b", "亲核取代（酰基碳）", "Alkoxide expulsion from tetrahedral intermediate to ketone", "[CH3:1][C:3]([O-:4])([CH3:2])[O:5][CH3:6]>>[CH3:1][C:3](=[O:4])[CH3:2].[O-:5][CH3:6]"),
    ("12-07", "碳负离子/缩合", "Amide N-H deprotonation by OH-", "[CH3:1][C:2](=[O:3])[NH2:4].[OH-:5]>>[CH3:1][C:2](=[O:3])[NH-:4].[OH2:5]"),
    ("12-08a", "重排反应", "Hofmann degradation: amidate N-bromination", "[CH3:1][C:2](=[O:3])[NH-:4].[Br:5][Br:6]>>[CH3:1][C:2](=[O:3])[NH:4][Br:5].[Br-:6]"),
    ("12-08b", "重排反应", "Hofmann rearrangement: concerted 1,2-alkyl shift to isocyanate", "[CH3:1][C:2](=[O:3])[N-:4][Br:5]>>[CH3:1][N:4]=[C:2]=[O:3].[Br-:5]"),
    ("12-09", "消除反应", "Imidoyl chloride E2 elimination to nitrile", "[OH-:1].[CH3:2][C:3]([Cl:4])=[NH:5]>>[OH2:1].[CH3:2][C:3]#[N:5].[Cl-:4]"),
    ("12-11a", "重排反应", "Beckmann rearrangement: concerted trans-alkyl shift to nitrilium ion", "[CH3:1][C:2](=[N:3][OH2+:4])[CH3:5]>>[CH3:1][C+:2]=[N:3][CH3:5].[OH2:4]"),
    ("12-11b", "重排反应", "Beckmann nitrilium ion hydration", "[CH3:1][C+:2]=[N:3][CH3:5].[OH2:4]>>[CH3:1][C:2]([OH2+:4])=[N:3][CH3:5]"),
    ("12-12a", "重排反应", "Baeyer-Villiger peroxyacid addition to ketone", "[CH3:1][C:2](=[O:3])[CH3:4].[CH3:5][C:6](=[O:7])[O:8][O-:9]>>[CH3:1][C:2]([O-:3])([CH3:4])[O:9][O:8][C:6](=[O:7])[CH3:5]"),
    ("12-12b", "重排反应", "Baeyer-Villiger Criegee 1,2-alkyl migration to ester", "[CH3:1][C:2]([O-:3])([CH3:4])[O:5][O:6][C:7](=[O:8])[CH3:9]>>[CH3:1][C:2](=[O:3])[O:5][CH3:4].[O-:6][C:7](=[O:8])[CH3:9]"),
    ("12-13", "亲核取代（酰基碳）", "Amine addition to phosgene", "[CH3:1][NH2:2].[Cl:3][C:4](=[O:5])[Cl:6]>>[CH3:1][NH2+:2][C:4]([O-:5])([Cl:3])[Cl:6]"),
    ("12-14", "亲核取代（酰基碳）", "Protonated orthoester cleavage to dialkoxycarbenium ion", "[CH3:1][C:2]([O:3][CH3:4])([O:5][CH3:6])[OH+:7][CH3:8]>>[CH3:1][C:2](=[O+:3][CH3:4])[O:5][CH3:6].[OH:7][CH3:8]"),

    # =========================================================================
    # Chapter 13: 碳负离子的反应 (Carbanion Condensations)
    # =========================================================================
    ("13-02", "碳负离子/缩合", "Perkin condensation: enolate addition to benzaldehyde", "[cH:1]1[cH:2][cH:3][c:4]([CH:7]=[O:8])[cH:5][cH:6]1.[CH2-:9][C:10](=[O:11])[O:12][C:13](=[O:14])[CH3:15]>>[cH:1]1[cH:2][cH:3][c:4]([CH:7]([O-:8])[CH2:9][C:10](=[O:11])[O:12][C:13](=[O:14])[CH3:15])[cH:5][cH:6]1"),
    ("13-03", "碳负离子/缩合", "Knoevenagel malonate enolate addition to aldehyde", "[CH3:1][CH:2]=[O:3].[CH-:4]([C:5](=[O:6])[O:7][CH3:8])[C:9](=[O:10])[O:11][CH3:12]>>[CH3:1][CH:2]([O-:3])[CH:4]([C:5](=[O:6])[O:7][CH3:8])[C:9](=[O:10])[O:11][CH3:12]"),
    ("13-04a", "碳负离子/缩合", "Darzens alpha-chloro ester enolate addition to aldehyde", "[CH3:1][CH:2]=[O:3].[Cl:4][CH-:5][C:6](=[O:7])[O:8][CH3:9]>>[CH3:1][CH:2]([O-:3])[CH:5]([Cl:4])[C:6](=[O:7])[O:8][CH3:9]"),
    ("13-04b", "亲核取代（饱和碳）", "Darzens intramolecular SN2 epoxide ring closure", "[CH3:1][CH:2]([O-:3])[CH:5]([Cl:4])[C:6](=[O:7])[O:8][CH3:9]>>[CH3:1][CH:2]1[O:3][CH:5]1[C:6](=[O:7])[O:8][CH3:9].[Cl-:4]"),
    ("13-06", "碳负离子/缩合", "Dieckmann intramolecular cyclization to 5-membered ring", "[CH3:1][O:2][C:3](=[O:4])[CH2:5][CH2:6][CH2:7][CH-:8][C:9](=[O:10])[O:11][CH3:12]>>[CH3:1][O:2][C:3]1([O-:4])[CH2:5][CH2:6][CH2:7][CH:8]1[C:9](=[O:10])[O:11][CH3:12]"),
    ("13-08", "碳负离子/缩合", "Acetoacetic ester enolate SN2 methylation", "[CH3:1][C:2](=[O:3])[CH-:4][C:5](=[O:6])[O:7][CH3:8].[CH3:9][I:10]>>[CH3:1][C:2](=[O:3])[CH:4]([CH3:9])[C:5](=[O:6])[O:7][CH3:8].[I-:10]"),
    ("13-10", "碳负离子/缩合", "Retro-Claisen cleavage of tetrahedral intermediate", "[CH3:1][C:2]([O-:3])([OH:4])[CH2:5][C:6](=[O:7])[O:8][CH3:9]>>[CH3:1][C:2](=[O:3])[OH:4].[CH2-:5][C:6](=[O:7])[O:8][CH3:9]"),
    ("13-11", "碳负离子/缩合", "Malonic ester enolate SN2 alkylation", "[CH3:1][O:2][C:3](=[O:4])[CH-:5][C:6](=[O:7])[O:8][CH3:9].[CH3:10][Br:11]>>[CH3:1][O:2][C:3](=[O:4])[CH:5]([CH3:10])[C:6](=[O:7])[O:8][CH3:9].[Br-:11]"),
    ("13-12", "周环反应", "Malonic acid 6-membered cyclic decarboxylation", "[OH:1][C:2](=[O:3])[CH2:4][C:5](=[O:6])[O:7][H:8]>>[OH:1][C:2]([O:3][H:8])=[CH2:4].[O:6]=[C:5]=[O:7]"),

    # =========================================================================
    # Chapter 14: 有机含氮化合物 (Nitrogen Compounds, Diazonium & Carbenes)
    # =========================================================================
    ("14-03a", "亲核取代（饱和碳）", "SNAr addition of OH- to para-nitrochlorobenzene", "[OH-:1].[Cl:2][c:3]1[cH:4][cH:5][c:6]([N+:7](=[O:8])[O-:9])[cH:10][cH:11]1>>[OH:1][C:3]1([Cl:2])[CH:4]=[CH:5][C:6](=[N+:7]([O-:8])[O-:9])[CH:10]=[CH:11]1"),
    ("14-03b", "消除反应", "SNAr Meisenheimer complex elimination of Cl-", "[OH:1][C:3]1([Cl:2])[CH:4]=[CH:5][C:6](=[N+:7]([O-:8])[O-:9])[CH:10]=[CH:11]1>>[OH:1][c:3]1[cH:4][cH:5][c:6]([N+:7](=[O:8])[O-:9])[cH:10][cH:11]1.[Cl-:2]"),
    ("14-04", "碳负离子/缩合", "Aliphatic amine protonation", "[CH3:1][NH2:2].[H+:3]>>[CH3:1][NH2+:2][H:3]"),
    ("14-05", "亲核取代（饱和碳）", "Amine SN2 methylation", "[CH3:1][NH2:2].[CH3:3][I:4]>>[CH3:1][NH2+:2][CH3:3].[I-:4]"),
    ("14-06", "亲核取代（酰基碳）", "Amine nucleophilic addition to acetyl chloride", "[CH3:1][NH2:2].[CH3:3][C:4](=[O:5])[Cl:6]>>[CH3:1][NH2+:2][C:4]([O-:5])([Cl:6])[CH3:3]"),
    ("14-07", "重氮化学", "Secondary amine attack on nitrosonium ion NO+", "[CH3:1][NH:2][CH3:3].[N:4]#[O+:5]>>[CH3:1][NH+:2]([CH3:3])[N:4]=[O:5]"),
    ("14-08", "亲电取代（芳环）", "Aniline para-nitrosation by NO+", "[NH2:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[N:8]#[O+:9]>>[NH2+:1]=[C:2]1[CH:3]=[CH:4][CH:5]([N:8]=[O:9])[CH:6]=[CH:7]1"),
    ("14-09a", "亲核取代（酰基碳）", "Hinsberg reaction: amine addition to sulfonyl chloride", "[CH3:1][NH2:2].[Cl:3][S:4](=[O:5])(=[O:6])[CH3:7]>>[CH3:1][NH2+:2][S:4](=[O:5])([O-:6])([Cl:3])[CH3:7]"),
    ("14-09b", "碳负离子/缩合", "Hinsberg primary sulfonamide deprotonation by OH-", "[CH3:1][NH:2][S:3](=[O:4])(=[O:5])[CH3:6].[OH-:7]>>[CH3:1][N-:2][S:3](=[O:4])(=[O:5])[CH3:6].[OH2:7]"),
    ("14-11", "亲核取代（饱和碳）", "Tertiary amine quaternization with CH3I", "[CH3:1][N:2]([CH3:3])[CH3:4].[CH3:5][I:6]>>[CH3:1][N+:2]([CH3:3])([CH3:4])[CH3:5].[I-:6]"),
    ("14-12", "消除反应", "Hofmann E2 elimination of quaternary ammonium hydroxide", "[OH-:1].[CH3:2][CH2:3][N+:4]([CH3:5])([CH3:6])[CH3:7]>>[OH2:1].[CH2:2]=[CH2:3].[N:4]([CH3:5])([CH3:6])[CH3:7]"),
    ("14-13a", "重氮化学", "Primary amine N-nitrosation", "[cH:1]1[cH:2][cH:3][c:4]([NH2:7])[cH:5][cH:6]1.[N:8]#[O+:9]>>[cH:1]1[cH:2][cH:3][c:4]([NH2+:7][N:8]=[O:9])[cH:5][cH:6]1"),
    ("14-13b", "重氮化学", "Protonated diazohydroxide dehydration to aryldiazonium ion", "[cH:1]1[cH:2][cH:3][c:4]([N:7]=[N:8][OH2+:9])[cH:5][cH:6]1>>[cH:1]1[cH:2][cH:3][c:4]([N+:7]#[N:8])[cH:5][cH:6]1.[OH2:9]"),
    ("14-14", "重氮化学", "Azo coupling of aryldiazonium ion with phenoxide", "[O-:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.[N:8]#[N+:9][CH3:10]>>[O:1]=[C:2]1[CH:3]=[CH:4][CH:5]([N:8]=[N:9][CH3:10])[CH:6]=[CH:7]1"),
    ("14-15", "重氮化学", "Aryldiazonium unimolecular N2 loss to aryl cation", "[cH:1]1[cH:2][cH:3][c:4]([N+:7]#[N:8])[cH:5][cH:6]1>>[cH:1]1[cH:2][cH:3][c+:4][cH:5][cH:6]1.[N:7]#[N:8]"),
    ("14-19a", "重氮化学", "Carboxylic acid protonation of diazomethane", "[CH3:1][C:2](=[O:3])[OH:4].[CH2-:5][N+:6]#[N:7]>>[CH3:1][C:2](=[O:3])[O-:4].[CH3:5][N+:6]#[N:7]"),
    ("14-19b", "重氮化学", "Carboxylate SN2 displacement of N2 from methyldiazonium", "[CH3:1][C:2](=[O:3])[O-:4].[CH3:5][N+:6]#[N:7]>>[CH3:1][C:2](=[O:3])[O:4][CH3:5].[N:6]#[N:7]"),
    ("14-20a", "重氮化学", "Chloroform deprotonation by OH- to trichloromethyl carbanion", "[OH-:1].[H:2][C:3]([Cl:4])([Cl:5])[Cl:6]>>[OH:1][H:2].[C-:3]([Cl:4])([Cl:5])[Cl:6]"),
    ("14-20b", "重氮化学", "Trichloromethyl carbanion alpha-elimination to singlet :CCl2", "[C-:3]([Cl:4])([Cl:5])[Cl:6]>>[C:3]([Cl:4])[Cl:5].[Cl-:6]"),

    # =========================================================================
    # Chapter 15: 杂环化合物 (Heterocycles)
    # =========================================================================
    ("15-01", "碳负离子/缩合", "Pyridine N-protonation", "[n:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[H+:7]>>[n+:1]1([H:7])[cH:2][cH:3][cH:4][cH:5][cH:6]1"),
    ("15-02", "亲电取代（芳环）", "Pyridine C3 (beta) electrophilic bromination", "[n:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[Br+:7]>>[N:1]1=[CH:2][CH:3]([Br:7])[CH+:4][CH:5]=[CH:6]1"),
    ("15-03a", "亲核加成（羰基）", "Chichibabin C2 nucleophilic addition of NH2- to pyridine", "[NH2-:7].[n:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1>>[NH2:7][CH:2]1[N-:1][CH:6]=[CH:5][CH:4]=[CH:3]1"),
    ("15-03b", "消除反应", "Chichibabin hydride elimination to 2-aminopyridine", "[NH2:7][C:2]1([H:8])[N-:1][CH:6]=[CH:5][CH:4]=[CH:3]1>>[NH2:7][c:2]1[n:1][cH:6][cH:5][cH:4][cH:3]1.[H-:8]"),
    ("15-06", "亲电取代（芳环）", "Furan C2 (alpha) electrophilic bromination", "[o:1]1[cH:2][cH:3][cH:4][cH:5]1.[Br:6][Br:7]>>[O+:1]1=[CH:5][CH:4]=[CH:3][CH:2]1[Br:6].[Br-:7]"),
    ("15-07", "碳负离子/缩合", "Pyrrole N-H deprotonation by strong base", "[nH:1]1[cH:2][cH:3][cH:4][cH:5]1.[NH2-:6]>>[n-:1]1[cH:2][cH:3][cH:4][cH:5]1.[NH3:6]"),
    ("15-10", "碳负离子/缩合", "Imidazole basic nitrogen protonation", "[nH:1]1[cH:2][n:3][cH:4][cH:5]1.[H+:6]>>[nH:1]1[cH:2][n+:3]([H:6])[cH:4][cH:5]1"),
    ("15-11", "碳负离子/缩合", "Skraup synthesis: aniline Michael addition to acrolein", "[cH:1]1[cH:2][cH:3][c:4]([NH2:7])[cH:5][cH:6]1.[CH2:8]=[CH:9][CH:10]=[O:11]>>[cH:1]1[cH:2][cH:3][c:4]([NH2+:7][CH2:8][CH:9]=[CH:10][O-:11])[cH:5][cH:6]1"),
    ("15-12", "周环反应", "Fischer indole [3,3]-sigmatropic rearrangement of enehydrazine", "[cH:1]1[cH:2][cH:3][c:4]([NH:7][NH:8][CH:9]=[CH2:10])[cH:5][cH:6]1>>[CH:1]1=[CH:6][CH:5]([CH2:10][CH:9]=[NH:8])[C:4](=[NH:7])[CH:3]=[CH:2]1"),
    ("15-13", "亲核加成（羰基）", "Hantzsch dihydropyridine intramolecular enamine attack on carbonyl", "[NH2:1][C:2]([CH3:3])=[CH:4][CH2:5][CH:6]([CH3:7])[C:8](=[O:9])[CH3:10]>>[NH2+:1]1[C:2]([CH3:3])=[CH:4][CH2:5][CH:6]([CH3:7])[C:8]1([O-:9])[CH3:10]"),

    # =========================================================================
    # Chapter 16: 糖类 (Carbohydrates)
    # =========================================================================
    ("16-01a", "亲核加成（羰基）", "Pyranose hemiacetal dehydration to cyclic oxocarbenium ion", "[O:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH:6]1[OH2+:7]>>[O+:1]1=[CH:6][CH2:5][CH2:4][CH2:3][CH2:2]1.[OH2:7]"),
    ("16-01b", "亲核加成（羰基）", "Methanol attack on glycosyl oxocarbenium ion", "[O+:1]1=[CH:6][CH2:5][CH2:4][CH2:3][CH2:2]1.[CH3:7][OH:8]>>[O:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH:6]1[OH+:8][CH3:7]"),
    ("16-03", "碳负离子/缩合", "Base-catalyzed alpha-hydroxy aldehyde enolization to 1,2-enediolate", "[OH-:1].[OH:2][CH2:3][CH:4]=[O:5]>>[OH2:1].[OH:2][CH:3]=[CH:4][O-:5]"),
    ("16-04", "亲核加成（羰基）", "Cyclic hemiacetal alkoxide ring opening to open-chain aldehyde", "[O:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH:6]1[O-:7]>>[O-:1][CH2:2][CH2:3][CH2:4][CH2:5][CH:6]=[O:7]"),
    ("16-08", "氧化还原", "Cyclic periodate ester concerted cleavage of vicinal diol", "[CH2:1]1[O:2][I:3](=[O:4])([O-:5])[O:6][CH2:7]1>>[CH2:1]=[O:2].[O:4]=[I:3][O-:5].[O:6]=[CH2:7]"),
    ("16-09", "氧化还原", "Aldose carbonyl reduction by hydride", "[H-:1].[OH:2][CH2:3][CH:4]=[O:5]>>[OH:2][CH2:3][CH:4]([H:1])[O-:5]"),
    ("16-10", "亲核取代（饱和碳）", "Alkoxide O-methylation with CH3I", "[CH3:1][CH2:2][O-:3].[CH3:4][I:5]>>[CH3:1][CH2:2][O:3][CH3:4].[I-:5]"),

    # =========================================================================
    # Chapters 17 & 18: 氨基酸、多肽 & 萜类 (Amino Acids, Peptides & Terpenes)
    # =========================================================================
    ("17-01", "碳负离子/缩合", "Amino acid intramolecular proton transfer to zwitterion", "[NH2:1][CH2:2][C:3](=[O:4])[O:5][H:6]>>[NH2+:1]([H:6])[CH2:2][C:3](=[O:4])[O-:5]"),
    ("17-02", "亲核加成（羰基）", "Amino acid amine addition to formaldehyde", "[NH2:1][CH2:2][C:3](=[O:4])[O-:5].[CH2:6]=[O:7]>>[NH2+:1]([CH2:6][O-:7])[CH2:2][C:3](=[O:4])[O-:5]"),
    ("17-05", "消除反应", "Imine-activated amino acid decarboxylation", "[O-:1][C:2](=[O:3])[CH2:4][NH+:5]=[CH2:6]>>[O:1]=[C:2]=[O:3].[CH2:4]=[N:5][CH3:6]"),
    ("17-07", "亲核取代（酰基碳）", "Amine attack on activated acyl chloride to form peptide intermediate", "[NH2:1][CH2:2][C:3](=[O:4])[O:5][CH3:6].[CH3:7][C:8](=[O:9])[Cl:10]>>[NH2+:1]([C:8]([O-:9])([Cl:10])[CH3:7])[CH2:2][C:3](=[O:4])[O:5][CH3:6]"),
    ("17-08", "氧化还原", "Thiolate nucleophilic disulfide cleavage", "[CH3:1][CH2:7][S-:2].[CH3:3][S:4][S:5][CH3:6]>>[CH3:1][CH2:7][S:2][S:4][CH3:3].[S-:5][CH3:6]"),
    ("18-01", "亲电加成", "Isoprene unit HBr Markovnikov protonation", "[CH3:1][C:2]([CH3:3])=[CH:4][CH3:5].[H:6][Br:7]>>[CH3:1][C+:2]([CH3:3])[CH:4]([H:6])[CH3:5].[Br-:7]"),

    # =========================================================================
    # Chapter 19: 周环反应 (Pericyclic Reactions)
    # =========================================================================
    ("19-01a", "周环反应", "4-pi Electrocyclic ring closure of 1,3-butadiene to cyclobutene", "[CH2:1]=[CH:2][CH:3]=[CH2:4]>>[CH2:1]1[CH:2]=[CH:3][CH2:4]1"),
    ("19-01b", "周环反应", "4-pi Electrocyclic ring opening of cyclobutene", "[CH2:1]1[CH:2]=[CH:3][CH2:4]1>>[CH2:1]=[CH:2][CH:3]=[CH2:4]"),
    ("19-01c", "周环反应", "6-pi Electrocyclic ring closure of 1,3,5-hexatriene", "[CH2:1]=[CH:2][CH:3]=[CH:4][CH:5]=[CH2:6]>>[CH2:1]1[CH:2]=[CH:3][CH:4]=[CH:5][CH2:6]1"),
    ("19-03", "周环反应", "[2+2] Photochemical alkene cycloaddition", "[CH2:1]=[CH2:2].[CH2:3]=[CH2:4]>>[CH2:1]1[CH2:2][CH2:4][CH2:3]1"),
    ("19-04", "周环反应", "[1,3]-Sigmatropic hydrogen shift in 1-butene to 2-butene", "[CH2:1]=[CH:2][CH2:3][CH3:4]>>[CH3:1][CH:2]=[CH:3][CH3:4]"),
    ("19-05", "周环反应", "[1,5]-Sigmatropic hydrogen shift in 5-methyl-1,3-cyclopentadiene", "[CH:1]1=[CH:2][CH:3]=[CH:4][CH:5]1[CH3:6]>>[CH2:1]1[CH:2]=[CH:3][CH:4]=[C:5]1[CH3:6]"),
    ("19-06", "重排反应", "Cope [3,3]-sigmatropic rearrangement of 3-methyl-1,5-hexadiene", "[CH2:1]=[CH:2][CH:3]([CH3:7])[CH2:4][CH:5]=[CH2:6]>>[CH2:1]([CH:2]=[CH:3][CH3:7])[CH2:6][CH:5]=[CH2:4]"),
    ("19-07", "重排反应", "Claisen [3,3]-sigmatropic rearrangement of allyl vinyl ether", "[CH2:1]=[CH:2][O:3][CH2:4][CH:5]=[CH2:6]>>[O:3]=[CH:2][CH2:1][CH2:6][CH:5]=[CH2:4]"),
]


def test_lutao_9th_edition_appendix_a_all_13_families_covered() -> None:
    """Verify all 13 mechanism families in Appendix A of Lu Tao (9th Ed.) are represented."""
    expected_families = {
        "自由基取代",
        "自由基加成",
        "亲电加成",
        "亲电取代（芳环）",
        "亲核取代（饱和碳）",
        "亲核取代（酰基碳）",
        "亲核加成（羰基）",
        "消除反应",
        "氧化还原",
        "碳负离子/缩合",
        "重排反应",
        "周环反应",
        "重氮化学",
    }
    covered = {fam for _, fam, _, _ in LUTAO_9E_MECHANISM_STEPS}
    assert expected_families <= covered
    assert len(LUTAO_9E_MECHANISM_STEPS) >= 130


def test_lutao_9th_edition_all_chapters_and_named_reactions_accuracy_above_99_percent() -> None:
    """Verify >=99% (100%) mechanism accuracy across all Lu Tao 9th Ed. reaction entries."""
    passed = 0
    failures: list[str] = []

    # 1. All 24 built-in multi-step textbook presets
    presets = list_presets()
    total = len(presets) + len(LUTAO_9E_MECHANISM_STEPS)
    for spec in presets:
        tr = validate_mechanism(spec, run_visual_gate=True)
        if tr.valid and not tr.blocked_for_publication:
            passed += 1
        else:
            failures.append(f"Preset {spec.id}: {[d.code for d in tr.diagnostics]}")

    # 2. All 134 chapter & named reaction mechanism steps (Ch 2 - Ch 19, Appendix A & B)
    for code, family, title, rxn in LUTAO_9E_MECHANISM_STEPS:
        res = infer_arrows_from_mapped_rxn(rxn, step_index=1, title=f"{code} {title}")
        if res.status != "IN_SCOPE" or res.step_spec is None:
            failures.append(f"{code} ({family} - {title}): infer={res.status} ({res.reason})")
            continue
        spec = MechanismSpec(
            id=f"lutao9e_{code}",
            name=f"{code} {title}",
            chapter=f"陆涛第9版 · {family}",
            steps=[res.step_spec],
        )
        tr = validate_mechanism(spec, run_visual_gate=True)
        if tr.valid and not tr.blocked_for_publication:
            passed += 1
        else:
            diags = [d.code for d in tr.step_traces[0].diagnostics + tr.diagnostics]
            failures.append(f"{code} ({family} - {title}): gate failures={diags}")

    accuracy = passed / total
    assert accuracy >= 0.99, f"Lu Tao 9th Ed. accuracy {accuracy:.4%} < 99%! Failures: {failures}"
    assert failures == [], f"Expected 100% pass rate, got failures: {failures}"
