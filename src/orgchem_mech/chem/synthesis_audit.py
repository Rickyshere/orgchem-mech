"""Deterministic organic synthesis chemical-plausibility, stereochemistry, and SEAr regioselectivity auditor.

Used by both the local RDKit SMARTS BFS planner (`synthesis_engine.py`) and the
neuro-symbolic LLM synthesis verifier (`llm_engine.py`) to block textbook errors:
  - Aromatic SEAr directing-effect violations (o/p vs meta, unprotected aniline nitration, FC on deactivated rings)
  - Stereochemistry mismatches (meso vs chiral diastereomers, E/Z inversion, cis/trans rings)
  - Reagent/transformation contradictions (alkene hydroboration -> aldehyde, cis-2-butene + Br2 -> meso)
  - Invalid organometallic radicals ([Mg]Ph missing halide) and explicit user negative constraints
"""

from __future__ import annotations

import re
from typing import Any

from rdkit import Chem


# ---------------------------------------------------------------------------
# 1. Stereochemistry Verification (Meso vs Chiral, E/Z, Cis/Trans)
# ---------------------------------------------------------------------------


def _canonical_ez_only(mol: Chem.Mol) -> str:
    """Canonical SMILES keeping E/Z bond stereo while stripping tetrahedral @ tags."""
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(copy, isomericSmiles=True, canonical=True)


def _invert_all_tetrahedral_stereo(mol: Chem.Mol) -> str:
    """Return canonical isomeric SMILES of the exact enantiomer (all tetrahedral centers inverted)."""
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(copy, isomericSmiles=True, canonical=True)


def check_target_stereochemistry(
    actual_smi: str,
    target_smi: str,
    *,
    prompt_text: str = "",
) -> str | None:
    """Return an error string if ``actual_smi`` violates explicit stereochemistry in ``target_smi``."""
    t_mol = Chem.MolFromSmiles(target_smi)
    a_mol = Chem.MolFromSmiles(actual_smi)
    if t_mol is None or a_mol is None:
        return None

    t_iso = Chem.MolToSmiles(t_mol, isomericSmiles=True, canonical=True)
    a_iso = Chem.MolToSmiles(a_mol, isomericSmiles=True, canonical=True)

    has_ez = ("/" in t_iso) or ("\\" in t_iso)
    has_chiral = "@" in t_iso
    if not has_ez and not has_chiral:
        return None

    # Check E/Z double-bond stereochemistry
    if has_ez:
        t_ez = _canonical_ez_only(t_mol)
        a_ez = _canonical_ez_only(a_mol)
        if a_ez != t_ez:
            return (
                f"最终产物 E/Z 顺反立体构型不匹配：当前为 `{a_iso}`，目标要求 `{t_iso}`（请明确写出正确的 `/` 与 `\\` 顺反构型）。"
            )

    # Check tetrahedral stereochemistry (meso / cis-trans / absolute D/L)
    if has_chiral:
        t_mirror = _invert_all_tetrahedral_stereo(t_mol)
        is_meso_or_achiral_cis = t_iso == t_mirror
        if is_meso_or_achiral_cis:
            # Target is meso or symmetric cis-ring (e.g. meso-2,3-dibromobutane, cis-1,2-cyclohexanediol)
            if a_iso != t_iso:
                if "@" not in a_iso:
                    return (
                        f"目标产物要求明确立体构型（内消旋/顺式 `{t_iso}`），但最终产物 `{a_iso}` 缺失 `@/@@` 手性标注。"
                    )
                return (
                    f"最终产物非对映异构体错误！当前 `{a_iso}` 不是目标的内消旋/顺式构型 `{t_iso}`（注意区分内消旋体与外消旋对映体）。"
                )
        else:
            # Chiral target: allow enantiomer only if prompt says racemic / DL / (±)
            allow_racemic = any(tok in prompt_text for tok in ("外消旋", "DL-", "(±)", "rac"))
            if a_iso != t_iso:
                if allow_racemic and a_iso == t_mirror:
                    return None
                if "@" not in a_iso:
                    return (
                        f"目标产物 `{t_iso}` 含明确手性构型，但最终产物 `{a_iso}` 缺失 `@/@@` 立体标注。"
                    )
                if a_iso != t_mirror:
                    return (
                        f"最终产物立体构型与目标 `{t_iso}` 不匹配（当前为 `{a_iso}`）。"
                    )
    return None


# ---------------------------------------------------------------------------
# 2. Aromatic SEAr Directing Effects & Reactivity Validator
# ---------------------------------------------------------------------------


def _classify_ring_substituent(mol: Chem.Mol, ring_atom_idx: int, sub_atom_idx: int) -> str:
    """Classify a substituent attached at ``ring_atom_idx -> sub_atom_idx`` as:
    'strong_op_unprotected_nh', 'strong_op_oh', 'mod_op', 'weak_op_halo', 'meta'.
    """
    a = mol.GetAtomWithIdx(sub_atom_idx)
    z = int(a.GetAtomicNum())
    q = int(a.GetFormalCharge())

    # Positively charged N (e.g. -NO2, -NR3+) -> strong meta director
    if z == 7 and q > 0:
        return "meta"
    # Neutral N attached to ring
    if z == 7:
        # Check if amide (-NHC(=O)R) or imide
        for nb in a.GetNeighbors():
            if nb.GetIdx() == ring_atom_idx:
                continue
            if nb.GetAtomicNum() == 6:
                for b in nb.GetBonds():
                    other = b.GetOtherAtom(nb)
                    if other.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
                        return "mod_op"  # Acetanilide / amide is protected moderate o/p director
        # Check if azo -N=N-
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()):
            return "mod_op"
        # Unprotected -NH2 / -NHR / -NR2
        return "strong_op_unprotected_nh"

    # Oxygen attached to ring
    if z == 8:
        # Check if ester -OC(=O)R or ether -OR or phenol -OH
        non_ring_nbrs = [nb for nb in a.GetNeighbors() if nb.GetIdx() != ring_atom_idx]
        if not non_ring_nbrs:
            return "strong_op_oh"  # -OH or -O-
        return "mod_op"  # -OR or -OCOR

    # Halogens -> weakly deactivating o/p directors
    if z in (9, 17, 35, 53):
        return "weak_op_halo"

    # Sulfur attached to ring: -SO3H / -SO2R -> meta; -SR / -SH -> o/p
    if z == 16:
        dbl_o = sum(
            1
            for b in a.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 8
        )
        return "meta" if dbl_o >= 1 else "mod_op"

    # Carbon attached to ring
    if z == 6:
        # -C#N -> meta
        for b in a.GetBonds():
            if b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(a).GetAtomicNum() == 7:
                return "meta"
        # -C(=O)X (CHO, COR, COOH, COOR, COCl, CONH2) -> meta
        for b in a.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 8:
                return "meta"
        # -CF3 / -CCl3 -> meta
        halo_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() in (9, 17))
        if halo_cnt >= 3:
            return "meta"
        # Alkyl / aryl / alkenyl -> o/p
        return "mod_op"

    return "mod_op"


def _find_benzene_rings(mol: Chem.Mol) -> list[tuple[int, ...]]:
    """Return ordered 6-membered aromatic all-carbon rings."""
    rings: list[tuple[int, ...]] = []
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) != 6:
            continue
        if all(
            mol.GetAtomWithIdx(i).GetIsAromatic() and mol.GetAtomWithIdx(i).GetAtomicNum() == 6
            for i in ring
        ):
            rings.append(tuple(ring))
    return rings


def _detect_added_sear_group(
    rct_mol: Chem.Mol,
    prd_mol: Chem.Mol,
) -> tuple[str, list[tuple[int, str]], int] | None:
    """If ``rct_mol -> prd_mol`` adds exactly 1 substituent onto an existing benzene ring,
    return ``(added_kind, [(ring_pos, existing_dir_class), ...], new_ring_pos)``.
    """
    r_rings = _find_benzene_rings(rct_mol)
    p_rings = _find_benzene_rings(prd_mol)
    if len(r_rings) != 1 or len(p_rings) != 1:
        return None
    # Skip fused polycycles (naphthalene/anthracene) where alpha/beta rules differ
    if rct_mol.GetRingInfo().NumRings() > 1 or prd_mol.GetRingInfo().NumRings() > 1:
        return None

    r_ring = r_rings[0]
    p_ring = p_rings[0]
    r_ring_set = set(r_ring)
    p_ring_set = set(p_ring)

    def _ring_subs(mol: Chem.Mol, ring: tuple[int, ...], rset: set[int]) -> list[tuple[int, int, str]]:
        out: list[tuple[int, int, str]] = []
        for pos, idx in enumerate(ring):
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                if nb.GetIdx() not in rset and nb.GetAtomicNum() != 1:
                    sub_cls = _classify_ring_substituent(mol, idx, nb.GetIdx())
                    out.append((pos, nb.GetIdx(), sub_cls))
        return out

    r_subs = _ring_subs(rct_mol, r_ring, r_ring_set)
    p_subs = _ring_subs(prd_mol, p_ring, p_ring_set)

    # Exactly one new substituent added on the benzene ring
    if len(p_subs) != len(r_subs) + 1:
        return None

    # Identify what group was added by comparing heavy-atom counts
    from collections import Counter

    def _hc(m: Chem.Mol) -> Counter[int]:
        return Counter(int(a.GetAtomicNum()) for a in m.GetAtoms() if a.GetAtomicNum() != 1)

    diff = _hc(prd_mol) - _hc(rct_mol)
    neg_diff = _hc(rct_mol) - _hc(prd_mol)
    if neg_diff:
        return None  # Not a simple additive SEAr (e.g. ipso substitution)

    added_kind = ""
    if diff == Counter({35: 1}):
        added_kind = "bromination"
    elif diff == Counter({17: 1}):
        added_kind = "chlorination"
    elif diff == Counter({7: 1, 8: 2}):
        added_kind = "nitration"
    elif diff == Counter({16: 1, 8: 3}):
        added_kind = "sulfonation"
    elif diff.get(6, 0) >= 2 and diff.get(8, 0) == 1 and set(diff.keys()) == {6, 8}:
        added_kind = "fc_acylation"
    elif diff.get(6, 0) >= 1 and set(diff.keys()) == {6}:
        added_kind = "fc_alkylation"
    else:
        return None

    # For monosubstituted reactant (len(r_subs) == 1), determine relative distance (1=ortho, 2=meta, 3=para)
    if len(r_subs) == 1 and len(p_subs) == 2:
        pos0, pos1 = p_subs[0][0], p_subs[1][0]
        dist = min((pos1 - pos0) % 6, (pos0 - pos1) % 6)
        existing_cls = r_subs[0][2]
        return added_kind, [(0, existing_cls)], dist

    if len(r_subs) == 0:
        return added_kind, [], 0

    # Disubstituted reactant: return existing classes without exact relative pos unless needed
    return added_kind, [(pos, cls) for pos, _, cls in r_subs], -1


def check_sear_regioselectivity(
    rct_mol: Chem.Mol,
    prd_mol: Chem.Mol,
    *,
    reaction_hint: str = "",
) -> str | None:
    """Validate aromatic SEAr directing effects and protection rules. Returns error message or None."""
    detected = _detect_added_sear_group(rct_mol, prd_mol)
    if detected is None:
        return None

    added_kind, existing_list, rel_dist = detected
    if not existing_list:
        return None  # Monosubstitution of unsubstituted benzene is always valid

    existing_classes = [cls for _, cls in existing_list]

    # 1. Unprotected aniline (-NH2 / -NHR / -NR2) protections
    if "strong_op_unprotected_nh" in existing_classes:
        if added_kind == "nitration":
            return (
                "苯胺未保护氨基时严禁直接用混酸硝化（易被硝酸氧化，且强酸中质子化为 —NH₃⁺ 转变为间位定位基），请先乙酰化保护生成乙酰苯胺后再硝化。"
            )
        if added_kind in ("fc_acylation", "fc_alkylation"):
            return (
                "游离芳胺（—NH₂）会与路易斯酸 AlCl₃ 发生络合使芳环强钝化，不能直接进行 Friedel–Crafts 反应。"
            )
        if added_kind == "bromination" and "FeBr" in reaction_hint:
            return (
                "游离苯胺活化能力过强且与 FeBr₃ 络合，直接溴代会生成 2,4,6-三溴苯胺而非单溴代物，需先乙酰化保护。"
            )

    # 2. Friedel-Crafts blocked on rings with ANY meta-directing deactivating group
    if added_kind in ("fc_acylation", "fc_alkylation") and "meta" in existing_classes:
        return (
            "芳环上已存在间位吸电子钝化基（如 —NO₂、—COOH、—COR、—CN、—SO₃H），不能发生 Friedel–Crafts 烷基化或酰基化反应。"
        )

    # 3. Monosubstituted benzene directing rules (rel_dist: 1=ortho, 2=meta, 3=para)
    if len(existing_list) == 1 and rel_dist in (1, 2, 3):
        ex_cls = existing_list[0][1]
        if ex_cls == "meta" and rel_dist in (1, 3):
            pos_zh = "邻位" if rel_dist == 1 else "对位"
            return (
                f"芳环定位规律错误：现有取代基为间位定位基，亲电取代应高选择性进入间位，不能直接作为主产物生成{pos_zh}异构体。"
            )
        if ex_cls in ("strong_op_unprotected_nh", "strong_op_oh", "mod_op", "weak_op_halo") and rel_dist == 2:
            return (
                "芳环定位规律错误：现有取代基为邻/对位定位基，直接亲电取代不能主要生成间位异构体（需通过定位-保护-脱除策略间接合成）。"
            )

    # 4. Disubstituted 1,4-benzene with 1 o/p director + 1 meta director (reinforcing positions!)
    if len(existing_list) == 2:
        p_rings = _find_benzene_rings(prd_mol)
        if len(p_rings) == 1:
            p_ring = p_rings[0]
            p_rset = set(p_ring)
            p_subs_info: list[tuple[int, str]] = []
            for pos, idx in enumerate(p_ring):
                for nb in prd_mol.GetAtomWithIdx(idx).GetNeighbors():
                    if nb.GetIdx() not in p_rset and nb.GetAtomicNum() != 1:
                        p_subs_info.append((pos, _classify_ring_substituent(prd_mol, idx, nb.GetIdx())))
            # Identify the newly added group by matching expected class of added_kind
            new_cls_expected = (
                "weak_op_halo"
                if added_kind in ("bromination", "chlorination")
                else ("meta" if added_kind in ("nitration", "sulfonation", "fc_acylation") else "mod_op")
            )
            # Check classic 1,4-disubstituted reinforcing case: e.g. p-toluenesulfonic acid (Me at 0, SO3H at 3)
            # Both Me (o/p) and SO3H (meta) direct exclusively to positions ortho to Me / meta to SO3H!
            r_rings = _find_benzene_rings(rct_mol)
            if len(r_rings) == 1 and len(p_subs_info) == 3:
                r_pos0, r_cls0 = existing_list[0]
                r_pos1, r_cls1 = existing_list[1]
                r_dist = min((r_pos1 - r_pos0) % 6, (r_pos0 - r_pos1) % 6)
                op_set = {"strong_op_unprotected_nh", "strong_op_oh", "mod_op", "weak_op_halo"}
                if r_dist == 3 and ((r_cls0 in op_set and r_cls1 == "meta") or (r_cls1 in op_set and r_cls0 == "meta")):
                    # In product, find the 1,4-pair corresponding to the original o/p and meta directors
                    for i in range(3):
                        for j in range(i + 1, 3):
                            d_ij = min((p_subs_info[j][0] - p_subs_info[i][0]) % 6, (p_subs_info[i][0] - p_subs_info[j][0]) % 6)
                            if d_ij == 3:
                                k = 3 - i - j
                                ci, cj, ck = p_subs_info[i][1], p_subs_info[j][1], p_subs_info[k][1]
                                if ck == new_cls_expected and ((ci in op_set and cj == "meta") or (cj in op_set and ci == "meta")):
                                    op_pos = p_subs_info[i][0] if ci in op_set else p_subs_info[j][0]
                                    new_pos = p_subs_info[k][0]
                                    d_to_op = min((new_pos - op_pos) % 6, (op_pos - new_pos) % 6)
                                    if d_to_op == 2:
                                        return (
                                            "芳环协同定位错误：1,4-二取代苯中邻/对位定位基与间位定位基协同指向邻/对位定位基的邻位（即间位定位基的间位），请检查产物 SMILES 取代基位置（当前误写在了邻/对位定位基的间位）。"
                                        )

    return None


def check_aromatic_removal_position_preservation(
    rct_mol: Chem.Mol,
    prd_mol: Chem.Mol,
) -> str | None:
    """Detect hallucinated substituent teleportation during aromatic group removal
    (e.g. desulfonation -SO3H -> H or diazonium deamination -N2+ -> H changing ortho to meta!).
    """
    if rct_mol.GetRingInfo().NumRings() != 1 or prd_mol.GetRingInfo().NumRings() != 1:
        return None
    r_rings = _find_benzene_rings(rct_mol)
    p_rings = _find_benzene_rings(prd_mol)
    if len(r_rings) != 1 or len(p_rings) != 1:
        return None

    r_ring = set(r_rings[0])
    p_ring = set(p_rings[0])

    r_subs: list[tuple[int, int]] = []
    for idx in r_rings[0]:
        for nb in rct_mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() not in r_ring and nb.GetAtomicNum() != 1:
                r_subs.append((idx, nb.GetIdx()))
    p_subs_cnt = sum(
        1
        for idx in p_rings[0]
        for nb in prd_mol.GetAtomWithIdx(idx).GetNeighbors()
        if nb.GetIdx() not in p_ring and nb.GetAtomicNum() != 1
    )
    if len(r_subs) < 2 or p_subs_cnt != len(r_subs) - 1:
        return None

    # Only trigger on pure substituent removal (product heavy atoms are strict subset of reactant heavy atoms)
    from collections import Counter

    r_hc = Counter(int(a.GetAtomicNum()) for a in rct_mol.GetAtoms() if a.GetAtomicNum() != 1)
    p_hc = Counter(int(a.GetAtomicNum()) for a in prd_mol.GetAtoms() if a.GetAtomicNum() != 1)
    if any(p_hc[z] > r_hc[z] for z in p_hc):
        return None

    prd_c = Chem.MolToSmiles(prd_mol, isomericSmiles=False, canonical=True)
    reachable: set[str] = set()
    for ring_idx, sub_root in r_subs:
        # Collect full substituent subtree rooted at sub_root (not crossing back into r_ring)
        to_del: set[int] = set()
        stack = [sub_root]
        while stack:
            cur = stack.pop()
            if cur in to_del or cur in r_ring:
                continue
            to_del.add(cur)
            for nb in rct_mol.GetAtomWithIdx(cur).GetNeighbors():
                if nb.GetIdx() not in r_ring and nb.GetIdx() not in to_del:
                    stack.append(nb.GetIdx())
        rw = Chem.RWMol(rct_mol)
        for del_idx in sorted(to_del, reverse=True):
            rw.RemoveAtom(del_idx)
        try:
            cand = rw.GetMol()
            Chem.SanitizeMol(cand)
            reachable.add(Chem.MolToSmiles(cand, isomericSmiles=False, canonical=True))
        except Exception:
            continue

    if reachable and prd_c not in reachable:
        return (
            "芳环脱除取代基（如脱磺酸基/重氮盐脱氨基）时发生取代基位置错位！脱除一个基团不会改变苯环上其余取代基的相对邻/间/对位置，请核对反应物与产物的苯环 SMILES 定位。"
        )
    return None


# ---------------------------------------------------------------------------
# 3. Comprehensive Single-Step & Route Synthesis Auditor (for LLM Planner)
# ---------------------------------------------------------------------------


def _has_broken_grignard_mg(mol: Chem.Mol) -> bool:
    """Detect divalent Mg written with degree 1 (missing halide, e.g. '[Mg]c1ccccc1')."""
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 12 and a.GetDegree() == 1 and a.GetFormalCharge() == 0:
            return True
    return False


def _count_element(mol: Chem.Mol, z: int) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == z)


def _mol_unsaturation(mol: Chem.Mol) -> int:
    """Exact graph-based unsaturation count: NumRings + sum(pi_bond_orders) after Kekulization."""
    copy = Chem.Mol(mol)
    try:
        Chem.Kekulize(copy, clearAromaticFlags=True)
    except Exception:
        pass
    rings = copy.GetRingInfo().NumRings()
    pi_bonds = 0
    for b in copy.GetBonds():
        bo = int(round(float(b.GetBondTypeAsDouble())))
        if bo > 1:
            pi_bonds += bo - 1
    return rings + pi_bonds


_STAGE_MARKER_RE = re.compile(
    r"(?:^|[\s；;,，/])(?:([①②③④⑤])|(?:\(\s*([1-5])\s*\))|(?:([1-5])\s*[)）\.、]))"
)

_WORKUP_STAGE_TOKENS = (
    "h3o+",
    "h₃o⁺",
    "h+",
    "h⁺",
    "h2o",
    "h₂o",
    "nh4cl",
    "nh₄cl",
    "h2o2",
    "h₂o₂",
    "zn",
    "me2s",
    "dms",
    "nabh4",
    "nabh₄",
    "酸化",
    "中和",
    "淬灭",
    "后处理",
    "脱硼",
    "还原水解",
    "氧化水解",
    "稀酸",
    "稀盐酸",
    "水洗",
    "碱化",
    "游离",
)

_REACTION_TYPE_RE = re.compile(
    r"脱水|加成|环化|关环|氧化|还原|硝化|溴代|氯代|磺化|水解|酯化|重氮化|脱羧|酰化|烷基化|芳构化"
)


def audit_step_granularity(
    step_idx: int,
    *,
    title_zh: str,
    reagents: str,
    conditions: str,
    rationale_zh: str = "",
    r_mol: Chem.Mol,
    p_mol: Chem.Mol,
    total_steps: int = 1,
    max_steps: int = 4,
) -> list[str]:
    """Ensure every synthesis step represents ONE unit synthetic transformation (a -> a1),
    NOT a collapsed multi-stage / one-pot cascade (a -> b + piled-up conditions).
    """
    errors: list[str] = []
    title = (title_zh or "").strip()
    reag_cond = f"{reagents or ''} {conditions or ''}".strip()
    full_text = f"{title} {reag_cond} {rationale_zh or ''}"
    reag_low = reag_cond.lower()
    can_expand = total_steps < max_steps or total_steps == 1

    # 1. Explicit one-pot / multi-reaction cascade markers
    is_concerted_pericyclic = any(
        k in full_text.lower() for k in ("diels", "环加成", "claisen 重排", "claisen重排", "cope", "电环化")
    )
    if (
        not is_concerted_pericyclic
        and can_expand
        and any(k in full_text for k in ("一锅", "一锅法", "一锅反应", "一步串联", "串联反应", "多步串联"))
    ):
        errors.append(
            f"第 {step_idx} 步（{title}）将一锅串联多阶段反应压缩成了单步！合成路线中每一步应为独立单元转化（a → a1 → a2 → … → b），请按关键中间体（如丙烯醛、加成中间体、二氢环化中间体等）拆分为多个独立步骤。"
        )
        return errors

    # 2. Structural jump guard: forming >=2 brand-new rings, or ring + large DBE jump + multi-deoxygenation (e.g. collapsed Skraup)
    d_rings = p_mol.GetRingInfo().NumRings() - r_mol.GetRingInfo().NumRings()
    d_unsat = _mol_unsaturation(p_mol) - _mol_unsaturation(r_mol)
    o_drop = _count_element(r_mol, 8) - _count_element(p_mol, 8)
    if d_rings >= 2:
        errors.append(
            f"第 {step_idx} 步（{title}）单步同时新建了 {d_rings} 个环，跨度过大！请按关键中间体拆分为多个独立步骤（a → a1 → a2 → … → b）。"
        )
        return errors
    if d_rings >= 1 and d_unsat >= 2 and (o_drop >= 2 or (can_expand and d_unsat >= 3)):
        errors.append(
            f"第 {step_idx} 步（{title}）单步同时跨越了成环（Δ环=+{d_rings}）与多步氧化/脱水（Δ不饱和度=+{d_unsat}），属于多步串联压缩！请拆出中间体，按单元转化分步书写（例如先脱水/缩合得关键中间体，再环化，最后氧化芳构化）。"
        )
        return errors

    # 3. Title explicitly bundles 3+ distinct chemical transformation types or "先...再..."
    rxn_mentions = set(_REACTION_TYPE_RE.findall(title))
    if can_expand and (len(rxn_mentions) >= 3 or ("先" in title and "再" in title)):
        errors.append(
            f"第 {step_idx} 步标题“{title}”合并了多项连续反应！请将每项单元转化拆分为单独一步，并明确写出各步中间体结构。"
        )
        return errors

    # 4. Numbered multi-stage reagents/conditions (e.g. "1. HNO3/H2SO4  2. Fe/HCl" or "① ... ② ... ③ ...")
    matches = list(_STAGE_MARKER_RE.finditer(reag_cond))
    if len(matches) >= 2:
        stages: list[str] = []
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(reag_cond)
            stages.append(reag_cond[start:end].strip())

        if len(stages) >= 3 and can_expand:
            # Allow Kolbe-Schmitt (NaOH / CO2 / H+) only when explicitly named as such
            is_kolbe = "kolbe" in full_text.lower() or ("naoh" in stages[0].lower() and "co" in stages[1].lower())
            if not is_kolbe:
                errors.append(
                    f"第 {step_idx} 步试剂栏包含 {len(stages)} 个连续编号操作（{reag_cond[:60]}），已将多步反应打包为一步！请拆分为独立步骤并写出每步中间体。"
                )
                return errors

        if len(stages) == 2 and can_expand:
            st1_low = stages[0].lower()
            st2_low = stages[1].lower()
            st2_is_workup = any(tok in st2_low for tok in _WORKUP_STAGE_TOKENS)
            # Explicit non-workup pairs even if stage 2 mentions H3O+/H2O:
            is_cn_then_hydrolysis = any(k in st1_low for k in ("nacn", "kcn", "cucn", "cn-", "氰")) and any(
                k in st2_low for k in ("h3o", "h₃o", "h2so4", "hcl", "水解")
            )
            is_nitration_then_red = any(k in st1_low for k in ("hno3", "hno₃", "硝化")) and any(
                k in st2_low for k in ("fe", "sn", "h2", "pd", "还原")
            )
            is_diazo_then_sub = any(k in st1_low for k in ("nano2", "nano₂", "重氮")) and any(
                k in st2_low for k in ("cucl", "cubr", "cucn", "ki", "h3po2", "h₃po₂", "hbf4", "水解", "加热", "h2o", "h₂o")
            )
            is_hydroboration = any(k in st1_low for k in ("bh3", "bh₃", "b2h6", "9-bbn", "硼"))
            is_ozonolysis = "o3" in st1_low or "o₃" in st1_low or "臭氧" in st1_low
            is_oxymerc = "hg(" in st1_low or "汞" in st1_low
            is_hydride_or_organomet = any(
                k in st1_low for k in ("mgbr", "mgcl", "mgi", "lialh", "nabh", "rli", "ch3li", "phli", "格氏", "锂")
            ) or any(a.GetAtomicNum() in (3, 12) for a in r_mol.GetAtoms())
            is_sapon_or_salt_acidify = any(k in st1_low for k in ("naoh", "koh", "naome", "naoet")) and any(
                k in st2_low for k in ("h+", "h⁺", "h3o", "h₃o", "酸化", "中和")
            )

            allowed_two_stage = (
                is_hydroboration
                or is_ozonolysis
                or is_oxymerc
                or is_hydride_or_organomet
                or is_sapon_or_salt_acidify
                or (st2_is_workup and not is_cn_then_hydrolysis and not is_diazo_then_sub)
            )
            if is_nitration_then_red or is_cn_then_hydrolysis or is_diazo_then_sub or not allowed_two_stage:
                errors.append(
                    f"第 {step_idx} 步（{title}）将两步独立转化合并写入了试剂栏（{reag_cond[:60]}）！请拆分为两步并明确写出中间体结构（仅单次反应的标准酸化/淬灭/氧化后处理可保留在同一步）。"
                )
                return errors

    return errors


def audit_synthesis_step(
    step_idx: int,
    *,
    title_zh: str,
    reagents: str,
    conditions: str,
    r_smi: str,
    p_smi: str,
    r_mol: Chem.Mol,
    p_mol: Chem.Mol,
    free_text_constraints: str = "",
    rationale_zh: str = "",
    total_steps: int = 1,
    max_steps: int = 4,
) -> list[str]:
    """Run deterministic chemical-plausibility checks on one planned synthesis step."""
    errors: list[str] = []
    meta_text = f"{title_zh} {reagents} {conditions}"
    meta_low = meta_text.lower()
    ft = free_text_constraints or ""

    # 1. Broken Grignard [Mg] without halide (e.g. [Mg]c1ccccc1) & accidental Boron typo ('CCCB' for 'CCCBr')
    if _has_broken_grignard_mg(p_mol) or _has_broken_grignard_mg(r_mol):
        errors.append(
            f"第 {step_idx} 步格氏试剂 SMILES 缺少卤素配体（二价镁应写作 `Br[Mg]R` 或 `Cl[Mg]R`，严禁写孤立单键 `[Mg]R`）。"
        )

    b_rct = _count_element(r_mol, 5)
    b_prd = _count_element(p_mol, 5)
    if b_prd > b_rct and not any(k in meta_low for k in ("bh3", "bh₃", "b2h6", "b₂h₆", "9-bbn", "硼", "bor")):
        errors.append(
            f"第 {step_idx} 步产物 SMILES 意外引入了硼原子 `B`（是否将溴原子 `Br` 误写成了 `B`？例如 `CCCBr` 误写为 `CCCB`）。"
        )

    # 1b. Strictly carbon-conserving reaction classes must preserve total carbon count (catches ring-size / chain-length hallucinations)
    c_rct = _count_element(r_mol, 6)
    c_prd = _count_element(p_mol, 6)
    c_conserving_kw = (
        "氢化",
        "加氢",
        "lindlar",
        "溶解金属",
        "可溶性金属还原",
        "分子内脱水",
        "醇的分子内脱水",
        "醇脱水",
        "酸催化脱水",
        "脱水消除",
        "分子内关环",
        "亲电关环",
        "关环脱水",
        "分子内亲电关环",
        "脱溴化氢",
        "脱氯化氢",
        "双羟化",
        "环氧化",
        "硼氢化",
        "自由基溴",
        "自由基氯",
        "α-氯代",
        "α-溴代",
        "α-溴化",
        "苄位溴",
        "苄位氯",
        "重氮化",
        "硝化",
        "硝基还原",
        "格氏试剂制备",
        "制格氏试剂",
        "制备格氏试剂",
        "格氏试剂的制备",
        "baeyer",
        "beckmann",
        "pinacol",
        "电环化",
        "claisen 重排",
        "claisen重排",
        "酸化",
    )
    c_changing_kw = (
        "烷基化",
        "甲基化",
        "乙基化",
        "增碳",
        "减碳",
        "脱羧",
        "卤仿",
        "臭氧",
        "断裂",
        "开环",
        "酯化",
        "皂化",
        "水解",
        "氨解",
        "酰化",
        "乙酰化",
        "苯甲酰",
        "缩合",
        "diels",
        "wittig",
        "hofmann",
        "hunsdiecker",
        "kolbe",
        "reimer",
        "perkin",
        "knoevenagel",
        "darzens",
        "michael",
        "robinson",
        "skraup",
        "fischer",
        "hantzsch",
        "williamson",
        "醚化",
        "氰",
        "co2",
        "co₂",
        "偶合",
        "偶联",
        "保护",
        "脱保护",
        "氢解",
        "sandmeyer",
        "脱甲基",
        "脱乙基",
        "脱苄",
        "重氮盐与",
        "与丙酮",
        "与醛",
        "与酮",
        "与酯",
        "与环氧",
        "卡宾",
        "二氯卡宾",
        "chcl3",
        "chcl₃",
    )
    if (
        c_prd != c_rct
        and any(k in meta_low for k in c_conserving_kw)
        and not any(k in meta_low for k in c_changing_kw)
    ):
        errors.append(
            f"第 {step_idx} 步碳原子数不守恒：“{title_zh}”属于不增减碳骨架的转化，但反应物含 {c_rct} 个碳、产物却含 {c_prd} 个碳（请仔细核对链长、环元数与取代基 SMILES）！"
        )
    # 1b-2. Multi-component addition (e.g. A.B -> C via Michael or Diels-Alder) must conserve total carbons across A+B -> C
    if "." in r_smi and c_prd != c_rct and any(k in meta_low for k in ("michael", "共轭加成", "1,4-加成", "1,4加成", "diels", "环加成")):
        errors.append(
            f"第 {step_idx} 步加成反应碳原子数不守恒：双组分反应物 `{r_smi}` 共含 {c_rct} 个碳，但加成产物 `{p_smi}` 却含 {c_prd} 个碳（请检查是否多写或漏写了亚甲基/取代基，例如苯胺加成应写 `O=CCCNc1ccccc1` 而非苄胺 `O=CCCNCc1ccccc1`）！"
        )

    # 1c. Grignard preparation sanity: reactant must be an organic halide (Cl/Br/I)
    if any(k in title_zh for k in ("格氏试剂制备", "制格氏试剂", "制备格氏试剂", "格氏试剂的制备")):
        has_r_halo = any(a.GetAtomicNum() in (17, 35, 53) for a in r_mol.GetAtoms())
        has_p_mg = any(a.GetAtomicNum() == 12 for a in p_mol.GetAtoms())
        if not has_r_halo or not has_p_mg:
            errors.append(
                f"第 {step_idx} 步格氏试剂制备不合法：反应物须含卤素（Cl/Br/I）且产物须含 `Mg`（如 `CCCBr >> CCC[Mg]Br`）。"
            )

    # 2. Disallowed [C-]#[C-] dianion in liquid NH3 / NaNH2
    if "[C-]#[C-]" in p_smi or "[C-]#[C-]" in r_smi:
        errors.append(
            f"第 {step_idx} 步炔钠在 NaNH₂/液 NH₃ 中应分步生成单负离子 `[C-]#C` 再单次烷基化，严禁写二价碳负离子 `[C-]#[C-]`。"
        )

    # 3. Alkene hydroboration-oxidation cannot produce an aldehyde/ketone (only terminal alkynes do!)
    if ("硼氢化" in meta_text or "bh3" in meta_low or "9-bbn" in meta_low):
        has_alkene = r_mol.HasSubstructMatch(Chem.MolFromSmarts("C=C"))
        has_alkyne = r_mol.HasSubstructMatch(Chem.MolFromSmarts("C#C"))
        prd_has_carbonyl = p_mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3]=[OX1]"))
        rct_has_carbonyl = r_mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3]=[OX1]"))
        if has_alkene and not has_alkyne and prd_has_carbonyl and not rct_has_carbonyl:
            errors.append(
                f"第 {step_idx} 步化学错误：烯烃的硼氢化—氧化产物是醇（—OH）而非醛/酮（C=O）；若要一步硼氢化—氧化制醛，底物必须是端炔（R—C≡CH）。"
            )

    # 4. Textbook stereospecific addition checks (Problem #3 & #4)
    r_iso = Chem.MolToSmiles(r_mol, isomericSmiles=True, canonical=True)
    p_iso = Chem.MolToSmiles(p_mol, isomericSmiles=True, canonical=True)
    cis_2_butene = Chem.MolToSmiles(Chem.MolFromSmiles("C/C=C\\C"), isomericSmiles=True, canonical=True)
    trans_2_butene = Chem.MolToSmiles(Chem.MolFromSmiles("C/C=C/C"), isomericSmiles=True, canonical=True)
    meso_dibromo = Chem.MolToSmiles(Chem.MolFromSmiles("C[C@H](Br)[C@H](Br)C"), isomericSmiles=True, canonical=True)
    meso_diol = Chem.MolToSmiles(Chem.MolFromSmiles("C[C@H](O)[C@H](O)C"), isomericSmiles=True, canonical=True)
    if r_iso == cis_2_butene and p_iso == meso_dibromo:
        errors.append(
            f"第 {step_idx} 步立体化学错误：顺-2-丁烯与 Br₂ 发生反式加成得到的是外消旋 (2R,3R)/(2S,3S)-2,3-二溴丁烷，不是内消旋体！制备内消旋-2,3-二溴丁烷需先经 Na/液 NH₃ 还原得反-2-丁烯再与 Br₂ 加成。"
        )
    if r_iso == trans_2_butene and p_iso == meso_diol and any(k in meta_low for k in ("kmno4", "oso4", "顺式", "高锰酸钾", "四氧化锇")):
        errors.append(
            f"第 {step_idx} 步立体化学错误：反-2-丁烯顺式双羟化得到的是外消旋体，不是内消旋-2,3-丁二醇！制备内消旋-2,3-丁二醇需由顺-2-丁烯顺式双羟化。"
        )

    # 5. Aromatic SEAr regioselectivity & protection check + removal position preservation
    sear_err = check_sear_regioselectivity(r_mol, p_mol, reaction_hint=meta_text)
    if sear_err is not None:
        errors.append(f"第 {step_idx} 步{sear_err}")
    rem_err = check_aromatic_removal_position_preservation(r_mol, p_mol)
    if rem_err is not None:
        errors.append(f"第 {step_idx} 步{rem_err}")

    # 6. Baeyer-Villiger errata guard (12-12: acetophenone -> phenyl acetate, phenyl migrates over methyl!)
    acetophenone_c = Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)c1ccccc1"), isomericSmiles=False, canonical=True)
    methyl_benzoate_c = Chem.MolToSmiles(Chem.MolFromSmiles("COC(=O)c1ccccc1"), isomericSmiles=False, canonical=True)
    r_ns = Chem.MolToSmiles(r_mol, isomericSmiles=False, canonical=True)
    p_ns = Chem.MolToSmiles(p_mol, isomericSmiles=False, canonical=True)
    if r_ns == acetophenone_c and p_ns == methyl_benzoate_c:
        errors.append(
            f"第 {step_idx} 步 Baeyer–Villiger 迁移能力错误：苯基迁移能力大于甲基（芳基 > 1° > 甲基），苯乙酮过氧酸氧化产物应为乙酸苯酯（`CC(=O)Oc1ccccc1`），不是苯甲酸甲酯。"
        )

    # 7. Epoxide ring-opening regioselectivity guard (9-22 / 9-23 on styrene oxide)
    styrene_ox_c = Chem.MolToSmiles(Chem.MolFromSmiles("c1ccc(C2CO2)cc1"), isomericSmiles=False, canonical=True)
    base_open_c = Chem.MolToSmiles(Chem.MolFromSmiles("COCC(O)c1ccccc1"), isomericSmiles=False, canonical=True)
    acid_open_c = Chem.MolToSmiles(Chem.MolFromSmiles("COC(CO)c1ccccc1"), isomericSmiles=False, canonical=True)
    if r_ns == styrene_ox_c:
        is_basic = any(k in meta_low for k in ("naome", "ch3ona", "meona", "甲醇钠", "naoh", "碱性")) and not any(
            k in meta_low for k in ("h+", "h⁺", "h2so4", "hcl", "酸性", "酸催化")
        )
        is_acidic = any(k in meta_low for k in ("h+", "h⁺", "h2so4", "hcl", "酸性", "酸催化")) and not any(
            k in meta_low for k in ("naome", "ch3ona", "meona", "甲醇钠", "碱性")
        )
        if is_basic and p_ns == acid_open_c:
            errors.append(
                f"第 {step_idx} 步环氧化物开环区域选择性错误：碱性条件下（SN2 位阻控制）甲醇钠进攻取代较少的末端 CH₂ 碳，产物应为 2-甲氧基-1-苯乙醇（`COCC(O)c1ccccc1`）。"
            )
        if is_acidic and p_ns == base_open_c:
            errors.append(
                f"第 {step_idx} 步环氧化物开环区域选择性错误：酸催化条件下（电子效应控制）甲醇进攻稳定正电荷的苄位碳，产物应为 2-甲氧基-2-苯乙醇（`COC(CO)c1ccccc1`）。"
            )

    # 8. Unexplained carbon loss in intramolecular aldol / dehydration without cleavage or decarboxylation
    if (
        "分子内羟醛" in meta_text
        and not any(k in meta_text for k in ("脱羧", "卤仿", "水解", "Dieckmann", "Claisen"))
        and c_prd != c_rct
    ):
        errors.append(
            f"第 {step_idx} 步碳原子数不守恒：分子内羟醛缩合（仅脱水）前后碳数应保持不变（反应物含 {c_rct} 个碳，产物却含 {c_prd} 个碳）。"
        )

    # 9. Explicit negative constraints parsed from free_text_constraints
    if any(k in ft for k in ("不用 Friedel-Crafts", "不用傅-克", "不用傅克", "禁止 Friedel-Crafts")):
        if any(k in meta_low for k in ("friedel", "傅-克", "傅克", "alcl3", "alcl₃")):
            errors.append(f"第 {step_idx} 步违反题目限制条件：题目明确要求不使用 Friedel–Crafts 反应。")

    if any(k in ft for k in ("不经重氮盐", "不用重氮盐", "禁止重氮")):
        if "[N+]#N" in p_smi or "[N+]#N" in r_smi or "重氮" in meta_text or "nano2" in meta_low or "nano₂" in meta_low:
            errors.append(f"第 {step_idx} 步违反题目限制条件：题目明确要求不经过重氮盐。")

    if any(k in ft for k in ("不经硝化", "不用硝化", "禁止硝化")):
        if "硝化" in meta_text or "hno3" in meta_low or "hno₃" in meta_low or (
            "[N+](=O)[O-]" in p_smi and "[N+](=O)[O-]" not in r_smi
        ):
            errors.append(f"第 {step_idx} 步违反题目限制条件：题目明确要求不经硝化反应。")

    if "不能混有对位异构体" in ft and "邻溴甲苯" in ft:
        # Problem #24: direct bromination of toluene without sulfonic acid blocking gives para isomer
        toluene_c = Chem.MolToSmiles(Chem.MolFromSmiles("Cc1ccccc1"), isomericSmiles=False, canonical=True)
        o_bromotol_c = Chem.MolToSmiles(Chem.MolFromSmiles("Cc1ccccc1Br"), isomericSmiles=False, canonical=True)
        if r_ns == toluene_c and p_ns == o_bromotol_c:
            errors.append(
                f"第 {step_idx} 步违反题目限制：甲苯直接溴化会混有大量对溴甲苯；必须先对位磺化占位（对甲苯磺酸），溴化后再稀酸水蒸气脱磺！"
            )

    # 10. Step granularity check: enforce single unit transformation (a -> a1) instead of collapsed multi-stage cascades
    errors.extend(
        audit_step_granularity(
            step_idx,
            title_zh=title_zh,
            reagents=reagents,
            conditions=conditions,
            rationale_zh=rationale_zh,
            r_mol=r_mol,
            p_mol=p_mol,
            total_steps=total_steps,
            max_steps=max_steps,
        )
    )

    return errors


def audit_sole_organic_source_constraint(
    steps: list[dict[str, Any]],
    start_smi: str,
    free_text_constraints: str,
) -> list[str]:
    """If the user prompt explicitly requires a sole organic starting material ('唯一有机原料'),
    detect obvious smuggling of forbidden external organic carbon reagents (e.g. MeCN, MeMgBr, PhOH).
    """
    if "唯一有机原料" not in (free_text_constraints or ""):
        return []

    errors: list[str] = []
    start_mol = Chem.MolFromSmiles(start_smi)
    start_c = _count_element(start_mol, 6) if start_mol is not None else 0

    # Forbidden external organic carbon building blocks when sole organic source is required
    # (Inorganic C1 sources like CO2/NaCN/HCHO? Actually textbook "唯一有机原料" allows inorganic reagents only!)
    forbidden_patterns: list[tuple[str, str]] = [
        (r"乙腈|ch3cn|mecn", "乙腈（CH₃CN）"),
        (r"甲基溴化镁|甲基碘化镁|ch3mgbr|ch3mgi|memgbr|memgi", "甲基格氏试剂（CH₃MgX）"),
        (r"乙基溴化镁|ch3ch2mgbr|etmgbr", "乙基格氏试剂"),
        (r"溴甲烷|碘甲烷|ch3br|ch3i|mei", "卤甲烷（CH₃X）"),
        (r"丙酮|ch3coch3", "外部丙酮"),
        (r"乙醛|ch3cho", "外部乙醛"),
        (r"苯酚|phoh", "外部苯酚"),
        (r"苯胺|phnh2", "外部苯胺"),
    ]
    # Collect intermediate names produced earlier in the route (those ARE allowed as coupling partners!)
    produced_names = " ".join(
        str(st.get("product_name_zh") or "") for st in steps
    ).lower()
    produced_smiles = {
        Chem.MolToSmiles(Chem.MolFromSmiles(str(st.get("product_smiles") or "")), isomericSmiles=False, canonical=True)
        for st in steps
        if Chem.MolFromSmiles(str(st.get("product_smiles") or "")) is not None
    }

    for idx, st in enumerate(steps, start=1):
        reag = f"{st.get('reagents') or ''} {st.get('conditions') or ''}".lower()
        r_mol = Chem.MolFromSmiles(str(st.get("reactant_smiles") or ""))
        p_mol = Chem.MolFromSmiles(str(st.get("product_smiles") or ""))
        if r_mol is None or p_mol is None:
            continue
        dc = _count_element(p_mol, 6) - _count_element(r_mol, 6)
        # Only flag if this step adds carbon atoms using an external organic reagent not synthesized earlier
        if dc > 0:
            for pat, label in forbidden_patterns:
                if re.search(pat, reag):
                    # Allow if that intermediate was actually synthesized in an earlier step (e.g. acetone in #6, phenol in #76)
                    if label == "外部丙酮" and ("丙酮" in produced_names or "CC(C)=O" in produced_smiles):
                        continue
                    if label == "外部苯酚" and ("苯酚" in produced_names or "Oc1ccccc1" in produced_smiles):
                        continue
                    if label == "外部苯胺" and ("苯胺" in produced_names or "Nc1ccccc1" in produced_smiles):
                        continue
                    errors.append(
                        f"第 {idx} 步违反“唯一有机原料”限制：引入了未经起始原料合成的外部有机试剂 {label}（所有碳骨架砌块必须由起始原料自身转化制得，再相互偶联）。"
                    )
                    break
        # Also catch Problem #6 style carbon delta that doesn't match starting C3 fragments (e.g. C3 -> C5 via +2C)
        if start_c == 3 and dc in (1, 2) and "co2" not in reag and "cn" not in reag and "hcn" not in reag:
            # Adding 1 or 2 carbons to a C3 chain when sole organic source is C3 propene!
            if not any(k in reag for k in ("丙", "c3", "ch3ch2ch2", "ch3coch3")):
                errors.append(
                    f"第 {idx} 步违反“唯一有机原料”限制：起始原料为 C3 化合物，本步碳数变化 ΔC=+{dc} 却未说明如何由起始原料制得该碳砌块（应由丙烯分别制取丙酮与正丙基格氏试剂再偶联）。"
                )
    return errors
