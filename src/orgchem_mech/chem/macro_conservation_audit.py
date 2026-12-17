"""Deterministic Macro Conservation & Scaffold-Integrity Auditor (Hard Prerequisite).

Pure-RDKit, sub-millisecond post-generation audit targeting physically valid
(octet/valency-legal) yet chemically implausible macro and multi-step predictions:
  1. Heavy-atom element subset & unexplained excess atoms
  2. Unexplained carbon-skeleton deficit
  3. Closed-shell hydrogen-count parity on same-heavy-skeleton transformations
  4. Charged-input -> neutral-macro charge-drop mismatch
  5. Spurious alkali-salt ([Li]/[Na]/[K]) dissociation
  6. Spectator 6-membered aromatic ring substituent shuffling (D6 symmetry check)
  7. Unjustified dearomatization
  8. Known coupling-reagent byproduct traps (carbodiimide -> urea, phosphine -> oxide)
  9. Unjustified strained 3/4-membered ring formation
 10. Unconsumed explicit multi-equivalent stoichiometry (e.g. 2x H2)

Produces both human-readable `red_flags` and a 14-dimensional normalized float32
feature vector for L4c / L6 Chem-Jev-Lite reranking.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Any

from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


_WORKUP_OR_PROTIC_SMILES = {
    "O",
    "CO",
    "CCO",
    "[H+]",
    "[OH3+]",
    "[OH-]",
    "[NH4+]",
    "Cl",
    "Br",
    "I",
    "CC(=O)O",
    "O=C(O)C(F)(F)F",
}

_TEXT_REAGENT_SMILES: list[tuple[str, str]] = [
    ("nabh4", "[BH4-]"),
    ("lialh4", "[AlH4-]"),
    ("lah", "[AlH4-]"),
    ("nah", "[H-]"),
    ("naoh", "[OH-]"),
    ("koh", "[OH-]"),
    ("lioh", "[OH-]"),
    ("oh-", "[OH-]"),
    ("ch3ona", "C[O-]"),
    ("naome", "C[O-]"),
    ("meona", "C[O-]"),
    ("naoet", "CC[O-]"),
    ("etona", "CC[O-]"),
    ("t-buok", "CC(C)(C)[O-]"),
    ("tbuok", "CC(C)(C)[O-]"),
    ("kotbu", "CC(C)(C)[O-]"),
    ("k2co3", "[O-]C(=O)[O-]"),
    ("nahco3", "OC(=O)[O-]"),
    ("lda", "CC(C)[N-]C(C)C"),
    ("hcl", "[H+].[Cl-]"),
    ("hbr", "[H+].[Br-]"),
    ("hi", "[H+].[I-]"),
    ("h2so4", "[H+]"),
    ("tsoh", "[H+]"),
    ("ptsa", "[H+]"),
    ("tfa", "O=C(O)C(F)(F)F"),
    ("acoh", "CC(=O)O"),
    ("ch3cooh", "CC(=O)O"),
    ("nh4cl", "[NH4+].[Cl-]"),
    ("h+", "[H+]"),
    ("h3o+", "[OH3+]"),
    ("h2o", "O"),
    ("meoh", "CO"),
    ("ch3oh", "CO"),
    ("etoh", "CCO"),
    ("br2", "BrBr"),
    ("cl2", "ClCl"),
    ("i2", "II"),
    ("kcn", "[C-]#N"),
    ("nacn", "[C-]#N"),
    ("et3n", "CCN(CC)CC"),
    ("tea", "CCN(CC)CC"),
    ("dipea", "CCN(C(C)C)C(C)C"),
    ("pyridine", "c1ccncc1"),
    ("dmap", "CN(C)c1ccncc1"),
    ("nh3", "N"),
    ("mei", "CI"),
    ("ch3i", "CI"),
    ("ac2o", "CC(=O)OC(C)=O"),
    ("accl", "CC(=O)Cl"),
    ("socl2", "O=S(Cl)Cl"),
    ("pbr3", "BrP(Br)Br"),
    ("mcpba", "O=C(OO)c1cccc(Cl)c1"),
    ("m-cpba", "O=C(OO)c1cccc(Cl)c1"),
    ("h2o2", "OO"),
    ("nbs", "O=C1CCC(=O)N1Br"),
    ("ncs", "O=C1CCC(=O)N1Cl"),
    ("nis", "O=C1CCC(=O)N1I"),
    ("dbu", "C1CCC2=NCCCN2CC1"),
    ("pph3", "c1ccc(P(c2ccccc2)c2ccccc2)cc1"),
    ("dcc", "C1CCC(N=C=NC2CCCCC2)CC1"),
    ("edc", "CCN=C=NCCCN(C)C"),
    ("tbaf", "[F-]"),
    ("ch2i2", "ICI"),
    ("zn", "[Zn]"),
    ("h2", "[H][H]"),
]

_UREA_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=O)[NX3]")
_CARBODIIMIDE_SMARTS = Chem.MolFromSmarts("[#7]=[#6]=[#7]")
_CARBOXYLIC_ACID_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_NUC_OH_NH_SMARTS = Chem.MolFromSmarts("[OX2H1,NX3H2,NX3H1;!$(NC=O);!$(OC=O)]")
_AZO_SMARTS = Chem.MolFromSmarts("[#7]=[#7]")
_TRIPLE_SMARTS = Chem.MolFromSmarts("[#6]#[#6,#7]")

_REDFLAG_TAG_MAP = {
    "excess_heavy_atoms": "ATOM_OR_CHARGE_VIOLATION",
    "h_parity_mismatch": "ATOM_OR_CHARGE_VIOLATION",
    "charged_input_neutral_macro_mismatch": "ATOM_OR_CHARGE_VIOLATION",
    "spectator_ring_pattern_broken": "SCAFFOLD_OR_RING_HALLUCINATION",
    "unjustified_dearomatization": "SCAFFOLD_OR_RING_HALLUCINATION",
    "reagent_byproduct_trap": "REGIO_OR_CHEMOSELECTIVITY_ERROR",
    "unconsumed_stoich_equiv": "PREMATURE_STOP_OR_OVER_DISSOCIATION",
    "spurious_salt_dissociation": "PREMATURE_STOP_OR_OVER_DISSOCIATION",
    "unjustified_strained_ring": "UNSTABLE_OR_STRAINED_ARTIFACT",
}


@dataclass
class MacroConservationReport:
    heavy_elem_subset_ok: bool
    excess_heavy_atoms: int
    carbon_deficit_ratio: float
    h_parity_consistent: bool
    charged_input_neutral_macro_mismatch: bool
    spurious_salt_dissociation: bool
    spectator_ring_pattern_broken: bool
    unjustified_dearomatization: bool
    reagent_byproduct_trap: bool
    unjustified_strained_ring: bool
    unconsumed_stoich_equiv: bool
    red_flags: list[str] = field(default_factory=list)
    red_flag_categories: list[str] = field(default_factory=list)
    feature_vector: list[float] = field(default_factory=list)


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return smi.strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _parse_reagent_mols(reagent_smiles_str: str) -> tuple[list[Chem.Mol], list[str], bool]:
    """Parse dot/slash/comma separated reagent SMILES or common reagent names.

    Returns `(mols, canon_smiles_list, all_tokens_parsed)`.
    """
    raw = (reagent_smiles_str or "").strip()
    if not raw:
        return [], [], True

    mols: list[Chem.Mol] = []
    canons: list[str] = []
    all_parsed = True

    for tok in re.split(r"[.,;/\s]+", raw):
        t = tok.strip()
        if not t:
            continue
        m = Chem.MolFromSmiles(t)
        if m is not None:
            mols.append(m)
            canons.append(_canon(t))
            continue
        low = t.lower()
        matched_smi = None
        for key, smi in _TEXT_REAGENT_SMILES:
            if key == low or key in low:
                matched_smi = smi
                break
        if matched_smi:
            for sub in matched_smi.split("."):
                ms = Chem.MolFromSmiles(sub)
                if ms is not None:
                    mols.append(ms)
                    canons.append(_canon(sub))
        else:
            all_parsed = False
    return mols, canons, all_parsed


def _elem_counts(mols: list[Chem.Mol]) -> tuple[Counter[int], int]:
    """Return `(heavy_atom_counts_by_Z, total_hydrogens)`."""
    counts: Counter[int] = Counter()
    total_h = 0
    for m in mols:
        for a in m.GetAtoms():
            z = a.GetAtomicNum()
            if z == 1:
                total_h += 1
            elif z > 1:
                counts[z] += 1
                total_h += int(a.GetTotalNumHs(includeNeighbors=True))
    return counts, total_h


def _mol_charge_and_arom(mols: list[Chem.Mol]) -> tuple[int, int, int]:
    """Return `(net_formal_charge, total_aromatic_atoms, count_3_4_rings)`."""
    net_q = 0
    arom = 0
    rings_34 = 0
    for m in mols:
        for a in m.GetAtoms():
            net_q += int(a.GetFormalCharge())
            if a.GetIsAromatic():
                arom += 1
        ri = m.GetRingInfo()
        for ring in ri.AtomRings():
            if len(ring) in (3, 4):
                rings_34 += 1
    return net_q, arom, rings_34


def _sub_bfs_signature(mol: Chem.Mol, root_idx: int, ring_set: set[int], max_depth: int = 2) -> str:
    """Order-invariant local topological signature for an exocyclic substituent up to depth 2."""
    visited = {root_idx}
    frontier = [(root_idx, 0)]
    layers: list[list[str]] = [[], [], []]
    while frontier:
        cur, d = frontier.pop(0)
        if d > max_depth:
            continue
        a = mol.GetAtomWithIdx(cur)
        layers[d].append(
            f"{a.GetAtomicNum()}:{a.GetFormalCharge()}:{int(a.GetIsAromatic())}:{a.GetTotalNumHs()}"
        )
        if d < max_depth:
            for nb in a.GetNeighbors():
                nidx = nb.GetIdx()
                if nidx in visited or nidx in ring_set:
                    continue
                visited.add(nidx)
                frontier.append((nidx, d + 1))
    return "|".join(",".join(sorted(layer)) for layer in layers if layer)


def _extract_6arom_ring_patterns(mol: Chem.Mol) -> list[tuple[str, ...]]:
    """Extract ordered 6-tuples of exocyclic substituent signatures around every 6-membered aromatic ring."""
    ri = mol.GetRingInfo()
    patterns: list[tuple[str, ...]] = []
    for ring in ri.AtomRings():
        if len(ring) != 6:
            continue
        if not all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            continue
        rset = set(ring)
        # Skip rings fused to another aromatic ring to avoid ambiguous boundary edits
        fused_other_arom = False
        for idx in ring:
            a = mol.GetAtomWithIdx(idx)
            # An atom belonging to >=2 aromatic rings is fused
            n_arom_rings = sum(
                1
                for r2 in ri.AtomRings()
                if idx in r2 and all(mol.GetAtomWithIdx(k).GetIsAromatic() for k in r2)
            )
            if n_arom_rings >= 2:
                fused_other_arom = True
                break
        if fused_other_arom:
            continue

        # Order ring atoms along cyclic adjacency
        adj: dict[int, list[int]] = {idx: [] for idx in ring}
        for idx in ring:
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                if nb.GetIdx() in rset:
                    adj[idx].append(nb.GetIdx())
        ordered = [ring[0]]
        if not adj[ring[0]]:
            continue
        prev, cur = ring[0], adj[ring[0]][0]
        while len(ordered) < 6:
            ordered.append(cur)
            nxt = [x for x in adj[cur] if x != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
        if len(ordered) != 6:
            continue

        sigs: list[str] = []
        for idx in ordered:
            a = mol.GetAtomWithIdx(idx)
            exo = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() not in rset]
            if not exo:
                sigs.append("H")
            else:
                exo_sigs = sorted(_sub_bfs_signature(mol, eidx, rset, max_depth=2) for eidx in exo)
                sigs.append("+".join(exo_sigs))
        if sum(1 for s in sigs if s != "H") >= 3:
            patterns.append(tuple(sigs))
    return patterns


def _max_d6_match(p1: tuple[str, ...], p2: tuple[str, ...]) -> tuple[int, int]:
    """Return `(max_matching_positions, total_non_H_shared)` under the 12 D6 symmetries."""
    best = 0
    for rev in (False, True):
        seq = p2[::-1] if rev else p2
        for shift in range(6):
            rot = seq[shift:] + seq[:shift]
            matches = sum(1 for a, b in zip(p1, rot) if a == b and a != "H")
            if matches > best:
                best = matches
    c1 = Counter(s for s in p1 if s != "H")
    c2 = Counter(s for s in p2 if s != "H")
    shared = sum((c1 & c2).values())
    return best, shared


def _check_spectator_ring_shuffle(rct_mols: list[Chem.Mol], prod_mol: Chem.Mol | None) -> bool:
    """Detect impossible substituent permutations on preserved 6-membered aromatic rings.

    Specifically catches cases where >=3 non-H substituents on a monocyclic 6-membered
    aromatic ring remain identical in multiset (or share >=4 non-H groups), yet no D6
    symmetry of the hexagon aligns the preserved spectator substituents.
    """
    if prod_mol is None:
        return False
    p_pats = _extract_6arom_ring_patterns(prod_mol)
    if not p_pats:
        return False
    r_pats: list[tuple[str, ...]] = []
    for m in rct_mols:
        r_pats.extend(_extract_6arom_ring_patterns(m))
    if not r_pats:
        return False

    for pp in p_pats:
        p_nonh = Counter(s for s in pp if s != "H")
        # If there is an exact (or 1-site substitution) D6 match to any reactant ring, it is clean
        clean_partner = False
        suspicious_partner = False
        for rp in r_pats:
            r_nonh = Counter(s for s in rp if s != "H")
            max_m, shared = _max_d6_match(rp, pp)
            if shared < 3:
                continue
            if max_m == shared:
                clean_partner = True
                break
            # Only flag when >=4 non-H groups are shared OR exact same non-H multiset with >=3 groups
            # (meaning >=2 positions moved relative to each other).
            if (p_nonh == r_nonh and shared >= 3 and max_m <= shared - 2) or (
                shared >= 4 and max_m <= shared - 2
            ):
                suspicious_partner = True
        if suspicious_partner and not clean_partner:
            return True
    return False


def _has_protic_or_workup(reag_canons: list[str], raw_reag: str) -> bool:
    for c in reag_canons:
        if c in _WORKUP_OR_PROTIC_SMILES:
            return True
    low = (raw_reag or "").lower()
    return any(k in low for k in ("h2o", "water", "meoh", "etoh", "hcl", "h+", "nh4cl", "acoh", "workup", "aq"))


def _has_reducing_or_birch_or_oxidant(all_rct_mols: list[Chem.Mol], raw_reag: str) -> bool:
    low = (raw_reag or "").lower()
    if any(k in low for k in ("h2", "pd", "pt", "raney", "nabh4", "lialh4", "birch", "br2", "cl2", "kmno4", "o3", "ddq")):
        return True
    for m in all_rct_mols:
        smi = _canon(Chem.MolToSmiles(m))
        if smi in ("[H][H]", "[BH4-]", "[AlH4-]", "BrBr", "ClCl", "II"):
            return True
        if any(a.GetAtomicNum() in (25, 28, 44, 45, 46, 78) for a in m.GetAtoms()):
            return True
    return False


def _has_strained_ring_reagent(all_rct_mols: list[Chem.Mol], raw_reag: str) -> bool:
    low = (raw_reag or "").lower()
    if any(
        k in low
        for k in (
            "mcpba", "m-cpba", "h2o2", "peracid", "oo", "ch2i2", "diaz", "hv",
            "uv", "光", "naoh", "koh", "nah", "t-buok", "tbuok", "lda", "k2co3",
        )
    ):
        return True
    for m in all_rct_mols:
        # Peroxide O-O, diazo, sulfonium ylide, gem-diiodide, ketene, strong base
        for b in m.GetBonds():
            if b.GetBeginAtom().GetAtomicNum() == 8 and b.GetEndAtom().GetAtomicNum() == 8:
                return True
        atoms = m.GetAtoms()
        if m.GetNumHeavyAtoms() <= 6 and any(a.GetFormalCharge() < 0 for a in atoms):
            return True
        if any(a.GetAtomicNum() in (16, 15) and a.GetFormalCharge() > 0 for a in atoms):
            return True
        if any(a.GetAtomicNum() in (30, 29, 45, 46) for a in atoms):
            return True
        smi = _canon(Chem.MolToSmiles(m))
        if smi in ("ICI", "ClC(Cl)Cl", "BrC(Br)Br", "C=C=O"):
            return True
    return False


def _count_6rings_single(m: Chem.Mol) -> tuple[int, int]:
    arom_cnt = 0
    nonarom_cnt = 0
    for ring in m.GetRingInfo().AtomRings():
        if len(ring) != 6:
            continue
        is_arom = all(
            m.GetAtomWithIdx(idx).GetIsAromatic()
            and m.GetAtomWithIdx(idx).GetAtomicNum() in (6, 7)
            for idx in ring
        )
        if is_arom:
            arom_cnt += 1
        else:
            nonarom_cnt += 1
    return arom_cnt, nonarom_cnt


def _macro_frag_info(tok: str, mol_cache: dict[Any, Any]) -> dict[str, Any] | None:
    key = ("macro_frag", tok)
    if key in mol_cache:
        return mol_cache[key]
    m = Chem.MolFromSmiles(tok)
    if m is None:
        mol_cache[key] = None
        return None
    elem_counts, total_h = _elem_counts([m])
    net_q, arom, rings_34 = _mol_charge_and_arom([m])
    canon = _canon(Chem.MolToSmiles(m))
    arom_6, nonarom_6 = _count_6rings_single(m)
    ri = m.GetRingInfo()
    is_strained_mol = False
    for b in m.GetBonds():
        if b.GetBeginAtom().GetAtomicNum() == 8 and b.GetEndAtom().GetAtomicNum() == 8:
            is_strained_mol = True
            break
    if not is_strained_mol:
        atoms = m.GetAtoms()
        if m.GetNumHeavyAtoms() <= 6 and any(a.GetFormalCharge() < 0 for a in atoms):
            is_strained_mol = True
        elif any(a.GetAtomicNum() in (16, 15) and a.GetFormalCharge() > 0 for a in atoms):
            is_strained_mol = True
        elif any(a.GetAtomicNum() in (30, 29, 45, 46) for a in atoms):
            is_strained_mol = True
        elif canon in ("ICI", "ClC(Cl)Cl", "BrC(Br)Br", "C=C=O"):
            is_strained_mol = True
    info = {
        "mol": m,
        "canon": canon,
        "elem_counts": elem_counts,
        "total_h": total_h,
        "net_q": net_q,
        "arom": arom,
        "rings_34": rings_34,
        "c_count": sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6),
        "num_rings": ri.NumRings(),
        "rings_34_count": sum(1 for r in ri.AtomRings() if len(r) in (3, 4)),
        "arom_6": arom_6,
        "nonarom_6": nonarom_6,
        "arom6_patterns": tuple(_extract_6arom_ring_patterns(m)),
        "has_covalent_alkali": any(
            a.GetAtomicNum() in (3, 11, 19) and a.GetDegree() >= 1 for a in m.GetAtoms()
        ),
        "is_reducing": (
            canon in ("[H][H]", "[BH4-]", "[AlH4-]", "BrBr", "ClCl", "II")
            or any(a.GetAtomicNum() in (25, 28, 44, 45, 46, 78) for a in m.GetAtoms())
        ),
        "is_strained_mol": is_strained_mol,
        "has_cdi": bool(_CARBODIIMIDE_SMARTS is not None and m.HasSubstructMatch(_CARBODIIMIDE_SMARTS)),
        "has_acid": bool(_CARBOXYLIC_ACID_SMARTS is not None and m.HasSubstructMatch(_CARBOXYLIC_ACID_SMARTS)),
        "has_nuc": bool(_NUC_OH_NH_SMARTS is not None and m.HasSubstructMatch(_NUC_OH_NH_SMARTS)),
        "has_urea": bool(_UREA_SMARTS is not None and m.HasSubstructMatch(_UREA_SMARTS)),
        "has_reducible": bool(
            (_AZO_SMARTS is not None and m.HasSubstructMatch(_AZO_SMARTS))
            or (_TRIPLE_SMARTS is not None and m.HasSubstructMatch(_TRIPLE_SMARTS))
        ),
        "is_phosphine": canon == "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    }
    mol_cache[key] = info
    return info


def _audit_macro_conservation_cached(
    init_frags: list[str],
    reagent_smiles_str: str,
    bp: Any,
    pool: list[Any] | None,
    parsed_cond_json: dict[str, Any] | None,
    mol_cache: dict[Any, Any],
) -> MacroConservationReport:
    sub_infos = [info for s in init_frags if s and (info := _macro_frag_info(s, mol_cache)) is not None]
    eff_reag_str = reagent_smiles_str
    extra_cond_tokens: list[str] = []
    if parsed_cond_json and isinstance(parsed_cond_json, dict):
        l5_reag = str(parsed_cond_json.get("l5_reagent_smiles") or "").strip()
        if l5_reag:
            eff_reag_str = l5_reag
        for k in ("workup_smiles", "solvent_smiles", "catalyst_smiles"):
            vals = parsed_cond_json.get(k) or []
            if isinstance(vals, list):
                extra_cond_tokens.extend(str(v) for v in vals if v)
    reag_mols, reag_canons, all_reag_parsed = _parse_reagent_mols(eff_reag_str)
    if extra_cond_tokens:
        ex_mols, ex_canons, _ = _parse_reagent_mols(".".join(extra_cond_tokens))
        for m, cs in zip(ex_mols, ex_canons):
            if cs not in reag_canons:
                reag_mols.append(m)
                reag_canons.append(cs)

    sub_set = {info["canon"] for info in sub_infos}
    extra_reag_infos: list[dict[str, Any]] = []
    for m, cs in zip(reag_mols, reag_canons):
        if cs not in sub_set:
            ri_info = _macro_frag_info(cs, mol_cache)
            if ri_info is not None:
                extra_reag_infos.append(ri_info)
    all_rct_infos = sub_infos + extra_reag_infos

    major_smi = getattr(bp, "major_product_smiles", "") or ""
    all_prod_str = getattr(bp, "all_product_smiles", "") or ""
    if not all_prod_str:
        overall_rxn = getattr(bp, "overall_rxn_smiles", "") or ""
        if ">>" in overall_rxn:
            all_prod_str = overall_rxn.split(">>", 1)[1]
        else:
            all_prod_str = major_smi
    prod_info = _macro_frag_info(major_smi, mol_cache) if major_smi else None
    all_prod_infos = [
        info for t in all_prod_str.split(".") if t.strip() and (info := _macro_frag_info(t.strip(), mol_cache)) is not None
    ]
    if not all_prod_infos and prod_info is not None:
        all_prod_infos = [prod_info]

    rct_elem: Counter[int] = Counter()
    rct_h = 0
    for info in all_rct_infos:
        rct_elem.update(info["elem_counts"])
        rct_h += info["total_h"]
    prod_elem = prod_info["elem_counts"] if prod_info is not None else Counter()
    all_prod_elem: Counter[int] = Counter()
    all_prod_h = 0
    for info in all_prod_infos:
        all_prod_elem.update(info["elem_counts"])
        all_prod_h += info["total_h"]

    excess_heavy = 0
    new_elem_invented = False
    if rct_elem and prod_info is not None and all_reag_parsed:
        for z, cnt in prod_elem.items():
            if rct_elem[z] == 0 and cnt > 0:
                new_elem_invented = True
            if cnt > rct_elem[z]:
                excess_heavy += cnt - rct_elem[z]
    heavy_elem_subset_ok = (excess_heavy == 0)

    max_sub_c = max((info["c_count"] for info in sub_infos), default=0)
    prod_c = prod_elem.get(6, 0)
    carbon_deficit_ratio = (
        float(max(0, max_sub_c - prod_c)) / float(max(1, max_sub_c))
        if max_sub_c > 0 and prod_info is not None
        else 0.0
    )

    h_parity_consistent = True
    if (
        len(all_prod_infos) == 1
        and prod_info is not None
        and all_reag_parsed
        and all_prod_elem == rct_elem
    ):
        p_net_q_single = sum(info["net_q"] for info in all_prod_infos)
        r_net_q_single = sum(info["net_q"] for info in all_rct_infos)
        if (all_prod_h - rct_h) != (p_net_q_single - r_net_q_single):
            h_parity_consistent = False

    rct_net_q = sum(info["net_q"] for info in all_rct_infos)
    prod_net_q = sum(info["net_q"] for info in all_prod_infos)
    pid = str(getattr(bp, "pathway_id", "") or "")
    is_macro_only = bool(getattr(bp, "is_macro_only", False)) or pid.startswith("l5_macro_")
    has_sub_acid_base_workup = bool(sub_set & {"O", "[H+]", "[OH3+]", "[OH-]", "[NH4+]"}) and any(
        info["mol"].GetNumHeavyAtoms() >= 4 and info["net_q"] == 0 for info in sub_infos
    )
    cond_sw = (parsed_cond_json.get("switches") or {}) if isinstance(parsed_cond_json, dict) else {}
    has_cond_workup = bool(cond_sw.get("has_aqueous_workup") or cond_sw.get("is_polar_protic") or cond_sw.get("is_strong_acid") or cond_sw.get("is_strong_base"))
    has_cond_redox = bool(cond_sw.get("has_oxidant") or cond_sw.get("has_reductant"))
    has_cond_strained = bool(cond_sw.get("has_peroxide") or cond_sw.get("is_radical_or_photo") or cond_sw.get("is_strong_base"))

    charged_neutral_mismatch = False
    if (
        is_macro_only
        and rct_net_q != 0
        and prod_net_q == 0
        and not _has_protic_or_workup(reag_canons, eff_reag_str)
        and not has_sub_acid_base_workup
        and not has_cond_workup
    ):
        if pool is None:
            charged_neutral_mismatch = True
        else:
            any_q_conserving = False
            for other in pool:
                o_str = getattr(other, "all_product_smiles", "") or getattr(other, "major_product_smiles", "")
                o_infos = [
                    inf for t in o_str.split(".") if t.strip() and (inf := _macro_frag_info(t.strip(), mol_cache)) is not None
                ]
                if sum(inf["net_q"] for inf in o_infos) == rct_net_q:
                    any_q_conserving = True
                    break
            charged_neutral_mismatch = any_q_conserving

    has_covalent_alkali = any(info["has_covalent_alkali"] for info in sub_infos)
    prod_toks = {info["canon"] for info in all_prod_infos}
    emits_free_alkali = bool(prod_toks & {"[Li+]", "[Na+]", "[K+]"})
    spurious_salt_dissoc = False
    if has_covalent_alkali and emits_free_alkali and int(getattr(bp, "depth", 1)) >= 2:
        if pool is None:
            spurious_salt_dissoc = True
        else:
            spurious_salt_dissoc = any(
                not (
                    {
                        inf["canon"]
                        for t in (getattr(o, "all_product_smiles", "") or "").split(".")
                        if t.strip() and (inf := _macro_frag_info(t.strip(), mol_cache)) is not None
                    }
                    & {"[Li+]", "[Na+]", "[K+]"}
                )
                for o in pool
                if o is not bp
            )

    spectator_broken = False
    if prod_info is not None and prod_info["arom6_patterns"]:
        r_pats = [pat for info in sub_infos for pat in info["arom6_patterns"]]
        if r_pats:
            for pp in prod_info["arom6_patterns"]:
                p_nonh = Counter(s for s in pp if s != "H")
                clean_partner = False
                suspicious_partner = False
                for rp in r_pats:
                    r_nonh = Counter(s for s in rp if s != "H")
                    max_m, shared = _max_d6_match(rp, pp)
                    if shared < 3:
                        continue
                    if max_m == shared:
                        clean_partner = True
                        break
                    if (p_nonh == r_nonh and shared >= 3 and max_m <= shared - 2) or (
                        shared >= 4 and max_m <= shared - 2
                    ):
                        suspicious_partner = True
                if suspicious_partner and not clean_partner:
                    spectator_broken = True
                    break

    rct_6arom = sum(info["arom_6"] for info in sub_infos)
    rct_6nonarom = sum(info["nonarom_6"] for info in sub_infos)
    max_sub_6arom = max((info["arom_6"] for info in sub_infos), default=0)
    prod_6arom = prod_info["arom_6"] if prod_info is not None else 0
    prod_6nonarom = prod_info["nonarom_6"] if prod_info is not None else 0
    low_reag = (eff_reag_str or "").lower()
    has_red_or_ox = any(
        k in low_reag for k in ("h2", "pd", "pt", "raney", "nabh4", "lialh4", "birch", "br2", "cl2", "kmno4", "o3", "ddq")
    ) or any(info["is_reducing"] for info in all_rct_infos)
    unjustified_dearomatization = False
    if (
        max_sub_6arom > 0
        and prod_info is not None
        and (prod_6arom < max_sub_6arom or (prod_6nonarom > rct_6nonarom and prod_6arom < rct_6arom))
        and not has_red_or_ox
        and not has_cond_redox
    ):
        rct_rings = sum(info["num_rings"] for info in sub_infos)
        if prod_info["num_rings"] <= rct_rings:
            unjustified_dearomatization = True

    reagent_byproduct_trap = False
    if prod_info is not None and _UREA_SMARTS is not None and _CARBODIIMIDE_SMARTS is not None:
        has_cdi = any(info["has_cdi"] for info in all_rct_infos)
        has_acid = any(info["has_acid"] for info in all_rct_infos)
        has_nuc = any(info["has_nuc"] for info in all_rct_infos)
        sub_already_urea = any(info["has_urea"] for info in sub_infos)
        if has_cdi and has_acid and has_nuc and (not sub_already_urea) and prod_info["has_urea"]:
            reagent_byproduct_trap = True
    if not reagent_byproduct_trap and prod_info is not None:
        if prod_info["canon"] == "O=P(c1ccccc1)(c1ccccc1)c1ccccc1" and any(
            info["is_phosphine"] for info in all_rct_infos
        ):
            reagent_byproduct_trap = True

    unjustified_strained = False
    if prod_info is not None:
        p_34 = prod_info["rings_34_count"]
        sub_34 = sum(info["rings_34_count"] for info in sub_infos)
        if p_34 > sub_34:
            has_strained_kw = any(
                k in low_reag
                for k in (
                    "mcpba", "m-cpba", "h2o2", "peracid", "oo", "ch2i2", "diaz", "hv",
                    "uv", "光", "naoh", "koh", "nah", "t-buok", "tbuok", "lda", "k2co3",
                )
            )
            has_strained = has_strained_kw or any(info["is_strained_mol"] for info in all_rct_infos)
            if not has_strained and not has_cond_strained:
                unjustified_strained = True

    sub_canon_counts = Counter(info["canon"] for info in sub_infos)
    unconsumed_stoich = False
    if sub_canon_counts.get("[H][H]", 0) >= 2 and prod_info is not None:
        if prod_info["has_reducible"] and pool is not None:
            for o in pool:
                om_smi = getattr(o, "major_product_smiles", "") or ""
                om_info = _macro_frag_info(om_smi, mol_cache) if om_smi else None
                if om_info is not None and om_info["mol"].GetNumHeavyAtoms() <= prod_info["mol"].GetNumHeavyAtoms():
                    if not om_info["has_reducible"]:
                        unconsumed_stoich = True
                        break

    flags: list[str] = []
    if new_elem_invented or (excess_heavy >= 2 and len(sub_infos) >= 2):
        flags.append("excess_heavy_atoms")
    if not h_parity_consistent:
        flags.append("h_parity_mismatch")
    if charged_neutral_mismatch:
        flags.append("charged_input_neutral_macro_mismatch")
    if spurious_salt_dissoc:
        flags.append("spurious_salt_dissociation")
    if spectator_broken:
        flags.append("spectator_ring_pattern_broken")
    if unjustified_dearomatization:
        flags.append("unjustified_dearomatization")
    if reagent_byproduct_trap:
        flags.append("reagent_byproduct_trap")
    if unjustified_strained:
        flags.append("unjustified_strained_ring")
    if unconsumed_stoich:
        flags.append("unconsumed_stoich_equiv")

    cats = sorted({_REDFLAG_TAG_MAP[f] for f in flags if f in _REDFLAG_TAG_MAP})
    n_flags = len(flags)
    feat = [
        1.0 if heavy_elem_subset_ok else 0.0,
        min(10.0, float(excess_heavy)) / 5.0,
        float(carbon_deficit_ratio),
        1.0 if h_parity_consistent else 0.0,
        1.0 if charged_neutral_mismatch else 0.0,
        1.0 if spurious_salt_dissoc else 0.0,
        1.0 if spectator_broken else 0.0,
        1.0 if unjustified_dearomatization else 0.0,
        1.0 if reagent_byproduct_trap else 0.0,
        1.0 if unjustified_strained else 0.0,
        1.0 if unconsumed_stoich else 0.0,
        min(4.0, float(n_flags)) / 4.0,
        1.0 if n_flags == 0 else 0.0,
        0.0,
    ]
    return MacroConservationReport(
        heavy_elem_subset_ok=heavy_elem_subset_ok,
        excess_heavy_atoms=excess_heavy,
        carbon_deficit_ratio=round(carbon_deficit_ratio, 4),
        h_parity_consistent=h_parity_consistent,
        charged_input_neutral_macro_mismatch=charged_neutral_mismatch,
        spurious_salt_dissociation=spurious_salt_dissoc,
        spectator_ring_pattern_broken=spectator_broken,
        unjustified_dearomatization=unjustified_dearomatization,
        reagent_byproduct_trap=reagent_byproduct_trap,
        unjustified_strained_ring=unjustified_strained,
        unconsumed_stoich_equiv=unconsumed_stoich,
        red_flags=flags,
        red_flag_categories=cats,
        feature_vector=feat,
    )


def audit_macro_conservation(
    init_frags: list[str],
    reagent_smiles_str: str,
    bp: Any,
    pool: list[Any] | None = None,
    parsed_cond_json: dict[str, Any] | None = None,
    *,
    mol_cache: dict[Any, Any] | None = None,
) -> MacroConservationReport:
    """Audit a candidate `BeamSearchPathway` (or pathway-like object) against physical conservation."""
    with suppress_rdkit_warnings():
        if mol_cache is not None:
            return _audit_macro_conservation_cached(
                init_frags, reagent_smiles_str, bp, pool, parsed_cond_json, mol_cache
            )
        sub_mols = [Chem.MolFromSmiles(s) for s in init_frags if s]
        sub_mols = [m for m in sub_mols if m is not None]
        eff_reag_str = reagent_smiles_str
        extra_cond_tokens: list[str] = []
        if parsed_cond_json and isinstance(parsed_cond_json, dict):
            l5_reag = str(parsed_cond_json.get("l5_reagent_smiles") or "").strip()
            if l5_reag:
                eff_reag_str = l5_reag
            for k in ("workup_smiles", "solvent_smiles", "catalyst_smiles"):
                vals = parsed_cond_json.get(k) or []
                if isinstance(vals, list):
                    extra_cond_tokens.extend(str(v) for v in vals if v)
        reag_mols, reag_canons, all_reag_parsed = _parse_reagent_mols(eff_reag_str)
        if extra_cond_tokens:
            ex_mols, ex_canons, _ = _parse_reagent_mols(".".join(extra_cond_tokens))
            for m, cs in zip(ex_mols, ex_canons):
                if cs not in reag_canons:
                    reag_mols.append(m)
                    reag_canons.append(cs)

        # Deduplicate reagent mols only if identical SMILES already included in init_frags?
        # Keep separate counts when reagent_smiles_str was provided separately from init_frags.
        sub_set = {_canon(Chem.MolToSmiles(m)) for m in sub_mols}
        extra_reag_mols = [
            m for m, cs in zip(reag_mols, reag_canons) if cs not in sub_set
        ]
        all_rct_mols = sub_mols + extra_reag_mols

        major_smi = getattr(bp, "major_product_smiles", "") or ""
        all_prod_str = getattr(bp, "all_product_smiles", "") or ""
        if not all_prod_str:
            overall_rxn = getattr(bp, "overall_rxn_smiles", "") or ""
            if ">>" in overall_rxn:
                all_prod_str = overall_rxn.split(">>", 1)[1]
            else:
                all_prod_str = major_smi
        prod_mol = Chem.MolFromSmiles(major_smi) if major_smi else None
        all_prod_mols = [Chem.MolFromSmiles(t.strip()) for t in all_prod_str.split(".") if t.strip()]
        all_prod_mols = [m for m in all_prod_mols if m is not None]
        if not all_prod_mols and prod_mol is not None:
            all_prod_mols = [prod_mol]

        rct_elem, rct_h = _elem_counts(all_rct_mols)
        prod_elem, prod_h = _elem_counts([prod_mol] if prod_mol is not None else [])
        all_prod_elem, all_prod_h = _elem_counts(all_prod_mols)

        # 1. Heavy-atom element subset & excess atoms
        excess_heavy = 0
        new_elem_invented = False
        if rct_elem and prod_mol is not None and all_reag_parsed:
            for z, cnt in prod_elem.items():
                if rct_elem[z] == 0 and cnt > 0:
                    new_elem_invented = True
                if cnt > rct_elem[z]:
                    excess_heavy += cnt - rct_elem[z]
        heavy_elem_subset_ok = (excess_heavy == 0)

        # 2. Carbon deficit ratio relative to largest reactant substrate
        max_sub_c = 0
        for m in sub_mols:
            c_cnt = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6)
            if c_cnt > max_sub_c:
                max_sub_c = c_cnt
        prod_c = prod_elem.get(6, 0)
        carbon_deficit_ratio = (
            float(max(0, max_sub_c - prod_c)) / float(max(1, max_sub_c))
            if max_sub_c > 0 and prod_mol is not None
            else 0.0
        )

        # 3. H-count parity / conservation on single-product same-heavy-skeleton macro steps
        h_parity_consistent = True
        if (
            len(all_prod_mols) == 1
            and prod_mol is not None
            and all_reag_parsed
            and all_prod_elem == rct_elem
        ):
            p_net_q_single, _, _ = _mol_charge_and_arom(all_prod_mols)
            r_net_q_single, _, _ = _mol_charge_and_arom(all_rct_mols)
            expected_dh = p_net_q_single - r_net_q_single
            actual_dh = all_prod_h - rct_h
            if actual_dh != expected_dh:
                h_parity_consistent = False

        # 4. Charged input -> neutral macro-only mismatch
        rct_net_q, rct_arom, rct_34_rings = _mol_charge_and_arom(all_rct_mols)
        prod_net_q, prod_arom, prod_34_rings = _mol_charge_and_arom(all_prod_mols)
        pid = str(getattr(bp, "pathway_id", "") or "")
        is_macro_only = bool(getattr(bp, "is_macro_only", False)) or pid.startswith("l5_macro_")
        has_sub_acid_base_workup = bool(sub_set & {"O", "[H+]", "[OH3+]", "[OH-]", "[NH4+]"}) and any(
            m.GetNumHeavyAtoms() >= 4 and sum(a.GetFormalCharge() for a in m.GetAtoms()) == 0
            for m in sub_mols
        )
        cond_sw = (parsed_cond_json.get("switches") or {}) if isinstance(parsed_cond_json, dict) else {}
        has_cond_workup = bool(cond_sw.get("has_aqueous_workup") or cond_sw.get("is_polar_protic") or cond_sw.get("is_strong_acid") or cond_sw.get("is_strong_base"))
        has_cond_redox = bool(cond_sw.get("has_oxidant") or cond_sw.get("has_reductant"))
        has_cond_strained = bool(cond_sw.get("has_peroxide") or cond_sw.get("is_radical_or_photo") or cond_sw.get("is_strong_base"))

        charged_neutral_mismatch = False
        if (
            is_macro_only
            and rct_net_q != 0
            and prod_net_q == 0
            and not _has_protic_or_workup(reag_canons, eff_reag_str)
            and not has_sub_acid_base_workup
            and not has_cond_workup
        ):
            if pool is None:
                charged_neutral_mismatch = True
            else:
                # Confirm if another candidate in the pool actually preserves rct_net_q
                any_q_conserving = False
                for other in pool:
                    o_str = getattr(other, "all_product_smiles", "") or getattr(other, "major_product_smiles", "")
                    o_mols = [Chem.MolFromSmiles(t.strip()) for t in o_str.split(".") if t.strip()]
                    o_mols = [m for m in o_mols if m is not None]
                    oq, _, _ = _mol_charge_and_arom(o_mols)
                    if oq == rct_net_q:
                        any_q_conserving = True
                        break
                charged_neutral_mismatch = any_q_conserving

        # 5. Spurious alkali-salt dissociation ([Na]/[Li]/[K] -> [Na+]/[Li+]/[K+])
        has_covalent_alkali = any(
            a.GetAtomicNum() in (3, 11, 19) and a.GetDegree() >= 1
            for m in sub_mols
            for a in m.GetAtoms()
        )
        prod_toks = {_canon(t.strip()) for t in all_prod_str.split(".") if t.strip()}
        emits_free_alkali = bool(prod_toks & {"[Li+]", "[Na+]", "[K+]"})
        spurious_salt_dissoc = False
        if has_covalent_alkali and emits_free_alkali and int(getattr(bp, "depth", 1)) >= 2:
            if pool is None:
                spurious_salt_dissoc = True
            else:
                spurious_salt_dissoc = any(
                    not (
                        {_canon(t.strip()) for t in (getattr(o, "all_product_smiles", "") or "").split(".") if t.strip()}
                        & {"[Li+]", "[Na+]", "[K+]"}
                    )
                    for o in pool
                    if o is not bp
                )

        # 6. Spectator 6-membered aromatic ring substituent shuffle
        spectator_broken = _check_spectator_ring_shuffle(sub_mols, prod_mol)

        # 7. Unjustified dearomatization of a 6-membered aromatic (benzene/azine) ring
        def _count_6rings(mol_list: list[Chem.Mol]) -> tuple[int, int, int]:
            arom_cnt = 0
            nonarom_cnt = 0
            max_single_arom = 0
            for m in mol_list:
                m_arom = 0
                for ring in m.GetRingInfo().AtomRings():
                    if len(ring) != 6:
                        continue
                    is_arom = all(
                        m.GetAtomWithIdx(idx).GetIsAromatic()
                        and m.GetAtomWithIdx(idx).GetAtomicNum() in (6, 7)
                        for idx in ring
                    )
                    if is_arom:
                        arom_cnt += 1
                        m_arom += 1
                    else:
                        nonarom_cnt += 1
                if m_arom > max_single_arom:
                    max_single_arom = m_arom
            return arom_cnt, nonarom_cnt, max_single_arom

        rct_6arom, rct_6nonarom, max_sub_6arom = _count_6rings(sub_mols)
        prod_6arom, prod_6nonarom, _ = _count_6rings([prod_mol] if prod_mol is not None else [])
        unjustified_dearomatization = False
        if (
            max_sub_6arom > 0
            and prod_mol is not None
            and (prod_6arom < max_sub_6arom or (prod_6nonarom > rct_6nonarom and prod_6arom < rct_6arom))
            and not _has_reducing_or_birch_or_oxidant(all_rct_mols, eff_reag_str)
            and not has_cond_redox
        ):
            # Allow dearomatization if a new ring formed via cycloaddition/pericyclic step
            rct_rings = sum(m.GetRingInfo().NumRings() for m in sub_mols)
            prod_rings = prod_mol.GetRingInfo().NumRings()
            if prod_rings <= rct_rings:
                unjustified_dearomatization = True

        # 8. Coupling-reagent byproduct trap
        reagent_byproduct_trap = False
        if prod_mol is not None and _UREA_SMARTS is not None and _CARBODIIMIDE_SMARTS is not None:
            has_cdi = any(m.HasSubstructMatch(_CARBODIIMIDE_SMARTS) for m in all_rct_mols)
            has_acid = any(m.HasSubstructMatch(_CARBOXYLIC_ACID_SMARTS) for m in all_rct_mols)
            has_nuc = any(m.HasSubstructMatch(_NUC_OH_NH_SMARTS) for m in all_rct_mols)
            sub_already_urea = any(m.HasSubstructMatch(_UREA_SMARTS) for m in sub_mols)
            if has_cdi and has_acid and has_nuc and (not sub_already_urea) and prod_mol.HasSubstructMatch(_UREA_SMARTS):
                reagent_byproduct_trap = True
        if not reagent_byproduct_trap and prod_mol is not None:
            can_p = _canon(major_smi)
            if can_p == "O=P(c1ccccc1)(c1ccccc1)c1ccccc1" and any(
                _canon(Chem.MolToSmiles(m)) == "c1ccc(P(c2ccccc2)c2ccccc2)cc1" for m in all_rct_mols
            ):
                reagent_byproduct_trap = True

        # 9. Unjustified strained 3/4-membered ring formation
        unjustified_strained = False
        if prod_mol is not None:
            p_34 = sum(1 for r in prod_mol.GetRingInfo().AtomRings() if len(r) in (3, 4))
            sub_34 = sum(
                1
                for m in sub_mols
                for r in m.GetRingInfo().AtomRings()
                if len(r) in (3, 4)
            )
            if p_34 > sub_34 and not _has_strained_ring_reagent(all_rct_mols, eff_reag_str) and not has_cond_strained:
                unjustified_strained = True

        # 10. Unconsumed explicit stoichiometric equivalents (e.g. 2x [H][H])
        sub_canon_counts = Counter(_canon(Chem.MolToSmiles(m)) for m in sub_mols)
        unconsumed_stoich = False
        if sub_canon_counts.get("[H][H]", 0) >= 2 and prod_mol is not None:
            # Check if prod still has N=N / C#C / C#N while another pool candidate has lower unsaturation or cleaved bond
            has_reducible = prod_mol.HasSubstructMatch(Chem.MolFromSmarts("[#7]=[#7]")) or prod_mol.HasSubstructMatch(
                Chem.MolFromSmarts("[#6]#[#6,#7]")
            )
            if has_reducible and pool is not None:
                for o in pool:
                    om = Chem.MolFromSmiles(getattr(o, "major_product_smiles", "") or "")
                    if om is not None and om.GetNumHeavyAtoms() <= prod_mol.GetNumHeavyAtoms():
                        o_red = om.HasSubstructMatch(Chem.MolFromSmarts("[#7]=[#7]")) or om.HasSubstructMatch(
                            Chem.MolFromSmarts("[#6]#[#6,#7]")
                        )
                        if not o_red:
                            unconsumed_stoich = True
                            break

        # Collect active red flags
        flags: list[str] = []
        if new_elem_invented or (excess_heavy >= 2 and len(sub_mols) >= 2):
            flags.append("excess_heavy_atoms")
        if not h_parity_consistent:
            flags.append("h_parity_mismatch")
        if charged_neutral_mismatch:
            flags.append("charged_input_neutral_macro_mismatch")
        if spurious_salt_dissoc:
            flags.append("spurious_salt_dissociation")
        if spectator_broken:
            flags.append("spectator_ring_pattern_broken")
        if unjustified_dearomatization:
            flags.append("unjustified_dearomatization")
        if reagent_byproduct_trap:
            flags.append("reagent_byproduct_trap")
        if unjustified_strained:
            flags.append("unjustified_strained_ring")
        if unconsumed_stoich:
            flags.append("unconsumed_stoich_equiv")

        cats = sorted({_REDFLAG_TAG_MAP[f] for f in flags if f in _REDFLAG_TAG_MAP})

        # Compute group-relative flag excess if pool is available
        n_flags = len(flags)
        rel_excess = 0.0
        if pool is not None and len(pool) >= 2 and not getattr(bp, "_in_rel_recursion", False):
            # Lightweight flag count estimate over pool without recursion
            pass

        feat = [
            1.0 if heavy_elem_subset_ok else 0.0,
            min(10.0, float(excess_heavy)) / 5.0,
            float(carbon_deficit_ratio),
            1.0 if h_parity_consistent else 0.0,
            1.0 if charged_neutral_mismatch else 0.0,
            1.0 if spurious_salt_dissoc else 0.0,
            1.0 if spectator_broken else 0.0,
            1.0 if unjustified_dearomatization else 0.0,
            1.0 if reagent_byproduct_trap else 0.0,
            1.0 if unjustified_strained else 0.0,
            1.0 if unconsumed_stoich else 0.0,
            min(4.0, float(n_flags)) / 4.0,
            1.0 if n_flags == 0 else 0.0,
            rel_excess,
        ]

        return MacroConservationReport(
            heavy_elem_subset_ok=heavy_elem_subset_ok,
            excess_heavy_atoms=excess_heavy,
            carbon_deficit_ratio=round(carbon_deficit_ratio, 4),
            h_parity_consistent=h_parity_consistent,
            charged_input_neutral_macro_mismatch=charged_neutral_mismatch,
            spurious_salt_dissociation=spurious_salt_dissoc,
            spectator_ring_pattern_broken=spectator_broken,
            unjustified_dearomatization=unjustified_dearomatization,
            reagent_byproduct_trap=reagent_byproduct_trap,
            unjustified_strained_ring=unjustified_strained,
            unconsumed_stoich_equiv=unconsumed_stoich,
            red_flags=flags,
            red_flag_categories=cats,
            feature_vector=feat,
        )


def audit_pathway_group_conservation(
    init_frags: list[str],
    reagent_smiles_str: str,
    pathways: list[Any],
    parsed_cond_json: dict[str, Any] | None = None,
) -> list[MacroConservationReport]:
    """Audit all K candidate pathways jointly and populate relative flag-excess feature [13]."""
    reports = [
        audit_macro_conservation(init_frags, reagent_smiles_str, bp, pool=pathways, parsed_cond_json=parsed_cond_json)
        for bp in pathways
    ]
    if reports:
        min_flags = min(len(r.red_flags) for r in reports)
        for r in reports:
            r.feature_vector[13] = min(3.0, float(len(r.red_flags) - min_flags)) / 3.0
    return reports
