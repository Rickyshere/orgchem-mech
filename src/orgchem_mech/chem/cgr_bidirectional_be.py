"""CGR-BiBE-ESM Pillar 1 & 2: Unmapped CGR Reconstruction & Bidirectional ΔBE Unfolding.

Provides:
  1. `reconstruct_unmapped_cgr`: Reconstructs atom-to-atom reaction centers, broken/formed
     bonds, unactivated C-C sigma bond cleavages, ΔBE edit L1 magnitude, and exact
     stoichiometric expelled byproducts from unmapped `(reactants, reagents) -> product`.
  2. `compute_activation_aware_be_distance`: Activation-aware ΔBE progress metric that
     gives credit for legitimate high-energy polar activations (protonation, tetrahedral
     zwitterions, ylides/enolates) instead of penalizing them via naive Morgan Tanimoto.
  3. `generate_retro_elementary_precursors`: Microscopic-reverse elementary operators
     (retro-elimination/dehydration, retro-tetrahedral collapse, retro-3..7-ring closure,
     retro-tautomerization) that emit forward-validated `ElementaryPolarCandidate` tails.
  4. `unfold_bidirectional_be_chain`: Meet-in-the-middle forward + retro elementary
     unfolding whose spliced chains are normalized and strictly verified via `MechGate`
     (`audit_reaction_step` + `audit_predicted_pathway`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import os
import time
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdFMCS

from .mechanism_chain_validator import audit_predicted_pathway, audit_reaction_step
from .polar_elementary_engine import (
    ElementaryPolarCandidate,
    _largest_organic_frag,
    run_polar_elementary_engine,
)
from .rdkit_utils import suppress_rdkit_warnings


_CGR_CACHE: dict[tuple[tuple[str, ...], str, str], "CGRDecomposition"] = {}
_CGR_CACHE_MAX = 4096

_KNOWN_BYPRODUCTS: tuple[str, ...] = (
    "O",
    "CO",
    "CCO",
    "O=C=O",
    "N#N",
    "Cl",
    "Br",
    "I",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "[OH-]",
    "CSC",
    "CC(=O)O",
    "N",
)

_SPECTATOR_TOKENS = frozenset(
    {
        "[Na+]",
        "[K+]",
        "[Li+]",
        "[Cs+]",
        "[Mg+2]",
        "ClCCl",
        "ClC(Cl)Cl",
        "ClC(Cl)(Cl)Cl",
        "Cc1ccccc1",
        "CCCCCC",
        "C1CCOC1",
        "CN(C)C=O",
        "CS(C)=O",
        "CC#N",
        "CCOCC",
        "C1COCCO1",
        "CCOC(C)=O",
    }
)

_ALKALI_SPECTATORS = frozenset({"[Na+]", "[K+]", "[Li+]", "[Cs+]"})
_CATALYST_AUX_SMILES = frozenset(
    {
        "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
        "CN(C)c1ccncc1",
        "CCN(CC)CC",
        "CCN(C(C)C)C(C)C",
        "C1CCC(N=C=NC2CCCCC2)CC1",
        "C1CCC2=NCCCN2CC1",
        "Cc1ccc(S(=O)(=O)O)cc1",
        "CC(C)(C)OC(=O)N=NC(=O)OCC",
        "CCOC(=O)N=NC(=O)OCC",
    }
)


@dataclass(frozen=True)
class _EmptyCond:
    raw_conditions: str = ""


@dataclass
class _AuditCandidateProxy:
    pathway_id: str
    reactant_smiles: str
    major_product_smiles: str
    steps_raw: list[tuple[str, str, str]]
    family: str = "polar_elementary"
    reagents_display: str = "极性基元多步推导"


@dataclass
class CGRDecomposition:
    """Condensed-Graph-of-Reaction decomposition between unmapped `(R, Reag)` and `P`."""

    reactant_frags: tuple[str, ...]
    active_reagent_frags: tuple[str, ...]
    product_canon: str
    mapped_r_to_p: dict[int, int]
    broken_bonds: list[tuple[int, int, float, float, bool, bool]] = field(default_factory=list)
    formed_bonds: list[tuple[int, int, float, float, bool]] = field(default_factory=list)
    reacting_sub_atoms: list[tuple[int, int, float, int, int, str]] = field(default_factory=list)
    unactivated_cc_sigma_broken: int = 0
    be_edit_l1: float = 0.0
    inferred_byproducts: list[str] = field(default_factory=list)
    unexplained_prod_heavy: int = 0
    mapped_heavy_frac: float = 0.0
    r_frag_atom_offsets: list[tuple[int, int, int]] = field(default_factory=list)
    co_sub_incorporated_ratio: float = 1.0
    total_reactive_co_subs: int = 0
    prod_formula: str = ""
    sub_heavy_sum: int = 0
    prod_heavy: int = 0


def _canon(smi: str) -> str:
    if not smi:
        return ""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            for a in m.GetAtoms():
                a.SetAtomMapNum(0)
            return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        pass
    return smi.strip()


def _extract_active_reagent_tokens(
    reagent_smiles_str: str,
    parsed_cond_json: dict[str, Any] | None,
) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(smi: str) -> None:
        cs = _canon(smi)
        if not cs or cs in _SPECTATOR_TOKENS or cs in seen:
            return
        m = Chem.MolFromSmiles(cs)
        if m is None:
            return
        seen.add(cs)
        tokens.append(cs)

    if isinstance(parsed_cond_json, dict) and parsed_cond_json:
        for k in ("active_reagent_smiles", "workup_smiles"):
            for tok in parsed_cond_json.get(k) or []:
                for sub in str(tok).split("."):
                    _add(sub)
        for tok in parsed_cond_json.get("solvent_smiles") or []:
            cs = _canon(str(tok))
            if cs in ("O", "CO", "CCO", "CC(=O)O"):
                _add(cs)

    if not tokens and reagent_smiles_str:
        from .elementary_beam_search import _extract_initial_reagent_frags

        for tok in _extract_initial_reagent_frags(reagent_smiles_str):
            _add(tok)
    return tokens


def _is_activated_cc_cleavage_context(mol: Chem.Mol, idx_u: int, idx_v: int) -> bool:
    """Return True if a broken C-C single bond is legitimately activated (strain, C=O, N2/O-O)."""
    au = mol.GetAtomWithIdx(idx_u)
    av = mol.GetAtomWithIdx(idx_v)
    for a in (au, av):
        if a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4)):
            return True
    for center, other in ((au, av), (av, au)):
        # Decarboxylation / retro-aldol / retro-Claisen / haloform-like:
        # C attached to C(=O)O or C(=O) with alpha-heteroatom / beta-carbonyl
        has_carboxyl = any(
            nb.GetAtomicNum() == 8 and nb.GetTotalNumHs(includeNeighbors=True) >= 1
            for nb in center.GetNeighbors()
        ) and any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(center).GetAtomicNum() == 8
            for b in center.GetBonds()
        )
        if has_carboxyl:
            return True
        # Retro-aldol / beta-dicarbonyl / alpha-cleavage adjacent to C=O + beta-O/N/C=O
        is_carbonyl = any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(center).GetAtomicNum() in (7, 8)
            for b in center.GetBonds()
        )
        if is_carbonyl:
            # Retro-aldol / retro-Claisen / haloform if `other` bears -OH, -OR, =O, or 3 halogens
            hal_cnt = sum(1 for nb in other.GetNeighbors() if nb.GetAtomicNum() in (9, 17, 35, 53))
            has_o_or_co = any(nb.GetAtomicNum() in (7, 8) for nb in other.GetNeighbors())
            if hal_cnt >= 2 or has_o_or_co:
                return True
        # Epoxide / peroxide / diazo / azide adjacent rearrangement
        for nb in center.GetNeighbors():
            if nb.GetIdx() == other.GetIdx():
                continue
            if nb.GetAtomicNum() in (7, 8) and nb.GetFormalCharge() != 0:
                return True
            if nb.IsInRing() and nb.IsInRingSize(3) and nb.GetAtomicNum() in (7, 8):
                return True
    return False


def _greedy_fallback_align(
    r_mol: Chem.Mol,
    p_mol: Chem.Mol,
    mapped_r: dict[int, int],
) -> None:
    """Fill remaining unmapped heavy atoms by local element + degree + neighbor-element signature."""
    used_p = set(mapped_r.values())

    def _sig(mol: Chem.Mol, idx: int) -> tuple[int, int, tuple[int, ...]]:
        a = mol.GetAtomWithIdx(idx)
        nbs = tuple(sorted(nb.GetAtomicNum() for nb in a.GetNeighbors() if nb.GetAtomicNum() > 1))
        return (a.GetAtomicNum(), 1 if a.GetIsAromatic() else 0, nbs)

    p_by_sig: dict[tuple[int, int, tuple[int, ...]], list[int]] = {}
    p_by_elem: dict[int, list[int]] = {}
    for pa in p_mol.GetAtoms():
        pi = pa.GetIdx()
        if pi in used_p or pa.GetAtomicNum() <= 1:
            continue
        p_by_sig.setdefault(_sig(p_mol, pi), []).append(pi)
        p_by_elem.setdefault(pa.GetAtomicNum(), []).append(pi)

    for ra in r_mol.GetAtoms():
        ri = ra.GetIdx()
        if ri in mapped_r or ra.GetAtomicNum() <= 1:
            continue
        s = _sig(r_mol, ri)
        cands = [pi for pi in p_by_sig.get(s, []) if pi not in used_p]
        if cands:
            pi = cands[0]
            mapped_r[ri] = pi
            used_p.add(pi)

    for ra in r_mol.GetAtoms():
        ri = ra.GetIdx()
        if ri in mapped_r or ra.GetAtomicNum() <= 1:
            continue
        z = ra.GetAtomicNum()
        cands = [pi for pi in p_by_elem.get(z, []) if pi not in used_p]
        if cands:
            pi = cands[0]
            mapped_r[ri] = pi
            used_p.add(pi)


def _extend_mapped_neighbors(
    frag_mol: Chem.Mol,
    p_mol: Chem.Mol,
    mapping: dict[int, int],
    forbidden_p_atoms: set[int],
) -> None:
    """Greedily extend a high-precision MCS seed across reacting bond-order edges (e.g. C=C -> C-C)."""
    used_p = set(forbidden_p_atoms) | set(mapping.values())
    changed = True
    while changed:
        changed = False
        for fi, pi in list(mapping.items()):
            fa = frag_mol.GetAtomWithIdx(fi)
            pa = p_mol.GetAtomWithIdx(pi)
            for f_nb in fa.GetNeighbors():
                fni = f_nb.GetIdx()
                if fni in mapping or f_nb.GetAtomicNum() <= 1:
                    continue
                z = f_nb.GetAtomicNum()
                cands = [
                    p_nb.GetIdx()
                    for p_nb in pa.GetNeighbors()
                    if p_nb.GetAtomicNum() == z and p_nb.GetIdx() not in used_p
                ]
                if not cands:
                    continue
                if len(cands) > 1:
                    f_nbs_z = Counter(x.GetAtomicNum() for x in f_nb.GetNeighbors() if x.GetAtomicNum() > 1)
                    cands.sort(
                        key=lambda pni: (
                            sum((f_nbs_z & Counter(x.GetAtomicNum() for x in p_mol.GetAtomWithIdx(pni).GetNeighbors() if x.GetAtomicNum() > 1)).values()),
                            1 if p_mol.GetAtomWithIdx(pni).IsInRing() == f_nb.IsInRing() else 0,
                        ),
                        reverse=True,
                    )
                chosen = cands[0]
                mapping[fni] = chosen
                used_p.add(chosen)
                changed = True


def _map_fragment_via_mcs(
    frag_mol: Chem.Mol,
    p_mol: Chem.Mol,
    forbidden_p_atoms: set[int],
) -> dict[int, int]:
    """Two-stage MCS alignment: exact bond-order/ring core first, then neighbor/CompareAny extension."""
    if frag_mol is None or p_mol is None:
        return {}
    if frag_mol.GetNumHeavyAtoms() == 0:
        return {}

    # Mask already-mapped atoms in p_mol so MCS avoids re-matching them
    p_work = Chem.Mol(p_mol)
    for a in p_work.GetAtoms():
        if a.GetIdx() in forbidden_p_atoms:
            a.SetAtomicNum(0)
    f_work = Chem.Mol(frag_mol)

    def _run_mcs_pass(bond_cmp: Any, ring_only: bool) -> dict[int, int]:
        try:
            mcs = rdFMCS.FindMCS(
                [f_work, p_work],
                timeout=1,
                atomCompare=rdFMCS.AtomCompare.CompareElements,
                bondCompare=bond_cmp,
                ringMatchesRingOnly=ring_only,
                completeRingsOnly=False,
                matchValences=False,
            )
        except Exception:
            return {}
        if not mcs.smartsString or mcs.numAtoms < 1:
            return {}
        q = Chem.MolFromSmarts(mcs.smartsString)
        if q is None:
            return {}
        f_matches = f_work.GetSubstructMatches(q, uniquify=True)
        p_matches = p_work.GetSubstructMatches(q, uniquify=True)
        if not f_matches or not p_matches:
            return {}
        best_pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        best_sc = -1e9
        for fm in f_matches[:4]:
            for pm in p_matches[:8]:
                if any(pi in forbidden_p_atoms for pi in pm):
                    continue
                sc = 0.0
                for fi, pi in zip(fm, pm):
                    fa = frag_mol.GetAtomWithIdx(fi)
                    pa = p_mol.GetAtomWithIdx(pi)
                    if fa.GetIsAromatic() == pa.GetIsAromatic():
                        sc += 2.0
                    else:
                        sc -= 2.0
                    if fa.IsInRing() == pa.IsInRing():
                        sc += 0.75
                    if fa.GetDegree() == pa.GetDegree():
                        sc += 0.25
                if sc > best_sc:
                    best_sc = sc
                    best_pair = (fm, pm)
        if best_pair is None:
            return {}
        return {fi: pi for fi, pi in zip(best_pair[0], best_pair[1])}

    # Stage 1: Exact bond order + ring preservation to prevent phenyl/cyclohexyl swaps
    strict_map = _run_mcs_pass(rdFMCS.BondCompare.CompareOrderExact, True)
    if len(strict_map) >= max(3, int(0.45 * frag_mol.GetNumHeavyAtoms())):
        _extend_mapped_neighbors(frag_mol, p_mol, strict_map, forbidden_p_atoms)
        return strict_map

    # Stage 2: BondCompare.CompareAny fallback when major bond-order reorganization occurred
    any_map = _run_mcs_pass(rdFMCS.BondCompare.CompareAny, False)
    if len(any_map) > len(strict_map):
        _extend_mapped_neighbors(frag_mol, p_mol, any_map, forbidden_p_atoms)
        return any_map
    if strict_map:
        _extend_mapped_neighbors(frag_mol, p_mol, strict_map, forbidden_p_atoms)
    return strict_map


def reconstruct_unmapped_cgr(
    init_sub_frags: list[str],
    reagent_smiles_str: str,
    candidate_product_smiles: str,
    parsed_cond_json: dict[str, Any] | None = None,
) -> CGRDecomposition:
    """Reconstruct unmapped CGR bond edits, reacting atoms, and stoichiometric byproducts."""
    sub_tuple = tuple(_canon(s) for s in (init_sub_frags or []) if _canon(s))
    reag_key = (reagent_smiles_str or "").strip()
    prod_canon = _canon(candidate_product_smiles)
    cache_k = (sub_tuple, reag_key, prod_canon)
    cached = _CGR_CACHE.get(cache_k)
    if cached is not None:
        return cached

    with suppress_rdkit_warnings():
        active_reags = _extract_active_reagent_tokens(reag_key, parsed_cond_json)
        all_frags = list(sub_tuple) + [r for r in active_reags if r not in sub_tuple]
        p_mol = Chem.MolFromSmiles(prod_canon) if prod_canon else None

        if p_mol is None or not all_frags:
            res = CGRDecomposition(
                reactant_frags=sub_tuple,
                active_reagent_frags=tuple(active_reags),
                product_canon=prod_canon,
                mapped_r_to_p={},
            )
            return res

        # Build combined reactant mol and offset map: global_idx -> (is_sub, frag_idx, local_idx)
        r_combined: Chem.Mol | None = None
        offsets: list[tuple[int, int, int]] = []
        frag_mols: list[Chem.Mol] = []
        frag_ranges: list[tuple[int, int]] = []
        cur_offset = 0
        for f_i, fsmi in enumerate(all_frags):
            fm = Chem.MolFromSmiles(fsmi)
            if fm is None:
                continue
            frag_mols.append(fm)
            n_a = fm.GetNumAtoms()
            frag_ranges.append((cur_offset, cur_offset + n_a))
            is_sub = 1 if f_i < len(sub_tuple) else 0
            for local_i in range(n_a):
                offsets.append((is_sub, f_i, local_i))
            cur_offset += n_a
            r_combined = fm if r_combined is None else Chem.CombineMols(r_combined, fm)

        if r_combined is None:
            res = CGRDecomposition(
                reactant_frags=sub_tuple,
                active_reagent_frags=tuple(active_reags),
                product_canon=prod_canon,
                mapped_r_to_p={},
            )
            return res

        # Iterative MCS alignment across reactant fragments (largest heavy first)
        mapped_r_to_p: dict[int, int] = {}
        used_p: set[int] = set()
        order = sorted(
            range(len(frag_mols)),
            key=lambda i: (1 if i < len(sub_tuple) else 0, frag_mols[i].GetNumHeavyAtoms()),
            reverse=True,
        )
        for fi in order:
            fm = frag_mols[fi]
            if fm.GetNumHeavyAtoms() == 0:
                continue
            if len(used_p) >= p_mol.GetNumHeavyAtoms():
                break
            local_map = _map_fragment_via_mcs(fm, p_mol, used_p)
            start_off = frag_ranges[fi][0]
            for l_idx, p_idx in local_map.items():
                if p_idx not in used_p:
                    mapped_r_to_p[start_off + l_idx] = p_idx
                    used_p.add(p_idx)

        _greedy_fallback_align(r_combined, p_mol, mapped_r_to_p)
        p_to_r = {p_i: r_i for r_i, p_i in mapped_r_to_p.items()}

        # Bond-order comparison on mapped atom pairs + unmapped edge boundary
        r_bonds: dict[tuple[int, int], tuple[float, bool]] = {}
        for b in r_combined.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if r_combined.GetAtomWithIdx(u).GetAtomicNum() <= 1 or r_combined.GetAtomWithIdx(v).GetAtomicNum() <= 1:
                continue
            key = (min(u, v), max(u, v))
            r_bonds[key] = (float(b.GetBondTypeAsDouble()), bool(b.IsInRing()))

        p_bonds: dict[tuple[int, int], tuple[float, bool]] = {}
        for b in p_mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if p_mol.GetAtomWithIdx(u).GetAtomicNum() <= 1 or p_mol.GetAtomWithIdx(v).GetAtomicNum() <= 1:
                continue
            key = (min(u, v), max(u, v))
            p_bonds[key] = (float(b.GetBondTypeAsDouble()), bool(b.IsInRing()))

        broken_bonds: list[tuple[int, int, float, float, bool, bool]] = []
        formed_bonds: list[tuple[int, int, float, float, bool]] = []
        atom_delta_bo: Counter[int] = Counter()
        be_edit_l1 = 0.0
        unact_cc = 0

        # Check all reactant heavy bonds
        for (ru, rv), (bo_r, in_ring_r) in r_bonds.items():
            zu = r_combined.GetAtomWithIdx(ru).GetAtomicNum()
            zv = r_combined.GetAtomWithIdx(rv).GetAtomicNum()
            pu = mapped_r_to_p.get(ru)
            pv = mapped_r_to_p.get(rv)
            if pu is not None and pv is not None:
                pkey = (min(pu, pv), max(pu, pv))
                bo_p = p_bonds.get(pkey, (0.0, False))[0]
                diff = bo_p - bo_r
                if abs(diff) > 0.25:
                    be_edit_l1 += abs(diff)
                    atom_delta_bo[ru] += diff
                    atom_delta_bo[rv] += diff
                    if diff < 0:
                        is_unact = (
                            zu == 6
                            and zv == 6
                            and abs(bo_r - 1.0) < 0.2
                            and bo_p == 0.0
                            and not _is_activated_cc_cleavage_context(r_combined, ru, rv)
                        )
                        if is_unact:
                            unact_cc += 1
                        broken_bonds.append((min(zu, zv), max(zu, zv), bo_r, bo_p, in_ring_r, is_unact))
                    else:
                        in_ring_p = p_bonds.get(pkey, (0.0, False))[1]
                        formed_bonds.append((min(zu, zv), max(zu, zv), bo_r, bo_p, in_ring_p))
            elif (pu is not None) != (pv is not None):
                # Cleaved bond to an expelled fragment (e.g., C-Br -> C-Nu + Br-)
                be_edit_l1 += bo_r
                kept_r = ru if pu is not None else rv
                atom_delta_bo[kept_r] -= bo_r
                is_unact = (
                    zu == 6
                    and zv == 6
                    and abs(bo_r - 1.0) < 0.2
                    and not _is_activated_cc_cleavage_context(r_combined, ru, rv)
                )
                if is_unact:
                    unact_cc += 1
                broken_bonds.append((min(zu, zv), max(zu, zv), bo_r, 0.0, in_ring_r, is_unact))

        # Check formed product heavy bonds not accounted for above
        for (pu, pv), (bo_p, in_ring_p) in p_bonds.items():
            ru = p_to_r.get(pu)
            rv = p_to_r.get(pv)
            if ru is not None and rv is not None:
                rkey = (min(ru, rv), max(ru, rv))
                if rkey not in r_bonds:
                    zu = p_mol.GetAtomWithIdx(pu).GetAtomicNum()
                    zv = p_mol.GetAtomWithIdx(pv).GetAtomicNum()
                    be_edit_l1 += bo_p
                    atom_delta_bo[ru] += bo_p
                    atom_delta_bo[rv] += bo_p
                    formed_bonds.append((min(zu, zv), max(zu, zv), 0.0, bo_p, in_ring_p))
            elif (ru is not None) != (rv is not None):
                kept_r = ru if ru is not None else rv
                zu = p_mol.GetAtomWithIdx(pu).GetAtomicNum()
                zv = p_mol.GetAtomWithIdx(pv).GetAtomicNum()
                be_edit_l1 += bo_p
                atom_delta_bo[kept_r] += bo_p
                formed_bonds.append((min(zu, zv), max(zu, zv), 0.0, bo_p, in_ring_p))

        # Reacting substrate atoms with delta_H, delta_q, and inferred donor/acceptor role
        reacting_sub_atoms: list[tuple[int, int, float, int, int, str]] = []
        for r_i, p_i in mapped_r_to_p.items():
            if r_i >= len(offsets):
                continue
            is_sub, f_i, local_i = offsets[r_i]
            ra = r_combined.GetAtomWithIdx(r_i)
            pa = p_mol.GetAtomWithIdx(p_i)
            if ra.GetAtomicNum() <= 1:
                continue
            dbo = float(atom_delta_bo.get(r_i, 0.0))
            dh = int(pa.GetTotalNumHs(includeNeighbors=True)) - int(ra.GetTotalNumHs(includeNeighbors=True))
            dq = int(pa.GetFormalCharge()) - int(ra.GetFormalCharge())
            if abs(dbo) > 0.25 or dh != 0 or dq != 0:
                if not is_sub:
                    continue
                z = ra.GetAtomicNum()
                if dq > 0 or (dh < 0 and z in (6, 7, 8, 16)):
                    role = "donor_like"
                elif z in (9, 17, 35, 53) or (dbo < -0.5 and z in (7, 8, 16)):
                    role = "leaving_anchor"
                elif dbo > 0.25 and z in (7, 8, 16):
                    role = "donor_like"
                else:
                    role = "acceptor_like"
                reacting_sub_atoms.append((f_i, local_i, round(dbo, 2), dh, dq, role))

        # Stoichiometric heavy-atom balance & expelled byproduct inference
        r_elem_counts = Counter(
            a.GetAtomicNum() for a in r_combined.GetAtoms() if a.GetAtomicNum() > 1
        )
        p_elem_counts = Counter(
            a.GetAtomicNum() for a in p_mol.GetAtoms() if a.GetAtomicNum() > 1
        )
        unexplained_prod_heavy = sum(
            max(0, p_elem_counts[z] - r_elem_counts[z]) for z in p_elem_counts
        )
        deficit = Counter()
        for z, cnt in r_elem_counts.items():
            d = cnt - p_elem_counts.get(z, 0)
            if d > 0:
                deficit[z] = d

        inferred_byproducts: list[str] = []
        for by_smi in _KNOWN_BYPRODUCTS:
            bm = Chem.MolFromSmiles(by_smi)
            if bm is None:
                continue
            bc = Counter(a.GetAtomicNum() for a in bm.GetAtoms() if a.GetAtomicNum() > 1)
            if bc and all(deficit.get(z, 0) >= cnt for z, cnt in bc.items()):
                inferred_byproducts.append(by_smi)
        # Always include mild proton/water shuttle options if not already present
        for default_w in ("O", "[Cl-]", "[Br-]"):
            if default_w not in inferred_byproducts:
                inferred_byproducts.append(default_w)

        p_heavy = max(1, p_mol.GetNumHeavyAtoms())
        mapped_heavy = sum(
            1 for r_i in mapped_r_to_p if r_combined.GetAtomWithIdx(r_i).GetAtomicNum() > 1
        )

        from rdkit.Chem import rdMolDescriptors

        prod_formula = rdMolDescriptors.CalcMolFormula(p_mol)
        sub_heavy_sum = sum(
            frag_mols[fi].GetNumHeavyAtoms() for fi in range(min(len(sub_tuple), len(frag_mols)))
        )

        # Reactive organic co-substrate incorporation check (>= 4 heavy atoms, has C, non-catalyst)
        mapped_by_frag: Counter[int] = Counter()
        for r_i in mapped_r_to_p:
            if r_i < len(offsets) and r_combined.GetAtomWithIdx(r_i).GetAtomicNum() > 1:
                _is_s, f_i, _li = offsets[r_i]
                mapped_by_frag[f_i] += 1
        reactive_co_subs = 0
        inc_co_subs = 0
        for fi in range(min(len(sub_tuple), len(frag_mols))):
            fsmi = sub_tuple[fi]
            fm = frag_mols[fi]
            if (
                fsmi not in _SPECTATOR_TOKENS
                and fsmi not in _CATALYST_AUX_SMILES
                and fm.GetNumHeavyAtoms() >= 4
                and any(a.GetAtomicNum() == 6 for a in fm.GetAtoms())
            ):
                reactive_co_subs += 1
                min_req = 1 if fm.GetNumHeavyAtoms() == 4 else 2
                if mapped_by_frag.get(fi, 0) >= min_req:
                    inc_co_subs += 1
        co_sub_ratio = (
            float(inc_co_subs) / float(reactive_co_subs) if reactive_co_subs > 0 else 1.0
        )

        res = CGRDecomposition(
            reactant_frags=sub_tuple,
            active_reagent_frags=tuple(active_reags),
            product_canon=prod_canon,
            mapped_r_to_p=mapped_r_to_p,
            broken_bonds=broken_bonds,
            formed_bonds=formed_bonds,
            reacting_sub_atoms=reacting_sub_atoms,
            unactivated_cc_sigma_broken=unact_cc,
            be_edit_l1=round(be_edit_l1, 2),
            inferred_byproducts=inferred_byproducts,
            unexplained_prod_heavy=unexplained_prod_heavy,
            mapped_heavy_frac=round(min(1.0, float(mapped_heavy) / float(p_heavy)), 4),
            r_frag_atom_offsets=offsets,
            co_sub_incorporated_ratio=round(co_sub_ratio, 4),
            total_reactive_co_subs=reactive_co_subs,
            prod_formula=prod_formula,
            sub_heavy_sum=sub_heavy_sum,
            prod_heavy=p_mol.GetNumHeavyAtoms(),
        )

    if len(_CGR_CACHE) >= _CGR_CACHE_MAX:
        _CGR_CACHE.clear()
    _CGR_CACHE[cache_k] = res
    return res


def _bond_hist(mol: Chem.Mol) -> Counter[tuple[int, int, int]]:
    hist: Counter[tuple[int, int, int]] = Counter()
    for b in mol.GetBonds():
        z1 = b.GetBeginAtom().GetAtomicNum()
        z2 = b.GetEndAtom().GetAtomicNum()
        if z1 <= 1 or z2 <= 1:
            continue
        bo2 = int(round(b.GetBondTypeAsDouble() * 2.0))
        hist[(min(z1, z2), max(z1, z2), bo2)] += 1
    return hist


def _has_polar_activation_motif(mol: Chem.Mol) -> float:
    """Credit legitimate polar activation intermediates (oxonium, protonated C=O/C=N, enolate/ylide)."""
    credit = 0.0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        q = a.GetFormalCharge()
        if q == 0:
            continue
        if z == 8 and q == 1:
            # Protonated carbonyl or good water leaving group [OH2+]
            credit = max(credit, 0.16)
        elif z == 7 and q == 1 and any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()):
            credit = max(credit, 0.16)
        elif z == 6 and q == -1:
            credit = max(credit, 0.18)
        elif z == 16 and q == 1:
            credit = max(credit, 0.14)
        elif z == 8 and q == -1 and any(
            nb.GetAtomicNum() == 6 and any(bb.GetBondType() == Chem.BondType.DOUBLE for bb in nb.GetBonds())
            for nb in a.GetNeighbors()
        ):
            credit = max(credit, 0.15)
    return credit


def compute_activation_aware_be_distance(
    cur_frags: list[str],
    target_canon: str,
    target_bond_hist: Counter[tuple[int, int, int]],
    init_cgr: CGRDecomposition,
) -> float:
    """Activation-aware ΔBE proximity score in `[0, 1.25]` for guiding forward expansion."""
    if not cur_frags:
        return 0.0
    if target_canon in cur_frags:
        return 1.25

    best_score = 0.0
    act_credit = 0.0
    cur_hist_max = None
    for s in cur_frags:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None or m.GetNumHeavyAtoms() < 2:
            continue
        act_credit = max(act_credit, _has_polar_activation_motif(m))
        h = _bond_hist(m)
        if not h or not target_bond_hist:
            continue
        inter = sum((h & target_bond_hist).values())
        union = sum((h | target_bond_hist).values())
        sim = float(inter) / float(max(1, union))
        if sim > best_score:
            best_score = sim
            cur_hist_max = h

    # Penalize states that drift away by breaking an unactivated skeleton C-C not broken in CGR
    if cur_hist_max is not None and init_cgr.unactivated_cc_sigma_broken == 0:
        r_cc = sum(v for (z1, z2, bo2), v in target_bond_hist.items() if z1 == 6 and z2 == 6 and bo2 == 2)
        c_cc = sum(v for (z1, z2, bo2), v in cur_hist_max.items() if z1 == 6 and z2 == 6 and bo2 == 2)
        if c_cc + 2 < r_cc:
            best_score = max(0.0, best_score - 0.15)

    return min(1.20, best_score + act_credit)


def _validate_and_make_retro_step(
    *,
    step_type: str,
    name_zh: str,
    name_en: str,
    score: float,
    precursor_smi: str,
    target_smi: str,
    byproduct_smi: str | None,
    rationale_zh: str,
) -> tuple[str, ElementaryPolarCandidate] | None:
    """Validate reverse-derived precursor by auditing the FORWARD step `precursor >> target(.W)`."""
    p_canon = _canon(precursor_smi)
    t_canon = _canon(target_smi)
    if not p_canon or not t_canon or p_canon == t_canon:
        return None
    if byproduct_smi:
        b_canon = _canon(byproduct_smi)
        rhs = f"{t_canon}.{b_canon}" if b_canon else t_canon
    else:
        rhs = t_canon

    rxn = f"{p_canon}>>{rhs}"
    sa = audit_reaction_step(rxn, step_index=1, allow_radical=False)
    if not (
        sa.sanitized_ok
        and sa.no_dummy_ok
        and sa.octet_ok
        and sa.closed_shell_ok
        and sa.charge_conserved
        and sa.electron_parity_ok
        and sa.non_trivial_ok
    ):
        return None

    cand = ElementaryPolarCandidate(
        step_type=step_type,
        name_zh=name_zh,
        name_en=name_en,
        score=score,
        reactant_smiles=p_canon,
        major_product_smiles=t_canon,
        all_product_smiles=rhs,
        rationale_zh=rationale_zh,
    )
    return p_canon, cand


def _attach_leaving_group_for_retro(
    rw: Chem.RWMol,
    attach_idx: int,
    w_smi: str,
    *,
    anionic_w: bool,
) -> bool:
    """Attach neutral/anionic leaving group fragment `W` covalently onto `attach_idx`."""
    if w_smi in ("O", "[OH-]"):
        o_idx = rw.AddAtom(Chem.Atom(8))
        if anionic_w:
            # Neutral M loses OH- -> no extra H needed on O? No: R-OH -> R+ + OH- (needs H on O)
            # For neutral R-OH2+ -> R+ + H2O, or R-O(H) in elimination:
            pass
        rw.AddBond(attach_idx, o_idx, Chem.BondType.SINGLE)
        return True
    if w_smi == "CO":
        o_idx = rw.AddAtom(Chem.Atom(8))
        c_idx = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(attach_idx, o_idx, Chem.BondType.SINGLE)
        rw.AddBond(o_idx, c_idx, Chem.BondType.SINGLE)
        return True
    if w_smi == "CCO":
        o_idx = rw.AddAtom(Chem.Atom(8))
        c1 = rw.AddAtom(Chem.Atom(6))
        c2 = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(attach_idx, o_idx, Chem.BondType.SINGLE)
        rw.AddBond(o_idx, c1, Chem.BondType.SINGLE)
        rw.AddBond(c1, c2, Chem.BondType.SINGLE)
        return True
    if w_smi in ("Cl", "[Cl-]"):
        x_idx = rw.AddAtom(Chem.Atom(17))
        rw.AddBond(attach_idx, x_idx, Chem.BondType.SINGLE)
        return True
    if w_smi in ("Br", "[Br-]"):
        x_idx = rw.AddAtom(Chem.Atom(35))
        rw.AddBond(attach_idx, x_idx, Chem.BondType.SINGLE)
        return True
    if w_smi in ("I", "[I-]"):
        x_idx = rw.AddAtom(Chem.Atom(53))
        rw.AddBond(attach_idx, x_idx, Chem.BondType.SINGLE)
        return True
    if w_smi == "N":
        n_idx = rw.AddAtom(Chem.Atom(7))
        rw.AddBond(attach_idx, n_idx, Chem.BondType.SINGLE)
        return True
    if w_smi == "CSC":
        s_idx = rw.AddAtom(Chem.Atom(16))
        rw.GetAtomWithIdx(s_idx).SetFormalCharge(1)
        c1 = rw.AddAtom(Chem.Atom(6))
        c2 = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(attach_idx, s_idx, Chem.BondType.SINGLE)
        rw.AddBond(s_idx, c1, Chem.BondType.SINGLE)
        rw.AddBond(s_idx, c2, Chem.BondType.SINGLE)
        return True
    return False


def generate_retro_elementary_precursors(
    target_canon: str,
    inferred_byproducts: list[str],
    init_cgr: CGRDecomposition | None = None,
    *,
    max_precursors: int = 12,
) -> list[tuple[str, ElementaryPolarCandidate]]:
    """Apply microscopic-reverse polar transforms to `(target, W)` and verify forward steps."""
    results: list[tuple[str, ElementaryPolarCandidate]] = []
    seen_precursors: set[str] = set()

    def _push(item: tuple[str, ElementaryPolarCandidate] | None) -> None:
        if item is None:
            return
        pre_smi, cand = item
        if pre_smi in seen_precursors or len(results) >= max_precursors:
            return
        seen_precursors.add(pre_smi)
        results.append(item)

    with suppress_rdkit_warnings():
        mol = Chem.MolFromSmiles(target_canon)
        if mol is None or mol.GetNumHeavyAtoms() < 2:
            return results

        w_set = list(dict.fromkeys(inferred_byproducts or ["O", "[Cl-]", "[Br-]"]))
        formed_atom_z_pairs = {
            (min(z1, z2), max(z1, z2))
            for (z1, z2, _b0, _b1, _ring) in (init_cgr.formed_bonds if init_cgr else [])
        }

        # Op R4: Retro-Tautomerization (C(=O)-CH -> C(OH)=C, C(=N)-CH -> C(NH)=C)
        for b in mol.GetBonds():
            if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.DOUBLE:
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() in (7, 8):
                c_at, het_at = a1, a2
            elif a2.GetAtomicNum() == 6 and a1.GetAtomicNum() in (7, 8):
                c_at, het_at = a2, a1
            else:
                continue
            if het_at.GetFormalCharge() != 0:
                continue
            for alpha in c_at.GetNeighbors():
                if alpha.GetIdx() == het_at.GetIdx() or alpha.GetAtomicNum() != 6 or alpha.GetIsAromatic():
                    continue
                if int(alpha.GetTotalNumHs(includeNeighbors=True)) < 1:
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(c_at.GetIdx(), het_at.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(c_at.GetIdx(), alpha.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                try:
                    pm = rw.GetMol()
                    Chem.SanitizeMol(pm)
                    pre = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    _push(
                        _validate_and_make_retro_step(
                            step_type="retro_tautomerization_forward",
                            name_zh="互变异构质子迁移",
                            name_en="Keto-Enol / Imine-Enamine Tautomerization",
                            score=8.35,
                            precursor_smi=pre,
                            target_smi=target_canon,
                            byproduct_smi=None,
                            rationale_zh="质子1,3-迁移互变异构体转化为目标羰基/亚胺产物。",
                        )
                    )
                except Exception:
                    pass

        # Op R1: Retro-Elimination / Retro-Dehydration across non-aromatic C=C / C=N
        elim_ws = [w for w in w_set if w in ("O", "CO", "CCO", "Cl", "Br", "I", "N")]
        if not elim_ws:
            elim_ws = ["O"]
        for b in mol.GetBonds():
            if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.DOUBLE:
                continue
            u, v = b.GetBeginAtom(), b.GetEndAtom()
            if {u.GetAtomicNum(), v.GetAtomicNum()} not in ({6, 6}, {6, 7}):
                continue
            z_pair = (min(u.GetAtomicNum(), v.GetAtomicNum()), max(u.GetAtomicNum(), v.GetAtomicNum()))
            bonus = 0.45 if (z_pair in formed_atom_z_pairs) else 0.0
            for w in elim_ws[:3]:
                for lg_idx, h_idx in ((u.GetIdx(), v.GetIdx()), (v.GetIdx(), u.GetIdx())):
                    # Prefer placing -OH/-LG on the more substituted or carbonyl-adjacent site
                    if mol.GetAtomWithIdx(lg_idx).GetAtomicNum() != 6:
                        continue
                    rw = Chem.RWMol(mol)
                    rw.GetBondBetweenAtoms(u.GetIdx(), v.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                    if not _attach_leaving_group_for_retro(rw, lg_idx, w, anionic_w=False):
                        continue
                    try:
                        pm = rw.GetMol()
                        Chem.SanitizeMol(pm)
                        pre = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        _push(
                            _validate_and_make_retro_step(
                                step_type="retro_elimination_forward",
                                name_zh="消去反应生成不饱和键",
                                name_en="Elimination / Dehydration",
                                score=8.45 + bonus,
                                precursor_smi=pre,
                                target_smi=target_canon,
                                byproduct_smi=w,
                                rationale_zh=f"前体经 β-消去反应脱除 {w} 形成不饱和双键产物。",
                            )
                        )
                    except Exception:
                        pass

        # Op R2: Retro-Acyl / Tetrahedral Collapse (C(=O)-X + W -> C(OH)(W)-X or C([O-])(W)-X)
        acyl_ws = [w for w in w_set if w in ("O", "CO", "CCO", "Cl", "Br", "I", "[Cl-]", "[Br-]", "[I-]", "[OH-]", "N")]
        if not acyl_ws:
            acyl_ws = ["O", "[Cl-]"]
        for a in mol.GetAtoms():
            if a.GetAtomicNum() != 6 or a.GetFormalCharge() != 0:
                continue
            oxo = None
            for b in a.GetBonds():
                if not b.GetIsAromatic() and b.GetBondType() == Chem.BondType.DOUBLE:
                    nb = b.GetOtherAtom(a)
                    if nb.GetAtomicNum() == 8 and nb.GetFormalCharge() == 0:
                        oxo = nb
                        break
            if oxo is None:
                continue
            has_het = any(nb.GetIdx() != oxo.GetIdx() and nb.GetAtomicNum() in (7, 8, 16) for nb in a.GetNeighbors())
            if not has_het:
                continue
            for w in acyl_ws[:4]:
                is_anionic_w = w.startswith("[") and "-" in w
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(a.GetIdx(), oxo.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                if is_anionic_w:
                    rw.GetAtomWithIdx(oxo.GetIdx()).SetFormalCharge(-1)
                w_attach = "O" if w == "[OH-]" else w
                if not _attach_leaving_group_for_retro(rw, a.GetIdx(), w_attach, anionic_w=is_anionic_w):
                    continue
                try:
                    pm = rw.GetMol()
                    Chem.SanitizeMol(pm)
                    pre = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                    _push(
                        _validate_and_make_retro_step(
                            step_type="retro_tetrahedral_collapse_forward",
                            name_zh="四面体中间体坍塌消去",
                            name_en="Tetrahedral Intermediate Collapse",
                            score=8.70,
                            precursor_smi=pre,
                            target_smi=target_canon,
                            byproduct_smi=w,
                            rationale_zh=f"四面体中间体经孤对电子回推并脱去 {w} 生成目标酰基产物。",
                        )
                    )
                except Exception:
                    pass

        # Op R3: Retro-Ring-Closure (3..7 membered non-aromatic ring bond cleavage + leaving group W)
        ring_ws = [w for w in w_set if w in ("CSC", "[Br-]", "[Cl-]", "[I-]", "[OH-]")]
        if not ring_ws:
            ring_ws = ["[Br-]", "[Cl-]"]
        ri = mol.GetRingInfo()
        ring_bond_min_sz: dict[int, int] = {}
        for bring in ri.BondRings():
            sz = len(bring)
            for bi in bring:
                prev = ring_bond_min_sz.get(bi)
                if prev is None or sz < prev:
                    ring_bond_min_sz[bi] = sz

        for b in mol.GetBonds():
            if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            r_sz = ring_bond_min_sz.get(b.GetIdx(), 99)
            if r_sz not in (3, 4, 5, 6, 7):
                continue
            u, v = b.GetBeginAtom(), b.GetEndAtom()
            if u.GetAtomicNum() <= 1 or v.GetAtomicNum() <= 1:
                continue
            # Prioritize strained 3/4 rings or newly formed ring bonds
            z_pair = (min(u.GetAtomicNum(), v.GetAtomicNum()), max(u.GetAtomicNum(), v.GetAtomicNum()))
            ring_bonus = 0.55 if (r_sz in (3, 4) or z_pair in formed_atom_z_pairs) else 0.0

            for w in ring_ws[:3]:
                for nuc_at, lg_at in ((u, v), (v, u)):
                    if lg_at.GetAtomicNum() != 6:
                        continue
                    # Only place carbanion if nuc_at is heteroatom OR stabilized by alpha-C=O / nitrile
                    nuc_z = nuc_at.GetAtomicNum()
                    if nuc_z not in (6, 7, 8, 16):
                        continue
                    if nuc_z == 6:
                        has_ewg = any(
                            nb.GetIdx() != lg_at.GetIdx()
                            and nb.GetAtomicNum() == 6
                            and any(
                                bb.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
                                and bb.GetOtherAtom(nb).GetAtomicNum() in (7, 8)
                                for bb in nb.GetBonds()
                            )
                            for nb in nuc_at.GetNeighbors()
                        )
                        if not has_ewg and r_sz not in (3, 4):
                            continue
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(u.GetIdx(), v.GetIdx())
                    nuc_rw = rw.GetAtomWithIdx(nuc_at.GetIdx())
                    # Neutral leaving group like CSC requires zwitterionic precursor: [C-]-...-[S+](C)C
                    # Anionic leaving group [Br-] requires anionic precursor: [N-/O-/C-]-...-Br
                    nuc_rw.SetFormalCharge(nuc_at.GetFormalCharge() - 1)
                    if nuc_z == 6 and int(nuc_at.GetTotalNumHs(includeNeighbors=True)) > 0:
                        pass  # FormalCharge -1 with implicit valence adjusts cleanly in RDKit
                    w_attach = "O" if w == "[OH-]" else w
                    if not _attach_leaving_group_for_retro(rw, lg_at.GetIdx(), w_attach, anionic_w=(w != "CSC")):
                        continue
                    try:
                        pm = rw.GetMol()
                        Chem.SanitizeMol(pm)
                        pre = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                        _push(
                            _validate_and_make_retro_step(
                                step_type="retro_ring_closure_forward",
                                name_zh="分子内成环关环反应",
                                name_en="Intramolecular Ring Closure",
                                score=8.60 + ring_bonus,
                                precursor_smi=pre,
                                target_smi=target_canon,
                                byproduct_smi=w,
                                rationale_zh=f"开环/两性离子前体经分子内亲核关环并离去 {w} 生成 {r_sz} 元环产物。",
                            )
                        )
                    except Exception:
                        pass

                    # Also emit resonance-equivalent enolate precursor when nuc_at is alpha to C=O
                    if nuc_z == 6:
                        for nb in nuc_at.GetNeighbors():
                            if nb.GetIdx() == lg_at.GetIdx() or nb.GetAtomicNum() != 6:
                                continue
                            oxo_nb = None
                            for bb in nb.GetBonds():
                                if not bb.GetIsAromatic() and bb.GetBondType() == Chem.BondType.DOUBLE:
                                    oa = bb.GetOtherAtom(nb)
                                    if oa.GetAtomicNum() == 8 and oa.GetFormalCharge() == 0:
                                        oxo_nb = oa
                                        break
                            if oxo_nb is None:
                                continue
                            rw_eno = Chem.RWMol(mol)
                            rw_eno.RemoveBond(u.GetIdx(), v.GetIdx())
                            rw_eno.GetBondBetweenAtoms(nuc_at.GetIdx(), nb.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw_eno.GetBondBetweenAtoms(nb.GetIdx(), oxo_nb.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                            rw_eno.GetAtomWithIdx(oxo_nb.GetIdx()).SetFormalCharge(-1)
                            w_attach = "O" if w == "[OH-]" else w
                            if not _attach_leaving_group_for_retro(rw_eno, lg_at.GetIdx(), w_attach, anionic_w=(w != "CSC")):
                                continue
                            try:
                                pm_eno = rw_eno.GetMol()
                                Chem.SanitizeMol(pm_eno)
                                pre_eno = Chem.MolToSmiles(pm_eno, isomericSmiles=False, canonical=True)
                                _push(
                                    _validate_and_make_retro_step(
                                        step_type="retro_ring_closure_forward",
                                        name_zh="烯醇盐分子内成环关环",
                                        name_en="Enolate Intramolecular Ring Closure",
                                        score=8.70 + ring_bonus,
                                        precursor_smi=pre_eno,
                                        target_smi=target_canon,
                                        byproduct_smi=w,
                                        rationale_zh=f"烯醇盐/两性离子前体经分子内电子回推关环并离去 {w} 生成 {r_sz} 元环产物。",
                                    )
                                )
                            except Exception:
                                pass

        # Op R5: Retro-Epoxide / Peroxide Ring-Opening (3-membered C-O-C ring + OH-/O -> hydroperoxide-anion)
        for b in mol.GetBonds():
            if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            r_sz = ring_bond_min_sz.get(b.GetIdx(), 99)
            if r_sz != 3:
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if {a1.GetAtomicNum(), a2.GetAtomicNum()} != {6, 8}:
                continue
            o_at = a1 if a1.GetAtomicNum() == 8 else a2
            c_attach = a2 if a1.GetAtomicNum() == 8 else a1
            # Find the other C in the 3-membered C-O-C ring
            c_other = None
            for nb in o_at.GetNeighbors():
                if nb.GetIdx() != c_attach.GetIdx() and nb.GetAtomicNum() == 6 and nb.IsInRingSize(3):
                    c_other = nb
                    break
            if c_other is None:
                continue
            if not any(w in w_set for w in ("[OH-]", "O")):
                continue
            for c_nuc, c_oo in ((c_attach, c_other), (c_other, c_attach)):
                # Cleave (o_at, c_nuc) and attach -O onto o_at to form c_oo-O-O (hydroperoxide)
                rw2 = Chem.RWMol(mol)
                rw2.RemoveBond(o_at.GetIdx(), c_nuc.GetIdx())
                rw2.GetAtomWithIdx(c_nuc.GetIdx()).SetFormalCharge(c_nuc.GetFormalCharge() - 1)
                o2_idx = rw2.AddAtom(Chem.Atom(8))
                rw2.AddBond(o_at.GetIdx(), o2_idx, Chem.BondType.SINGLE)
                try:
                    pm_ep = rw2.GetMol()
                    Chem.SanitizeMol(pm_ep)
                    pre_ep = Chem.MolToSmiles(pm_ep, isomericSmiles=False, canonical=True)
                    _push(
                        _validate_and_make_retro_step(
                            step_type="retro_ring_closure_forward",
                            name_zh="过氧阴离子分子内关环成环氧化合物",
                            name_en="Weitz-Scheffer Epoxide Ring Closure",
                            score=8.65,
                            precursor_smi=pre_ep,
                            target_smi=target_canon,
                            byproduct_smi="[OH-]",
                            rationale_zh="β-过氧化碳负离子经分子内亲核关环并离去 [OH-] 生成三元环氧化物。",
                        )
                    )
                except Exception:
                    pass

    results.sort(key=lambda item: item[1].score, reverse=True)
    return results[:max_precursors]


def _neutralize_zwitterion_tautomer(smi: str) -> str | None:
    """Convert a net-neutral (+1 on N/O/S with >=1 H, -1 on O/N/C) zwitterion to its neutral tautomer."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    pos = [a for a in m.GetAtoms() if a.GetFormalCharge() == 1 and a.GetAtomicNum() in (7, 8, 16) and int(a.GetTotalNumHs(includeNeighbors=True)) >= 1]
    neg = [a for a in m.GetAtoms() if a.GetFormalCharge() == -1 and a.GetAtomicNum() in (6, 7, 8, 16)]
    if len(pos) != 1 or len(neg) != 1:
        return None
    pa, na = pos[0], neg[0]
    rw = Chem.RWMol(m)
    rpa = rw.GetAtomWithIdx(pa.GetIdx())
    rna = rw.GetAtomWithIdx(na.GetIdx())
    rpa.SetFormalCharge(0)
    rpa.SetNumExplicitHs(int(pa.GetTotalNumHs(includeNeighbors=True)) - 1)
    rpa.SetNoImplicit(True)
    rna.SetFormalCharge(0)
    rna.SetNumExplicitHs(int(na.GetTotalNumHs(includeNeighbors=True)) + 1)
    rna.SetNoImplicit(True)
    try:
        pm = rw.GetMol()
        Chem.SanitizeMol(pm)
        return Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _build_zwitterion_pt_step(
    prev_frags: list[str],
    zw_frag: str,
    neut_frag: str,
) -> ElementaryPolarCandidate | None:
    """Build a balanced intramolecular proton-transfer step from zwitterion to neutral tautomer."""
    rhs_frags = [neut_frag if f == zw_frag else f for f in prev_frags]
    lhs_smi = ".".join(prev_frags)
    rhs_smi = ".".join(rhs_frags)
    sa = audit_reaction_step(f"{lhs_smi}>>{rhs_smi}", step_index=1)
    if not (sa.sanitized_ok and sa.octet_ok and sa.closed_shell_ok and sa.charge_conserved and sa.non_trivial_ok):
        return None
    return ElementaryPolarCandidate(
        step_type="intramolecular_proton_transfer",
        name_zh="两性离子分子内质子转移",
        name_en="Zwitterion Intramolecular Proton Transfer",
        score=8.1,
        reactant_smiles=lhs_smi,
        major_product_smiles=neut_frag,
        all_product_smiles=rhs_smi,
        rationale_zh="两性离子中间体经质子转移中和为中性四面体/闭壳中间体。",
    )


def _normalize_and_verify_spliced_chain(
    init_sub_frags: list[str],
    fwd_steps: list[ElementaryPolarCandidate],
    bridge_steps: list[ElementaryPolarCandidate],
    retro_tail: list[ElementaryPolarCandidate],
    target_canon: str,
) -> list[ElementaryPolarCandidate] | None:
    """Assemble `[fwd_steps + bridge_steps + retro_tail]` and strictly verify via `MechGate`."""
    full_chain = list(fwd_steps) + list(bridge_steps) + list(retro_tail)
    if not full_chain:
        return None

    proxy = _AuditCandidateProxy(
        pathway_id="l2_beam_bibe_unfolded",
        reactant_smiles=".".join(init_sub_frags),
        major_product_smiles=target_canon,
        steps_raw=[
            (st.name_zh, st.name_en, f"{st.reactant_smiles}>>{st.all_product_smiles}")
            for st in full_chain
        ],
    )
    report = audit_predicted_pathway(proxy, require_charge_conservation_on_elementary=True)
    if not report.passed_strict_gate:
        return None
    return full_chain


def unfold_bidirectional_be_chain(
    frag_smiles_list: list[str],
    reagent_smiles_str: str,
    target_product_smiles: str,
    *,
    parsed_cond_json: dict[str, Any] | None = None,
    beam_width: int = 8,
    max_forward_depth: int = 4,
    max_elapsed_ms: float = 140.0,
    gnn_cache: dict[str, tuple[Any, Any, Any, float, float] | None] | None = None,
) -> list[ElementaryPolarCandidate] | None:
    """Bidirectional forward-retro ΔBE meet-in-the-middle unfolding with strict MechGate audit."""
    from rdkit import DataStructs
    from rdkit.Chem import AllChem

    from .elementary_beam_search import (
        _build_workup_step,
        _extract_role_aware_reagent_frags,
        _workup_neutralize_single_ion,
    )
    from .l4_explicit_h_gnn import (
        build_reactive_explicit_h_mol,
        get_l4b_v4_session,
        predict_v4_policy_and_value,
        propose_gnn_v4_alternating_steps,
    )
    from .l4_bond_flow_gnn import compute_gnn_transition_prior

    if gnn_cache is None:
        gnn_cache = {}
    v4_sess = get_l4b_v4_session()
    t0 = time.perf_counter()

    with suppress_rdkit_warnings():
        tgt_canon = _canon(target_product_smiles)
        tgt_mol = Chem.MolFromSmiles(tgt_canon) if tgt_canon else None
        if tgt_mol is None:
            return None

        raw_sub_frags = [_canon(s) for s in frag_smiles_list if s and Chem.MolFromSmiles(s) is not None]
        if not raw_sub_frags:
            return None

        # De-salt spectator alkali counterions ([Na+], [K+], [Li+], [Cs+]) so they do not
        # hijack the forward beam with inorganic cation_capture ([Na+] + [H-] -> [NaH]).
        desalted_subs = [s for s in raw_sub_frags if s not in _ALKALI_SPECTATORS]
        init_sub_frags = desalted_subs if desalted_subs else raw_sub_frags

        role_info = _extract_role_aware_reagent_frags(reagent_smiles_str, parsed_cond_json)
        reag_frags = [rf for rf in (role_info.get("l2_frags") or []) if rf not in _ALKALI_SPECTATORS]
        init_frags = list(init_sub_frags)
        for rf in reag_frags:
            if rf not in init_frags:
                init_frags.append(rf)
        init_frag_set = set(init_frags)

        init_cgr = reconstruct_unmapped_cgr(
            init_sub_frags,
            reagent_smiles_str,
            tgt_canon,
            parsed_cond_json=parsed_cond_json,
        )

        # Retro wave (depth 1 + limited depth 2 on top-3 precursors)
        retro_index: dict[str, list[ElementaryPolarCandidate]] = {}
        retro_d1 = generate_retro_elementary_precursors(
            tgt_canon,
            init_cgr.inferred_byproducts,
            init_cgr,
            max_precursors=10,
        )
        for pre_smi, cand in retro_d1:
            retro_index.setdefault(pre_smi, [cand])
        for pre_smi, cand in retro_d1[:3]:
            if (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms * 0.35:
                break
            retro_d2 = generate_retro_elementary_precursors(
                pre_smi,
                init_cgr.inferred_byproducts,
                init_cgr,
                max_precursors=4,
            )
            for pre2_smi, cand2 in retro_d2:
                retro_index.setdefault(pre2_smi, [cand2, cand])

        # Depth-0 check against retro precursors
        for sf in init_frags:
            if sf in retro_index:
                verified = _normalize_and_verify_spliced_chain(
                    init_sub_frags, [], [], retro_index[sf], tgt_canon
                )
                if verified:
                    return verified

        tgt_fp = AllChem.GetMorganFingerprintAsBitVect(tgt_mol, 2, nBits=1024)
        tgt_hist = _bond_hist(tgt_mol)

        def _try_meet_in_middle(
            next_frags: list[str],
            fwd_hist: list[ElementaryPolarCandidate],
        ) -> list[ElementaryPolarCandidate] | None:
            for nf in next_frags:
                if nf == tgt_canon:
                    verified = _normalize_and_verify_spliced_chain(
                        init_sub_frags, fwd_hist, [], [], tgt_canon
                    )
                    if verified:
                        return verified
                neut = _workup_neutralize_single_ion(nf)
                if neut == tgt_canon:
                    wk = _build_workup_step(next_frags, nf, tgt_canon)
                    if wk is not None:
                        verified = _normalize_and_verify_spliced_chain(
                            init_sub_frags, fwd_hist, [wk], [], tgt_canon
                        )
                        if verified:
                            return verified
                if nf in retro_index:
                    verified = _normalize_and_verify_spliced_chain(
                        init_sub_frags, fwd_hist, [], retro_index[nf], tgt_canon
                    )
                    if verified:
                        return verified
                if neut and neut in retro_index:
                    wk = _build_workup_step(next_frags, nf, neut)
                    if wk is not None:
                        verified = _normalize_and_verify_spliced_chain(
                            init_sub_frags, fwd_hist, [wk], retro_index[neut], tgt_canon
                        )
                        if verified:
                            return verified
                zw_neut = _neutralize_zwitterion_tautomer(nf)
                if zw_neut == tgt_canon:
                    zw_step = _build_zwitterion_pt_step(next_frags, nf, tgt_canon)
                    if zw_step is not None:
                        verified = _normalize_and_verify_spliced_chain(
                            init_sub_frags, fwd_hist, [zw_step], [], tgt_canon
                        )
                        if verified:
                            return verified
                if zw_neut and zw_neut in retro_index:
                    zw_step = _build_zwitterion_pt_step(next_frags, nf, zw_neut)
                    if zw_step is not None:
                        verified = _normalize_and_verify_spliced_chain(
                            init_sub_frags, fwd_hist, [zw_step], retro_index[zw_neut], tgt_canon
                        )
                        if verified:
                            return verified
            return None

        init_key = ".".join(sorted(init_frags))
        beam: list[tuple[float, str, list[str], list[ElementaryPolarCandidate]]] = [
            (0.0, init_key, init_frags, [])
        ]
        visited_best: dict[str, float] = {init_key: 0.0}

        for depth in range(1, max_forward_depth + 1):
            if depth > 1 and (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms:
                break
            next_best_by_key: dict[str, tuple[float, str, list[str], list[ElementaryPolarCandidate]]] = {}
            for _h, cur_key, cur_frags, history in beam:
                if depth > 1 and (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms:
                    break
                cands = list(run_polar_elementary_engine(cur_frags, [], _EmptyCond())[:7])

                if v4_sess is not None:
                    state_mol = Chem.MolFromSmiles(".".join(cur_frags))
                    if state_mol is not None and 2 <= state_mol.GetNumAtoms() <= 85:
                        cache_k = f"{cur_key}||{reagent_smiles_str.strip()}"
                        if cache_k in gnn_cache:
                            cached_v4 = gnn_cache[cache_k]
                        else:
                            mol_h = build_reactive_explicit_h_mol(state_mol, max_total_atoms=92)
                            v4_preds = predict_v4_policy_and_value(mol_h, reagent_smiles_str)
                            cached_v4 = (
                                (mol_h, v4_preds[0], v4_preds[1], float(v4_preds[2]), float(v4_preds[3]))
                                if v4_preds is not None
                                else None
                            )
                            gnn_cache[cache_k] = cached_v4
                        if cached_v4 is not None:
                            mol_h, brk_p, frm_p, _, _ = cached_v4
                            for c in cands:
                                gp = compute_gnn_transition_prior(mol_h, brk_p, frm_p, c.all_product_smiles)
                                c.score = round(c.score + 0.85 * gp, 4)
                            existing_rhs = {
                                ".".join(sorted(_canon(t) for t in c.all_product_smiles.split(".") if t.strip()))
                                for c in cands
                            }
                            rct_joined = ".".join(cur_frags)
                            for gprop in propose_gnn_v4_alternating_steps(
                                cur_frags,
                                reagent_smiles_str,
                                max_proposals=5,
                                cached_preds=cached_v4,
                            ):
                                rhs_k = ".".join(
                                    sorted(_canon(t) for t in gprop["all_product_smiles"].split(".") if t.strip())
                                )
                                if rhs_k in existing_rhs:
                                    continue
                                existing_rhs.add(rhs_k)
                                cands.append(
                                    ElementaryPolarCandidate(
                                        step_type="l4b_v5_explicit_h",
                                        name_zh="L4b 显式氢图神经基元推演",
                                        name_en="L4b Explicit-H Bond-Flow GNN",
                                        reactant_smiles=rct_joined,
                                        major_product_smiles=gprop["major_product_smiles"],
                                        all_product_smiles=gprop["all_product_smiles"],
                                        score=round(6.15 + 3.30 * float(gprop["prob"]), 4),
                                        rationale_zh=f"L4b 显式氢图神经网络预测断键/成键概率 {gprop['prob']:.2f}（{gprop['label']}）。",
                                    )
                                )
                            cands.sort(key=lambda c: c.score, reverse=True)

                for cand in cands[:8]:
                    next_frags = [
                        _canon(tok)
                        for tok in cand.all_product_smiles.split(".")
                        if tok.strip() and Chem.MolFromSmiles(tok.strip()) is not None
                    ]
                    if not next_frags:
                        continue
                    next_key = ".".join(sorted(next_frags))
                    new_hist = history + [cand]

                    hit = _try_meet_in_middle(next_frags, new_hist)
                    if hit is not None:
                        return hit

                    major = _largest_organic_frag(cand.all_product_smiles, init_frag_set)
                    be_prog = compute_activation_aware_be_distance(
                        next_frags, tgt_canon, tgt_hist, init_cgr
                    )
                    m_maj = Chem.MolFromSmiles(major) if major else None
                    sim_fp = 0.0
                    if m_maj is not None:
                        try:
                            fp = AllChem.GetMorganFingerprintAsBitVect(m_maj, 2, nBits=1024)
                            sim_fp = float(DataStructs.TanimotoSimilarity(fp, tgt_fp))
                        except Exception:
                            sim_fp = 0.0
                    h_score = 2.2 * be_prog + 1.8 * sim_fp + 0.16 * cand.score
                    if visited_best.get(next_key, float("-inf")) >= h_score - 1e-4:
                        continue
                    visited_best[next_key] = h_score
                    next_best_by_key[next_key] = (h_score, next_key, next_frags, new_hist)

            next_beam = list(next_best_by_key.values())
            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0], reverse=True)
            beam = next_beam[:beam_width]
    return None
