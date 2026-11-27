"""Deterministic reaction-center H materialization and arrow-pushing inference."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Literal

from rdkit import Chem

from ..schema import ArrowSpec, EndpointRef, ReactionClass, StepSpec
from .lewis_graph import LewisGraph, canonical_edge
from .rdkit_utils import (
    SmilesParseError,
    make_kekule_working_copy,
    parse_mapped_mol,
    sanitize_reconstructed_mol,
)
from .replay import replay_arrows

TRANSITION_METAL_Z = frozenset(range(21, 31)) | frozenset(range(39, 49)) | frozenset(range(57, 81))

SPECTATOR_COUNTERIONS = frozenset({
    "[Na+]",
    "[K+]",
    "[Li+]",
    "[Cs+]",
    "[Mg+2]",
    "[Ca+2]",
    "[NH4+]",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "[BF4-]",
    "F[B-](F)(F)F",
    "F[P-](F)(F)(F)(F)F",
    "[PF6-]",
})

StepScopeStatus = Literal[
    "IN_SCOPE",
    "TRANSITION_METAL_PHASE3",
    "SINGLE_ELECTRON_TRANSFER_SET",
    "EXTERNAL_MAPPING_INCOMPLETE",
    "EXTERNAL_DATA_UNBALANCED",
    "INFER_FAILED",
]


@dataclass
class InferenceResult:
    """Result of inferring and verifying elementary arrows for one mapped reaction step."""

    status: StepScopeStatus
    step_spec: StepSpec | None = None
    reason: str = ""
    details: dict[str, object] = field(default_factory=dict)


def _canonical_unmapped_frag(mol: Chem.Mol) -> str:
    copy = Chem.Mol(mol)
    for a in copy.GetAtoms():
        a.SetAtomMapNum(0)
    try:
        return Chem.MolToSmiles(copy, canonical=True)
    except Exception:
        return ""


def _strip_identical_unmapped_spectators(
    rct_smiles: str,
    prd_smiles: str,
) -> tuple[str, str]:
    """Strip exact identical unmapped spectator counterions present on both sides."""
    r_mol, _ = parse_mapped_mol(rct_smiles)
    p_mol, _ = parse_mapped_mol(prd_smiles)
    r_frags = Chem.GetMolFrags(r_mol, asMols=True, sanitizeFrags=False)
    p_frags = Chem.GetMolFrags(p_mol, asMols=True, sanitizeFrags=False)

    r_unmapped_counter: Counter[str] = Counter()
    p_unmapped_counter: Counter[str] = Counter()
    r_tags: list[tuple[Chem.Mol, str | None]] = []
    p_tags: list[tuple[Chem.Mol, str | None]] = []

    for f in r_frags:
        if all(a.GetAtomMapNum() == 0 for a in f.GetAtoms()):
            csmi = _canonical_unmapped_frag(f)
            if csmi in SPECTATOR_COUNTERIONS:
                r_unmapped_counter[csmi] += 1
                r_tags.append((f, csmi))
                continue
        r_tags.append((f, None))

    for f in p_frags:
        if all(a.GetAtomMapNum() == 0 for a in f.GetAtoms()):
            csmi = _canonical_unmapped_frag(f)
            if csmi in SPECTATOR_COUNTERIONS:
                p_unmapped_counter[csmi] += 1
                p_tags.append((f, csmi))
                continue
        p_tags.append((f, None))

    common = {k: min(r_unmapped_counter[k], p_unmapped_counter[k]) for k in r_unmapped_counter}
    if not any(common.values()):
        return rct_smiles, prd_smiles

    def _keep(tags: list[tuple[Chem.Mol, str | None]]) -> str:
        drop_budget = dict(common)
        kept: list[str] = []
        for f, key in tags:
            if key is not None and drop_budget.get(key, 0) > 0:
                drop_budget[key] -= 1
                continue
            kept.append(Chem.MolToSmiles(f, isomericSmiles=True, canonical=False))
        return ".".join(kept)

    return _keep(r_tags), _keep(p_tags)


def _has_transition_metal(mol: Chem.Mol) -> bool:
    return any(int(a.GetAtomicNum()) in TRANSITION_METAL_Z for a in mol.GetAtoms())


def _non_mapped_h_on_heavy(atom: Chem.Atom) -> int:
    """Count implicit Hs plus any unmapped explicit H neighbors on a heavy atom."""
    impl = int(atom.GetTotalNumHs(includeNeighbors=False))
    unmapped_expl = sum(
        1
        for nb in atom.GetNeighbors()
        if nb.GetAtomicNum() == 1 and nb.GetAtomMapNum() <= 0
    )
    return impl + unmapped_expl


def _heavy_atom_signature(mol: Chem.Mol) -> Counter[tuple[int, int]]:
    return Counter(
        (int(a.GetAtomicNum()), int(a.GetIsotope()))
        for a in mol.GetAtoms()
        if a.GetAtomicNum() != 1
    )


def _total_h_count(mol: Chem.Mol) -> int:
    return sum(
        (1 if a.GetAtomicNum() == 1 else int(a.GetTotalNumHs(includeNeighbors=False)))
        for a in mol.GetAtoms()
    )


def _total_charge(mol: Chem.Mol) -> int:
    return sum(int(a.GetFormalCharge()) for a in mol.GetAtoms())


def _fold_unmapped_explicit_hs(mol: Chem.Mol) -> Chem.Mol:
    """Fold unmapped explicit Hs bonded to heavy atoms back into implicit counts."""
    rw = Chem.RWMol(mol)
    remove_idxs: list[int] = []
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetAtomMapNum() <= 0 and atom.GetDegree() == 1:
            nbr = atom.GetNeighbors()[0]
            if nbr.GetAtomicNum() != 1:
                remove_idxs.append(atom.GetIdx())
    if not remove_idxs:
        return mol
    # Increment explicit/implicit H count on heavy neighbors via RemoveHs-like update
    for idx in sorted(remove_idxs, reverse=True):
        h_atom = rw.GetAtomWithIdx(idx)
        nbr = h_atom.GetNeighbors()[0]
        nbr_idx = nbr.GetIdx()
        iso_h = h_atom.GetIsotope()
        if iso_h != 0:
            continue
        cur_expl = int(rw.GetAtomWithIdx(nbr_idx).GetNumExplicitHs())
        rw.RemoveAtom(idx)
        # Adjust nbr index if shifted
        new_nbr_idx = nbr_idx - 1 if idx < nbr_idx else nbr_idx
        a_nbr = rw.GetAtomWithIdx(new_nbr_idx)
        a_nbr.SetNumExplicitHs(cur_expl + 1)
    out, _ = sanitize_reconstructed_mol(rw)
    return out


def _attach_explicit_h(rw: Chem.RWMol, heavy_idx: int, map_num: int) -> None:
    """Detach 1 implicit/explicit H from ``heavy_idx`` and bond explicit ``[H:map_num]``."""
    h_parent = rw.GetAtomWithIdx(heavy_idx)
    cur_expl = int(h_parent.GetNumExplicitHs())
    if cur_expl > 0:
        h_parent.SetNumExplicitHs(cur_expl - 1)
    h_parent.SetNoImplicit(True)
    h_new = Chem.Atom(1)
    h_new.SetAtomMapNum(map_num)
    h_new.SetNoImplicit(True)
    h_idx = rw.AddAtom(h_new)
    rw.AddBond(heavy_idx, h_idx, Chem.BondType.SINGLE)


def _find_unmapped_or_orphan_standalone_hs(
    r_mol: Chem.Mol,
    p_mol: Chem.Mol,
) -> tuple[list[int], list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """Return unmapped standalone H indices and orphan mapped H (idx, map) pairs.

    Orphan mapped hydrogens include both standalone ions (e.g. ``[H+:13]``) and
    hydrogens bonded to another hydrogen (e.g. ``[H:15][H:16]`` formed from ``[H-:15]``).
    """
    r_maps = {a.GetAtomMapNum() for a in r_mol.GetAtoms() if a.GetAtomMapNum() > 0}
    p_maps = {a.GetAtomMapNum() for a in p_mol.GetAtoms() if a.GetAtomMapNum() > 0}

    unmapped_r = [
        a.GetIdx()
        for a in r_mol.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetDegree() == 0 and a.GetAtomMapNum() <= 0
    ]
    unmapped_p = [
        a.GetIdx()
        for a in p_mol.GetAtoms()
        if a.GetAtomicNum() == 1 and a.GetDegree() == 0 and a.GetAtomMapNum() <= 0
    ]
    orphan_r = [
        (a.GetIdx(), a.GetAtomMapNum())
        for a in r_mol.GetAtoms()
        if a.GetAtomicNum() == 1
        and a.GetAtomMapNum() > 0
        and a.GetAtomMapNum() not in p_maps
    ]
    orphan_p = [
        (a.GetIdx(), a.GetAtomMapNum())
        for a in p_mol.GetAtoms()
        if a.GetAtomicNum() == 1
        and a.GetAtomMapNum() > 0
        and a.GetAtomMapNum() not in r_maps
    ]
    return unmapped_r, unmapped_p, orphan_r, orphan_p


def materialize_reacting_hydrogens(
    r_mol_in: Chem.Mol,
    p_mol_in: Chem.Mol,
) -> tuple[Chem.Mol, Chem.Mol]:
    """Ensure every proton/hydride transferred or ionized has matching explicit [H:map]."""
    r_mol = _fold_unmapped_explicit_hs(r_mol_in)
    p_mol = _fold_unmapped_explicit_hs(p_mol_in)

    r_rw = Chem.RWMol(r_mol)
    p_rw = Chem.RWMol(p_mol)

    r_heavy_idx = {
        a.GetAtomMapNum(): a.GetIdx()
        for a in r_rw.GetAtoms()
        if a.GetAtomMapNum() > 0 and a.GetAtomicNum() != 1
    }
    p_heavy_idx = {
        a.GetAtomMapNum(): a.GetIdx()
        for a in p_rw.GetAtoms()
        if a.GetAtomMapNum() > 0 and a.GetAtomicNum() != 1
    }

    existing_maps = {
        a.GetAtomMapNum()
        for a in list(r_rw.GetAtoms()) + list(p_rw.GetAtoms())
        if a.GetAtomMapNum() > 0
    }
    next_map = (max(existing_maps) + 1) if existing_maps else 1

    unmapped_r, unmapped_p, orphan_r, orphan_p = _find_unmapped_or_orphan_standalone_hs(
        r_rw, p_rw
    )

    # First, make sure every heavy atom with changing H count uses explicit NumExplicitHs
    # (instead of implicit Hs) so _attach_explicit_h decrements cleanly.
    r_h_avail: dict[int, int] = {}
    p_h_avail: dict[int, int] = {}
    for m, ri in r_heavy_idx.items():
        if m not in p_heavy_idx:
            continue
        pi = p_heavy_idx[m]
        ra = r_rw.GetAtomWithIdx(ri)
        pa = p_rw.GetAtomWithIdx(pi)
        rh = int(ra.GetTotalNumHs(includeNeighbors=False))
        ph = int(pa.GetTotalNumHs(includeNeighbors=False))
        r_h_avail[m] = rh
        p_h_avail[m] = ph

    donors: list[int] = []  # heavy maps that lost H (rh > ph)
    acceptors: list[int] = []  # heavy maps that gained H (ph > rh)
    for m in sorted(r_h_avail.keys()):
        diff = p_h_avail[m] - r_h_avail[m]
        if diff < 0:
            donors.extend([m] * (-diff))
        elif diff > 0:
            acceptors.extend([m] * diff)

    # Prepare heavy atoms involved in H changes so NumExplicitHs holds their exact implicit H count
    for m in set(donors) | set(acceptors):
        ra = r_rw.GetAtomWithIdx(r_heavy_idx[m])
        pa = p_rw.GetAtomWithIdx(p_heavy_idx[m])
        ra.SetNumExplicitHs(int(ra.GetTotalNumHs(includeNeighbors=False)))
        ra.SetNoImplicit(True)
        pa.SetNumExplicitHs(int(pa.GetTotalNumHs(includeNeighbors=False)))
        pa.SetNoImplicit(True)

    # 1. Pair orphan mapped standalone H in reactants (e.g. [H+:k]) -> acceptor in products
    for r_idx, k_map in orphan_r:
        if acceptors:
            acc = acceptors.pop(0)
            _attach_explicit_h(p_rw, p_heavy_idx[acc], k_map)

    # 2. Pair unmapped standalone H in reactants (e.g. [H+]) -> acceptor in products
    for r_idx in unmapped_r:
        if acceptors:
            acc = acceptors.pop(0)
            k_map = next_map
            next_map += 1
            r_rw.GetAtomWithIdx(r_idx).SetAtomMapNum(k_map)
            _attach_explicit_h(p_rw, p_heavy_idx[acc], k_map)

    # 3. Pair donor in reactants -> orphan mapped standalone H in products (e.g. [H+:13])
    for p_idx, k_map in orphan_p:
        if donors:
            don = donors.pop(0)
            _attach_explicit_h(r_rw, r_heavy_idx[don], k_map)

    # 4. Pair donor in reactants -> unmapped standalone H in products
    for p_idx in unmapped_p:
        if donors:
            don = donors.pop(0)
            k_map = next_map
            next_map += 1
            p_rw.GetAtomWithIdx(p_idx).SetAtomMapNum(k_map)
            _attach_explicit_h(r_rw, r_heavy_idx[don], k_map)

    # 5. Pair remaining donors with remaining acceptors (proton transfer / tautomerism)
    while donors and acceptors:
        don = donors.pop(0)
        acc = acceptors.pop(0)
        k_map = next_map
        next_map += 1
        _attach_explicit_h(r_rw, r_heavy_idx[don], k_map)
        _attach_explicit_h(p_rw, p_heavy_idx[acc], k_map)

    r_out, _ = sanitize_reconstructed_mol(r_rw)
    p_out, _ = sanitize_reconstructed_mol(p_rw)
    return r_out, p_out


def _aromatic_bond_components(mol: Chem.Mol) -> list[set[tuple[int, int]]]:
    """Return connected components of aromatic bonds keyed by atom-map pairs."""
    adj: dict[int, set[int]] = defaultdict(set)
    arom_edges: set[tuple[int, int]] = set()
    for b in mol.GetBonds():
        if b.GetIsAromatic():
            u = b.GetBeginAtom().GetAtomMapNum()
            v = b.GetEndAtom().GetAtomMapNum()
            if u > 0 and v > 0:
                e = canonical_edge(u, v)
                arom_edges.add(e)
                adj[u].add(v)
                adj[v].add(u)
    visited: set[int] = set()
    comps: list[set[tuple[int, int]]] = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        stack = [start]
        nodes: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            nodes.add(cur)
            stack.extend(adj[cur] - visited)
        comp_edges = {e for e in arom_edges if e[0] in nodes and e[1] in nodes}
        if comp_edges:
            comps.append(comp_edges)
    return comps


def _kekule_variants_for_mol(mol: Chem.Mol, max_variants: int = 16) -> list[dict[tuple[int, int], int]]:
    """Enumerate up to ``max_variants`` Kekule bond-order maps for ``mol``."""
    variants: list[dict[tuple[int, int], int]] = []
    seen: set[tuple[tuple[tuple[int, int], int], ...]] = set()

    def _extract_bo(m: Chem.Mol) -> dict[tuple[int, int], int]:
        out: dict[tuple[int, int], int] = {}
        for b in m.GetBonds():
            u = b.GetBeginAtom().GetAtomMapNum()
            v = b.GetEndAtom().GetAtomMapNum()
            if u > 0 and v > 0:
                out[canonical_edge(u, v)] = max(1, int(round(float(b.GetBondTypeAsDouble()))))
        return out

    kek_base, _ = make_kekule_working_copy(mol)
    base_bo = _extract_bo(kek_base)
    sig0 = tuple(sorted(base_bo.items()))
    seen.add(sig0)
    variants.append(base_bo)

    try:
        sup = Chem.ResonanceMolSupplier(
            mol, Chem.ResonanceFlags.KEKULE_ALL, maxStructs=max_variants
        )
        for idx in range(min(len(sup), max_variants)):
            rm = sup[idx]
            if rm is None:
                continue
            bo = _extract_bo(rm)
            sig = tuple(sorted(bo.items()))
            if sig not in seen:
                seen.add(sig)
                variants.append(bo)
    except Exception:
        pass
    return variants


def _aligned_product_bond_maps(
    r_mol: Chem.Mol,
    p_mol: Chem.Mol,
    g_r: LewisGraph,
    g_p: LewisGraph,
    top_k: int = 4,
) -> list[dict[tuple[int, int], int]]:
    """Return top-k Kekule bond maps for ``g_p`` aligned to fixed ``g_r.bonds``.

    Never mutates ``g_r.bonds`` so downstream ``validate_step(r_smi)`` sees the
    exact same canonical Kekule structure used during inference.
    """
    r_comps = _aromatic_bond_components(r_mol)
    p_comps = _aromatic_bond_components(p_mol)
    p_comp_set = {frozenset(c) for c in p_comps}
    r_comp_set = {frozenset(c) for c in r_comps}

    unchanged_edges: dict[tuple[int, int], int] = {}
    for comp in r_comps:
        if frozenset(comp) in p_comp_set:
            nodes = {m for e in comp for m in e}
            same_state = all(
                m in g_r.atoms
                and m in g_p.atoms
                and g_r.atoms[m].formal_charge == g_p.atoms[m].formal_charge
                and g_r.atoms[m].implicit_hs == g_p.atoms[m].implicit_hs
                for m in nodes
            )
            if same_state:
                for e in comp:
                    if e in g_r.bonds:
                        unchanged_edges[e] = g_r.bonds[e]

    changed_p = any(frozenset(c) not in r_comp_set for c in p_comps)
    if not changed_p:
        base = dict(g_p.bonds)
        base.update(unchanged_edges)
        return [base]

    p_vars = _kekule_variants_for_mol(p_mol, 16)
    scored: list[tuple[int, dict[tuple[int, int], int]]] = []
    seen_sigs: set[tuple[tuple[tuple[int, int], int], ...]] = set()
    for pv in p_vars:
        pv_fixed = dict(pv)
        pv_fixed.update(unchanged_edges)
        sig = tuple(sorted(pv_fixed.items()))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        all_e = set(g_r.bonds.keys()) | set(pv_fixed.keys())
        cost = sum(abs(g_r.bonds.get(e, 0) - pv_fixed.get(e, 0)) for e in all_e)
        scored.append((cost, pv_fixed))

    scored.sort(key=lambda item: item[0])
    return [bm for _, bm in scored[:top_k]] if scored else [dict(g_p.bonds)]


def _solve_polar_arrows(
    g_r: LewisGraph,
    g_p: LewisGraph,
    step_index: int,
) -> list[ArrowSpec] | None:
    """Bounded exact DFS solver decomposing Delta-B + Delta-LP into 2e curved arrows."""
    all_edges = sorted(set(g_r.bonds.keys()) | set(g_p.bonds.keys()))
    broken: list[tuple[int, int]] = []
    formed: list[tuple[int, int]] = []
    for e in all_edges:
        diff = g_p.bonds.get(e, 0) - g_r.bonds.get(e, 0)
        if diff < 0:
            broken.extend([e] * (-diff))
        elif diff > 0:
            formed.extend([e] * diff)

    if len(broken) + len(formed) > 16:
        return None  # Too large for single elementary polar step

    lp_donors: Counter[int] = Counter()
    lp_acceptors: Counter[int] = Counter()
    for m, ra in g_r.atoms.items():
        pa = g_p.atoms.get(m)
        if pa is None:
            return None
        d_lp = pa.total_lp - ra.total_lp
        if d_lp < 0:
            lp_donors[m] = -d_lp
        elif d_lp > 0:
            lp_acceptors[m] = d_lp

    if sum(lp_donors.values()) != sum(lp_acceptors.values()) + (len(broken) - len(formed)) * 0:
        pass
    # Electron-pair count check: each arrow uses 1 LP donor or 1 broken bond,
    # and produces 1 LP acceptor or 1 formed bond.
    if len(broken) + sum(lp_donors.values()) != len(formed) + sum(lp_acceptors.values()):
        return None
    if len(broken) + sum(lp_donors.values()) == 0:
        return None

    # Check available_lp before generating moves
    for u, need in lp_donors.items():
        if g_r.atoms[u].available_lp < need:
            return None

    # Target formal charges for fast pruning
    target_dq = {
        m: g_p.atoms[m].formal_charge - g_r.atoms[m].formal_charge
        for m in g_r.atoms
    }

    # Build indexed counts
    broken_cnt = Counter(broken)
    formed_cnt = Counter(formed)
    node_visits = 0
    max_visits = 5000

    def _arr_sig(arr: ArrowSpec) -> tuple:
        s_k = (arr.source.kind, arr.source.atom if arr.source.kind != "bond" else canonical_edge(*arr.source.bond))  # type: ignore[arg-type]
        t_k = (arr.target.kind, arr.target.atom if arr.target.kind != "bond" else canonical_edge(*arr.target.bond))  # type: ignore[arg-type]
        return (arr.kind, s_k, t_k, arr.forming_bond_pivot)

    def _dfs(
        b_rem: Counter[tuple[int, int]],
        f_rem: Counter[tuple[int, int]],
        lpd_rem: Counter[int],
        lpa_rem: Counter[int],
        cur_dq: dict[int, int],
        acc_arrows: list[ArrowSpec],
        used_sigs: set[tuple],
    ) -> list[ArrowSpec] | None:
        nonlocal node_visits
        node_visits += 1
        if node_visits > max_visits:
            return None

        total_left = sum(b_rem.values()) + sum(lpd_rem.values())
        if total_left == 0:
            if any(cur_dq.get(m, 0) != target_dq[m] for m in target_dq):
                return None
            out = replay_arrows(g_r, acc_arrows, step_index)
            if out.success:
                return list(acc_arrows)
            return None

        # Priority 1: Consume lone-pair donors (must connect to a formed edge incident to u)
        if sum(lpd_rem.values()) > 0:
            u = next(m for m, c in sorted(lpd_rem.items()) if c > 0)
            cand_edges = sorted(
                (e for e, c in f_rem.items() if c > 0 and u in e),
                key=lambda e: (
                    0 if g_r.atoms[e[1] if e[0] == u else e[0]].atomic_num == 1 else 1,
                    e,
                ),
            )
            for e in cand_edges:
                v = e[1] if e[0] == u else e[0]
                if g_r.bond_order(u, v) == 0:
                    tgt = EndpointRef(kind="atom", atom=v)
                else:
                    tgt = EndpointRef(kind="bond", bond=(u, v))
                arr = ArrowSpec(
                    id=f"a{len(acc_arrows) + 1}",
                    kind="curved_2e",
                    source=EndpointRef(kind="lone_pair", atom=u),
                    target=tgt,
                )
                sig = _arr_sig(arr)
                if sig in used_sigs:
                    continue
                lpd_rem[u] -= 1
                f_rem[e] -= 1
                cur_dq[u] = cur_dq.get(u, 0) + 1
                cur_dq[v] = cur_dq.get(v, 0) - 1
                res = _dfs(b_rem, f_rem, lpd_rem, lpa_rem, cur_dq, [*acc_arrows, arr], used_sigs | {sig})
                if res is not None:
                    return res
                cur_dq[u] -= 1
                cur_dq[v] += 1
                f_rem[e] += 1
                lpd_rem[u] += 1
            return None

        # Priority 2: Satisfy lone-pair acceptors (must receive a broken bond incident to w)
        if sum(lpa_rem.values()) > 0:
            w = next(m for m, c in sorted(lpa_rem.items()) if c > 0)
            cand_edges = sorted(
                (e for e, c in b_rem.items() if c > 0 and w in e),
                key=lambda e: (0 if g_p.bond_order(*e) == 0 else 1, e),
            )
            for e in cand_edges:
                other = e[1] if e[0] == w else e[0]
                arr = ArrowSpec(
                    id=f"a{len(acc_arrows) + 1}",
                    kind="curved_2e",
                    source=EndpointRef(kind="bond", bond=e),
                    target=EndpointRef(kind="atom", atom=w),
                )
                sig = _arr_sig(arr)
                if sig in used_sigs:
                    continue
                b_rem[e] -= 1
                lpa_rem[w] -= 1
                cur_dq[other] = cur_dq.get(other, 0) + 1
                cur_dq[w] = cur_dq.get(w, 0) - 1
                res = _dfs(b_rem, f_rem, lpd_rem, lpa_rem, cur_dq, [*acc_arrows, arr], used_sigs | {sig})
                if res is not None:
                    return res
                cur_dq[other] -= 1
                cur_dq[w] += 1
                lpa_rem[w] += 1
                b_rem[e] += 1
            return None

        # Priority 3: Pair remaining broken bonds with adjacent formed bonds (sharing 1 pivot)
        s_edge = next(e for e, c in sorted(b_rem.items()) if c > 0)
        su, sv = s_edge
        cand_formed = [
            fe
            for fe, c in sorted(f_rem.items())
            if c > 0 and len({su, sv} & {fe[0], fe[1]}) == 1
        ]
        for f_edge in cand_formed:
            pivot = next(iter({su, sv} & {f_edge[0], f_edge[1]}))
            s_other = sv if pivot == su else su
            t_other = f_edge[1] if pivot == f_edge[0] else f_edge[0]

            # When a heteronuclear multiple bond (e.g. C=O) attacks a heavy atom via the
            # heteroatom pivot (e.g. O:24 in Smiles rearrangement C002 Step 4), prefer
            # explicit heteroatom lone-pair attack (C=O -> O + O(LP) -> target) so the
            # attacking heteroatom's lone-pair origin is visually unmistakable.
            used_lp_piv = sum(
                1 for a in acc_arrows if a.source.kind == "lone_pair" and a.source.atom == pivot
            )
            if (
                g_r.bond_order(*f_edge) == 0
                and g_r.bond_order(*s_edge) >= 2
                and g_r.atoms[pivot].atomic_num != 6
                and g_r.atoms[t_other].atomic_num != 1
                and g_r.atoms[pivot].available_lp > used_lp_piv
            ):
                arr_pi = ArrowSpec(
                    id=f"a{len(acc_arrows) + 1}",
                    kind="curved_2e",
                    source=EndpointRef(kind="bond", bond=s_edge),
                    target=EndpointRef(kind="atom", atom=pivot),
                )
                arr_lp = ArrowSpec(
                    id=f"a{len(acc_arrows) + 2}",
                    kind="curved_2e",
                    source=EndpointRef(kind="lone_pair", atom=pivot),
                    target=EndpointRef(kind="atom", atom=t_other),
                )
                sig_pi = _arr_sig(arr_pi)
                sig_lp = _arr_sig(arr_lp)
                if sig_pi not in used_sigs and sig_lp not in used_sigs:
                    b_rem[s_edge] -= 1
                    f_rem[f_edge] -= 1
                    cur_dq[s_other] = cur_dq.get(s_other, 0) + 1
                    cur_dq[t_other] = cur_dq.get(t_other, 0) - 1
                    res = _dfs(
                        b_rem,
                        f_rem,
                        lpd_rem,
                        lpa_rem,
                        cur_dq,
                        [*acc_arrows, arr_pi, arr_lp],
                        used_sigs | {sig_pi, sig_lp},
                    )
                    if res is not None:
                        return res
                    cur_dq[s_other] -= 1
                    cur_dq[t_other] += 1
                    f_rem[f_edge] += 1
                    b_rem[s_edge] += 1

            if g_r.bond_order(*f_edge) > 0:
                tgt = EndpointRef(kind="bond", bond=f_edge)
                piv_arg = None
            else:
                tgt = EndpointRef(kind="atom", atom=t_other)
                piv_arg = pivot
            arr = ArrowSpec(
                id=f"a{len(acc_arrows) + 1}",
                kind="curved_2e",
                source=EndpointRef(kind="bond", bond=s_edge),
                target=tgt,
                forming_bond_pivot=piv_arg,
            )
            sig = _arr_sig(arr)
            if sig in used_sigs:
                continue
            b_rem[s_edge] -= 1
            f_rem[f_edge] -= 1
            cur_dq[s_other] = cur_dq.get(s_other, 0) + 1
            cur_dq[t_other] = cur_dq.get(t_other, 0) - 1
            res = _dfs(b_rem, f_rem, lpd_rem, lpa_rem, cur_dq, [*acc_arrows, arr], used_sigs | {sig})
            if res is not None:
                return res
            cur_dq[s_other] -= 1
            cur_dq[t_other] += 1
            f_rem[f_edge] += 1
            b_rem[s_edge] += 1

        return None

    return _dfs(broken_cnt, formed_cnt, lp_donors, lp_acceptors, defaultdict(int), [], set())


def _solve_radical_arrows(
    g_r: LewisGraph,
    g_p: LewisGraph,
    step_index: int,
) -> list[ArrowSpec] | None:
    """Bounded exact solver decomposing homolytic bond/radical changes into 1e fishhooks."""
    all_edges = sorted(set(g_r.bonds.keys()) | set(g_p.bonds.keys()))
    broken: list[tuple[int, int]] = []
    formed: list[tuple[int, int]] = []
    for e in all_edges:
        diff = g_p.bonds.get(e, 0) - g_r.bonds.get(e, 0)
        if diff < 0:
            broken.extend([e] * (-diff))
        elif diff > 0:
            formed.extend([e] * diff)

    if len(broken) + len(formed) > 8:
        return None
    # Formal charges & lone pairs should stay invariant in pure homolytic steps
    for m, ra in g_r.atoms.items():
        pa = g_p.atoms.get(m)
        if pa is None or pa.formal_charge != ra.formal_charge or pa.total_lp != ra.total_lp:
            return None

    rad_donors: Counter[int] = Counter()
    rad_acceptors: Counter[int] = Counter()
    for m, ra in g_r.atoms.items():
        d_rad = g_p.atoms[m].radical_electrons - ra.radical_electrons
        if d_rad < 0:
            rad_donors[m] = -d_rad
        elif d_rad > 0:
            rad_acceptors[m] = d_rad

    # Each broken bond emits 2 half-arrows; each radical donor emits 1 half-arrow.
    # Each formed bond absorbs 2 half-arrows (1 per endpoint); each radical acceptor absorbs 1.
    if 2 * len(broken) + sum(rad_donors.values()) != 2 * len(formed) + sum(rad_acceptors.values()):
        return None
    if len(broken) + sum(rad_donors.values()) == 0:
        return None

    # Every formed edge needs 1 electron from endpoint u and 1 electron from endpoint v
    formed_slots: Counter[tuple[tuple[int, int], int]] = Counter()
    for e in formed:
        formed_slots[(e, e[0])] += 1
        formed_slots[(e, e[1])] += 1

    # Emit 1e arrows from each broken edge (u, v) -> either rad_acceptor(u/v) or formed_slot((e', u/v))
    # and from each rad_donor(u) -> formed_slot((e', u))
    arrows: list[ArrowSpec] = []
    slots_rem = Counter(formed_slots)
    acc_rem = Counter(rad_acceptors)

    for u, cnt in sorted(rad_donors.items()):
        for _ in range(cnt):
            cand = [k for k, c in sorted(slots_rem.items()) if c > 0 and k[1] == u]
            if not cand:
                return None
            slot = cand[0]
            slots_rem[slot] -= 1
            arrows.append(
                ArrowSpec(
                    id=f"a{len(arrows) + 1}",
                    kind="fishhook_1e",
                    source=EndpointRef(kind="radical", atom=u),
                    target=EndpointRef(kind="bond", bond=slot[0]),
                )
            )

    for e in broken:
        for end_atom in e:
            if acc_rem.get(end_atom, 0) > 0:
                acc_rem[end_atom] -= 1
                arrows.append(
                    ArrowSpec(
                        id=f"a{len(arrows) + 1}",
                        kind="fishhook_1e",
                        source=EndpointRef(kind="bond", bond=e),
                        target=EndpointRef(kind="atom", atom=end_atom),
                    )
                )
            else:
                cand = [k for k, c in sorted(slots_rem.items()) if c > 0 and k[1] == end_atom]
                if not cand:
                    return None
                slot = cand[0]
                slots_rem[slot] -= 1
                arrows.append(
                    ArrowSpec(
                        id=f"a{len(arrows) + 1}",
                        kind="fishhook_1e",
                        source=EndpointRef(kind="bond", bond=e),
                        target=EndpointRef(kind="bond", bond=slot[0]),
                        forming_bond_pivot=end_atom,
                    )
                )

    if any(c != 0 for c in slots_rem.values()) or any(c != 0 for c in acc_rem.values()):
        return None

    out = replay_arrows(g_r, arrows, step_index)
    return arrows if out.success else None


def infer_arrows_from_mapped_rxn(
    mapped_rxn: str,
    *,
    step_index: int = 1,
    title: str = "",
    conditions: str = "",
) -> InferenceResult:
    """Convert an atom-mapped elementary reaction SMILES into a verified StepSpec."""
    if ">>" not in mapped_rxn:
        return InferenceResult(status="EXTERNAL_DATA_UNBALANCED", reason="Missing '>>' separator.")
    raw_rct, raw_prd = mapped_rxn.split(">>", 1)

    try:
        rct_clean, prd_clean = _strip_identical_unmapped_spectators(raw_rct, raw_prd)
        r_mol, _ = parse_mapped_mol(rct_clean)
        p_mol, _ = parse_mapped_mol(prd_clean)
    except SmilesParseError as exc:
        return InferenceResult(status="EXTERNAL_DATA_UNBALANCED", reason=f"SMILES parse error: {exc}")

    if _has_transition_metal(r_mol) or _has_transition_metal(p_mol):
        return InferenceResult(
            status="TRANSITION_METAL_PHASE3",
            reason="Contains d-block transition metal (deferred to Phase 3 Tier 3).",
        )

    # Check heavy atom mapping completeness
    r_unmapped_heavy = [
        a.GetSymbol()
        for a in r_mol.GetAtoms()
        if a.GetAtomicNum() != 1 and a.GetAtomMapNum() <= 0
    ]
    p_unmapped_heavy = [
        a.GetSymbol()
        for a in p_mol.GetAtoms()
        if a.GetAtomicNum() != 1 and a.GetAtomMapNum() <= 0
    ]
    if r_unmapped_heavy or p_unmapped_heavy:
        return InferenceResult(
            status="EXTERNAL_MAPPING_INCOMPLETE",
            reason=(
                f"Unmapped heavy atoms present (reactants={r_unmapped_heavy}, "
                f"products={p_unmapped_heavy})."
            ),
        )

    # Check heavy-atom & mapped-atom conservation
    r_heavy_sig = _heavy_atom_signature(r_mol)
    p_heavy_sig = _heavy_atom_signature(p_mol)
    if r_heavy_sig != p_heavy_sig:
        return InferenceResult(
            status="EXTERNAL_DATA_UNBALANCED",
            reason=f"Heavy atom imbalance: reactants={dict(r_heavy_sig)} vs products={dict(p_heavy_sig)}.",
        )

    r_heavy_maps = {
        a.GetAtomMapNum(): (a.GetAtomicNum(), a.GetIsotope())
        for a in r_mol.GetAtoms()
        if a.GetAtomicNum() != 1
    }
    p_heavy_maps = {
        a.GetAtomMapNum(): (a.GetAtomicNum(), a.GetIsotope())
        for a in p_mol.GetAtoms()
        if a.GetAtomicNum() != 1
    }
    if r_heavy_maps != p_heavy_maps:
        return InferenceResult(
            status="EXTERNAL_DATA_UNBALANCED",
            reason="Mapped heavy atoms do not match 1:1 between reactants and products.",
        )

    # Check H and charge conservation
    delta_h = _total_h_count(p_mol) - _total_h_count(r_mol)
    delta_q = _total_charge(p_mol) - _total_charge(r_mol)
    if delta_h != 0 or delta_q != 0:
        return InferenceResult(
            status="EXTERNAL_DATA_UNBALANCED",
            reason=f"Stoichiometric imbalance in source reaction (delta_H={delta_h:+d}, delta_Q={delta_q:+d}).",
            details={"delta_h": delta_h, "delta_q": delta_q},
        )

    # Materialize reacting implicit hydrogens into matching explicit [H:map]
    r_mat, p_mat = materialize_reacting_hydrogens(r_mol, p_mol)
    r_smi = Chem.MolToSmiles(r_mat, isomericSmiles=True, canonical=False)
    p_smi = Chem.MolToSmiles(p_mat, isomericSmiles=True, canonical=False)

    g_r, r_mol_parsed, _ = LewisGraph.from_smiles(r_smi)
    g_p, p_mol_parsed, _ = LewisGraph.from_smiles(p_smi)

    if g_r.unmapped_maps or g_p.unmapped_maps or g_r.duplicate_maps or g_p.duplicate_maps:
        return InferenceResult(
            status="EXTERNAL_MAPPING_INCOMPLETE",
            reason=(
                f"Incomplete/duplicate atom map after H materialization "
                f"(unmapped_r={len(g_r.unmapped_maps)}, unmapped_p={len(g_p.unmapped_maps)}, "
                f"dup_r={g_r.duplicate_maps}, dup_p={g_p.duplicate_maps})."
            ),
        )
    if (
        g_r.invalid_initial_valence_atoms
        or g_p.invalid_initial_valence_atoms
        or g_r.non_integer_electron_atoms
        or g_p.non_integer_electron_atoms
    ):
        return InferenceResult(
            status="EXTERNAL_DATA_UNBALANCED",
            reason="Source structure has invalid valence or odd electron parity.",
        )

    # Detect alkali-metal / dissolving-metal single-electron transfer (Birch / Na(0) -> Na+)
    for m, ra in g_r.atoms.items():
        pa = g_p.atoms.get(m)
        if (
            pa is not None
            and ra.atomic_num in (3, 11, 19)
            and ra.formal_charge != pa.formal_charge
        ):
            return InferenceResult(
                status="SINGLE_ELECTRON_TRANSFER_SET",
                reason="Dissolving alkali-metal single-electron transfer (SET / Birch reduction).",
            )

    candidate_p_maps = _aligned_product_bond_maps(r_mol_parsed, p_mol_parsed, g_r, g_p, top_k=4)

    any_rad_change = any(
        g_r.atoms[m].radical_electrons != g_p.atoms[m].radical_electrons
        for m in g_r.atoms
        if m in g_p.atoms
    )

    arrows: list[ArrowSpec] | None = None
    rxn_class: ReactionClass = "polar"
    for p_bmap in candidate_p_maps:
        g_p_try = g_p.clone()
        g_p_try.bonds = dict(p_bmap)
        if any_rad_change:
            rxn_class = "radical"
            arrows = _solve_radical_arrows(g_r, g_p_try, step_index)
        else:
            arrows = _solve_polar_arrows(g_r, g_p_try, step_index)
            lp_changed = any(
                g_r.atoms[m].total_lp != g_p_try.atoms[m].total_lp
                for m in g_r.atoms
                if m in g_p_try.atoms
            )
            rxn_class = (
                "pericyclic" if (arrows and not lp_changed and len(arrows) >= 3) else "polar"
            )
        if arrows:
            break

    if not arrows:
        return InferenceResult(
            status="INFER_FAILED",
            reason="Could not decompose Delta-B / Delta-LP into a verified elementary arrow sequence.",
        )

    spec = StepSpec(
        step_index=step_index,
        title=title or f"Step {step_index}",
        reaction_class=rxn_class,
        conditions=conditions,
        reactants_smiles=r_smi,
        products_smiles=p_smi,
        arrows=arrows,
    )
    return InferenceResult(status="IN_SCOPE", step_spec=spec)
