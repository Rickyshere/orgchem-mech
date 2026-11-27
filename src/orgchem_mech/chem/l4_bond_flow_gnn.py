"""L4b: Local Bond-Electron Flow Graph Neural Network (Non-LLM, Pure-CPU ONNX Inference).

Supports both v1 (24-dim, 2-input) and v2 (32-dim, 3-input multi-bond + global-context
6-layer ~2.24M-param Residual GNN with asymmetric donor->acceptor heads).

Runtime inference uses `onnxruntime` on CPU (~5–8 ms per reaction, ZERO PyTorch
runtime dependency). Provides:
  1. `predict_bond_flow_matrices(mol)` -> `(break_probs [N,N], form_probs [N,N])`
  2. `compute_atom_reactivity_prior(mol, brk_p, frm_p)` -> per-atom neural reactivity prior
  3. `propose_gnn_elementary_steps(frag_smiles_list)` -> electron-conserving zero-SMARTS
     elementary steps generated directly by applying top predicted ΔBO edits + heterolytic
     charge transfer (`dq_donor=+1, dq_pivot=0, dq_acceptor=-1`) on RDKit RWMol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


ATOM_TYPES = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14)  # 11 + 1 other = 12
NODE_FEAT_DIM = 24
NODE_FEAT_DIM_V2 = 32

_PAULING_EN = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66,
}


def featurize_reactant_graph(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """Build v1 node feature matrix `X [N, 24]` and bond-order adjacency `A [N, N]` (float32)."""
    n = mol.GetNumAtoms()
    x = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    adj = np.eye(n, dtype=np.float32)

    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        if z in ATOM_TYPES:
            x[i, ATOM_TYPES.index(z)] = 1.0
        else:
            x[i, len(ATOM_TYPES)] = 1.0

        q = float(a.GetFormalCharge())
        x[i, 12] = max(-2.0, min(2.0, q)) / 2.0
        x[i, 13] = 1.0 if q > 0 else 0.0
        x[i, 14] = 1.0 if q < 0 else 0.0
        x[i, 15] = min(4.0, float(a.GetDegree())) / 4.0
        x[i, 16] = min(4.0, float(a.GetTotalNumHs(includeNeighbors=True))) / 4.0
        hyb = str(a.GetHybridization())
        x[i, 17] = 1.0 if hyb == "SP" else 0.0
        x[i, 18] = 1.0 if hyb == "SP2" else 0.0
        x[i, 19] = 1.0 if hyb == "SP3" else 0.0
        x[i, 20] = 1.0 if a.GetIsAromatic() else 0.0
        x[i, 21] = 1.0 if a.IsInRing() else 0.0
        x[i, 22] = 1.0 if (a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4))) else 0.0
        x[i, 23] = 1.0 if z in (7, 8, 16, 15, 9, 17, 35, 53) else 0.0

    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        adj[u, v] = bo
        adj[v, u] = bo

    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
    adj_norm = (adj * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]).astype(np.float32)
    return x, adj_norm


def featurize_reactant_graph_v2(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build v2 `(X [N, 32], adj_norm [N, N], adj_pi_norm [N, N])` float32 tensors."""
    n = mol.GetNumAtoms()
    x = np.zeros((n, NODE_FEAT_DIM_V2), dtype=np.float32)
    adj = np.eye(n, dtype=np.float32)
    adj_pi = np.zeros((n, n), dtype=np.float32)

    frags = Chem.GetMolFrags(mol)
    largest_frag = set(max(frags, key=len)) if frags else set(range(n))

    pi_atoms: set[int] = set()
    ewg_carbons: set[int] = set()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        adj[u, v] = bo
        adj[v, u] = bo
        if not b.GetIsAromatic() and bo >= 1.9:
            pi_atoms.add(u)
            pi_atoms.add(v)
            adj_pi[u, v] = bo - 1.0
            adj_pi[v, u] = bo - 1.0
            zu = mol.GetAtomWithIdx(u).GetAtomicNum()
            zv = mol.GetAtomWithIdx(v).GetAtomicNum()
            if zu == 6 and zv in (7, 8, 16):
                ewg_carbons.add(u)
            elif zv == 6 and zu in (7, 8, 16):
                ewg_carbons.add(v)

    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        if z in ATOM_TYPES:
            x[i, ATOM_TYPES.index(z)] = 1.0
        else:
            x[i, len(ATOM_TYPES)] = 1.0

        q = float(a.GetFormalCharge())
        tot_h = int(a.GetTotalNumHs(includeNeighbors=True))
        x[i, 12] = max(-2.0, min(2.0, q)) / 2.0
        x[i, 13] = 1.0 if q > 0 else 0.0
        x[i, 14] = 1.0 if q < 0 else 0.0
        x[i, 15] = min(4.0, float(a.GetDegree())) / 4.0
        x[i, 16] = min(4.0, float(tot_h)) / 4.0
        hyb = str(a.GetHybridization())
        x[i, 17] = 1.0 if hyb == "SP" else 0.0
        x[i, 18] = 1.0 if hyb == "SP2" else 0.0
        x[i, 19] = 1.0 if hyb == "SP3" else 0.0
        x[i, 20] = 1.0 if a.GetIsAromatic() else 0.0
        x[i, 21] = 1.0 if a.IsInRing() else 0.0
        x[i, 22] = 1.0 if (a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4))) else 0.0
        x[i, 23] = 1.0 if z in (7, 8, 16, 15, 9, 17, 35, 53) else 0.0

        has_lp = (z in (7, 8, 15, 16, 9, 17, 35, 53) and q <= 0) or (z == 6 and q < 0)
        x[i, 24] = 1.0 if has_lp else 0.0
        x[i, 25] = 1.0 if i in ewg_carbons else 0.0
        x[i, 26] = 1.0 if i in pi_atoms else 0.0
        is_alpha_ewg = z == 6 and any(nb.GetIdx() in ewg_carbons for nb in a.GetNeighbors())
        x[i, 27] = 1.0 if is_alpha_ewg else 0.0
        is_lg = (z in (17, 35, 53) and a.GetDegree() == 1) or (z in (7, 8, 16) and q > 0)
        x[i, 28] = 1.0 if is_lg else 0.0
        is_acidic_xh = (z in (7, 8, 16, 17, 35, 53) and tot_h > 0) or (is_alpha_ewg and tot_h > 0)
        x[i, 29] = 1.0 if is_acidic_xh else 0.0
        x[i, 30] = (_PAULING_EN.get(z, 2.20) - 2.0) / 2.0
        x[i, 31] = 1.0 if i in largest_frag else 0.0

    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
    adj_norm = (adj * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]).astype(np.float32)

    deg_pi = np.sum(adj_pi, axis=1)
    d_pi_inv = np.where(deg_pi > 0, 1.0 / np.sqrt(np.maximum(deg_pi, 1e-8)), 0.0).astype(np.float32)
    adj_pi_norm = (adj_pi * d_pi_inv[:, None] * d_pi_inv[None, :]).astype(np.float32)
    return x, adj_norm, adj_pi_norm


_ORT_SESSION: Any = None
_ORT_IS_V2 = False
_ORT_LOADED = False


def reload_l4b_onnx_session() -> Any:
    """Force reload of `models/l4b_bond_flow_gnn.onnx` (used after RSI model promotion)."""
    global _ORT_SESSION, _ORT_LOADED, _ORT_IS_V2
    _ORT_SESSION = None
    _ORT_LOADED = False
    _ORT_IS_V2 = False
    return get_l4b_onnx_session()


def get_l4b_onnx_session() -> Any:
    """Lazy-load `models/l4b_bond_flow_gnn.onnx` with pure-CPU `onnxruntime`."""
    global _ORT_SESSION, _ORT_LOADED, _ORT_IS_V2
    if _ORT_LOADED:
        return _ORT_SESSION
    _ORT_LOADED = True
    model_path = Path(__file__).resolve().parents[3] / "models" / "l4b_bond_flow_gnn.onnx"
    if not model_path.exists():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_names = [inp.name for inp in sess.get_inputs()]
        _ORT_IS_V2 = "adj_pi_norm" in input_names
        _ORT_SESSION = sess
    except Exception:
        _ORT_SESSION = None
    return _ORT_SESSION


def predict_bond_flow_matrices(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray] | None:
    """Run L4b ONNX GNN on `mol` -> `(break_probs [N,N], form_probs [N,N])` in [0, 1]."""
    sess = get_l4b_onnx_session()
    if sess is None or mol.GetNumAtoms() < 2 or mol.GetNumAtoms() > 120:
        return None
    try:
        if _ORT_IS_V2:
            x, adj_norm, adj_pi_norm = featurize_reactant_graph_v2(mol)
            outs = sess.run(None, {"node_feats": x, "adj_norm": adj_norm, "adj_pi_norm": adj_pi_norm})
        else:
            x, adj_norm = featurize_reactant_graph(mol)
            outs = sess.run(None, {"node_feats": x, "adj_norm": adj_norm})
        brk_logits, frm_logits = outs[0], outs[1]
        brk_p = 1.0 / (1.0 + np.exp(-np.clip(brk_logits, -20.0, 20.0)))
        frm_p = 1.0 / (1.0 + np.exp(-np.clip(frm_logits, -20.0, 20.0)))
        return brk_p, frm_p
    except Exception:
        return None


def _bond_multiset_by_z(mol: Chem.Mol) -> dict[tuple[int, int, int], int]:
    """Count heavy-atom bonds keyed by `(min_z, max_z, round(bo*2))` for fast transition alignment."""
    counts: dict[tuple[int, int, int], int] = {}
    for b in mol.GetBonds():
        z1 = b.GetBeginAtom().GetAtomicNum()
        z2 = b.GetEndAtom().GetAtomicNum()
        if z1 == 1 or z2 == 1:
            continue
        k = (min(z1, z2), max(z1, z2), int(round(b.GetBondTypeAsDouble() * 2)))
        counts[k] = counts.get(k, 0) + 1
    return counts


def compute_gnn_transition_prior(
    mol_lhs: Chem.Mol,
    brk_p: np.ndarray,
    frm_p: np.ndarray,
    rhs_all_smiles: str,
) -> float:
    """Compute a fast neural policy prior in [-0.5, +1.5] measuring how well a candidate
    elementary transition's changed bond types match L4b GNN's highest-probability ΔBE edits.
    """
    m_rhs = Chem.MolFromSmiles(rhs_all_smiles)
    if m_rhs is None:
        return 0.0
    n = mol_lhs.GetNumAtoms()
    if n < 2 or brk_p.shape[0] != n:
        return 0.0

    lhs_counts = _bond_multiset_by_z(mol_lhs)
    rhs_counts = _bond_multiset_by_z(m_rhs)

    # Identify element-pair signatures of broken and formed bonds
    broken_z_pairs: set[tuple[int, int]] = set()
    formed_z_pairs: set[tuple[int, int]] = set()
    for k in set(lhs_counts.keys()) | set(rhs_counts.keys()):
        dl = lhs_counts.get(k, 0)
        dr = rhs_counts.get(k, 0)
        if dr < dl:
            broken_z_pairs.add((k[0], k[1]))
        elif dr > dl:
            formed_z_pairs.add((k[0], k[1]))

    if not broken_z_pairs and not formed_z_pairs:
        return 0.0

    zs = [mol_lhs.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)]
    existing_pairs: set[tuple[int, int]] = set()
    for b in mol_lhs.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        existing_pairs.add((min(u, v), max(u, v)))

    # Best predicted break probability among matching element pairs
    best_brk = 0.0
    if broken_z_pairs:
        for u, v in existing_pairs:
            zp = (min(zs[u], zs[v]), max(zs[u], zs[v]))
            if zp in broken_z_pairs and brk_p[u, v] > best_brk:
                best_brk = float(brk_p[u, v])

    # Best predicted form probability among matching element pairs
    best_frm = 0.0
    if formed_z_pairs:
        for i in range(n):
            zi = zs[i]
            for j in range(i + 1, n):
                zp = (min(zi, zs[j]), max(zi, zs[j]))
                if zp in formed_z_pairs and frm_p[i, j] > best_frm:
                    best_frm = float(frm_p[i, j])

    terms = []
    if broken_z_pairs:
        terms.append(best_brk)
    if formed_z_pairs:
        terms.append(best_frm)
    if not terms:
        return 0.0
    avg_p = sum(terms) / len(terms)
    # Center around ~0.35 baseline -> maps [0, 1] to [-0.5, +1.1]
    return round((avg_p - 0.35) * 1.65, 4)


def _octet_and_stability_ok(mol: Chem.Mol, init_mol: Chem.Mol) -> bool:
    """Reject octet violations, radicals, and newly created unstabilized sp3 carbanions (e.g. [CH3-])."""
    init_unstab_c_neg = sum(
        1
        for a in init_mol.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetFormalCharge() < 0
    )
    new_unstab_c_neg = 0
    for a in mol.GetAtoms():
        if a.GetNumRadicalElectrons() != 0:
            return False
        z = a.GetAtomicNum()
        if z in (6, 7, 8, 9):
            val = a.GetTotalValence()
            if z == 6 and val > 4:
                return False
            if z == 7 and val > 4:
                return False
            if z == 8 and val > 3:
                return False
            if z == 9 and val > 1:
                return False
        if z == 6 and a.GetFormalCharge() < 0:
            # Allow carbanion only if stabilized (pi-bond, sp/sp2, or alpha to EWG/heteroatom/aromatic)
            is_stab = (
                a.GetHybridization() in (Chem.HybridizationType.SP, Chem.HybridizationType.SP2)
                or a.GetIsAromatic()
                or any(
                    nb.GetAtomicNum() in (7, 8, 15, 16)
                    or nb.GetIsAromatic()
                    or any(
                        b.GetBondTypeAsDouble() >= 1.9 and b.GetOtherAtom(nb).GetAtomicNum() in (7, 8, 16)
                        for b in nb.GetBonds()
                    )
                    for nb in a.GetNeighbors()
                )
            )
            if not is_stab:
                new_unstab_c_neg += 1
    return new_unstab_c_neg <= init_unstab_c_neg


def propose_gnn_elementary_steps(
    frag_smiles_list: list[str],
    *,
    max_proposals: int = 5,
    cached_preds: tuple[Chem.Mol, np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Use L4b ONNX Bond-Electron Flow GNN to propose electron-conserving zero-SMARTS steps.

    Applies the highest-probability predicted bond-break / bond-form / concerted
    2-arrow polar shifts onto RDKit `RWMol` WITH heterolytic formal-charge conservation
    (`dq_donor=+1, dq_pivot=0, dq_acceptor=-1`), sanitizes, verifies octet & charge
    conservation, and returns valid transformed candidates.
    """
    if not frag_smiles_list:
        return []

    with suppress_rdkit_warnings():
        if cached_preds is not None:
            mol, brk_p, frm_p = cached_preds
        else:
            sess = get_l4b_onnx_session()
            if sess is None:
                return []
            rct_all = ".".join(frag_smiles_list)
            mol = Chem.MolFromSmiles(rct_all)
            if mol is None or mol.GetNumAtoms() < 2 or mol.GetNumAtoms() > 90:
                return []
            preds = predict_bond_flow_matrices(mol)
            if preds is None:
                return []
            brk_p, frm_p = preds

        n = mol.GetNumAtoms()
        init_net_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())

        existing: dict[tuple[int, int], float] = {}
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            existing[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

        top_breaks: list[tuple[float, int, int]] = []
        top_forms: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in existing and brk_p[i, j] >= 0.28:
                    top_breaks.append((float(brk_p[i, j]), i, j))
                if frm_p[i, j] >= 0.28 and existing.get((i, j), 0.0) < 3.0:
                    top_forms.append((float(frm_p[i, j]), i, j))

        top_breaks.sort(reverse=True)
        top_forms.sort(reverse=True)

        proposals: list[dict[str, Any]] = []
        seen_smi: set[str] = set()
        in_frags = {
            Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True)
            for s in frag_smiles_list
            if Chem.MolFromSmiles(s) is not None
        }
        in_all_canon = ".".join(sorted(in_frags))

        def _try_apply(
            breaks: list[tuple[int, int]],
            forms: list[tuple[int, int]],
            charge_deltas: dict[int, int],
            prob: float,
            label: str,
        ) -> None:
            rw = Chem.RWMol(mol)
            # Freeze explicit Hs on touched atoms so RDKit does not silently invent/delete hydrogens!
            touched: set[int] = set(charge_deltas.keys())
            for u, v in breaks:
                touched.add(u)
                touched.add(v)
            for u, v in forms:
                touched.add(u)
                touched.add(v)
            for idx in touched:
                a = rw.GetAtomWithIdx(idx)
                a.SetNumExplicitHs(int(a.GetTotalNumHs(includeNeighbors=True)))
                a.SetNoImplicit(True)

            for u, v in breaks:
                b = rw.GetBondBetweenAtoms(u, v)
                if b is None:
                    return
                bt = b.GetBondType()
                if bt == Chem.BondType.TRIPLE:
                    b.SetBondType(Chem.BondType.DOUBLE)
                elif bt == Chem.BondType.DOUBLE:
                    b.SetBondType(Chem.BondType.SINGLE)
                else:
                    rw.RemoveBond(u, v)
            for u, v in forms:
                b = rw.GetBondBetweenAtoms(u, v)
                if b is None:
                    rw.AddBond(u, v, Chem.BondType.SINGLE)
                elif b.GetBondType() == Chem.BondType.SINGLE:
                    b.SetBondType(Chem.BondType.DOUBLE)
                elif b.GetBondType() == Chem.BondType.DOUBLE:
                    b.SetBondType(Chem.BondType.TRIPLE)

            for idx, dq in charge_deltas.items():
                a = rw.GetAtomWithIdx(idx)
                new_q = a.GetFormalCharge() + dq
                if abs(new_q) > 2:
                    return
                a.SetFormalCharge(new_q)

            try:
                pm = rw.GetMol()
                Chem.SanitizeMol(pm)
                if not _octet_and_stability_ok(pm, mol):
                    return
                if sum(a.GetFormalCharge() for a in pm.GetAtoms()) != init_net_q:
                    return
                all_p = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                parts = [p for p in all_p.split(".") if p]
                all_p_sorted = ".".join(sorted(parts))
                if all_p_sorted == in_all_canon or all_p_sorted in seen_smi:
                    return
                changed = [p for p in parts if p not in in_frags]
                if not changed:
                    return
                major = max(
                    changed,
                    key=lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0,
                )
                seen_smi.add(all_p_sorted)
                proposals.append(
                    {
                        "label": label,
                        "prob": round(prob, 4),
                        "major_product_smiles": major,
                        "all_product_smiles": all_p,
                    }
                )
            except Exception:
                return

        # 1. Concerted 2-arrow polar shift: form(a, pivot) + break(pivot, c)
        #    Electron pair flows a -> pivot -> c (dq_a=+1, dq_c=-1) OR reverse (dq_c=+1, dq_a=-1)
        for pf, fi, fj in top_forms[:6]:
            for pb, bi, bj in top_breaks[:6]:
                shared = {fi, fj} & {bi, bj}
                if len(shared) != 1 or (fi, fj) == (bi, bj):
                    continue
                pivot = next(iter(shared))
                a_end = fj if fi == pivot else fi
                c_end = bj if bi == pivot else bi
                p_comb = 0.5 * (pf + pb)
                _try_apply([(bi, bj)], [(fi, fj)], {a_end: +1, c_end: -1}, p_comb, f"gnn_2arrow_{a_end}_{pivot}_{c_end}")
                _try_apply([(bi, bj)], [(fi, fj)], {a_end: -1, c_end: +1}, p_comb, f"gnn_2arrow_rev_{c_end}_{pivot}_{a_end}")

        # 2. Single bond formation (1-arrow Lewis capture / cyclization): dq_i=+1, dq_j=-1 or reverse
        for p, i, j in top_forms[:5]:
            _try_apply([], [(i, j)], {i: +1, j: -1}, p * 0.92, f"gnn_form_{i}_{j}")
            _try_apply([], [(i, j)], {i: -1, j: +1}, p * 0.92, f"gnn_form_rev_{j}_{i}")

        # 3. Single bond break (heterolytic dissociation / leaving group departure)
        for p, i, j in top_breaks[:5]:
            _try_apply([(i, j)], [], {i: +1, j: -1}, p * 0.90, f"gnn_break_{i}_{j}")
            _try_apply([(i, j)], [], {i: -1, j: +1}, p * 0.90, f"gnn_break_rev_{j}_{i}")

        proposals.sort(key=lambda d: d["prob"], reverse=True)
        return proposals[:max_proposals]
