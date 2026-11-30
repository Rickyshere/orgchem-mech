"""L4b v6: Edge-Biased Graph Transformer with Directed Electron-Flow, Atom Δq Head,
Selective Explicit-H, Stereochemistry + Gasteiger Charge Features, FiLM Conditioning,
and Live Value/Stop Dual Head.

ONNX Inputs:
  - node_feats: [N, 40] float32 (36 explicit-H features + chiral R/S + E/Z + Gasteiger q)
  - edge_feats: [N, N, 6] float32 (bond_order, is_pi, same_ring, same_frag, inv_dist, is_5_6_cyc)
  - cond_vec:   [32] float32 (structured reaction conditions)

ONNX Outputs:
  - break_logits:      [N, N] float32 (symmetric bond-break)
  - form_logits:       [N, N] float32 (symmetric bond-form)
  - flow_logits:       [N, N] float32 (DIRECTED electron flow i -> j)
  - dq_logits:         [N, 3] float32 (per-atom charge change: -1, 0, +1)
  - value_stop_logits: [2]    float32 ([v_progress_logit, p_stop_logit])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .l4_explicit_h_gnn import (
    COND_DIM_V4,
    _octet_and_stability_ok_v4,
    build_reactive_explicit_h_mol,
    featurize_explicit_h_graph_v4,
)
from .rdkit_utils import suppress_rdkit_warnings


NODE_FEAT_DIM_V6 = 40
EDGE_FEAT_DIM_V6 = 6
COND_DIM_V6 = COND_DIM_V4


def featurize_graph_transformer_v6(
    mol: Chem.Mol, conditions_text: str = ""
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(X [N, 40], E [N, N, 6], cond_vec [32])` float32 tensors."""
    x36, _, _, cond_vec = featurize_explicit_h_graph_v4(mol, conditions_text)
    n = mol.GetNumAtoms()
    x = np.zeros((n, NODE_FEAT_DIM_V6), dtype=np.float32)
    x[:, :36] = x36

    # 4 new features: chiral CW/CCW, E/Z double-bond atom, Gasteiger partial charge
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    ez_atoms: set[int] = set()
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() != Chem.BondStereo.STEREONONE:
            ez_atoms.add(b.GetBeginAtomIdx())
            ez_atoms.add(b.GetEndAtomIdx())

    for i, a in enumerate(mol.GetAtoms()):
        ct = a.GetChiralTag()
        if ct == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            x[i, 36] = 1.0
        elif ct == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            x[i, 37] = 1.0
        if i in ez_atoms:
            x[i, 38] = 1.0
        try:
            gq = float(a.GetProp("_GasteigerCharge"))
            if not np.isfinite(gq):
                gq = 0.0
        except Exception:
            gq = 0.0
        x[i, 39] = max(-1.0, min(1.0, gq))

    # Pairwise edge features [N, N, 6]
    edge = np.zeros((n, n, EDGE_FEAT_DIM_V6), dtype=np.float32)

    # Fragment membership
    frag_id = np.zeros(n, dtype=np.int32)
    for fi, f_atoms in enumerate(Chem.GetMolFrags(mol)):
        for ai in f_atoms:
            frag_id[ai] = fi
    same_frag = (frag_id[:, None] == frag_id[None, :]).astype(np.float32)
    edge[:, :, 3] = same_frag

    # Topological shortest-path distance matrix
    try:
        dmat = Chem.GetDistanceMatrix(mol)
        valid_d = (dmat > 0) & (dmat < 1000)
        edge[:, :, 4] = np.where(valid_d, 1.0 / (1.0 + np.minimum(dmat, 20.0)), 0.0).astype(np.float32)
        # 5- or 6-membered ring closure distance (4 or 5 bonds apart within same fragment)
        edge[:, :, 5] = ((dmat == 4) | (dmat == 5)).astype(np.float32)
    except Exception:
        pass

    # Ring membership pairs
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        for a1 in ring:
            for a2 in ring:
                if a1 != a2:
                    edge[a1, a2, 2] = 1.0

    # Bond order & pi-bond flags
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        bo_n = min(3.0, bo) / 3.0
        edge[u, v, 0] = bo_n
        edge[v, u, 0] = bo_n
        if not b.GetIsAromatic() and bo >= 1.9:
            edge[u, v, 1] = 1.0
            edge[v, u, 1] = 1.0

    return x, edge, cond_vec


_V6_SESSION: Any = None
_V6_LOADED = False


def reload_l4b_v6_session() -> Any:
    global _V6_SESSION, _V6_LOADED
    _V6_SESSION = None
    _V6_LOADED = False
    return get_l4b_v6_session()


def get_l4b_v6_session() -> Any:
    """Lazy-load `models/l4b_v6_graph_transformer.onnx` via pure-CPU ONNX Runtime."""
    global _V6_SESSION, _V6_LOADED
    if _V6_LOADED:
        return _V6_SESSION
    _V6_LOADED = True
    model_path = Path(__file__).resolve().parents[3] / "models" / "l4b_v6_graph_transformer.onnx"
    if not model_path.exists():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        _V6_SESSION = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception:
        _V6_SESSION = None
    return _V6_SESSION


def predict_v6_all(
    mol_h: Chem.Mol, conditions_text: str = ""
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Run L4b v6 Graph Transformer ONNX ->
    `(brk_p [N,N], frm_p [N,N], flow_p [N,N], dq_probs [N,3], v_progress, p_stop)`.
    """
    sess = get_l4b_v6_session()
    if sess is None or mol_h.GetNumAtoms() < 2 or mol_h.GetNumAtoms() > 110:
        return None
    x, edge, cond_vec = featurize_graph_transformer_v6(mol_h, conditions_text)
    try:
        outs = sess.run(
            None,
            {"node_feats": x, "edge_feats": edge, "cond_vec": cond_vec},
        )
        brk_l, frm_l, flow_l, dq_l, val_l = outs[0], outs[1], outs[2], outs[3], outs[4]
        brk_p = 1.0 / (1.0 + np.exp(-np.clip(brk_l, -20.0, 20.0)))
        frm_p = 1.0 / (1.0 + np.exp(-np.clip(frm_l, -20.0, 20.0)))
        flow_p = 1.0 / (1.0 + np.exp(-np.clip(flow_l, -20.0, 20.0)))
        # Softmax for dq_logits [N, 3] -> indices 0=(-1), 1=(0), 2=(+1)
        dq_shift = dq_l - np.max(dq_l, axis=-1, keepdims=True)
        dq_exp = np.exp(np.clip(dq_shift, -20.0, 20.0))
        dq_probs = dq_exp / np.maximum(np.sum(dq_exp, axis=-1, keepdims=True), 1e-8)
        val_p = 1.0 / (1.0 + np.exp(-np.clip(val_l.reshape(-1), -20.0, 20.0)))
        return brk_p, frm_p, flow_p, dq_probs, float(val_p[0]), float(val_p[1])
    except Exception:
        return None


def propose_v6_directed_steps(
    frag_smiles_list: list[str],
    conditions_text: str = "",
    *,
    max_proposals: int = 6,
    cached_preds: tuple[Chem.Mol, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Decode directed 1/2/3-arrow elementary steps using L4b v6's directed `flow_p`
    and per-atom `dq_probs` (`P(Δq=-1), P(Δq=0), P(Δq=+1)`) to score exact electron-flow direction!
    """
    if not frag_smiles_list:
        return []

    with suppress_rdkit_warnings():
        if cached_preds is not None:
            mol_h, brk_p, frm_p, flow_p, dq_probs, _, _ = cached_preds
        else:
            base_m = Chem.MolFromSmiles(".".join(frag_smiles_list))
            if base_m is None or base_m.GetNumAtoms() < 2 or base_m.GetNumAtoms() > 85:
                return []
            mol_h = build_reactive_explicit_h_mol(base_m, max_total_atoms=92)
            preds = predict_v6_all(mol_h, conditions_text)
            if preds is None:
                return []
            brk_p, frm_p, flow_p, dq_probs, _, _ = preds

        n = mol_h.GetNumAtoms()
        init_net_q = sum(a.GetFormalCharge() for a in mol_h.GetAtoms())

        existing: dict[tuple[int, int], float] = {}
        for b in mol_h.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            existing[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

        top_breaks: list[tuple[float, int, int]] = []
        top_forms: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in existing and brk_p[i, j] >= 0.22:
                    top_breaks.append((float(brk_p[i, j]), i, j))
                if frm_p[i, j] >= 0.22 and existing.get((i, j), 0.0) < 3.0:
                    top_forms.append((float(frm_p[i, j]), i, j))

        top_breaks.sort(reverse=True)
        top_forms.sort(reverse=True)

        in_frags = {
            Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True)
            for s in frag_smiles_list
            if Chem.MolFromSmiles(s) is not None
        }
        in_all_canon = ".".join(sorted(in_frags))
        seen_smi: set[str] = set()
        proposals: list[dict[str, Any]] = []

        def _dir_score(donor: int, acceptor: int, base_p: float) -> float:
            """Combine undirected bond edit prob with directed flow_p & atom Δq head!"""
            f_dir = float(flow_p[donor, acceptor])
            dq_d = float(dq_probs[donor, 2])   # P(Δq_donor = +1)
            dq_a = float(dq_probs[acceptor, 0])  # P(Δq_acceptor = -1)
            return 0.62 * base_p + 0.18 * f_dir + 0.10 * dq_d + 0.10 * dq_a

        def _try_apply(
            breaks: list[tuple[int, int]],
            forms: list[tuple[int, int]],
            charge_deltas: dict[int, int],
            prob: float,
            label: str,
        ) -> None:
            rw = Chem.RWMol(mol_h)
            touched: set[int] = set(charge_deltas.keys())
            for u, v in breaks:
                touched.add(u)
                touched.add(v)
            for u, v in forms:
                touched.add(u)
                touched.add(v)
            for idx in touched:
                a = rw.GetAtomWithIdx(idx)
                a.SetNumExplicitHs(int(a.GetNumImplicitHs() + a.GetNumExplicitHs()))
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
                if not _octet_and_stability_ok_v4(pm, mol_h):
                    return
                if sum(a.GetFormalCharge() for a in pm.GetAtoms()) != init_net_q:
                    return
                pm_clean = Chem.RemoveHs(pm)
                all_p = Chem.MolToSmiles(pm_clean, isomericSmiles=False, canonical=True)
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

        frm_adj: dict[int, list[tuple[int, float]]] = {}
        for p, u, v in top_forms[:10]:
            frm_adj.setdefault(u, []).append((v, p))
            frm_adj.setdefault(v, []).append((u, p))
        brk_adj: dict[int, list[tuple[int, float]]] = {}
        for p, u, v in top_breaks[:10]:
            brk_adj.setdefault(u, []).append((v, p))
            brk_adj.setdefault(v, []).append((u, p))

        # 1. Directed 2-arrow alternating path: form(u_end, pivot) + break(pivot, c)
        for pf, a, b in top_forms[:8]:
            for u_end, pivot in ((a, b), (b, a)):
                for c, pb in brk_adj.get(pivot, []):
                    if c == u_end:
                        continue
                    p2 = 0.5 * (pf + pb)
                    s_fwd = _dir_score(u_end, c, p2)
                    s_rev = _dir_score(c, u_end, p2)
                    _try_apply([(pivot, c)], [(u_end, pivot)], {u_end: +1, c: -1}, s_fwd, f"v6_2arr_{u_end}_{pivot}_{c}")
                    _try_apply([(pivot, c)], [(u_end, pivot)], {u_end: -1, c: +1}, s_rev, f"v6_2arr_r_{c}_{pivot}_{u_end}")

                    # 2. Directed 3-arrow linear concerted (E2 elimination, proton-coupled collapse)
                    for d, pf2 in frm_adj.get(c, []):
                        if d in (u_end, pivot, c):
                            continue
                        for e, pb2 in brk_adj.get(d, []):
                            if e in (u_end, pivot, c, d):
                                continue
                            p3 = 0.25 * (pf + pb + pf2 + pb2)
                            s3 = _dir_score(u_end, e, p3)
                            _try_apply(
                                [(pivot, c), (d, e)],
                                [(u_end, pivot), (c, d)],
                                {u_end: +1, e: -1},
                                s3,
                                f"v6_3arr_{u_end}_{pivot}_{c}_{d}_{e}",
                            )
                            # 3. 3-arrow cyclic 6-electron concerted (Diels-Alder / Claisen / Cope):
                            #    form(e, f_end) -> break(f_end, u_end)
                            for f_end, pf3 in frm_adj.get(e, []):
                                if f_end in (u_end, pivot, c, d, e):
                                    continue
                                for g_end, pb3 in brk_adj.get(f_end, []):
                                    if g_end == u_end:
                                        pc = (pf + pb + pf2 + pb2 + pf3 + pb3) / 6.0
                                        _try_apply(
                                            [(pivot, c), (d, e), (f_end, u_end)],
                                            [(u_end, pivot), (c, d), (e, f_end)],
                                            {},
                                            pc,
                                            f"v6_pericyclic6_{u_end}_{pivot}_{c}_{d}_{e}_{f_end}",
                                        )

        # 4. Directed 1-arrow Lewis capture / heterolytic dissociation
        for p, i, j in top_forms[:5]:
            _try_apply([], [(i, j)], {i: +1, j: -1}, _dir_score(i, j, p * 0.92), f"v6_1arr_f_{i}_{j}")
            _try_apply([], [(i, j)], {i: -1, j: +1}, _dir_score(j, i, p * 0.92), f"v6_1arr_fr_{j}_{i}")
        for p, i, j in top_breaks[:5]:
            _try_apply([(i, j)], [], {i: +1, j: -1}, _dir_score(i, j, p * 0.90), f"v6_1arr_b_{i}_{j}")
            _try_apply([(i, j)], [], {i: -1, j: +1}, _dir_score(j, i, p * 0.90), f"v6_1arr_br_{j}_{i}")

        proposals.sort(key=lambda d: d["prob"], reverse=True)
        return proposals[:max_proposals]
