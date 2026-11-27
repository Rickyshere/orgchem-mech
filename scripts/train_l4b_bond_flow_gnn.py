"""Train L4b Local Bond-Electron Flow Graph Neural Network (FlowER / ΔBE Matrix Predictor)
strictly on disjoint `data/splits/l4_train_elementary.jsonl`, and export to ONNX for CPU inference.

ZERO leakage: never reads Dev 600-Set or Sealed Blind Test Set.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.l4_bond_flow_gnn import NODE_FEAT_DIM, featurize_reactant_graph


class BondElectronFlowGNN(nn.Module):
    """4-layer Residual Message-Passing GNN predicting symmetric [N, N] bond-break & bond-form logits."""

    def __init__(self, in_dim: int = NODE_FEAT_DIM, hidden_dim: int = 192, n_layers: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        # Symmetric pairwise bilinear/MLP projections
        self.brk_proj = nn.Linear(hidden_dim, hidden_dim)
        self.frm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.brk_bias = nn.Parameter(torch.tensor(-3.0))
        self.frm_bias = nn.Parameter(torch.tensor(-4.5))

    def forward(self, node_feats: torch.Tensor, adj_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # node_feats: [N, 24], adj_norm: [N, N]
        h = F.silu(self.in_proj(node_feats))
        for lin, norm in zip(self.layers, self.norms):
            agg = torch.matmul(adj_norm, h)
            h_new = F.silu(lin(torch.cat([h, agg], dim=-1)))
            h = norm(h + h_new)

        hb = self.brk_proj(h)
        hf = self.frm_proj(h)
        scale = 1.0 / (hb.shape[-1] ** 0.5)
        brk_logits = torch.matmul(hb, hb.transpose(0, 1)) * scale + self.brk_bias
        frm_logits = torch.matmul(hf, hf.transpose(0, 1)) * scale + self.frm_bias
        return brk_logits, frm_logits


def _extract_ground_truth_be_delta(smirks: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Parse atom-mapped `smirks` -> `(X, adj_norm, Y_break [N,N], Y_form [N,N])`."""
    if ">>" not in smirks:
        return None
    lhs_s, rhs_s = smirks.split(">>", 1)
    m_lhs = Chem.MolFromSmiles(lhs_s)
    m_rhs = Chem.MolFromSmiles(rhs_s)
    if m_lhs is None or m_rhs is None:
        return None
    n = m_lhs.GetNumAtoms()
    if n < 2 or n > 85:
        return None

    # Map atom_map_num -> index in LHS
    map_to_lhs: dict[int, int] = {}
    for a in m_lhs.GetAtoms():
        mn = a.GetAtomMapNum()
        if mn > 0:
            map_to_lhs[mn] = a.GetIdx()
    if len(map_to_lhs) < 2:
        return None

    # Collect LHS bond orders for mapped pairs
    lhs_bo: dict[tuple[int, int], float] = {}
    for b in m_lhs.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0:
            u, v = map_to_lhs[m1], map_to_lhs[m2]
            lhs_bo[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

    # Collect RHS bond orders for mapped pairs
    rhs_bo: dict[tuple[int, int], float] = {}
    for b in m_rhs.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 in map_to_lhs and m2 in map_to_lhs:
            u, v = map_to_lhs[m1], map_to_lhs[m2]
            rhs_bo[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

    y_brk = np.zeros((n, n), dtype=np.float32)
    y_frm = np.zeros((n, n), dtype=np.float32)
    all_pairs = set(lhs_bo.keys()) | set(rhs_bo.keys())
    has_edit = False
    for u, v in all_pairs:
        bo_l = lhs_bo.get((u, v), 0.0)
        bo_r = rhs_bo.get((u, v), 0.0)
        if bo_r < bo_l - 0.1:
            y_brk[u, v] = 1.0
            y_brk[v, u] = 1.0
            has_edit = True
        elif bo_r > bo_l + 0.1:
            y_frm[u, v] = 1.0
            y_frm[v, u] = 1.0
            has_edit = True

    if not has_edit:
        return None

    x, adj_norm = featurize_reactant_graph(m_lhs)
    return x, adj_norm, y_brk, y_frm


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    train_path = ROOT / "data" / "splits" / "l4_train_elementary.jsonl"
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    samples = []
    for row in rows:
        item = _extract_ground_truth_be_delta(row.get("smirks", ""))
        if item is not None:
            samples.append(item)
    print(f"Extracted {len(samples)} atom-mapped ΔBE graph training samples from {len(rows)} rows in {time.perf_counter() - t0:.1f}s")

    rng = random.Random(42)
    rng.shuffle(samples)
    n_val = max(60, int(0.15 * len(samples)))
    val_samples = samples[:n_val]
    tr_samples = samples[n_val:]

    model = BondElectronFlowGNN(in_dim=NODE_FEAT_DIM, hidden_dim=192, n_layers=4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BondElectronFlowGNN parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)

    pos_w_brk = torch.tensor(18.0)
    pos_w_frm = torch.tensor(35.0)

    best_val_recall = -1.0
    best_state = None

    for epoch in range(1, 29):
        model.train()
        rng.shuffle(tr_samples)
        tot_loss = 0.0
        for x_np, a_np, yb_np, yf_np in tr_samples:
            x = torch.from_numpy(x_np)
            a = torch.from_numpy(a_np)
            yb = torch.from_numpy(yb_np)
            yf = torch.from_numpy(yf_np)

            opt.zero_grad()
            brk_l, frm_l = model(x, a)
            # Mask diagonal
            n = x.shape[0]
            mask = ~torch.eye(n, dtype=torch.bool)
            loss_b = F.binary_cross_entropy_with_logits(brk_l[mask], yb[mask], pos_weight=pos_w_brk)
            loss_f = F.binary_cross_entropy_with_logits(frm_l[mask], yf[mask], pos_weight=pos_w_frm)
            loss = loss_b + loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
        scheduler.step()

        if epoch % 4 == 0 or epoch == 28:
            model.eval()
            hit_top3_brk = tot_brk = 0
            hit_top3_frm = tot_frm = 0
            with torch.no_grad():
                for x_np, a_np, yb_np, yf_np in val_samples:
                    x = torch.from_numpy(x_np)
                    a = torch.from_numpy(a_np)
                    brk_l, frm_l = model(x, a)
                    n = x.shape[0]
                    # Upper triangle pairs
                    iu, iv = np.triu_indices(n, k=1)
                    if yb_np[iu, iv].sum() > 0:
                        tot_brk += 1
                        scores = brk_l.numpy()[iu, iv]
                        top3 = np.argsort(scores)[-3:]
                        if any(yb_np[iu[k], iv[k]] > 0.5 for k in top3):
                            hit_top3_brk += 1
                    if yf_np[iu, iv].sum() > 0:
                        tot_frm += 1
                        scores = frm_l.numpy()[iu, iv]
                        top3 = np.argsort(scores)[-3:]
                        if any(yf_np[iu[k], iv[k]] > 0.5 for k in top3):
                            hit_top3_frm += 1
            rb = hit_top3_brk / max(1, tot_brk)
            rf = hit_top3_frm / max(1, tot_frm)
            avg_r = 0.5 * (rb + rf)
            print(
                f"Epoch {epoch:2d} | loss={tot_loss/len(tr_samples):.4f} | "
                f"Val Top-3 Bond-Break Recall={rb*100:.1f}% ({hit_top3_brk}/{tot_brk}) | "
                f"Val Top-3 Bond-Form Recall={rf*100:.1f}% ({hit_top3_frm}/{tot_frm})"
            )
            if avg_r > best_val_recall:
                best_val_recall = avg_r
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Export to ONNX for pure-CPU millisecond inference via onnxruntime
    out_path = ROOT / "models" / "l4b_bond_flow_gnn.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_x = torch.randn(12, NODE_FEAT_DIM)
    dummy_a = torch.eye(12)
    torch.onnx.export(
        model,
        (dummy_x, dummy_a),
        str(out_path),
        input_names=["node_feats", "adj_norm"],
        output_names=["break_logits", "form_logits"],
        dynamic_axes={
            "node_feats": {0: "num_atoms"},
            "adj_norm": {0: "num_atoms", 1: "num_atoms"},
            "break_logits": {0: "num_atoms", 1: "num_atoms"},
            "form_logits": {0: "num_atoms", 1: "num_atoms"},
        },
        opset_version=14,
        dynamo=False,
    )
    print(f"Exported L4b ONNX model ({out_path.stat().st_size / 1024:.1f} KB) -> {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
