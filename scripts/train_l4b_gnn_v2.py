"""Train L4b v2: Scaled-Up 6-Layer Residual Bond-Electron Flow GNN (~2.24M params)
with Multi-Bond Message Passing (sigma + pi), Global Inter-Fragment Context,
and Asymmetric Donor->Acceptor Pairwise Heads.

Strictly trained on disjoint `data/splits/l4_train_expanded.jsonl` (+ optional RSI
verified trajectories from `rsi_train_pool.jsonl`).
ZERO overlap with Dev 600-Set or ANY of the 5 Sealed Blind Suites (A/B/C/D/E).
"""

from __future__ import annotations

import argparse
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

from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


ATOM_TYPES_V2 = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14)  # 11 + 1 other = 12
NODE_FEAT_DIM_V2 = 32

_PAULING_EN = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66,
}


def featurize_reactant_graph_v2(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(X [N, 32], adj_norm [N, N], adj_pi_norm [N, N])` float32 tensors."""
    n = mol.GetNumAtoms()
    x = np.zeros((n, NODE_FEAT_DIM_V2), dtype=np.float32)
    adj = np.eye(n, dtype=np.float32)
    adj_pi = np.zeros((n, n), dtype=np.float32)

    # Identify largest connected component (substrate vs small reagent/ion)
    frags = Chem.GetMolFrags(mol)
    largest_frag = set(max(frags, key=len)) if frags else set(range(n))

    # Pre-scan pi-bonded atoms and electrophilic carbonyl/imine/nitrile carbons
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
        if z in ATOM_TYPES_V2:
            x[i, ATOM_TYPES_V2.index(z)] = 1.0
        else:
            x[i, len(ATOM_TYPES_V2)] = 1.0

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

        # 8 new physical-organic reactivity features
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
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    adj_norm = (adj * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]).astype(np.float32)

    deg_pi = np.sum(adj_pi, axis=1)
    d_pi_inv = np.where(deg_pi > 0, 1.0 / np.sqrt(deg_pi), 0.0).astype(np.float32)
    adj_pi_norm = (adj_pi * d_pi_inv[:, None] * d_pi_inv[None, :]).astype(np.float32)
    return x, adj_norm, adj_pi_norm


class GNNBlockV2(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward_single(self, h: torch.Tensor, adj: torch.Tensor, adj_pi: torch.Tensor) -> torch.Tensor:
        agg = torch.matmul(adj, h)
        agg_pi = torch.matmul(adj_pi, h)
        g_ctx = h.mean(dim=0, keepdim=True).expand_as(h)
        h_new = self.lin2(F.silu(self.lin1(torch.cat([h, agg, agg_pi, g_ctx], dim=-1))))
        return self.norm(h + h_new)

    def forward_batched(
        self, h: torch.Tensor, adj: torch.Tensor, adj_pi: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # h: [B, N, H], mask: [B, N, 1]
        agg = torch.bmm(adj, h)
        agg_pi = torch.bmm(adj_pi, h)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        g_ctx = ((h * mask).sum(dim=1, keepdim=True) / denom).expand_as(h)
        h_new = self.lin2(F.silu(self.lin1(torch.cat([h, agg, agg_pi, g_ctx], dim=-1))))
        return self.norm(h + h_new) * mask


class BondElectronFlowGNNv2(nn.Module):
    """6-layer Residual Multi-Bond Global-Context GNN (~2.24M params) with Donor->Acceptor Heads."""

    def __init__(self, in_dim: int = NODE_FEAT_DIM_V2, hidden_dim: int = 256, n_layers: int = 6) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([GNNBlockV2(hidden_dim) for _ in range(n_layers)])
        self.brk_u = nn.Linear(hidden_dim, hidden_dim)
        self.brk_v = nn.Linear(hidden_dim, hidden_dim)
        self.frm_u = nn.Linear(hidden_dim, hidden_dim)
        self.frm_v = nn.Linear(hidden_dim, hidden_dim)
        self.brk_bias = nn.Parameter(torch.tensor(-3.0))
        self.frm_bias = nn.Parameter(torch.tensor(-4.5))

    def forward(
        self, node_feats: torch.Tensor, adj_norm: torch.Tensor, adj_pi_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-graph forward for ONNX export & CPU inference."""
        h = F.silu(self.in_proj(node_feats))
        for blk in self.blocks:
            h = blk.forward_single(h, adj_norm, adj_pi_norm)
        scale = 1.0 / (h.shape[-1] ** 0.5)
        bu, bv = self.brk_u(h), self.brk_v(h)
        fu, fv = self.frm_u(h), self.frm_v(h)
        brk_logits = 0.5 * (torch.matmul(bu, bv.transpose(0, 1)) + torch.matmul(bv, bu.transpose(0, 1))) * scale + self.brk_bias
        frm_logits = 0.5 * (torch.matmul(fu, fv.transpose(0, 1)) + torch.matmul(fv, fu.transpose(0, 1))) * scale + self.frm_bias
        return brk_logits, frm_logits

    def forward_batched(
        self,
        node_feats: torch.Tensor,
        adj_norm: torch.Tensor,
        adj_pi_norm: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched padded forward for fast CPU training."""
        m3 = node_mask.unsqueeze(-1)  # [B, N, 1]
        h = F.silu(self.in_proj(node_feats)) * m3
        for blk in self.blocks:
            h = blk.forward_batched(h, adj_norm, adj_pi_norm, m3)
        scale = 1.0 / (h.shape[-1] ** 0.5)
        bu, bv = self.brk_u(h), self.brk_v(h)
        fu, fv = self.frm_u(h), self.frm_v(h)
        brk_logits = 0.5 * (torch.bmm(bu, bv.transpose(1, 2)) + torch.bmm(bv, bu.transpose(1, 2))) * scale + self.brk_bias
        frm_logits = 0.5 * (torch.bmm(fu, fv.transpose(1, 2)) + torch.bmm(fv, fu.transpose(1, 2))) * scale + self.frm_bias
        return brk_logits, frm_logits


def _extract_ground_truth_be_delta_v2(
    smirks: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if ">>" not in smirks:
        return None
    lhs_s, rhs_s = smirks.split(">>", 1)
    m_lhs = Chem.MolFromSmiles(lhs_s)
    m_rhs = Chem.MolFromSmiles(rhs_s)
    if m_lhs is None or m_rhs is None:
        return None
    n = m_lhs.GetNumAtoms()
    if n < 2 or n > 64:
        return None

    map_to_lhs: dict[int, int] = {}
    for a in m_lhs.GetAtoms():
        mn = a.GetAtomMapNum()
        if mn > 0:
            map_to_lhs[mn] = a.GetIdx()
    if len(map_to_lhs) < 2:
        return None

    lhs_bo: dict[tuple[int, int], float] = {}
    for b in m_lhs.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0:
            u, v = map_to_lhs[m1], map_to_lhs[m2]
            lhs_bo[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

    rhs_bo: dict[tuple[int, int], float] = {}
    for b in m_rhs.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 in map_to_lhs and m2 in map_to_lhs:
            u, v = map_to_lhs[m1], map_to_lhs[m2]
            rhs_bo[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

    y_brk = np.zeros((n, n), dtype=np.float32)
    y_frm = np.zeros((n, n), dtype=np.float32)
    has_edit = False
    for u, v in set(lhs_bo.keys()) | set(rhs_bo.keys()):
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

    x, a_norm, a_pi = featurize_reactant_graph_v2(m_lhs)
    return x, a_norm, a_pi, y_brk, y_frm


def _collate_batch(
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    n_max = max(item[0].shape[0] for item in batch)
    xs = np.zeros((bsz, n_max, NODE_FEAT_DIM_V2), dtype=np.float32)
    adjs = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    apis = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    ybs = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    yfs = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    mask = np.zeros((bsz, n_max), dtype=np.float32)
    for idx, (x, a, ap, yb, yf) in enumerate(batch):
        n = x.shape[0]
        xs[idx, :n] = x
        adjs[idx, :n, :n] = a
        apis[idx, :n, :n] = ap
        ybs[idx, :n, :n] = yb
        yfs[idx, :n, :n] = yf
        mask[idx, :n] = 1.0
    return (
        torch.from_numpy(xs),
        torch.from_numpy(adjs),
        torch.from_numpy(apis),
        torch.from_numpy(ybs),
        torch.from_numpy(yfs),
        torch.from_numpy(mask),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default="data/splits/l4_train_expanded.jsonl")
    ap.add_argument("--extra-rsi-jsonl", default="", help="Optional RSI verified elementary SMIRKS to mix in")
    ap.add_argument("--rsi-weight", type=int, default=3, help="Oversampling factor for RSI verified samples")
    ap.add_argument("--max-samples", type=int, default=14000, help="Cap samples for bounded CPU runtime")
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--init-ckpt", default="", help="Optional .pt checkpoint for warm-start RSI fine-tuning")
    ap.add_argument("--save-ckpt", default="models/l4b_bond_flow_gnn_v2.pt")
    ap.add_argument("--out-onnx", default="models/l4b_bond_flow_gnn.onnx")
    args = ap.parse_args()

    torch.set_num_threads(6)
    t0 = time.perf_counter()

    train_path = ROOT / args.train_jsonl
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    if args.max_samples > 0 and len(rows) > args.max_samples:
        rows = rows[: args.max_samples]

    samples = []
    with suppress_rdkit_warnings():
        for row in rows:
            item = _extract_ground_truth_be_delta_v2(row.get("smirks", ""))
            if item is not None:
                samples.append(item)

        rsi_added = 0
        if args.extra_rsi_jsonl:
            ep = ROOT / args.extra_rsi_jsonl
            if ep.exists():
                for line in ep.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    item = _extract_ground_truth_be_delta_v2(row.get("smirks", ""))
                    if item is not None:
                        for _ in range(max(1, args.rsi_weight)):
                            samples.append(item)
                        rsi_added += 1

    print(
        f"Extracted {len(samples)} ΔBE graph training samples (incl. {rsi_added} unique RSI samples x{args.rsi_weight}) "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    rng.shuffle(samples)
    n_val = min(800, max(200, int(0.10 * len(samples))))
    val_samples = samples[:n_val]
    tr_samples = samples[n_val:]

    model = BondElectronFlowGNNv2(
        in_dim=NODE_FEAT_DIM_V2, hidden_dim=args.hidden_dim, n_layers=args.n_layers
    )
    if args.init_ckpt and (ROOT / args.init_ckpt).exists():
        model.load_state_dict(torch.load(str(ROOT / args.init_ckpt), map_location="cpu"))
        print(f"Warm-started weights from {args.init_ckpt}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"BondElectronFlowGNNv2 (H={args.hidden_dim}, L={args.n_layers}) parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pos_w_brk = torch.tensor(22.0)
    pos_w_frm = torch.tensor(40.0)

    best_val_avg = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        # Sort roughly by size with noise to minimize padding waste!
        rng.shuffle(tr_samples)
        chunks = [tr_samples[i : i + args.batch_size * 8] for i in range(0, len(tr_samples), args.batch_size * 8)]
        ordered: list = []
        for ch in chunks:
            ch.sort(key=lambda s: s[0].shape[0])
            ordered.extend(ch)

        tot_loss = 0.0
        n_batches = 0
        for i in range(0, len(ordered), args.batch_size):
            batch = ordered[i : i + args.batch_size]
            xs, adjs, apis, ybs, yfs, mask = _collate_batch(batch)
            opt.zero_grad()
            brk_l, frm_l = model.forward_batched(xs, adjs, apis, mask)

            # Valid off-diagonal pair mask [B, N, N]
            pair_mask = (mask.unsqueeze(2) * mask.unsqueeze(1)) > 0.5
            n_max = xs.shape[1]
            eye = torch.eye(n_max, dtype=torch.bool).unsqueeze(0)
            pair_mask = pair_mask & (~eye)

            loss_b = F.binary_cross_entropy_with_logits(brk_l[pair_mask], ybs[pair_mask], pos_weight=pos_w_brk)
            loss_f = F.binary_cross_entropy_with_logits(frm_l[pair_mask], yfs[pair_mask], pos_weight=pos_w_frm)
            loss = loss_b + loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Evaluate on internal validation set every 2 epochs (or last epoch)
        if epoch % 2 == 0 or epoch == args.epochs:
            model.eval()
            hit1_b = hit3_b = tot_b = 0
            hit1_f = hit3_f = tot_f = 0
            with torch.no_grad():
                for x_np, a_np, ap_np, yb_np, yf_np in val_samples:
                    brk_l, frm_l = model(
                        torch.from_numpy(x_np), torch.from_numpy(a_np), torch.from_numpy(ap_np)
                    )
                    n = x_np.shape[0]
                    iu, iv = np.triu_indices(n, k=1)
                    if yb_np[iu, iv].sum() > 0:
                        tot_b += 1
                        sc = brk_l.numpy()[iu, iv]
                        top3 = np.argsort(sc)[-3:]
                        if yb_np[iu[top3[-1]], iv[top3[-1]]] > 0.5:
                            hit1_b += 1
                        if any(yb_np[iu[k], iv[k]] > 0.5 for k in top3):
                            hit3_b += 1
                    if yf_np[iu, iv].sum() > 0:
                        tot_f += 1
                        sc = frm_l.numpy()[iu, iv]
                        top3 = np.argsort(sc)[-3:]
                        if yf_np[iu[top3[-1]], iv[top3[-1]]] > 0.5:
                            hit1_f += 1
                        if any(yf_np[iu[k], iv[k]] > 0.5 for k in top3):
                            hit3_f += 1
            rb1, rb3 = hit1_b / max(1, tot_b), hit3_b / max(1, tot_b)
            rf1, rf3 = hit1_f / max(1, tot_f), hit3_f / max(1, tot_f)
            avg_score = 0.25 * (rb1 + rf1) + 0.25 * (rb3 + rf3)
            print(
                f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | loss={tot_loss/max(1,n_batches):.4f} | "
                f"Val Break Top1={rb1*100:.1f}% Top3={rb3*100:.1f}% | "
                f"Val Form Top1={rf1*100:.1f}% Top3={rf3*100:.1f}%",
                flush=True,
            )
            if avg_score > best_val_avg:
                best_val_avg = avg_score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            print(
                f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | loss={tot_loss/max(1,n_batches):.4f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    ckpt_path = ROOT / args.save_ckpt
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(ckpt_path))

    out_path = ROOT / args.out_onnx
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_x = torch.randn(12, NODE_FEAT_DIM_V2)
    dummy_a = torch.eye(12)
    dummy_ap = torch.zeros(12, 12)
    torch.onnx.export(
        model,
        (dummy_x, dummy_a, dummy_ap),
        str(out_path),
        input_names=["node_feats", "adj_norm", "adj_pi_norm"],
        output_names=["break_logits", "form_logits"],
        dynamic_axes={
            "node_feats": {0: "num_atoms"},
            "adj_norm": {0: "num_atoms", 1: "num_atoms"},
            "adj_pi_norm": {0: "num_atoms", 1: "num_atoms"},
            "break_logits": {0: "num_atoms", 1: "num_atoms"},
            "form_logits": {0: "num_atoms", 1: "num_atoms"},
        },
        opset_version=14,
        dynamo=False,
    )
    print(
        f"Exported L4b v2 ONNX ({out_path.stat().st_size / 1024:.1f} KB, {n_params:,} params) -> {out_path} "
        f"in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
