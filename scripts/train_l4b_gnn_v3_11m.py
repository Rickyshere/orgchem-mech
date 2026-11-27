"""Train L4b v3: 10M+ Parameter (千万级, ~11.57M params) Pre-Norm Residual Bond-Electron Flow GNN.

Architecture:
  - Input: 32-dim physical-organic atom features + normalized sigma/total adjacency + pi-bond adjacency
  - 8 Pre-Norm Residual Multi-Bond Global-Context GNN blocks (hidden_dim=512, dropout=0.10)
    * Each block fuses [h_i, (A_norm @ h)_i, (A_pi @ h)_i, global_mean(h)] -> 2048 -> 512 -> 512
  - Asymmetric Donor->Acceptor Pairwise Heads (brk_u, brk_v, frm_u, frm_v: 512 -> 512)
  - Total parameters: 11,569,666 (~11.57M)

Strictly trained on disjoint `data/splits/l4_train_expanded.jsonl` (+ optional RSI verified steps).
ZERO overlap with Dev 600-Set or ANY of the 5 Sealed Blind Suites (A/B/C/D/E).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings
from train_l4b_gnn_v2 import (
    NODE_FEAT_DIM_V2,
    _collate_batch,
    _extract_ground_truth_be_delta_v2,
)


class PreNormGNNBlockV3(nn.Module):
    """Pre-Norm Residual Multi-Bond Global-Context GNN Block (H=512 -> ~1.31M params/block)."""

    def __init__(self, hidden_dim: int = 512, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.lin1 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward_single(self, h: torch.Tensor, adj: torch.Tensor, adj_pi: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        agg = torch.matmul(adj, hn)
        agg_pi = torch.matmul(adj_pi, hn)
        g_ctx = hn.mean(dim=0, keepdim=True).expand_as(hn)
        delta = self.lin2(self.drop(F.silu(self.lin1(torch.cat([hn, agg, agg_pi, g_ctx], dim=-1)))))
        return h + self.drop(delta)

    def forward_batched(
        self, h: torch.Tensor, adj: torch.Tensor, adj_pi: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        hn = self.norm(h) * mask
        agg = torch.bmm(adj, hn)
        agg_pi = torch.bmm(adj_pi, hn)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        g_ctx = ((hn * mask).sum(dim=1, keepdim=True) / denom).expand_as(hn)
        delta = self.lin2(self.drop(F.silu(self.lin1(torch.cat([hn, agg, agg_pi, g_ctx], dim=-1)))))
        return (h + self.drop(delta)) * mask


class BondElectronFlowGNNv3(nn.Module):
    """8-layer Pre-Norm Residual Multi-Bond Global-Context GNN (H=512, L=8 -> 11.57M params)."""

    def __init__(
        self,
        in_dim: int = NODE_FEAT_DIM_V2,
        hidden_dim: int = 512,
        n_layers: int = 8,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([PreNormGNNBlockV3(hidden_dim, dropout=dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.brk_u = nn.Linear(hidden_dim, hidden_dim)
        self.brk_v = nn.Linear(hidden_dim, hidden_dim)
        self.frm_u = nn.Linear(hidden_dim, hidden_dim)
        self.frm_v = nn.Linear(hidden_dim, hidden_dim)
        self.brk_bias = nn.Parameter(torch.tensor(-3.0))
        self.frm_bias = nn.Parameter(torch.tensor(-4.5))

    def forward(
        self, node_feats: torch.Tensor, adj_norm: torch.Tensor, adj_pi_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.in_proj(node_feats))
        for blk in self.blocks:
            h = blk.forward_single(h, adj_norm, adj_pi_norm)
        h = self.final_norm(h)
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
        m3 = node_mask.unsqueeze(-1)
        h = F.silu(self.in_proj(node_feats)) * m3
        for blk in self.blocks:
            h = blk.forward_batched(h, adj_norm, adj_pi_norm, m3)
        h = self.final_norm(h) * m3
        scale = 1.0 / (h.shape[-1] ** 0.5)
        bu, bv = self.brk_u(h), self.brk_v(h)
        fu, fv = self.frm_u(h), self.frm_v(h)
        brk_logits = 0.5 * (torch.bmm(bu, bv.transpose(1, 2)) + torch.bmm(bv, bu.transpose(1, 2))) * scale + self.brk_bias
        frm_logits = 0.5 * (torch.bmm(fu, fv.transpose(1, 2)) + torch.bmm(fv, fu.transpose(1, 2))) * scale + self.frm_bias
        return brk_logits, frm_logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default="data/splits/l4_train_expanded.jsonl")
    ap.add_argument("--extra-rsi-jsonl", default="data/rsi_logs/rsi_round1_verified_steps.jsonl")
    ap.add_argument("--rsi-weight", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--save-ckpt", default="models/l4b_bond_flow_gnn_11m.pt")
    ap.add_argument("--out-onnx", default="models/l4b_bond_flow_gnn_11m.onnx")
    args = ap.parse_args()

    torch.set_num_threads(8)
    t0 = time.perf_counter()

    train_path = ROOT / args.train_jsonl
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)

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
        f"Extracted {len(samples)} ΔBE graph training samples (incl. {rsi_added} unique RSI steps x{args.rsi_weight}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    rng.shuffle(samples)
    n_val = 800
    val_samples = samples[:n_val]
    tr_samples = samples[n_val:]

    model = BondElectronFlowGNNv3(
        in_dim=NODE_FEAT_DIM_V2,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    if args.init_ckpt and (ROOT / args.init_ckpt).exists():
        model.load_state_dict(torch.load(str(ROOT / args.init_ckpt), map_location="cpu"))
        print(f"Warm-started 11M GNN from {args.init_ckpt}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"BondElectronFlowGNNv3 (H={args.hidden_dim}, L={args.n_layers}) parameters: {n_params:,}", flush=True)
    assert n_params >= 10_000_000, f"Expected >= 10M params, got {n_params:,}"

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    total_steps = args.epochs * math.ceil(len(tr_samples) / args.batch_size)
    warmup_steps = max(20, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    pos_w_brk = torch.tensor(22.0)
    pos_w_frm = torch.tensor(40.0)

    best_val_avg = -1.0
    best_state = None
    ckpt_path = ROOT / args.save_ckpt
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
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

            pair_mask = (mask.unsqueeze(2) * mask.unsqueeze(1)) > 0.5
            n_max = xs.shape[1]
            eye = torch.eye(n_max, dtype=torch.bool).unsqueeze(0)
            pair_mask = pair_mask & (~eye)

            loss_b = F.binary_cross_entropy_with_logits(brk_l[pair_mask], ybs[pair_mask], pos_weight=pos_w_brk)
            loss_f = F.binary_cross_entropy_with_logits(frm_l[pair_mask], yfs[pair_mask], pos_weight=pos_w_frm)
            loss = loss_b + loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            scheduler.step()
            tot_loss += float(loss.item())
            n_batches += 1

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
                torch.save(best_state, str(ckpt_path))
        else:
            print(
                f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | loss={tot_loss/max(1,n_batches):.4f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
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
        f"Exported L4b v3 11.57M ONNX ({out_path.stat().st_size / (1024*1024):.2f} MB, {n_params:,} params) "
        f"-> {out_path} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
