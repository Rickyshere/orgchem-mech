"""Train L4b v4: ~52.5M-Parameter (5千万级) Explicit-H + FiLM Condition-Conditioned
Policy & Value/Stop GNN on RTX 4060 CUDA (BF16 + Gradient Checkpointing),
strictly reserving >= 2 GB free VRAM (`set_per_process_memory_fraction(0.58)`).

Trained strictly on disjoint `data/splits/l4_v4_train_steps.jsonl`.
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
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.l4_explicit_h_gnn import (
    COND_DIM_V4,
    NODE_FEAT_DIM_V4,
    build_reactive_explicit_h_mol,
    featurize_explicit_h_graph_v4,
)
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


class PreNormFiLMBlockV4(nn.Module):
    """Pre-Norm Residual Multi-Bond Global-Context + FiLM Condition-Modulated GNN Block."""

    def __init__(self, hidden_dim: int = 896, cond_dim: int = COND_DIM_V4, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        self.lin1 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        # Initialize FiLM near identity so early training is rock-stable
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward_single(
        self, h: torch.Tensor, adj: torch.Tensor, adj_pi: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        hn = self.norm(h)
        gb = self.film(cond)  # [2*H]
        gamma, beta = gb.chunk(2, dim=-1)
        hn = hn * (1.0 + gamma.unsqueeze(0)) + beta.unsqueeze(0)
        agg = torch.matmul(adj, hn)
        agg_pi = torch.matmul(adj_pi, hn)
        g_ctx = hn.mean(dim=0, keepdim=True).expand_as(hn)
        delta = self.lin2(self.drop(F.silu(self.lin1(torch.cat([hn, agg, agg_pi, g_ctx], dim=-1)))))
        return h + self.drop(delta)

    def forward_batched(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        adj_pi: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hn = self.norm(h)
        gb = self.film(cond)  # [B, 2*H]
        gamma, beta = gb.chunk(2, dim=-1)
        hn = (hn * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)) * mask
        agg = torch.bmm(adj, hn)
        agg_pi = torch.bmm(adj_pi, hn)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        g_ctx = ((hn * mask).sum(dim=1, keepdim=True) / denom).expand_as(hn)
        delta = self.lin2(self.drop(F.silu(self.lin1(torch.cat([hn, agg, agg_pi, g_ctx], dim=-1)))))
        return (h + self.drop(delta)) * mask


class BondElectronFlowGNNv4(nn.Module):
    """12-Layer ~52.5M-Param Explicit-H + FiLM Conditioned Policy & Value/Stop GNN."""

    def __init__(
        self,
        in_dim: int = NODE_FEAT_DIM_V4,
        cond_dim: int = COND_DIM_V4,
        hidden_dim: int = 896,
        n_layers: int = 12,
        dropout: float = 0.10,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [PreNormFiLMBlockV4(hidden_dim, cond_dim=cond_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Asymmetric Donor -> Acceptor ΔBE Policy Heads
        self.brk_u = nn.Linear(hidden_dim, hidden_dim)
        self.brk_v = nn.Linear(hidden_dim, hidden_dim)
        self.frm_u = nn.Linear(hidden_dim, hidden_dim)
        self.frm_v = nn.Linear(hidden_dim, hidden_dim)
        self.brk_bias = nn.Parameter(torch.tensor(-3.2))
        self.frm_bias = nn.Parameter(torch.tensor(-4.8))

        # Attention-Pooled Value & Stop Head: [v_progress_logit, p_stop_logit]
        self.val_attn = nn.Linear(hidden_dim, 1)
        self.val_mlp = nn.Sequential(
            nn.Linear(hidden_dim + cond_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 2),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        adj_norm: torch.Tensor,
        adj_pi_norm: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-graph forward for ONNX export & inference."""
        h = F.silu(self.in_proj(node_feats))
        for blk in self.blocks:
            h = blk.forward_single(h, adj_norm, adj_pi_norm, cond_vec)
        h = self.final_norm(h)
        scale = 1.0 / (h.shape[-1] ** 0.5)
        bu, bv = self.brk_u(h), self.brk_v(h)
        fu, fv = self.frm_u(h), self.frm_v(h)
        brk_logits = 0.5 * (torch.matmul(bu, bv.transpose(0, 1)) + torch.matmul(bv, bu.transpose(0, 1))) * scale + self.brk_bias
        frm_logits = 0.5 * (torch.matmul(fu, fv.transpose(0, 1)) + torch.matmul(fv, fu.transpose(0, 1))) * scale + self.frm_bias

        w = torch.softmax(self.val_attn(h).squeeze(-1), dim=0)  # [N]
        g_pool = torch.sum(h * w.unsqueeze(-1), dim=0)  # [H]
        val_logits = self.val_mlp(torch.cat([g_pool, cond_vec], dim=-1))  # [2]
        return brk_logits, frm_logits, val_logits

    def forward_batched(
        self,
        node_feats: torch.Tensor,
        adj_norm: torch.Tensor,
        adj_pi_norm: torch.Tensor,
        cond_vec: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m3 = node_mask.unsqueeze(-1)
        h = F.silu(self.in_proj(node_feats)) * m3
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                h = checkpoint(blk.forward_batched, h, adj_norm, adj_pi_norm, cond_vec, m3, use_reentrant=False)
            else:
                h = blk.forward_batched(h, adj_norm, adj_pi_norm, cond_vec, m3)
        h = self.final_norm(h) * m3
        scale = 1.0 / (h.shape[-1] ** 0.5)
        bu, bv = self.brk_u(h), self.brk_v(h)
        fu, fv = self.frm_u(h), self.frm_v(h)
        brk_logits = 0.5 * (torch.bmm(bu, bv.transpose(1, 2)) + torch.bmm(bv, bu.transpose(1, 2))) * scale + self.brk_bias
        frm_logits = 0.5 * (torch.bmm(fu, fv.transpose(1, 2)) + torch.bmm(fv, fu.transpose(1, 2))) * scale + self.frm_bias

        attn_l = self.val_attn(h).squeeze(-1)  # [B, N]
        attn_l = attn_l.masked_fill(node_mask < 0.5, -1e4)
        w = torch.softmax(attn_l, dim=1)
        g_pool = torch.sum(h * w.unsqueeze(-1), dim=1)  # [B, H]
        val_logits = self.val_mlp(torch.cat([g_pool, cond_vec], dim=-1))  # [B, 2]
        return brk_logits, frm_logits, val_logits


def _extract_v4_sample(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Parse atom-mapped SMIRKS into Explicit-H ΔBE tensors + condition + value/stop targets."""
    smirks = row.get("smirks", "")
    if ">>" not in smirks:
        return None
    lhs_s, rhs_s = smirks.split(">>", 1)
    m_lhs = Chem.MolFromSmiles(lhs_s)
    m_rhs = Chem.MolFromSmiles(rhs_s)
    if m_lhs is None or m_rhs is None:
        return None
    if m_lhs.GetNumAtoms() < 2 or m_lhs.GetNumAtoms() > 64:
        return None

    # Expand selective reactive explicit H on LHS (preserving existing atom maps!)
    m_lhs_h = build_reactive_explicit_h_mol(m_lhs, max_total_atoms=88)
    n = m_lhs_h.GetNumAtoms()
    if n < 2 or n > 88:
        return None

    map_to_lhs: dict[int, int] = {}
    for a in m_lhs_h.GetAtoms():
        mn = a.GetAtomMapNum()
        if mn > 0:
            map_to_lhs[mn] = a.GetIdx()
    if len(map_to_lhs) < 2:
        return None

    lhs_bo: dict[tuple[int, int], float] = {}
    for b in m_lhs_h.GetBonds():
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

    # Also detect implicit H transfer (proton transfer where H wasn't mapped):
    # If mapped atom A lost an H and mapped atom B gained an H, label A's explicit H -> B!
    lhs_h_by_map: dict[int, int] = {}
    rhs_h_by_map: dict[int, int] = {}
    for a in m_lhs.GetAtoms():
        if a.GetAtomMapNum() > 0:
            lhs_h_by_map[a.GetAtomMapNum()] = int(a.GetTotalNumHs(includeNeighbors=True))
    for a in m_rhs.GetAtoms():
        if a.GetAtomMapNum() > 0:
            rhs_h_by_map[a.GetAtomMapNum()] = int(a.GetTotalNumHs(includeNeighbors=True))

    h_donors = [mn for mn in map_to_lhs if rhs_h_by_map.get(mn, lhs_h_by_map.get(mn, 0)) < lhs_h_by_map.get(mn, 0)]
    h_acceptors = [mn for mn in map_to_lhs if rhs_h_by_map.get(mn, lhs_h_by_map.get(mn, 0)) > lhs_h_by_map.get(mn, 0)]
    if h_donors and h_acceptors:
        d_idx = map_to_lhs[h_donors[0]]
        a_idx = map_to_lhs[h_acceptors[0]]
        # Find an explicit H attached to d_idx
        for nb in m_lhs_h.GetAtomWithIdx(d_idx).GetNeighbors():
            if nb.GetAtomicNum() == 1:
                h_idx = nb.GetIdx()
                y_brk[d_idx, h_idx] = 1.0
                y_brk[h_idx, d_idx] = 1.0
                y_frm[a_idx, h_idx] = 1.0
                y_frm[h_idx, a_idx] = 1.0
                has_edit = True
                break

    if not has_edit:
        return None

    x, a_norm, a_pi, c_vec = featurize_explicit_h_graph_v4(m_lhs_h, row.get("conditions", ""))
    return x, a_norm, a_pi, c_vec, y_brk, y_frm, float(row.get("v_progress", 0.8)), float(row.get("is_stop", 0.0))


def _collate_v4(batch: list) -> tuple[torch.Tensor, ...]:
    bsz = len(batch)
    n_max = max(item[0].shape[0] for item in batch)
    xs = np.zeros((bsz, n_max, NODE_FEAT_DIM_V4), dtype=np.float32)
    adjs = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    apis = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    conds = np.zeros((bsz, COND_DIM_V4), dtype=np.float32)
    ybs = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    yfs = np.zeros((bsz, n_max, n_max), dtype=np.float32)
    mask = np.zeros((bsz, n_max), dtype=np.float32)
    y_val = np.zeros((bsz, 2), dtype=np.float32)

    for i, (x, a, ap, cv, yb, yf, vp, st) in enumerate(batch):
        n = x.shape[0]
        xs[i, :n] = x
        adjs[i, :n, :n] = a
        apis[i, :n, :n] = ap
        conds[i] = cv
        ybs[i, :n, :n] = yb
        yfs[i, :n, :n] = yf
        mask[i, :n] = 1.0
        y_val[i, 0] = vp
        y_val[i, 1] = st

    return (
        torch.from_numpy(xs),
        torch.from_numpy(adjs),
        torch.from_numpy(apis),
        torch.from_numpy(conds),
        torch.from_numpy(ybs),
        torch.from_numpy(yfs),
        torch.from_numpy(mask),
        torch.from_numpy(y_val),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default="data/splits/l4_v4_train_steps.jsonl")
    ap.add_argument("--hidden-dim", type=int, default=896)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--cond-dropout", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--vram-fraction", type=float, default=0.58, help="Cap PyTorch VRAM so >=2 GB stays free on 8GB GPU")
    ap.add_argument("--save-ckpt", default="models/l4b_v4_explicit_h.pt")
    ap.add_argument("--out-onnx", default="models/l4b_v4_explicit_h.onnx")
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=0)
        torch.backends.cuda.matmul.allow_tf32 = True
        print(
            f"Using GPU: {torch.cuda.get_device_name(0)} | VRAM cap={args.vram_fraction*100:.0f}% "
            f"(>=2 GB reserved free) | BF16 AMP + Gradient Checkpointing ENABLED",
            flush=True,
        )
    else:
        print("WARNING: CUDA not available, falling back to CPU!", flush=True)

    t0 = time.perf_counter()
    train_path = ROOT / args.train_jsonl
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)

    samples = []
    with suppress_rdkit_warnings():
        for row in rows:
            item = _extract_v4_sample(row)
            if item is not None:
                samples.append(item)

    print(f"Extracted {len(samples)} Explicit-H + Conditioned ΔBE samples in {time.perf_counter()-t0:.1f}s", flush=True)

    rng.shuffle(samples)
    n_val = 900
    val_samples = samples[:n_val]
    tr_samples = samples[n_val:]

    model = BondElectronFlowGNNv4(
        in_dim=NODE_FEAT_DIM_V4,
        cond_dim=COND_DIM_V4,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        use_checkpoint=use_cuda,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"BondElectronFlowGNNv4 (H={args.hidden_dim}, L={args.n_layers}) parameters: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    total_steps = args.epochs * math.ceil(len(tr_samples) / args.batch_size)
    warmup_steps = max(30, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    pos_w_brk = torch.tensor(26.0, device=device)
    pos_w_frm = torch.tensor(48.0, device=device)

    best_val_avg = -1.0
    best_state = None
    ckpt_path = ROOT / args.save_ckpt
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        rng.shuffle(tr_samples)
        chunks = [tr_samples[i : i + args.batch_size * 8] for i in range(0, len(tr_samples), args.batch_size * 8)]
        ordered = []
        for ch in chunks:
            ch.sort(key=lambda s: s[0].shape[0])
            ordered.extend(ch)

        tot_loss = 0.0
        n_batches = 0
        for i in range(0, len(ordered), args.batch_size):
            batch = ordered[i : i + args.batch_size]
            xs, adjs, apis, conds, ybs, yfs, mask, y_val = _collate_v4(batch)
            # Apply condition dropout (25%) so unconditional inference works cleanly
            if args.cond_dropout > 0:
                drop_m = (torch.rand(conds.shape[0], 1) > args.cond_dropout).float()
                conds = conds * drop_m

            xs = xs.to(device, non_blocking=True)
            adjs = adjs.to(device, non_blocking=True)
            apis = apis.to(device, non_blocking=True)
            conds = conds.to(device, non_blocking=True)
            ybs = ybs.to(device, non_blocking=True)
            yfs = yfs.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y_val = y_val.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                brk_l, frm_l, val_l = model.forward_batched(xs, adjs, apis, conds, mask)
                pair_mask = (mask.unsqueeze(2) * mask.unsqueeze(1)) > 0.5
                eye = torch.eye(xs.shape[1], dtype=torch.bool, device=device).unsqueeze(0)
                pair_mask = pair_mask & (~eye)

                loss_b = F.binary_cross_entropy_with_logits(brk_l[pair_mask], ybs[pair_mask], pos_weight=pos_w_brk)
                loss_f = F.binary_cross_entropy_with_logits(frm_l[pair_mask], yfs[pair_mask], pos_weight=pos_w_frm)
                loss_v = F.binary_cross_entropy_with_logits(val_l, y_val)
                loss = loss_b + loss_f + 0.25 * loss_v

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            scheduler.step()
            tot_loss += float(loss.item())
            n_batches += 1

        vram_str = ""
        if use_cuda:
            peak_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
            free_mb, tot_mb = torch.cuda.mem_get_info(0)
            vram_str = f" | PeakVRAM={peak_mb:.0f}MB FreeVRAM={free_mb/(1024*1024):.0f}MB"

        if epoch % 2 == 0 or epoch == args.epochs:
            model.eval()
            hit1_b = hit3_b = tot_b = 0
            hit1_f = hit3_f = tot_f = 0
            with torch.no_grad():
                for x_np, a_np, ap_np, c_np, yb_np, yf_np, _, _ in val_samples:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                        brk_l, frm_l, _ = model(
                            torch.from_numpy(x_np).to(device),
                            torch.from_numpy(a_np).to(device),
                            torch.from_numpy(ap_np).to(device),
                            torch.from_numpy(c_np).to(device),
                        )
                    b_np = brk_l.float().cpu().numpy()
                    f_np = frm_l.float().cpu().numpy()
                    n = x_np.shape[0]
                    iu, iv = np.triu_indices(n, k=1)
                    if yb_np[iu, iv].sum() > 0:
                        tot_b += 1
                        sc = b_np[iu, iv]
                        top3 = np.argsort(sc)[-3:]
                        if yb_np[iu[top3[-1]], iv[top3[-1]]] > 0.5:
                            hit1_b += 1
                        if any(yb_np[iu[k], iv[k]] > 0.5 for k in top3):
                            hit3_b += 1
                    if yf_np[iu, iv].sum() > 0:
                        tot_f += 1
                        sc = f_np[iu, iv]
                        top3 = np.argsort(sc)[-3:]
                        if yf_np[iu[top3[-1]], iv[top3[-1]]] > 0.5:
                            hit1_f += 1
                        if any(yf_np[iu[k], iv[k]] > 0.5 for k in top3):
                            hit3_f += 1
            rb1, rb3 = hit1_b / max(1, tot_b), hit3_b / max(1, tot_b)
            rf1, rf3 = hit1_f / max(1, tot_f), hit3_f / max(1, tot_f)
            avg_sc = 0.25 * (rb1 + rf1 + rb3 + rf3)
            print(
                f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | loss={tot_loss/max(1,n_batches):.4f} | "
                f"Val Break Top1={rb1*100:.1f}% Top3={rb3*100:.1f}% | "
                f"Val Form Top1={rf1*100:.1f}% Top3={rf3*100:.1f}%{vram_str}",
                flush=True,
            )
            if avg_sc > best_val_avg:
                best_val_avg = avg_sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, str(ckpt_path))
        else:
            print(
                f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | loss={tot_loss/max(1,n_batches):.4f}{vram_str}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model_cpu = model.cpu().eval()
    torch.save(model_cpu.state_dict(), str(ckpt_path))

    out_path = ROOT / args.out_onnx
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_x = torch.randn(14, NODE_FEAT_DIM_V4)
    dummy_a = torch.eye(14)
    dummy_ap = torch.zeros(14, 14)
    dummy_c = torch.zeros(COND_DIM_V4)
    torch.onnx.export(
        model_cpu,
        (dummy_x, dummy_a, dummy_ap, dummy_c),
        str(out_path),
        input_names=["node_feats", "adj_norm", "adj_pi_norm", "cond_vec"],
        output_names=["break_logits", "form_logits", "value_stop_logits"],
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
        f"Exported L4b v4 ONNX ({out_path.stat().st_size / (1024*1024):.1f} MB, {n_params:,} params) "
        f"-> {out_path} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
