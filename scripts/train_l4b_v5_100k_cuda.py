"""Train L4b v5: 52.41M-Parameter Explicit-H + FiLM Conditioned Policy & Value/Stop GNN
on the 122,901-step strictly-disjoint 100K+ corpus (`data/splits/l4_v5_100k_corpus.jsonl`).

Uses compact sparse-graph storage in RAM (< 450 MB for 100K+ molecules) and BF16 +
Gradient Checkpointing on RTX 4060 CUDA with `--vram-fraction 0.58` (>= 2 GB VRAM free).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from rdkit import Chem
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.l4_explicit_h_gnn import (
    COND_DIM_V4,
    NODE_FEAT_DIM_V4,
    build_reactive_explicit_h_mol,
    featurize_explicit_h_graph_v4,
)
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings
from train_l4b_v4_cuda import BondElectronFlowGNNv4


def _mol_to_sparse(
    mol_h: Chem.Mol,
    conditions: str,
    brk_pairs: list[tuple[int, int]],
    frm_pairs: list[tuple[int, int]],
    v_prog: float,
    is_stop: float,
) -> tuple | None:
    if not brk_pairs and not frm_pairs:
        return None
    x, _, _, c_vec = featurize_explicit_h_graph_v4(mol_h, conditions)
    bonds: list[tuple[int, int, float, int]] = []
    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        is_pi = 1 if (not b.GetIsAromatic() and bo >= 1.9) else 0
        bonds.append((u, v, bo, is_pi))
    return (
        x.astype(np.float16),
        bonds,
        c_vec.astype(np.float16),
        brk_pairs,
        frm_pairs,
        float(v_prog),
        float(is_stop),
    )


def _extract_arrow_smi_sparse(row: dict) -> tuple | None:
    """Parse SchwallerGroup `mech_smi_min` (`REACTANT_SMI|ARROW_CODES`) into compact sparse Explicit-H graph."""
    ms = row.get("mech_smi", "")
    if "|" not in ms:
        return None
    rct_s, arrow_s = ms.split("|", 1)
    m = Chem.MolFromSmiles(rct_s)
    if m is None or m.GetNumAtoms() < 2 or m.GetNumAtoms() > 72:
        return None
    mol_h = build_reactive_explicit_h_mol(m, max_total_atoms=88)
    n = mol_h.GetNumAtoms()
    if n < 2 or n > 88:
        return None

    map_to_idx: dict[int, int] = {}
    for a in mol_h.GetAtoms():
        mn = a.GetAtomMapNum()
        if mn > 0:
            map_to_idx[mn] = a.GetIdx()
    if len(map_to_idx) < 2:
        return None

    brk_set: set[tuple[int, int]] = set()
    frm_set: set[tuple[int, int]] = set()
    for tok in arrow_s.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        try:
            item = ast.literal_eval(tok)
        except Exception:
            continue
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        src, dst = item
        if isinstance(src, int) and isinstance(dst, int):
            if src in map_to_idx and dst in map_to_idx and src != dst:
                u, v = map_to_idx[src], map_to_idx[dst]
                frm_set.add((min(u, v), max(u, v)))
        elif isinstance(src, tuple) and len(src) == 2 and isinstance(dst, int):
            a_m, b_m = src
            if a_m in map_to_idx and b_m in map_to_idx:
                ua, ub = map_to_idx[a_m], map_to_idx[b_m]
                brk_set.add((min(ua, ub), max(ua, ub)))
                if dst in map_to_idx and dst not in (a_m, b_m):
                    ud = map_to_idx[dst]
                    # Choose pivot atom that is already bonded to dst (e.g. E2 / pi shift), else ub
                    if mol_h.GetBondBetweenAtoms(ua, ud) is not None and mol_h.GetBondBetweenAtoms(ub, ud) is None:
                        frm_set.add((min(ua, ud), max(ua, ud)))
                    else:
                        frm_set.add((min(ub, ud), max(ub, ud)))

    return _mol_to_sparse(
        mol_h,
        row.get("conditions", ""),
        list(brk_set),
        list(frm_set),
        float(row.get("v_progress", 0.8)),
        float(row.get("is_stop", 0.0)),
    )


def _extract_smirks_sparse(row: dict) -> tuple | None:
    smirks = row.get("smirks", "")
    if ">>" not in smirks:
        return None
    lhs_s, rhs_s = smirks.split(">>", 1)
    m_lhs = Chem.MolFromSmiles(lhs_s)
    m_rhs = Chem.MolFromSmiles(rhs_s)
    if m_lhs is None or m_rhs is None or m_lhs.GetNumAtoms() < 2 or m_lhs.GetNumAtoms() > 64:
        return None
    mol_h = build_reactive_explicit_h_mol(m_lhs, max_total_atoms=88)
    n = mol_h.GetNumAtoms()
    if n < 2 or n > 88:
        return None

    map_to_lhs: dict[int, int] = {}
    for a in mol_h.GetAtoms():
        mn = a.GetAtomMapNum()
        if mn > 0:
            map_to_lhs[mn] = a.GetIdx()
    if len(map_to_lhs) < 2:
        return None

    lhs_bo: dict[tuple[int, int], float] = {}
    for b in mol_h.GetBonds():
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

    brk_set: set[tuple[int, int]] = set()
    frm_set: set[tuple[int, int]] = set()
    for u, v in set(lhs_bo.keys()) | set(rhs_bo.keys()):
        bl = lhs_bo.get((u, v), 0.0)
        br = rhs_bo.get((u, v), 0.0)
        if br < bl - 0.1:
            brk_set.add((u, v))
        elif br > bl + 0.1:
            frm_set.add((u, v))

    # Also detect implicit H transfer
    lhs_h = {a.GetAtomMapNum(): int(a.GetTotalNumHs(includeNeighbors=True)) for a in m_lhs.GetAtoms() if a.GetAtomMapNum() > 0}
    rhs_h = {a.GetAtomMapNum(): int(a.GetTotalNumHs(includeNeighbors=True)) for a in m_rhs.GetAtoms() if a.GetAtomMapNum() > 0}
    donors = [mn for mn in map_to_lhs if rhs_h.get(mn, lhs_h.get(mn, 0)) < lhs_h.get(mn, 0)]
    acceptors = [mn for mn in map_to_lhs if rhs_h.get(mn, lhs_h.get(mn, 0)) > lhs_h.get(mn, 0)]
    if donors and acceptors:
        d_i, a_i = map_to_lhs[donors[0]], map_to_lhs[acceptors[0]]
        for nb in mol_h.GetAtomWithIdx(d_i).GetNeighbors():
            if nb.GetAtomicNum() == 1:
                h_i = nb.GetIdx()
                brk_set.add((min(d_i, h_i), max(d_i, h_i)))
                frm_set.add((min(a_i, h_i), max(a_i, h_i)))
                break

    return _mol_to_sparse(
        mol_h,
        row.get("conditions", ""),
        list(brk_set),
        list(frm_set),
        float(row.get("v_progress", 0.8)),
        float(row.get("is_stop", 0.0)),
    )


def _collate_sparse(batch: list) -> tuple[torch.Tensor, ...]:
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

    for i, (x16, bonds, c16, brk_p, frm_p, vp, st) in enumerate(batch):
        n = x16.shape[0]
        xs[i, :n] = x16.astype(np.float32)
        conds[i] = c16.astype(np.float32)
        mask[i, :n] = 1.0
        y_val[i, 0] = vp
        y_val[i, 1] = st

        a = np.eye(n, dtype=np.float32)
        ap = np.zeros((n, n), dtype=np.float32)
        for u, v, bo, is_pi in bonds:
            a[u, v] = bo
            a[v, u] = bo
            if is_pi:
                ap[u, v] = bo - 1.0
                ap[v, u] = bo - 1.0
        deg = np.sum(a, axis=1)
        d_inv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
        adjs[i, :n, :n] = a * d_inv[:, None] * d_inv[None, :]
        deg_p = np.sum(ap, axis=1)
        dp_inv = np.where(deg_p > 0, 1.0 / np.sqrt(np.maximum(deg_p, 1e-8)), 0.0).astype(np.float32)
        apis[i, :n, :n] = ap * dp_inv[:, None] * dp_inv[None, :]

        for u, v in brk_p:
            ybs[i, u, v] = 1.0
            ybs[i, v, u] = 1.0
        for u, v in frm_p:
            yfs[i, u, v] = 1.0
            yfs[i, v, u] = 1.0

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
    ap.add_argument("--train-jsonl", default="data/splits/l4_v5_100k_corpus.jsonl")
    ap.add_argument("--hidden-dim", type=int, default=896)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--vram-fraction", type=float, default=0.58)
    ap.add_argument("--init-ckpt", default="models/l4b_v4_explicit_h.pt")
    ap.add_argument("--save-ckpt", default="models/l4b_v5_100k_52m.pt")
    ap.add_argument("--out-onnx", default="models/l4b_v4_explicit_h.onnx")
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=0)
        torch.backends.cuda.matmul.allow_tf32 = True
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | VRAM cap={args.vram_fraction*100:.0f}% "
            f"(>=2 GB reserved free) | BF16 + GradCheckpoint",
            flush=True,
        )

    t0 = time.perf_counter()
    rows = [json.loads(l) for l in (ROOT / args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    samples = []
    with suppress_rdkit_warnings():
        for idx, row in enumerate(rows):
            item = _extract_arrow_smi_sparse(row) if row.get("fmt") == "arrow_smi" else _extract_smirks_sparse(row)
            if item is not None:
                samples.append(item)
            if (idx + 1) % 30000 == 0:
                print(f"  Parsed {idx + 1:,}/{len(rows):,} rows -> {len(samples):,} valid Explicit-H graphs ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"Extracted {len(samples):,} sparse Explicit-H ΔBE graphs from {len(rows):,} rows in {time.perf_counter()-t0:.1f}s", flush=True)

    rng = random.Random(42)
    rng.shuffle(samples)
    n_val = 1500
    val_samples = samples[:n_val]
    tr_samples = samples[n_val:]

    model = BondElectronFlowGNNv4(
        in_dim=NODE_FEAT_DIM_V4,
        cond_dim=COND_DIM_V4,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        dropout=0.10,
        use_checkpoint=use_cuda,
    ).to(device)
    if args.init_ckpt and (ROOT / args.init_ckpt).exists():
        model.load_state_dict(torch.load(str(ROOT / args.init_ckpt), map_location=device))
        print(f"Warm-started 52.41M GNN from {args.init_ckpt}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"BondElectronFlowGNNv4/v5 parameters: {n_params:,} | train={len(tr_samples):,} | val={len(val_samples):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    total_steps = args.epochs * math.ceil(len(tr_samples) / args.batch_size)
    warmup_steps = max(40, int(0.06 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    pos_w_brk = torch.tensor(28.0, device=device)
    pos_w_frm = torch.tensor(52.0, device=device)

    best_val_avg = -1.0
    best_state = None
    ckpt_path = ROOT / args.save_ckpt
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        rng.shuffle(tr_samples)
        chunks = [tr_samples[i : i + args.batch_size * 10] for i in range(0, len(tr_samples), args.batch_size * 10)]
        ordered = []
        for ch in chunks:
            ch.sort(key=lambda s: s[0].shape[0])
            ordered.extend(ch)

        tot_loss = 0.0
        n_batches = 0
        for i in range(0, len(ordered), args.batch_size):
            batch = ordered[i : i + args.batch_size]
            xs, adjs, apis, conds, ybs, yfs, mask, y_val = _collate_sparse(batch)
            drop_m = (torch.rand(conds.shape[0], 1) > 0.25).float()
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
                loss = loss_b + loss_f + 0.20 * loss_v

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            scheduler.step()
            tot_loss += float(loss.item())
            n_batches += 1

        # Batched GPU Validation on all 1,500 val graphs (takes ~2s!)
        model.eval()
        hit1_b = hit3_b = tot_b = 0
        hit1_f = hit3_f = tot_f = 0
        with torch.no_grad():
            for i in range(0, len(val_samples), 32):
                vb = val_samples[i : i + 32]
                xs, adjs, apis, conds, ybs, yfs, mask, _ = _collate_sparse(vb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    brk_l, frm_l, _ = model.forward_batched(
                        xs.to(device), adjs.to(device), apis.to(device), conds.to(device), mask.to(device)
                    )
                b_np = brk_l.float().cpu().numpy()
                f_np = frm_l.float().cpu().numpy()
                yb_np = ybs.numpy()
                yf_np = yfs.numpy()
                for j, item in enumerate(vb):
                    n = item[0].shape[0]
                    iu, iv = np.triu_indices(n, k=1)
                    if yb_np[j, iu, iv].sum() > 0:
                        tot_b += 1
                        sc = b_np[j, iu, iv]
                        top3 = np.argsort(sc)[-3:]
                        if yb_np[j, iu[top3[-1]], iv[top3[-1]]] > 0.5:
                            hit1_b += 1
                        if any(yb_np[j, iu[k], iv[k]] > 0.5 for k in top3):
                            hit3_b += 1
                    if yf_np[j, iu, iv].sum() > 0:
                        tot_f += 1
                        sc = f_np[j, iu, iv]
                        top3 = np.argsort(sc)[-3:]
                        if yf_np[j, iu[top3[-1]], iv[top3[-1]]] > 0.5:
                            hit1_f += 1
                        if any(yf_np[j, iu[k], iv[k]] > 0.5 for k in top3):
                            hit3_f += 1

        rb1, rb3 = hit1_b / max(1, tot_b), hit3_b / max(1, tot_b)
        rf1, rf3 = hit1_f / max(1, tot_f), hit3_f / max(1, tot_f)
        avg_sc = 0.25 * (rb1 + rf1 + rb3 + rf3)
        vram_str = ""
        if use_cuda:
            peak_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
            free_mb, _ = torch.cuda.mem_get_info(0)
            vram_str = f" | PeakVRAM={peak_mb:.0f}MB FreeVRAM={free_mb/(1024*1024):.0f}MB"
        print(
            f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | loss={tot_loss/max(1,n_batches):.4f} | "
            f"Val(1500) Break Top1={rb1*100:.1f}% Top3={rb3*100:.1f}% | "
            f"Form Top1={rf1*100:.1f}% Top3={rf3*100:.1f}%{vram_str}",
            flush=True,
        )
        if avg_sc > best_val_avg:
            best_val_avg = avg_sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, str(ckpt_path))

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
        f"Exported L4b v5 (100K-trained 52.41M) ONNX ({out_path.stat().st_size / (1024*1024):.1f} MB) "
        f"-> {out_path} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
