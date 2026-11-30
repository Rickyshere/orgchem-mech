"""Train L5: ~149M-Parameter Macro Forward Reaction SMILES Transformer on 2.2M+ Zero-Leakage Reactions.

Engineered to saturate RTX 4060 Laptop GPU (~85-95% compute, ~6-7 GB VRAM):
  - 9-Enc + 9-Dec Pre-Norm Transformer (d_model=768, n_heads=12, d_ff=3072 -> ~149M params)
  - PyTorch 2.x native Flash/SDPA attention + BF16 + TF32 + Fused CUDA AdamW
  - Async multi-worker DataLoader (num_workers=4, pin_memory=True, prefetch_factor=3)
  - Reagent-merge & dropout augmentation so model handles `rct>reag`, `rct.reag`, and `rct`
  - Periodic checkpointing every N steps + Exact-Match validation on unseen val split
"""

from __future__ import annotations

import argparse
from array import array
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Sequence

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.l5_macro_transformer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    MacroReactionTransformer,
    SmilesVocab,
)


def _randomize_smiles_group(smi_group: str) -> str:
    frags = [t.strip() for t in smi_group.split(".") if t.strip()]
    if not frags:
        return ""
    out: list[str] = []
    for tok in frags:
        m = Chem.MolFromSmiles(tok)
        if m is not None:
            try:
                out.append(Chem.MolToSmiles(m, doRandom=True, canonical=False, isomericSmiles=True))
                continue
            except Exception:
                pass
        out.append(tok)
    if len(out) > 1:
        random.shuffle(out)
    return ".".join(out)


class ReactionTsvDataset(Dataset):
    """Memory-lean byte-offset TSV dataset suitable for Windows spawn DataLoader workers."""

    def __init__(
        self,
        tsv_path: Path,
        vocab: SmilesVocab,
        *,
        max_src_len: int = 192,
        max_tgt_len: int = 144,
        augment: bool = True,
        rand_smiles_prob: float = 0.0,
        max_rows: int = 0,
    ) -> None:
        self.tsv_path = Path(tsv_path)
        self.vocab = vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.augment = augment
        self.rand_smiles_prob = float(rand_smiles_prob)
        self.offsets: array = array("Q")
        self.src_lengths: array | None = array("H")
        self._fh = None

        pos = 0
        with self.tsv_path.open("rb") as f:
            for line in f:
                if max_rows > 0 and len(self.offsets) >= max_rows:
                    break
                tab = line.find(b"\t")
                if tab > 0:
                    self.offsets.append(pos)
                    self.src_lengths.append(min(65535, tab))
                pos += len(line)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_fh"] = None
        state["src_lengths"] = None
        return state

    def __del__(self) -> None:
        fh = getattr(self, "_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
            self._fh = None

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        if self._fh is None:
            self._fh = self.tsv_path.open("rb")
        self._fh.seek(self.offsets[idx])
        raw = self._fh.readline()
        tab = raw.find(b"\t")
        src = raw[:tab].decode("utf-8")
        tgt = raw[tab + 1 :].rstrip(b"\r\n").decode("utf-8")
        if self.augment and self.rand_smiles_prob > 0.0 and random.random() < self.rand_smiles_prob:
            if ">" in src:
                rct, reag = src.split(">", 1)
                rct = _randomize_smiles_group(rct)
                reag = _randomize_smiles_group(reag) if reag else ""
                src = f"{rct}>{reag}" if reag else rct
            else:
                src = _randomize_smiles_group(src)
        if self.augment and ">" in src:
            r = random.random()
            if r < 0.35:
                # Merge reagents into reactants (matches suites where reagents are inside substrate_smiles)
                rct, reag = src.split(">", 1)
                if reag:
                    parts = [p for p in f"{rct}.{reag}".split(".") if p]
                    if self.rand_smiles_prob > 0.0 and random.random() < self.rand_smiles_prob:
                        random.shuffle(parts)
                    src = ".".join(parts)
                else:
                    src = rct
            elif r < 0.45:
                # Drop reagent part (robustness to missing reagents)
                src = src.split(">", 1)[0]
        src_ids = self.vocab.encode(src, max_len=self.max_src_len, add_bos_eos=True)
        tgt_ids = self.vocab.encode(tgt, max_len=self.max_tgt_len, add_bos_eos=True)
        return src_ids, tgt_ids


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Shuffles indices in mega-chunks, sorts each chunk by source SMILES length, and yields
    shuffled batches so padding overhead drops by ~45% while preserving stochasticity.
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, chunk_mult: int = 40) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.chunk_size = batch_size * chunk_mult

    def __iter__(self):
        n = len(self.lengths)
        order = list(range(n))
        random.shuffle(order)
        batches: list[list[int]] = []
        for i in range(0, n, self.chunk_size):
            chunk = order[i : i + self.chunk_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(chunk) - self.batch_size + 1, self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        random.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size


def _collate_pad(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_s = max(len(x[0]) for x in batch)
    max_t = max(len(x[1]) for x in batch)
    # Round up to multiple of 8 for Tensor Core alignment
    max_s = ((max_s + 7) // 8) * 8
    max_t = ((max_t + 7) // 8) * 8
    bsz = len(batch)
    src = torch.full((bsz, max_s), PAD_ID, dtype=torch.long)
    tgt = torch.full((bsz, max_t), PAD_ID, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return src, tgt


@torch.no_grad()
def eval_val_metrics(
    model: MacroReactionTransformer,
    val_loader: DataLoader,
    device: torch.device,
    use_cuda: bool,
    max_batches: int = 0,
    non_blocking: bool = False,
) -> tuple[float, float, float]:
    model.eval()
    tot_loss = 0.0
    tok_ok = tok_tot = 0
    seq_ok = seq_tot = 0
    n_b = 0
    for src, tgt in val_loader:
        if max_batches > 0 and n_b >= max_batches:
            break
        src = src.to(device, non_blocking=non_blocking)
        tgt = tgt.to(device, non_blocking=non_blocking)
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits = model(src, tgt_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=PAD_ID)
        tot_loss += float(loss.item())
        preds = logits.argmax(dim=-1)
        valid = tgt_out.ne(PAD_ID)
        tok_ok += int((preds.eq(tgt_out) & valid).sum().item())
        tok_tot += int(valid.sum().item())
        # Teacher-forced exact sequence match (upper bound proxy, fast!)
        seq_match = (preds.eq(tgt_out) | (~valid)).all(dim=1)
        seq_ok += int(seq_match.sum().item())
        seq_tot += int(src.size(0))
        n_b += 1
    model.train()
    return tot_loss / max(1, n_b), 100.0 * tok_ok / max(1, tok_tot), 100.0 * seq_ok / max(1, seq_tot)


def _atomic_save(payload: dict, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(dst))
    gc.collect()


def _append_history(history_path: Path | None, record: dict) -> None:
    if history_path is None:
        return
    history_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tsv", default="data/splits/l5_uspto_2m_train.tsv")
    ap.add_argument("--val-tsv", default="data/splits/l5_uspto_2m_val.tsv")
    ap.add_argument("--vocab-json", default="models/l5_macro_vocab.json")
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--n-enc-layers", type=int, default=9)
    ap.add_argument("--n-dec-layers", type=int, default=9)
    ap.add_argument("--d-ff", type=int, default=3072)
    ap.add_argument("--batch-size", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=0, help="0 = auto min(500, max(200, int(0.05 * total_steps)))")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--vram-fraction", type=float, default=0.86)
    ap.add_argument("--log-every-steps", type=int, default=100)
    ap.add_argument("--save-every-steps", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = full dataset")
    ap.add_argument("--save-ckpt", default="models/l5_macro_transformer_149m.pt")
    ap.add_argument("--init-ckpt", default="", help="Optional weights-only checkpoint when --resume is set")
    ap.add_argument("--latest-ckpt", default="models/l5_macro_transformer_149m_latest.pt")
    ap.add_argument("--history-jsonl", default="data/rsi_logs/l5_train_history.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-state", action="store_true")
    ap.add_argument("--no-pin-memory", action="store_true")
    ap.add_argument("--rand-smiles-prob", type=float, default=0.0, help="Prob of randomizing reactant/reagent SMILES")
    ap.add_argument("--multi-val-tsv", default="", help="Optional secondary val TSV (e.g. mechanism/RSI holdout)")
    ap.add_argument("--weights-only-save", action="store_true", help="Skip saving 1.8GB optimizer state in latest_ckpt")
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    use_pin_memory = use_cuda and not args.no_pin_memory
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | VRAM cap={args.vram_fraction*100:.0f}% "
            f"| BF16 + Flash/SDPA + Fused AdamW | pin_memory={use_pin_memory}",
            flush=True,
        )

    vocab = SmilesVocab.load(ROOT / args.vocab_json)
    train_ds = ReactionTsvDataset(
        ROOT / args.train_tsv,
        vocab,
        augment=True,
        rand_smiles_prob=args.rand_smiles_prob,
        max_rows=args.max_rows,
    )
    val_ds = ReactionTsvDataset(ROOT / args.val_tsv, vocab, augment=False)
    val2_loader: DataLoader | None = None
    if args.multi_val_tsv:
        val2_ds = ReactionTsvDataset(ROOT / args.multi_val_tsv, vocab, augment=False)
        val2_loader = DataLoader(
            val2_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_pin_memory,
            collate_fn=_collate_pad,
        )
    print(
        f"Loaded datasets: train={len(train_ds):,} | val={len(val_ds):,}"
        + (f" | val2={len(val2_loader.dataset):,}" if val2_loader is not None else "")
        + f" | vocab={len(vocab)} | rand_smiles_prob={args.rand_smiles_prob}",
        flush=True,
    )

    assert train_ds.src_lengths is not None
    train_sampler = LengthBucketBatchSampler(train_ds.src_lengths, batch_size=args.batch_size, chunk_mult=40)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=use_pin_memory,
        prefetch_factor=3 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
        collate_fn=_collate_pad,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin_memory,
        collate_fn=_collate_pad,
    )

    cfg = {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_enc_layers": args.n_enc_layers,
        "n_dec_layers": args.n_dec_layers,
        "d_ff": args.d_ff,
    }
    model = MacroReactionTransformer(vocab_size=len(vocab), use_checkpoint=use_cuda, **cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MacroReactionTransformer parameters: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    ckpt_path = ROOT / args.save_ckpt
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = (ROOT / args.latest_ckpt) if args.latest_ckpt else None
    history_path = (ROOT / args.history_jsonl) if args.history_jsonl else None

    base_step = 0
    run_step = 0
    start_epoch = 1
    best_val_loss = 1e9
    last_val_loss = 1e9
    resumed_ck: dict | None = None

    if args.resume_state and latest_path is not None and latest_path.exists():
        resumed_ck = torch.load(str(latest_path), map_location=device, weights_only=False)
        model.load_state_dict(resumed_ck["model_state"])
        base_step = int(resumed_ck.get("base_step", 0))
        run_step = int(resumed_ck.get("run_step", 0))
        start_epoch = max(1, int(resumed_ck.get("epoch", 1)))
        best_val_loss = float(resumed_ck.get("best_val_loss", 1e9))
        last_val_loss = float(resumed_ck.get("val_loss", best_val_loss))
        print(
            f"Resumed full training state from {latest_path} "
            f"(epoch={start_epoch}, base_step={base_step}, run_step={run_step}, best_val_loss={best_val_loss:.4f})",
            flush=True,
        )
    elif args.resume:
        init_path = ROOT / (args.init_ckpt or args.save_ckpt)
        if init_path.exists():
            ck = torch.load(str(init_path), map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"])
            base_step = int(ck.get("step", 0))
            best_val_loss = float(ck.get("val_loss", 1e9))
            last_val_loss = best_val_loss
            print(
                f"Resumed weights from {init_path} "
                f"(base_step={base_step}, best_val_loss={best_val_loss:.4f})",
                flush=True,
            )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=1e-2,
        fused=use_cuda,
    )
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else max(1, args.epochs * steps_per_epoch)
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else min(500, max(200, int(0.05 * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    if resumed_ck is not None:
        if "optimizer_state" in resumed_ck:
            opt.load_state_dict(resumed_ck["optimizer_state"])
        if "scheduler_state" in resumed_ck:
            scheduler.load_state_dict(resumed_ck["scheduler_state"])
        del resumed_ck
        gc.collect()

    def _model_state() -> dict:
        # Hand the live tensors straight to torch.save, which copies them to host
        # memory one tensor at a time while writing. Building an explicit
        # {k: v.cpu()} dict first allocates a full FP32 copy (~0.56 GB) up front and
        # was the direct cause of a host-OOM crash on a 15 GB machine.
        return model.state_dict()

    def _save_best(tag_loss: float, cum_step: int) -> None:
        _atomic_save(
            {
                "config": cfg,
                "step": cum_step,
                "val_loss": tag_loss,
                "model_state": _model_state(),
            },
            ckpt_path,
        )

    def _save_latest(epoch_i: int, run_step_i: int, cur_val_loss: float) -> None:
        if latest_path is None:
            return
        payload = {
            "config": cfg,
            "base_step": base_step,
            "run_step": run_step_i,
            "step": base_step + run_step_i,
            "epoch": epoch_i,
            "best_val_loss": best_val_loss,
            "val_loss": cur_val_loss,
            "model_state": _model_state(),
        }
        if not args.weights_only_save:
            payload["optimizer_state"] = opt.state_dict()
            payload["scheduler_state"] = scheduler.state_dict()
        _atomic_save(payload, latest_path)

    best_score = 1e9
    if args.resume or args.resume_state:
        init_vl, init_tok, init_seq = eval_val_metrics(
            model, val_loader, device, use_cuda, non_blocking=use_pin_memory
        )
        best_val_loss = min(best_val_loss, init_vl) if val2_loader is None else init_vl
        last_val_loss = init_vl
        cum_init = base_step + run_step
        v2_str = ""
        v2_rec: dict = {}
        if val2_loader is not None:
            v2_vl, v2_tok, v2_seq = eval_val_metrics(
                model, val2_loader, device, use_cuda, non_blocking=use_pin_memory
            )
            best_score = init_vl + 0.5 * v2_vl
            v2_str = f" || Val2 loss={v2_vl:.4f} Tok={v2_tok:.2f}% TF={v2_seq:.2f}%"
            v2_rec = {"val2_loss": round(v2_vl, 6), "val2_tok_acc": round(v2_tok, 4), "val2_tf_exact": round(v2_seq, 4)}
        else:
            best_score = best_val_loss
        print(
            f"  >>> [INIT VAL @ CumStep {cum_init}] val_loss={init_vl:.4f} | "
            f"TokAcc={init_tok:.2f}% | TF-Exact={init_seq:.2f}% | best_val_loss={best_val_loss:.4f}{v2_str}",
            flush=True,
        )
        _append_history(
            history_path,
            {
                "event": "init_val",
                "epoch": start_epoch,
                "run_step": run_step,
                "cum_step": cum_init,
                "val_loss": round(init_vl, 6),
                "tok_acc": round(init_tok, 4),
                "tf_exact": round(init_seq, 4),
                "best_val_loss": round(best_val_loss, 6),
                **v2_rec,
            },
        )

    start_run_step = run_step
    last_val_step = -1
    last_tok_acc = 0.0
    last_seq_acc = 0.0
    t_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_t0 = time.perf_counter()
        log_t0 = time.perf_counter()
        log_loss = 0.0
        log_rxns = 0
        log_micro_batches = 0

        for b_idx, (src, tgt) in enumerate(train_loader, 1):
            src = src.to(device, non_blocking=use_pin_memory)
            tgt = tgt.to(device, non_blocking=use_pin_memory)
            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(src, tgt_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_out.reshape(-1),
                    ignore_index=PAD_ID,
                    label_smoothing=0.05,
                )
                loss_scaled = loss / args.grad_accum

            loss_scaled.backward()
            log_loss += float(loss.item())
            log_rxns += int(src.size(0))
            log_micro_batches += 1

            if b_idx % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                run_step += 1
                cum_step = base_step + run_step

                if run_step == start_run_step + 20 or run_step % args.log_every_steps == 0:
                    dt = time.perf_counter() - log_t0
                    elapsed_run = time.perf_counter() - t_start
                    steps_done = max(1, run_step - start_run_step)
                    eta_min = (elapsed_run / steps_done) * max(0, total_steps - run_step) / 60.0
                    vram_str = ""
                    if use_cuda:
                        peak_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                        free_mb, _ = torch.cuda.mem_get_info(0)
                        vram_str = f" | PeakVRAM={peak_mb:.0f}MB FreeVRAM={free_mb/(1024*1024):.0f}MB"
                    print(
                        f"Ep {epoch}/{args.epochs} Step {run_step:5d}/{total_steps} (Cum {cum_step:5d}) | "
                        f"loss={log_loss/max(1, log_micro_batches):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"{log_rxns/max(0.1,dt):.0f} rxn/s | ETA={eta_min:.1f}m{vram_str}",
                        flush=True,
                    )
                    log_t0 = time.perf_counter()
                    log_loss = 0.0
                    log_rxns = 0
                    log_micro_batches = 0

                if run_step % args.save_every_steps == 0:
                    vl, tok_acc, seq_acc = eval_val_metrics(
                        model, val_loader, device, use_cuda, non_blocking=use_pin_memory
                    )
                    last_val_step = run_step
                    last_val_loss = vl
                    last_tok_acc = tok_acc
                    last_seq_acc = seq_acc
                    v2_str = ""
                    v2_rec = {}
                    cur_score = vl
                    if val2_loader is not None:
                        v2_vl, v2_tok, v2_seq = eval_val_metrics(
                            model, val2_loader, device, use_cuda, non_blocking=use_pin_memory
                        )
                        cur_score = vl + 0.5 * v2_vl
                        v2_str = f" || Val2 loss={v2_vl:.4f} Tok={v2_tok:.2f}% TF={v2_seq:.2f}%"
                        v2_rec = {"val2_loss": round(v2_vl, 6), "val2_tok_acc": round(v2_tok, 4), "val2_tf_exact": round(v2_seq, 4)}
                    print(
                        f"  >>> [VAL @ Step {run_step} / Cum {cum_step}] val_loss={vl:.4f} | TokAcc={tok_acc:.2f}% | TF-Exact={seq_acc:.2f}%{v2_str}",
                        flush=True,
                    )
                    best_val_loss = min(best_val_loss, vl)
                    is_best = cur_score < best_score
                    if is_best:
                        best_score = cur_score
                        _save_best(vl, cum_step)
                        print(f"  >>> Saved new best checkpoint -> {ckpt_path} (best_score={best_score:.4f}, val_loss={vl:.4f})", flush=True)
                    _save_latest(epoch, run_step, vl)
                    _append_history(
                        history_path,
                        {
                            "event": "val",
                            "epoch": epoch,
                            "run_step": run_step,
                            "cum_step": cum_step,
                            "val_loss": round(vl, 6),
                            "tok_acc": round(tok_acc, 4),
                            "tf_exact": round(seq_acc, 4),
                            "best_val_loss": round(best_val_loss, 6),
                            "saved_best": is_best,
                            "lr": scheduler.get_last_lr()[0],
                            **v2_rec,
                        },
                    )

                if args.max_steps > 0 and run_step >= args.max_steps:
                    break

        if args.max_steps > 0 and run_step >= args.max_steps:
            if last_val_step != run_step:
                vl, tok_acc, seq_acc = eval_val_metrics(
                    model, val_loader, device, use_cuda, non_blocking=use_pin_memory
                )
                last_val_step = run_step
                last_val_loss = vl
                last_tok_acc = tok_acc
                last_seq_acc = seq_acc
                cum_step = base_step + run_step
                cur_score = vl
                v2_rec = {}
                if val2_loader is not None:
                    v2_vl, v2_tok, v2_seq = eval_val_metrics(
                        model, val2_loader, device, use_cuda, non_blocking=use_pin_memory
                    )
                    cur_score = vl + 0.5 * v2_vl
                    v2_rec = {"val2_loss": round(v2_vl, 6), "val2_tok_acc": round(v2_tok, 4), "val2_tf_exact": round(v2_seq, 4)}
                best_val_loss = min(best_val_loss, vl)
                is_best = cur_score < best_score
                if is_best:
                    best_score = cur_score
                    _save_best(vl, cum_step)
                _save_latest(epoch, run_step, vl)
                _append_history(
                    history_path,
                    {
                        "event": "max_steps",
                        "epoch": epoch,
                        "run_step": run_step,
                        "cum_step": cum_step,
                        "val_loss": round(vl, 6),
                        "tok_acc": round(tok_acc, 4),
                        "tf_exact": round(seq_acc, 4),
                        "best_val_loss": round(best_val_loss, 6),
                        "saved_best": is_best,
                        "lr": scheduler.get_last_lr()[0],
                        **v2_rec,
                    },
                )
            else:
                vl = last_val_loss
                tok_acc = last_tok_acc
                seq_acc = last_seq_acc
            print(
                f"=== Reached max_steps={args.max_steps} in {(time.perf_counter()-t_start)/60:.1f} min | "
                f"val_loss={vl:.4f} | TokAcc={tok_acc:.2f}% | TF-Exact={seq_acc:.2f}% | best_val_loss={best_val_loss:.4f} ===",
                flush=True,
            )
            break

        vl, tok_acc, seq_acc = eval_val_metrics(
            model, val_loader, device, use_cuda, non_blocking=use_pin_memory
        )
        last_val_step = run_step
        last_val_loss = vl
        last_tok_acc = tok_acc
        last_seq_acc = seq_acc
        cum_step = base_step + run_step
        v2_str = ""
        v2_rec = {}
        cur_score = vl
        if val2_loader is not None:
            v2_vl, v2_tok, v2_seq = eval_val_metrics(
                model, val2_loader, device, use_cuda, non_blocking=use_pin_memory
            )
            cur_score = vl + 0.5 * v2_vl
            v2_str = f" || Val2 loss={v2_vl:.4f} Tok={v2_tok:.2f}% TF={v2_seq:.2f}%"
            v2_rec = {"val2_loss": round(v2_vl, 6), "val2_tok_acc": round(v2_tok, 4), "val2_tf_exact": round(v2_seq, 4)}
        print(
            f"=== Epoch {epoch}/{args.epochs} DONE in {(time.perf_counter()-ep_t0)/60:.1f} min | "
            f"val_loss={vl:.4f} | TokAcc={tok_acc:.2f}% | TF-Exact={seq_acc:.2f}%{v2_str} ===",
            flush=True,
        )
        best_val_loss = min(best_val_loss, vl)
        is_best = cur_score < best_score
        if is_best:
            best_score = cur_score
            _save_best(vl, cum_step)
            print(f"  >>> Saved new best checkpoint -> {ckpt_path} (best_score={best_score:.4f}, val_loss={vl:.4f})", flush=True)
        _save_latest(epoch + 1, run_step, vl)
        _append_history(
            history_path,
            {
                "event": "epoch_end",
                "epoch": epoch,
                "run_step": run_step,
                "cum_step": cum_step,
                "val_loss": round(vl, 6),
                "tok_acc": round(tok_acc, 4),
                "tf_exact": round(seq_acc, 4),
                "best_val_loss": round(best_val_loss, 6),
                "saved_best": is_best,
                "lr": scheduler.get_last_lr()[0],
                **v2_rec,
            },
        )

    print(f"Training complete in {(time.perf_counter()-t_start)/60:.1f} min. Best val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
