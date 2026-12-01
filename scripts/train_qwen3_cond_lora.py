"""Fine-tune Qwen3-4B (4-bit NF4) with QLoRA for Pre-Phase-1 Condition-to-JSON parsing.

Fits comfortably within 8 GB VRAM (RTX 4060 Laptop):
  - 4-bit NF4 base weights (`unsloth/Qwen3-4B-bnb-4bit`)
  - Gradient checkpointing + PagedAdamW8bit
  - Prompt tokens masked (`labels = -100`) so loss is computed ONLY on target JSON
  - Compact target JSON keys (excludes redundant `raw_conditions` / `l5_reagent_smiles`)
  - Zero-leakage verified against `sealed_forbidden | nl_cond_bench`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.llm_condition_parser import (  # noqa: E402
    DEFAULT_QWEN3_MODEL_DIR,
    _extract_json_object,
    build_condition_prompt,
    validate_and_canonicalize_condition_json,
)


def _compact_target_json(tj: dict[str, Any]) -> str:
    compact = {
        "active_reagent_smiles": tj.get("active_reagent_smiles", []),
        "catalyst_smiles": tj.get("catalyst_smiles", []),
        "solvent_smiles": tj.get("solvent_smiles", []),
        "workup_smiles": tj.get("workup_smiles", []),
        "alpb_solvent": tj.get("alpb_solvent", ""),
        "switches": tj.get("switches", {}),
        "hsab_softness": tj.get("hsab_softness", 0.5),
        "detected_reagent_tags": tj.get("detected_reagent_tags", []),
        "mechanism_family_priors": tj.get("mechanism_family_priors", []),
        "step_sequence": tj.get("step_sequence", []),
    }
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


class CondSftDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 576) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for r in rows:
            msgs = build_condition_prompt(r.get("substrate_smiles", ""), r.get("raw_conditions", ""))
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            tgt_str = _compact_target_json(r["target_json"])
            tgt_ids = tokenizer(tgt_str, add_special_tokens=False)["input_ids"] + [eos_id]

            # Keep complete target JSON; trim prompt head slightly only if exceeding max_len
            if len(prompt_ids) + len(tgt_ids) > max_len:
                keep_p = max(64, max_len - len(tgt_ids))
                prompt_ids = prompt_ids[-keep_p:]
            input_ids = (prompt_ids + tgt_ids)[:max_len]
            labels = ([-100] * len(prompt_ids) + tgt_ids)[:max_len]
            if any(l != -100 for l in labels):
                self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def _make_collate_fn(pad_id: int):
    def _collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
        labels = torch.full((bsz, max_l), -100, dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

    return _collate


@torch.no_grad()
def _eval_val_loss_and_json(
    model: Any,
    val_loader: DataLoader,
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    dev: torch.device,
    *,
    gen_n: int = 32,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    for batch in val_loader:
        inp = batch["input_ids"].to(dev)
        msk = batch["attention_mask"].to(dev)
        lbl = batch["labels"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, attention_mask=msk, labels=lbl)
        losses.append(float(out.loss.item()))

    # Batched greedy JSON generation accuracy on first `gen_n` val items
    json_ok = 0
    f1_sum = 0.0
    model.config.use_cache = True
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    eval_slice = val_rows[:gen_n]
    try:
        for start in range(0, len(eval_slice), 8):
            chunk = eval_slice[start : start + 8]
            prompts = [
                tokenizer.apply_chat_template(
                    build_condition_prompt(r.get("substrate_smiles", ""), r.get("raw_conditions", "")),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r in chunk
            ]
            toks = tokenizer(prompts, return_tensors="pt", padding=True).to(dev)
            plen = toks["input_ids"].shape[1]
            out_ids = model.generate(
                **toks,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for idx_c, r in enumerate(chunk):
                gen = tokenizer.decode(out_ids[idx_c][plen:], skip_special_tokens=True)
                obj = _extract_json_object(gen)
                if obj is not None:
                    json_ok += 1
                    pred = validate_and_canonicalize_condition_json(
                        obj, r.get("raw_conditions", ""), merge_deterministic=False
                    )
                    pa = {s for s in pred.active_reagent_smiles if s not in ("[Na+]", "[K+]", "[Li+]")}
                    ga = {s for s in r["target_json"].get("active_reagent_smiles", []) if s not in ("[Na+]", "[K+]", "[Li+]")}
                    if not pa and not ga:
                        f1_sum += 1.0
                    elif pa and ga and (pa & ga):
                        tp = len(pa & ga)
                        f1_sum += 2.0 * tp / (len(pa) + len(ga))
    finally:
        tokenizer.padding_side = orig_side
        model.config.use_cache = False
    return {
        "val_loss": round(sum(losses) / max(1, len(losses)), 4),
        "val_json_pct": round(100.0 * json_ok / max(1, len(eval_slice)), 2),
        "val_reag_f1_pct": round(100.0 * f1_sum / max(1, len(eval_slice)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_QWEN3_MODEL_DIR)
    ap.add_argument("--train-file", default="data/splits/llm_cond_sft_train.jsonl")
    ap.add_argument("--val-file", default="data/splits/llm_cond_sft_val.jsonl")
    ap.add_argument("--out-dir", default="models/qwen3_4b_cond_lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import bitsandbytes as bnb

    tr_p = Path(args.train_file) if Path(args.train_file).is_absolute() else (ROOT / args.train_file)
    va_p = Path(args.val_file) if Path(args.val_file).is_absolute() else (ROOT / args.val_file)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_rows = [json.loads(l) for l in tr_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in va_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_train > 0:
        tr_rows = tr_rows[: args.max_train]
    print(f"Loaded SFT train={len(tr_rows)}, val={len(va_rows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    tr_ds = CondSftDataset(tr_rows, tok, max_len=576)
    va_ds = CondSftDataset(va_rows, tok, max_len=576)
    collate = _make_collate_fn(tok.pad_token_id)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    total_micro = int(math.ceil(len(tr_loader) * args.epochs))
    total_opt_steps = max(1, total_micro // args.grad_accum)
    warmup_steps = max(10, int(0.05 * total_opt_steps))
    eval_every = max(80, total_opt_steps // 3)

    opt = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    dev = torch.device("cuda")

    t0 = time.perf_counter()
    best_score = (-1.0, 999.0)  # (val_reag_f1_pct, -val_loss)
    micro_step = 0
    opt_step = 0
    running_loss = 0.0
    log_hist: list[dict[str, Any]] = []

    opt.zero_grad()
    n_epochs_ceil = int(math.ceil(args.epochs))
    for ep in range(1, n_epochs_ceil + 1):
        model.train()
        for batch in tr_loader:
            if micro_step >= total_micro:
                break
            inp = batch["input_ids"].to(dev)
            msk = batch["attention_mask"].to(dev)
            lbl = batch["labels"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, attention_mask=msk, labels=lbl)
                loss = out.loss / float(args.grad_accum)
            loss.backward()
            running_loss += float(out.loss.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0 or micro_step == total_micro:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                opt_step += 1

                if opt_step % 25 == 0 or opt_step == 1:
                    avg_l = running_loss / float(args.grad_accum if opt_step > 1 else micro_step)
                    running_loss = 0.0
                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(
                        f"  [Ep {ep} | OptStep {opt_step}/{total_opt_steps}] "
                        f"loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} "
                        f"vram={vram_gb:.2f}GB ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )
                else:
                    running_loss = 0.0

                if opt_step % eval_every == 0 or micro_step == total_micro:
                    val_stats = _eval_val_loss_and_json(model, va_loader, va_rows, tok, dev, gen_n=16)
                    model.train()
                    print(f"  [VAL @ step {opt_step}] {val_stats}", flush=True)
                    log_hist.append({"opt_step": opt_step, **val_stats})
                    key = (val_stats["val_reag_f1_pct"], -val_stats["val_loss"])
                    if key > best_score:
                        best_score = key
                        model.save_pretrained(str(out_dir))
                        tok.save_pretrained(str(out_dir))
                        print(f"  -> Saved best LoRA adapter ({best_score}) -> {out_dir}", flush=True)

    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "best_score": {"val_reag_f1_pct": best_score[0], "val_loss": -best_score[1]},
                "total_opt_steps": opt_step,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "history": log_hist,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"QLoRA training complete in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
