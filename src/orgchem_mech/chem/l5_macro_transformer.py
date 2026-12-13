"""L5: ~149M-Parameter Macro Forward Reaction SMILES Transformer (Encoder-Decoder).

Predicts Top-K canonical major products directly from `reactants > reagents` SMILES
using atom-level SMILES regex tokenization and a 9-Enc / 9-Dec Pre-Norm Transformer
(`d_model=768, n_heads=12, d_ff=3072`, PyTorch 2.x native Flash/SDPA attention).

Includes:
  - Exact zero-weight-change incremental Self-KV & Cross-KV cache (`decode_step_cached`)
  - GNMT length-penalized batched beam search
  - Batched multi-view / Randomized-SMILES Test-Time Augmentation (TTA) voting
  - `ORGCHEM_L5_MODEL` env-var override for clean checkpoint A/B evaluation
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any
import warnings

from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .rdkit_utils import suppress_rdkit_warnings


_SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


def tokenize_smiles(smi: str) -> list[str]:
    return _SMILES_REGEX.findall(smi.strip())


class SmilesVocab:
    """Compact atom-level SMILES tokenizer vocabulary."""

    def __init__(self, tokens: list[str]) -> None:
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, smi: str, max_len: int = 192, add_bos_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(t, UNK_ID) for t in tokenize_smiles(smi)]
        if add_bos_eos:
            ids = [BOS_ID] + ids[: max_len - 2] + [EOS_ID]
        else:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for i in ids:
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID):
                continue
            if 0 <= i < len(self.itos):
                tok = self.itos[i]
                if tok != "<unk>":
                    out.append(tok)
        return "".join(out)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"itos": self.itos}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SmilesVocab":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["itos"])


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class MacroReactionTransformer(nn.Module):
    """Pre-Norm Encoder-Decoder SMILES Transformer (~149M params at d=768, 9+9 layers)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        n_heads: int = 12,
        n_enc_layers: int = 9,
        n_dec_layers: int = 9,
        d_ff: int = 3072,
        dropout: float = 0.10,
        max_len: int = 256,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(d_model)
        self.use_checkpoint = use_checkpoint
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_enc_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers, norm=nn.LayerNorm(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights()
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[PAD_ID].zero_()

    def encode(self, src_ids: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.pos_enc(self.tok_emb(src_ids) * self.scale))
        if self.use_checkpoint and self.training:
            for layer in self.encoder.layers:
                x = checkpoint(layer, x, None, src_key_padding_mask, False, use_reentrant=False)
            return self.encoder.norm(x) if self.encoder.norm is not None else x
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_len = tgt_ids.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(t_len, device=tgt_ids.device, dtype=torch.bool)
        y = self.drop(self.pos_enc(self.tok_emb(tgt_ids) * self.scale))
        if self.use_checkpoint and self.training:
            for layer in self.decoder.layers:
                y = checkpoint(
                    layer, y, memory, causal_mask, None, tgt_key_padding_mask, memory_key_padding_mask, True, False,
                    use_reentrant=False,
                )
            out = self.decoder.norm(y) if self.decoder.norm is not None else y
        else:
            out = self.decoder(
                y,
                memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=True,
            )
        return self.lm_head(out)

    def precompute_cross_kv(self, memory: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Project encoder `memory` into per-layer `(K, V)` tensors `[B, H, S, D_h]` once."""
        bsz, src_len, d_model = memory.shape
        n_heads = self.decoder.layers[0].multihead_attn.num_heads
        head_dim = d_model // n_heads
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.decoder.layers:
            mha = layer.multihead_attn
            w = mha.in_proj_weight
            b = mha.in_proj_bias
            bk = b[d_model : 2 * d_model] if b is not None else None
            bv = b[2 * d_model :] if b is not None else None
            mk = F.linear(memory, w[d_model : 2 * d_model], bk).view(bsz, src_len, n_heads, head_dim).transpose(1, 2)
            mv = F.linear(memory, w[2 * d_model :], bv).view(bsz, src_len, n_heads, head_dim).transpose(1, 2)
            cross_kv.append((mk, mv))
        return cross_kv

    def decode_step_cached(
        self,
        tok_ids: torch.Tensor,
        step_idx: int,
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
        memory_attn_mask: torch.Tensor | None,
        self_kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None],
    ) -> torch.Tensor:
        """Exact single-token incremental decode step with self-KV and cross-KV caches.

        Returns `[B, Vocab]` logits for position `step_idx`, mutating `self_kv_caches` in place.
        """
        bsz = tok_ids.size(0)
        d_model = self.d_model
        n_heads = self.decoder.layers[0].self_attn.num_heads
        head_dim = d_model // n_heads

        emb = self.tok_emb(tok_ids.view(bsz, 1)) * self.scale
        pe = self.pos_enc.pe[:, step_idx : step_idx + 1].to(dtype=emb.dtype)
        x = self.drop(emb + pe)

        for i, layer in enumerate(self.decoder.layers):
            # 1. Pre-Norm Self-Attention (incremental KV append)
            h = layer.norm1(x)
            sa = layer.self_attn
            qkv = F.linear(h, sa.in_proj_weight, sa.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(bsz, 1, n_heads, head_dim).transpose(1, 2)
            k = k.view(bsz, 1, n_heads, head_dim).transpose(1, 2)
            v = v.view(bsz, 1, n_heads, head_dim).transpose(1, 2)
            prev = self_kv_caches[i]
            if prev is not None:
                k = torch.cat([prev[0], k], dim=2)
                v = torch.cat([prev[1], v], dim=2)
            self_kv_caches[i] = (k, v)
            sa_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            sa_out = sa_out.transpose(1, 2).contiguous().view(bsz, 1, d_model)
            x = x + layer.dropout1(sa.out_proj(sa_out))

            # 2. Pre-Norm Cross-Attention (cached memory K/V)
            h2 = layer.norm2(x)
            mha = layer.multihead_attn
            bq = mha.in_proj_bias[:d_model] if mha.in_proj_bias is not None else None
            q_m = F.linear(h2, mha.in_proj_weight[:d_model], bq).view(bsz, 1, n_heads, head_dim).transpose(1, 2)
            mem_k, mem_v = cross_kv[i]
            mha_out = F.scaled_dot_product_attention(
                q_m, mem_k, mem_v, attn_mask=memory_attn_mask, is_causal=False
            )
            mha_out = mha_out.transpose(1, 2).contiguous().view(bsz, 1, d_model)
            x = x + layer.dropout2(mha.out_proj(mha_out))

            # 3. Pre-Norm FFN
            h3 = layer.norm3(x)
            ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(h3))))
            x = x + layer.dropout3(ff)

        out = self.decoder.norm(x) if self.decoder.norm is not None else x
        return self.lm_head(out)[:, 0, :]

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        src_pad = src_ids.eq(PAD_ID)
        tgt_pad = tgt_in_ids.eq(PAD_ID)
        mem = self.encode(src_ids, src_pad)
        return self.decode(tgt_in_ids, mem, src_pad, tgt_pad)


_L5_MODEL: MacroReactionTransformer | None = None
_L5_VOCAB: SmilesVocab | None = None
_L5_DEVICE: torch.device | None = None
_L5_LOADED = False


def reload_l5_macro_predictor() -> tuple[MacroReactionTransformer, SmilesVocab, torch.device] | None:
    global _L5_MODEL, _L5_VOCAB, _L5_DEVICE, _L5_LOADED
    _L5_MODEL = None
    _L5_VOCAB = None
    _L5_DEVICE = None
    _L5_LOADED = False
    return get_l5_macro_predictor()


def get_l5_macro_predictor() -> tuple[MacroReactionTransformer, SmilesVocab, torch.device] | None:
    global _L5_MODEL, _L5_VOCAB, _L5_DEVICE, _L5_LOADED
    if _L5_LOADED:
        if _L5_MODEL is None or _L5_VOCAB is None or _L5_DEVICE is None:
            return None
        return _L5_MODEL, _L5_VOCAB, _L5_DEVICE
    _L5_LOADED = True
    root = Path(__file__).resolve().parents[3]
    override = os.environ.get("ORGCHEM_L5_MODEL")
    if override:
        ckpt_p = Path(override).expanduser()
        if not ckpt_p.is_absolute():
            ckpt_p = Path.cwd() / ckpt_p
    else:
        ckpt_p = root / "models" / "l5_macro_transformer_149m.pt"
    vocab_p = root / "models" / "l5_macro_vocab.json"
    if not ckpt_p.exists() or not vocab_p.exists():
        return None
    try:
        vocab = SmilesVocab.load(vocab_p)
        ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model = MacroReactionTransformer(
            vocab_size=len(vocab),
            d_model=int(cfg.get("d_model", 768)),
            n_heads=int(cfg.get("n_heads", 12)),
            n_enc_layers=int(cfg.get("n_enc_layers", 9)),
            n_dec_layers=int(cfg.get("n_dec_layers", 9)),
            d_ff=int(cfg.get("d_ff", 3072)),
            dropout=0.0,
        )
        model.load_state_dict(ckpt["model_state"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            try:
                model = model.to(dev, dtype=torch.bfloat16)
            except RuntimeError:
                warnings.warn(
                    "L5 Macro Transformer CUDA allocation failed; falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                torch.cuda.empty_cache()
                dev = torch.device("cpu")
                model = model.to(dev)
        else:
            model = model.to(dev)
        model.eval()
        _L5_MODEL, _L5_VOCAB, _L5_DEVICE = model, vocab, dev
        return _L5_MODEL, _L5_VOCAB, _L5_DEVICE
    except Exception:
        return None


def _canonical_input_group(text: str) -> str:
    """Preserve role, multiplicity, isotopes and stereochemistry; leave prose intact."""
    text = text.strip()
    if not text or any(c.isspace() for c in text):
        return text
    with suppress_rdkit_warnings():
        mol = Chem.MolFromSmiles(text)
    if mol is None:
        return text
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _build_tta_input_views(
    reactant_smiles: str,
    reagent_smiles: str,
    *,
    tta_views: int,
    include_merged_reagent_view: bool,
    solvent_smiles: str = "",
    canonicalize_inputs: bool = True,
) -> list[str]:
    """Construct canonical + optional reagent-merged + optional solvent + randomized-SMILES views."""
    normalize = _canonical_input_group if canonicalize_inputs else str.strip
    rct_clean = normalize(reactant_smiles)
    reag_clean = normalize(reagent_smiles)
    solv_clean = normalize(solvent_smiles or "")
    views: list[str] = []
    primary = f"{rct_clean}>{reag_clean}" if reag_clean else rct_clean
    views.append(primary)
    if include_merged_reagent_view and reag_clean and tta_views >= 1:
        merged = f"{rct_clean}.{reag_clean}"
        if merged not in views:
            views.append(merged)
    if solv_clean and tta_views >= 3:
        reag_toks = [t for t in reag_clean.split(".") if t]
        solv_toks = [t for t in solv_clean.split(".") if t and t not in reag_toks]
        if solv_toks:
            full_reag = ".".join(reag_toks + solv_toks)
            solv_view = f"{rct_clean}>{full_reag}"
            if solv_view not in views:
                views.append(solv_view)

    if tta_views <= len(views):
        return views[: max(1, tta_views)]

    rng = random.Random(20261128)
    rct_frags = [t.strip() for t in rct_clean.split(".") if t.strip()]
    reag_frags = [t.strip() for t in reag_clean.split(".") if t.strip()] if reag_clean else []
    with suppress_rdkit_warnings():
        rct_mols = [(t, Chem.MolFromSmiles(t)) for t in rct_frags]
        reag_mols = [(t, Chem.MolFromSmiles(t)) for t in reag_frags]

        def _rand_group(mols_list: list[tuple[str, Any]]) -> str:
            out: list[str] = []
            for tok, m in mols_list:
                if m is None or m.GetNumAtoms() < 2:
                    out.append(tok)
                    continue
                # doRandom=True consumes RDKit's process-wide RNG. Renumber with
                # this request's RNG so earlier predictions cannot change the views.
                order = list(range(m.GetNumAtoms()))
                rng.shuffle(order)
                view = Chem.RenumberAtoms(m, order)
                out.append(Chem.MolToSmiles(view, canonical=False, isomericSmiles=True))
            if len(out) > 1:
                rng.shuffle(out)
            return ".".join(out)

        attempts = 0
        while len(views) < tta_views and attempts < tta_views * 4:
            attempts += 1
            r_str = _rand_group(rct_mols)
            if reag_mols:
                if include_merged_reagent_view and (attempts % 3 == 0):
                    comb = rct_mols + reag_mols
                    rng.shuffle(comb)
                    cand = _rand_group(comb)
                else:
                    rg_str = _rand_group(reag_mols)
                    cand = f"{r_str}>{rg_str}"
            else:
                cand = r_str
            if cand and cand not in views:
                views.append(cand)
    return views


@torch.inference_mode()
def _beam_decode_batch(
    model: MacroReactionTransformer,
    vocab: SmilesVocab,
    dev: torch.device,
    src_strs: list[str],
    *,
    beam_size: int = 8,
    max_new_tokens: int = 112,
    length_penalty: float = 0.6,
    canonical_isomeric: bool = False,
) -> list[list[tuple[str, float]]]:
    """Run KV-cached, GNMT length-penalized pure-GPU beam search across `V` input views."""
    v_cnt = len(src_strs)
    enc_list = [vocab.encode(s, max_len=192, add_bos_eos=True) for s in src_strs]
    max_s = max(len(x) for x in enc_list)
    src_ids = torch.full((v_cnt, max_s), PAD_ID, dtype=torch.long, device=dev)
    for i, seq in enumerate(enc_list):
        src_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
    src_pad = src_ids.eq(PAD_ID)

    use_bf16 = dev.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        mem = model.encode(src_ids, src_pad)  # [V, S, D]
        mem_exp = mem.unsqueeze(1).expand(v_cnt, beam_size, -1, -1).reshape(v_cnt * beam_size, max_s, mem.size(-1))
        mem_pad_exp = src_pad.unsqueeze(1).expand(v_cnt, beam_size, -1).reshape(v_cnt * beam_size, max_s)
        memory_attn_mask = torch.where(mem_pad_exp, float("-inf"), 0.0)[:, None, None, :].to(dtype=mem_exp.dtype)
        cross_kv = model.precompute_cross_kv(mem_exp)
        self_kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(model.decoder.layers)

        scores = torch.full((v_cnt, beam_size), -1e9, dtype=torch.float32, device=dev)
        scores[:, 0] = 0.0
        finished = torch.zeros((v_cnt, beam_size), dtype=torch.bool, device=dev)
        fin_lens = torch.full((v_cnt, beam_size), float(max_new_tokens), dtype=torch.float32, device=dev)
        cur_toks = torch.full((v_cnt * beam_size,), BOS_ID, dtype=torch.long, device=dev)
        seqs = torch.full((v_cnt * beam_size, 1), BOS_ID, dtype=torch.long, device=dev)

        vocab_sz = len(vocab)
        v_offsets = (torch.arange(v_cnt, dtype=torch.long, device=dev) * beam_size).unsqueeze(1)

        for step_idx in range(max_new_tokens):
            logits = model.decode_step_cached(
                cur_toks, step_idx, cross_kv, memory_attn_mask, self_kv_caches
            ).float()
            log_p = F.log_softmax(logits, dim=-1).view(v_cnt, beam_size, vocab_sz)

            if finished.any():
                fin_mask = finished.unsqueeze(-1)
                log_p = log_p.masked_fill(fin_mask, -1e9)
                log_p[:, :, PAD_ID] = torch.where(finished, 0.0, log_p[:, :, PAD_ID])

            cand_raw = scores.unsqueeze(-1) + log_p  # [V, B, Vocab]
            if length_penalty > 0.0:
                cur_step_len = float(step_idx + 1)
                cand_len = torch.where(finished, fin_lens, cur_step_len).unsqueeze(-1).expand_as(cand_raw)
                lp_div = torch.pow((5.0 + cand_len) / 6.0, length_penalty)
                rank_sc = cand_raw / lp_div
            else:
                rank_sc = cand_raw

            _, top_idx = torch.topk(rank_sc.view(v_cnt, -1), beam_size, dim=-1)  # [V, B]
            beam_idx = top_idx // vocab_sz
            tok_idx = top_idx % vocab_sz
            scores = torch.gather(cand_raw.view(v_cnt, -1), 1, top_idx)

            gather_idx = (v_offsets + beam_idx).view(-1)
            prev_finished = torch.gather(finished, 1, beam_idx)
            prev_fin_lens = torch.gather(fin_lens, 1, beam_idx)
            newly_finished = (~prev_finished) & tok_idx.eq(EOS_ID)
            finished = prev_finished | newly_finished
            fin_lens = torch.where(newly_finished, float(step_idx + 1), prev_fin_lens)

            cur_toks = tok_idx.view(-1)
            seqs = torch.cat([seqs[gather_idx], cur_toks.unsqueeze(1)], dim=1)

            for li, kv in enumerate(self_kv_caches):
                if kv is not None:
                    self_kv_caches[li] = (kv[0].index_select(0, gather_idx), kv[1].index_select(0, gather_idx))

            k_done = min(5, beam_size)
            if (step_idx >= 12) and ((step_idx & 1) == 1) and bool(finished[:, :k_done].all()):
                break

        if length_penalty > 0.0:
            final_norm = scores / torch.pow((5.0 + fin_lens) / 6.0, length_penalty)
        else:
            final_norm = scores

        seqs_cpu = seqs.view(v_cnt, beam_size, -1).cpu().tolist()
        raw_cpu = scores.cpu().tolist()
        norm_cpu = final_norm.cpu().tolist()
        fin_lens_cpu = fin_lens.cpu().tolist()

    per_view_results: list[list[tuple[str, float]]] = []
    with suppress_rdkit_warnings():
        for v in range(v_cnt):
            best_by_smi: dict[str, tuple[float, float]] = {}
            order = sorted(range(beam_size), key=lambda b: norm_cpu[v][b], reverse=True)
            for b in order:
                raw_sc = raw_cpu[v][b]
                if raw_sc < -1e6:
                    continue
                tok_seq = seqs_cpu[v][b]
                raw_smi = vocab.decode(tok_seq)
                if not raw_smi:
                    continue
                m = Chem.MolFromSmiles(raw_smi)
                if m is None:
                    continue
                cs = Chem.MolToSmiles(m, isomericSmiles=canonical_isomeric, canonical=True)
                n_tok = max(1.0, float(fin_lens_cpu[v][b]))
                prob = float(math.exp(max(-20.0, raw_sc / n_tok)))
                norm_sc = norm_cpu[v][b]
                prev = best_by_smi.get(cs)
                if prev is None or norm_sc > prev[0]:
                    best_by_smi[cs] = (norm_sc, prob)
            ranked = sorted(best_by_smi.items(), key=lambda kv: kv[1][0], reverse=True)
            per_view_results.append([(smi, prob) for smi, (_, prob) in ranked[:beam_size]])
    return per_view_results


@torch.no_grad()
def predict_macro_products_beam(
    reactant_smiles: str,
    reagent_smiles: str = "",
    *,
    beam_size: int = 8,
    max_new_tokens: int = 112,
    length_penalty: float = 0.6,
    tta_views: int = 1,
    include_merged_reagent_view: bool = True,
    canonical_isomeric: bool = False,
    return_rich: bool = False,
    solvent_smiles: str = "",
) -> list[Any]:
    """Run KV-cached batched Beam Search (+ optional multi-view / TTA voting) on L5 Macro Transformer.

    Returns `[(canonical_product_smi, prob), ...]` by default, or rich dicts when `return_rich=True`.
    """
    bundle = get_l5_macro_predictor()
    if bundle is None:
        return []
    model, vocab, dev = bundle

    views = _build_tta_input_views(
        reactant_smiles,
        reagent_smiles,
        tta_views=tta_views,
        include_merged_reagent_view=include_merged_reagent_view,
        solvent_smiles=solvent_smiles,
    )
    per_view = _beam_decode_batch(
        model,
        vocab,
        dev,
        views,
        beam_size=beam_size,
        max_new_tokens=max_new_tokens,
        length_penalty=length_penalty,
        canonical_isomeric=canonical_isomeric,
    )
    merged = _aggregate_product_views(per_view, beam_size=beam_size)
    if return_rich:
        return merged
    return [(d["smiles"], d["prob"]) for d in merged]


def _aggregate_product_views(
    per_view: list[list[tuple[str, float]]], *, beam_size: int
) -> list[dict[str, Any]]:
    """Fuse canonical products without recalibrating the scores consumed by L6."""
    n_views = max(1, len(per_view))
    agg: dict[str, dict[str, Any]] = {}
    for view_list in per_view:
        for rank_idx, (smi, prob) in enumerate(view_list):
            rec = agg.get(smi)
            if rec is None:
                agg[smi] = {"smiles": smi, "sum_prob": prob, "max_prob": prob, "votes": 1, "best_rank": rank_idx}
            else:
                rec["sum_prob"] += prob
                rec["max_prob"] = max(rec["max_prob"], prob)
                rec["votes"] += 1
                rec["best_rank"] = min(rec["best_rank"], rank_idx)

    merged: list[dict[str, Any]] = []
    for rec in agg.values():
        avg_prob = float(rec["sum_prob"]) / float(n_views)
        vote_frac = float(rec["votes"]) / float(n_views)
        merged.append(
            {
                "smiles": rec["smiles"],
                "prob": round(avg_prob, 4),
                "max_prob": round(float(rec["max_prob"]), 4),
                "vote_frac": round(vote_frac, 4),
                "best_rank": int(rec["best_rank"]),
            }
        )
    merged.sort(key=lambda d: (d["prob"], d["vote_frac"], d["max_prob"]), reverse=True)
    return merged[:beam_size]


@torch.inference_mode()
def encode_smiles_batch_l5(
    smiles_list: list[str],
    *,
    max_len: int = 192,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run frozen L5 9-layer Transformer Encoder on `smiles_list`.

    Returns `(memory [B, S, D], src_pad [B, S])` on the L5 device, or `None` if L5 is unavailable.
    """
    bundle = get_l5_macro_predictor()
    if bundle is None or not smiles_list:
        return None
    model, vocab, dev = bundle
    enc_list = [vocab.encode(s, max_len=max_len, add_bos_eos=True) for s in smiles_list]
    max_s = max(len(x) for x in enc_list)
    src_ids = torch.full((len(smiles_list), max_s), PAD_ID, dtype=torch.long, device=dev)
    for i, seq in enumerate(enc_list):
        src_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
    src_pad = src_ids.eq(PAD_ID)
    use_bf16 = dev.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        mem = model.encode(src_ids, src_pad)
    return mem, src_pad


@torch.inference_mode()
def encode_smiles_pooled_l5(
    smiles_list: list[str],
    *,
    max_len: int = 192,
    batch_size: int = 128,
    to_cpu_fp16: bool = False,
) -> torch.Tensor | None:
    """Extract `[B, 1536]` pooled L5 encoder embeddings (`[mean_pool, bos_token]`)."""
    if not smiles_list:
        return None
    if get_l5_macro_predictor() is None:
        return None
    chunks: list[torch.Tensor] = []
    for start in range(0, len(smiles_list), max(1, batch_size)):
        sub = smiles_list[start : start + max(1, batch_size)]
        res = encode_smiles_batch_l5(sub, max_len=max_len)
        if res is None:
            return None
        mem, src_pad = res
        valid = (~src_pad).unsqueeze(-1).to(dtype=mem.dtype)
        mean_vec = (mem * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        bos_vec = mem[:, 0, :]
        pooled = torch.cat([mean_vec, bos_vec], dim=-1)
        if to_cpu_fp16:
            pooled = pooled.to(dtype=torch.float16, device="cpu")
        else:
            pooled = pooled.float()
        chunks.append(pooled)
    return torch.cat(chunks, dim=0)


_TF_PRIOR_CACHE: dict[str, tuple[float, float]] = {}
_TF_PRIOR_CACHE_MAX = 8192


@torch.inference_mode()
def score_candidates_tf_l5(
    src_strs: list[str],
    tgt_strs: list[str],
    *,
    batch_size: int = 64,
    src_max_len: int = 192,
    tgt_max_len: int = 128,
) -> tuple[list[float], list[float]] | None:
    """Compute teacher-forced L5 `(mean_logprob, sum_logprob)` for aligned `(src, tgt)` pairs."""
    if not src_strs or len(src_strs) != len(tgt_strs):
        return ([], []) if not src_strs and not tgt_strs else None
    bundle = get_l5_macro_predictor()
    if bundle is None:
        return None
    model, vocab, dev = bundle
    out_mean: list[float] = []
    out_sum: list[float] = []
    use_bf16 = dev.type == "cuda"

    for start in range(0, len(src_strs), max(1, batch_size)):
        s_chunk = src_strs[start : start + max(1, batch_size)]
        t_chunk = tgt_strs[start : start + max(1, batch_size)]
        src_ids_l = [vocab.encode(s, max_len=src_max_len, add_bos_eos=True) for s in s_chunk]
        tgt_ids_l = [vocab.encode(t, max_len=tgt_max_len, add_bos_eos=True) for t in t_chunk]
        ms = max(len(x) for x in src_ids_l)
        mt = max(2, max(len(x) for x in tgt_ids_l))
        bs = len(s_chunk)
        src_t = torch.full((bs, ms), PAD_ID, dtype=torch.long, device=dev)
        tgt_t = torch.full((bs, mt), PAD_ID, dtype=torch.long, device=dev)
        for j, (si, ti) in enumerate(zip(src_ids_l, tgt_ids_l)):
            src_t[j, : len(si)] = torch.tensor(si, dtype=torch.long, device=dev)
            tgt_t[j, : len(ti)] = torch.tensor(ti, dtype=torch.long, device=dev)
        tgt_in = tgt_t[:, :-1]
        tgt_out = tgt_t[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(src_t, tgt_in).float()
        log_p = F.log_softmax(logits, dim=-1)
        tok_lp = log_p.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1)
        mask = (~tgt_out.eq(PAD_ID)).float()
        s_lp = (tok_lp * mask).sum(dim=-1)
        n_tok = mask.sum(dim=-1).clamp_min(1.0)
        out_sum.extend(s_lp.cpu().tolist())
        out_mean.extend((s_lp / n_tok).cpu().tolist())
    return out_mean, out_sum


@torch.inference_mode()
def get_unconditional_prior_tf_l5(
    tgt_strs: list[str],
    *,
    batch_size: int = 64,
) -> list[tuple[float, float]] | None:
    """Return cached unconditional L5 `(mean_logprob, sum_logprob)` for `tgt_strs`."""
    if not tgt_strs:
        return []
    if get_l5_macro_predictor() is None:
        return None
    missing: list[str] = []
    seen_missing: set[str] = set()
    for t in tgt_strs:
        if t not in _TF_PRIOR_CACHE and t not in seen_missing:
            seen_missing.add(t)
            missing.append(t)
    if missing:
        res = score_candidates_tf_l5([""] * len(missing), missing, batch_size=batch_size)
        if res is None:
            return None
        m_lps, s_lps = res
        if len(_TF_PRIOR_CACHE) + len(missing) > _TF_PRIOR_CACHE_MAX:
            _TF_PRIOR_CACHE.clear()
        for t, ml, sl in zip(missing, m_lps, s_lps):
            _TF_PRIOR_CACHE[t] = (float(ml), float(sl))
    return [_TF_PRIOR_CACHE.get(t, (-2.0, -20.0)) for t in tgt_strs]
