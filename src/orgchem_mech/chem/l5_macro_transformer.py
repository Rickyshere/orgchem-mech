"""L5: ~149M-Parameter Macro Forward Reaction SMILES Transformer (Encoder-Decoder).

Predicts Top-K canonical major products directly from `reactants > reagents` SMILES
using atom-level SMILES regex tokenization and a 9-Enc / 9-Dec Pre-Norm Transformer
(`d_model=768, n_heads=12, d_ff=3072`, PyTorch 2.x native Flash/SDPA attention).

Designed to pair with `unfold_macro_pathway_to_elementary_chain` (A* elementary unfolding
+ L4b GNN + MechGate electron-conservation verification).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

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

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        src_pad = src_ids.eq(PAD_ID)
        tgt_pad = tgt_in_ids.eq(PAD_ID)
        mem = self.encode(src_ids, src_pad)
        return self.decode(tgt_in_ids, mem, src_pad, tgt_pad)


_L5_MODEL: MacroReactionTransformer | None = None
_L5_VOCAB: SmilesVocab | None = None
_L5_DEVICE: torch.device | None = None
_L5_LOADED = False


def get_l5_macro_predictor() -> tuple[MacroReactionTransformer, SmilesVocab, torch.device] | None:
    global _L5_MODEL, _L5_VOCAB, _L5_DEVICE, _L5_LOADED
    if _L5_LOADED:
        if _L5_MODEL is None or _L5_VOCAB is None or _L5_DEVICE is None:
            return None
        return _L5_MODEL, _L5_VOCAB, _L5_DEVICE
    _L5_LOADED = True
    root = Path(__file__).resolve().parents[3]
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
            model = model.to(dev, dtype=torch.bfloat16)
        else:
            model = model.to(dev)
        model.eval()
        _L5_MODEL, _L5_VOCAB, _L5_DEVICE = model, vocab, dev
        return _L5_MODEL, _L5_VOCAB, _L5_DEVICE
    except Exception:
        return None


@torch.no_grad()
def predict_macro_products_beam(
    reactant_smiles: str,
    reagent_smiles: str = "",
    *,
    beam_size: int = 5,
    max_new_tokens: int = 128,
) -> list[tuple[str, float]]:
    """Run batched Beam Search on L5 Macro Transformer -> list of `(canonical_product_smi, prob)`."""
    bundle = get_l5_macro_predictor()
    if bundle is None:
        return []
    model, vocab, dev = bundle
    src_str = f"{reactant_smiles.strip()}>{reagent_smiles.strip()}" if reagent_smiles.strip() else reactant_smiles.strip()
    src_ids = torch.tensor([vocab.encode(src_str, max_len=192, add_bos_eos=True)], dtype=torch.long, device=dev)
    src_pad = src_ids.eq(PAD_ID)

    use_bf16 = dev.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        mem = model.encode(src_ids, src_pad)  # [1, S, D]
        mem = mem.expand(beam_size, -1, -1)
        mem_pad = src_pad.expand(beam_size, -1)

        seqs = torch.full((beam_size, 1), BOS_ID, dtype=torch.long, device=dev)
        scores = torch.full((beam_size,), -1e9, dtype=torch.float32, device=dev)
        scores[0] = 0.0
        finished = torch.zeros(beam_size, dtype=torch.bool, device=dev)

        for _ in range(max_new_tokens):
            logits = model.decode(seqs, mem, mem_pad)[:, -1, :].float()  # [B, V]
            log_p = F.log_softmax(logits, dim=-1)
            # Keep finished beams frozen on EOS/PAD
            if finished.any():
                log_p[finished] = -1e9
                log_p[finished, PAD_ID] = 0.0

            cand_scores = scores.unsqueeze(1) + log_p  # [B, V]
            flat = cand_scores.view(-1)
            top_sc, top_idx = torch.topk(flat, beam_size)
            vocab_sz = log_p.size(-1)
            beam_idx = top_idx // vocab_sz
            tok_idx = top_idx % vocab_sz

            seqs = torch.cat([seqs[beam_idx], tok_idx.unsqueeze(1)], dim=1)
            scores = top_sc
            finished = finished[beam_idx] | tok_idx.eq(EOS_ID)
            if finished.all():
                break

    results: list[tuple[str, float]] = []
    seen: set[str] = set()
    with suppress_rdkit_warnings():
        for b in range(beam_size):
            raw_smi = vocab.decode(seqs[b].tolist())
            if not raw_smi:
                continue
            m = Chem.MolFromSmiles(raw_smi)
            if m is None:
                continue
            cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            if cs in seen:
                continue
            seen.add(cs)
            # Length-normalized confidence score
            n_tok = max(1, (seqs[b] != PAD_ID).sum().item() - 1)
            prob = float(math.exp(max(-20.0, float(scores[b].item()) / n_tok)))
            results.append((cs, round(prob, 4)))
    return results
