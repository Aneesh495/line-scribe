"""Autoregressive Cross-Attention Vision Transformer recognizer with glyph-alignment maps."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alphabet import VOCAB_SIZE
from .models import TransformerBlock


class VitCrossAttn(nn.Module):
    """Patch-Column ViT encoder paired with a causal + cross-attention character decoder."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 160,
        n_heads: int = 4,
        enc_layers: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.bos_id = vocab_size
        self.eos_id = vocab_size + 1

        self.stem1 = nn.Conv2d(1, 48, kernel_size=3, stride=(2, 2), padding=1)
        self.stem_bn1 = nn.BatchNorm2d(48)
        self.stem2 = nn.Conv2d(48, 96, kernel_size=3, stride=(2, 2), padding=1)
        self.stem_bn2 = nn.BatchNorm2d(96)
        self.patch_proj = nn.Conv2d(96, d_model, kernel_size=(12, 1), stride=(1, 1))
        self.enc_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_model * 2) for _ in range(enc_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        self.tok_emb = nn.Embedding(vocab_size + 2, d_model)
        self.dec_norm1 = nn.LayerNorm(d_model)
        self.dec_self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.dec_norm2 = nn.LayerNorm(d_model)
        self.dec_cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.dec_norm3 = nn.LayerNorm(d_model)
        self.dec_fc1 = nn.Linear(d_model, d_model * 2)
        self.dec_fc2 = nn.Linear(d_model * 2, d_model)
        self.dec_head = nn.Linear(d_model, vocab_size + 2)
        self.ctc_aux_head = nn.Linear(d_model, vocab_size)

    def _pos_enc(self, length: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(1, length, self.d_model, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = 1.0 - x
        h = F.gelu(self.stem_bn1(self.stem1(h)))
        h = F.gelu(self.stem_bn2(self.stem2(h)))
        h = self.patch_proj(h).squeeze(2).permute(0, 2, 1)
        h = h + self._pos_enc(h.shape[1], h.device)
        for blk in self.enc_blocks:
            h, _ = blk(h)
        return self.enc_norm(h)

    def forward(
        self, x: torch.Tensor, tgt_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mem = self.encode(x)
        ctc_logits = self.ctc_aux_head(mem)

        b, s = tgt_tokens.shape
        q = self.tok_emb(tgt_tokens) + self._pos_enc(s, tgt_tokens.device)
        causal_mask = torch.triu(torch.ones((s, s), device=q.device, dtype=torch.bool), diagonal=1)

        q_n1 = self.dec_norm1(q)
        sa_out, _ = self.dec_self_attn(q_n1, q_n1, q_n1, attn_mask=causal_mask)
        q = q + sa_out

        q_n2 = self.dec_norm2(q)
        ca_out, cross_weights = self.dec_cross_attn(q_n2, mem, mem, need_weights=True)
        q = q + ca_out

        q_n3 = self.dec_norm3(q)
        q = q + self.dec_fc2(F.gelu(self.dec_fc1(q_n3)))
        dec_logits = self.dec_head(q)
        return dec_logits, ctc_logits, cross_weights
