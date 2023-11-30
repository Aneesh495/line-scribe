"""Conformer-CTC handwriting recognizer combining Macaron FFN, MHSA, and depthwise conv."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alphabet import VOCAB_SIZE


class FeedForwardModule(nn.Module):
    """Half-step residual Macaron feed-forward block with Swish activation."""

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        inner = d_model * expansion
        self.norm = nn.LayerNorm(d_model)
        self.lin1 = nn.Linear(d_model, inner)
        self.lin2 = nn.Linear(inner, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.lin1(h))
        h = self.drop(h)
        h = self.lin2(h)
        return x + 0.5 * self.drop(h)


class ConformerConvModule(nn.Module):
    """Pointwise GLU -> 1D depthwise conv -> GroupNorm/LayerNorm -> Swish -> pointwise proj."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        pad = (kernel_size - 1) // 2
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=pad, groups=d_model
        )
        self.gn = nn.GroupNorm(num_groups=8, num_channels=d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.norm(x).transpose(1, 2)  # [B, C, T]
        a, b = self.pw_in(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = F.silu(self.gn(self.dw(h)))
        h = self.pw_out(h).transpose(1, 2)
        return x + self.drop(h)


class ConformerBlock(nn.Module):
    """Full Conformer block: 0.5 FFN -> MHSA -> Conv -> 0.5 FFN -> LayerNorm."""

    def __init__(
        self, d_model: int = 128, n_heads: int = 4, kernel_size: int = 7, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.ff1 = FeedForwardModule(d_model, expansion=2, dropout=dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.conv = ConformerConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.ff2 = FeedForwardModule(d_model, expansion=2, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ff1(x)
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = self.conv(x)
        x = self.ff2(x)
        return self.out_norm(x)


class ConformerCtc(nn.Module):
    """Conv2d subsampling stem + sinusoidal positional encoding + stacked Conformer blocks + CTC head."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Conv2d(96, d_model, kernel_size=(12, 1))
        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    @staticmethod
    def build_pos_encoding(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / float(d_model))
        )
        pe = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: [B, 1, 48, W]
        h = self.stem(img)
        h = self.proj(h).squeeze(2).transpose(1, 2)  # [B, T, d_model]
        h = h + self.build_pos_encoding(h.size(1), self.d_model, h.device)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
