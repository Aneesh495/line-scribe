"""Random-init neural handwriting recognizers: Conv-BiGRU-CTC and ViT-Encoder-CTC."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alphabet import VOCAB_SIZE


def init_weights_deterministic(model: nn.Module, seed: int) -> None:
    """Initialize all learnable weights from scratch using explicit seed (no pretrained weights)."""
    torch.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GRU):
            for name, p in m.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(p)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(p)
                elif "bias" in name:
                    nn.init.zeros_(p)


class ConvBiGruCtc(nn.Module):
    """Architecture A: 4-stage Conv stem (4x horizontal stride) + 2-layer BiGRU + CTC head."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden_dim: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        # Input: [B, 1, 48, W] (1.0 - paper_gray so ink > 0)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=(2, 2), padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=(2, 1), padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 96, kernel_size=3, stride=(2, 2), padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(96)
        self.conv4 = nn.Conv2d(96, 128, kernel_size=3, stride=(2, 1), padding=1, bias=True)
        self.bn4 = nn.BatchNorm2d(128)

        # Height 48 -> 24 -> 12 -> 6 -> 3. Flatten 3 * 128 = 384 features per frame.
        self.proj = nn.Linear(384, 160)
        self.gru = nn.GRU(
            input_size=160,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.head = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert 0=ink,1=paper to 1=ink,0=paper signal
        h = 1.0 - x
        h = F.relu(self.bn1(self.conv1(h)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))
        h = F.relu(self.bn4(self.conv4(h)))
        # [B, C=128, H=3, T] -> [B, T, C*H=384]
        b, c, hh, tt = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, tt, c * hh)
        h = F.relu(self.proj(h))
        seq, _ = self.gru(h)
        logits = self.head(seq)
        return logits


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn = attn.masked_fill(mask[:, None, None, :], float("-inf"))
        attn_w = F.softmax(attn, dim=-1)
        ctx = (attn_w @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.out_proj(ctx)
        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x, attn_w


class VitSeqCtc(nn.Module):
    """Architecture B: Vertical-strip Patch Stem + 3-layer Vision Transformer Encoder + CTC head."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 160, n_heads: int = 4, n_layers: int = 3) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        # Strip patch stem: 48x4 vertical strips via two strided convs + height collapse
        self.stem1 = nn.Conv2d(1, 48, kernel_size=3, stride=(2, 2), padding=1, bias=True)
        self.stem_bn1 = nn.BatchNorm2d(48)
        self.stem2 = nn.Conv2d(48, 96, kernel_size=3, stride=(2, 2), padding=1, bias=True)
        self.stem_bn2 = nn.BatchNorm2d(96)
        # Height 48 -> 24 -> 12. Vertical kernel (12, 1) collapses height cleanly.
        self.patch_proj = nn.Conv2d(96, d_model, kernel_size=(12, 1), stride=(1, 1), padding=0, bias=True)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_model * 2) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def _sinusoidal_pos(self, length: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(1, length, self.d_model, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = 1.0 - x
        h = F.gelu(self.stem_bn1(self.stem1(h)))
        h = F.gelu(self.stem_bn2(self.stem2(h)))
        h = self.patch_proj(h)  # [B, d_model, 1, T]
        h = h.squeeze(2).permute(0, 2, 1)  # [B, T, d_model]
        h = h + self._sinusoidal_pos(h.shape[1], h.device)
        for blk in self.blocks:
            h, _ = blk(h)
        h = self.final_norm(h)
        return self.head(h)
