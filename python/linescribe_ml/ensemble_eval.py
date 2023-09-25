"""Ensemble ROVER / log-posterior fusion evaluator across ConvBiGruCtc and VitSeqCtc checkpoints."""

from __future__ import annotations

import pathlib
import numpy as np
import torch
import torch.nn.functional as F

from .alphabet import decode_ctc_indices


def fuse_ctc_logits_batch(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    weight_a: float = 0.55,
    weight_b: float = 0.45,
    temp_a: float = 1.0,
    temp_b: float = 1.0,
) -> tuple[list[str], list[float]]:
    """Fuse frame-aligned logits from two heterogeneous architectures at identical T."""
    pa = F.softmax(logits_a / temp_a, dim=-1)
    pb = F.softmax(logits_b / temp_b, dim=-1)
    p_fused = weight_a * pa + weight_b * pb
    pred_ids = p_fused.argmax(dim=-1)
    texts: list[str] = []
    confs: list[float] = []
    for i in range(p_fused.shape[0]):
        seq = pred_ids[i].tolist()
        texts.append(decode_ctc_indices(seq))
        probs = [float(p_fused[i, t, idx].item()) for t, idx in enumerate(seq) if idx != 0]
        confs.append(float(np.mean(probs)) if probs else 0.25)
    return texts, confs


def verify_weight_archive_header(lsweights_path: pathlib.Path) -> dict:
    import json
    import struct

    data = lsweights_path.read_bytes()
    if data[:8] != b"LSWT0001":
        raise ValueError(f"Invalid magic in {lsweights_path}")
    header_len = struct.unpack("<I", data[8:12])[0]
    return json.loads(data[12 : 12 + header_len].decode("utf-8"))
