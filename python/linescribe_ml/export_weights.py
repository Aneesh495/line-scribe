"""Export trained PyTorch ConvBiGruCtc and VitSeqCtc checkpoints to compact .lsweights binary format."""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import numpy as np
import torch
import torch.nn as nn

from .alphabet import ALPHABET_CHARS


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float32)
        if conv.bias is not None
        else np.zeros(conv.out_channels, dtype=np.float32)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    scale = gamma / np.sqrt(var + float(bn.eps))
    w_fused = w * scale[:, None, None, None]
    b_fused = (b - mean) * scale + beta
    return np.ascontiguousarray(w_fused, dtype=np.float32), np.ascontiguousarray(b_fused, dtype=np.float32)


def export_model_weights(
    model: nn.Module,
    architecture: str,
    seed: int,
    temperature: float,
    out_path: pathlib.Path,
    metadata: dict | None = None,
) -> dict:
    """Serialize model tensors (with fused Conv+BN) into LSWT0001 binary format."""
    model.eval()
    tensors: list[tuple[str, np.ndarray]] = []

    if architecture == "conv_bi_gru_ctc":
        for idx, (conv_attr, bn_attr) in enumerate(
            [("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3"), ("conv4", "bn4")], start=1
        ):
            wf, bf = fuse_conv_bn(getattr(model, conv_attr), getattr(model, bn_attr))
            tensors.append((f"conv{idx}.weight", wf))
            tensors.append((f"conv{idx}.bias", bf))
        for name in ("proj.weight", "proj.bias", "head.weight", "head.bias"):
            p = dict(model.named_parameters())[name]
            tensors.append((name, np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32)))
        for name, p in model.gru.named_parameters():
            tensors.append((f"gru.{name}", np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32)))
    elif architecture == "vit_seq_ctc":
        for idx, (conv_attr, bn_attr) in enumerate(
            [("stem1", "stem_bn1"), ("stem2", "stem_bn2")], start=1
        ):
            wf, bf = fuse_conv_bn(getattr(model, conv_attr), getattr(model, bn_attr))
            tensors.append((f"stem{idx}.weight", wf))
            tensors.append((f"stem{idx}.bias", bf))
        for name, p in model.named_parameters():
            if name.startswith(("stem1.", "stem2.", "stem_bn1.", "stem_bn2.")):
                continue
            tensors.append((name, np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32)))
    else:
        raise ValueError(f"Unsupported architecture for export: {architecture}")

    blob = bytearray()
    tensor_index = []
    for name, arr in tensors:
        raw = arr.astype("<f4", copy=False).tobytes()
        offset = len(blob)
        blob.extend(raw)
        tensor_index.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "offset_bytes": offset,
                "len_bytes": len(raw),
            }
        )

    blob_sha = hashlib.sha256(bytes(blob)).hexdigest()
    header = {
        "format": "LSWT0001",
        "architecture": architecture,
        "seed": seed,
        "temperature": float(temperature),
        "alphabet": ALPHABET_CHARS,
        "vocab_size": len(ALPHABET_CHARS) + 1,
        "tensor_blob_sha256": blob_sha,
        "tensors": tensor_index,
        "metadata": metadata or {},
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"LSWT0001")
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        f.write(blob)

    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "file_sha256": file_sha,
        "tensor_blob_sha256": blob_sha,
        "bytes": out_path.stat().st_size,
        "num_tensors": len(tensor_index),
    }
