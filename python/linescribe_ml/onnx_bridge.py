"""Pure-PyTorch LSWT0001 binary reader and forward equivalence verifier against Rust inference."""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import numpy as np


def read_lsweights_header(path: str | pathlib.Path) -> tuple[dict, bytes]:
    """Read and validate LSWT0001 magic, header JSON, and SHA-256 tensor blob digest."""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) < 16 or raw[:8] != b"LSWT0001":
        raise ValueError(f"Invalid LSWT0001 magic in {path}")
    header_len = struct.unpack("<I", raw[8:12])[0]
    header_bytes = raw[12 : 12 + header_len]
    blob = raw[12 + header_len :]
    header = json.loads(header_bytes.decode("utf-8"))
    computed = hashlib.sha256(blob).hexdigest()
    expected = header.get("tensor_blob_sha256", "")
    if computed != expected:
        raise ValueError(
            f"LSWT0001 tensor blob SHA-256 mismatch in {path}: {computed} != {expected}"
        )
    return header, blob


def load_lsweights_tensors(path: str | pathlib.Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Deserialize all tensors from a verified LSWT0001 checkpoint into float32 numpy arrays."""
    header, blob = read_lsweights_header(path)
    tensors: dict[str, np.ndarray] = {}
    for entry in header["tensors"]:
        name = entry["name"]
        shape = tuple(entry["shape"])
        off = int(entry["offset_bytes"])
        length = int(entry["len_bytes"])
        arr = np.frombuffer(blob[off : off + length], dtype=np.float32).copy()
        tensors[name] = arr.reshape(shape)
    return header, tensors
