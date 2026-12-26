"""Photometric and geometric phone-camera augmentations for handwriting lines."""

from __future__ import annotations

import math
import numpy as np


def apply_shadow_vignette(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = arr.shape
    cx = float(rng.uniform(0.15, 0.85)) * w
    cy = float(rng.uniform(0.15, 0.85)) * h
    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt(((x_idx - cx) / max(1.0, w)) ** 2 + ((y_idx - cy) / max(1.0, h)) ** 2)
    strength = float(rng.uniform(0.08, 0.28))
    out = arr - strength * np.clip(dist, 0.0, 1.0).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def apply_elastic_baseline_wave(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = arr.shape
    amp = float(rng.uniform(0.6, 2.4))
    freq = float(rng.uniform(1.0, 2.5)) * (2.0 * math.pi / max(16.0, w))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    out = np.ones_like(arr)
    for x in range(w):
        shift = int(round(amp * math.sin(x * freq + phase)))
        for y in range(h):
            sy = y + shift
            if 0 <= sy < h:
                out[y, x] = arr[sy, x]
    return out


def apply_ink_bleed_and_grain(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    if rng.random() < 0.5:
        # Mild 3x1 vertical/horizontal bleed averaging with paper
        shifted_l = np.roll(out, 1, axis=1)
        shifted_r = np.roll(out, -1, axis=1)
        out = np.minimum(out, 0.55 * out + 0.45 * np.minimum(shifted_l, shifted_r))
    sigma = float(rng.uniform(0.01, 0.045))
    out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def augment_phone_line(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = apply_elastic_baseline_wave(arr, rng)
    x = apply_shadow_vignette(x, rng)
    x = apply_ink_bleed_and_grain(x, rng)
    return x
