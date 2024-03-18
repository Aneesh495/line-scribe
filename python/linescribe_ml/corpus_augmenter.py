"""Document-level physical degradation synthesizer (elastic warp, paper fiber, bleed-through)."""

from __future__ import annotations

import numpy as np


def apply_paper_fiber_grain(img: np.ndarray, amplitude: float = 0.035, seed: int = 11) -> np.ndarray:
    """Blend realistic low-frequency cotton paper fibers and high-frequency camera sensor noise."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    coarse_h = max(4, h // 8)
    coarse_w = max(4, w // 8)
    coarse = rng.normal(0.0, amplitude * 0.8, size=(coarse_h, coarse_w)).astype(np.float32)
    yy = np.linspace(0, coarse_h - 1.001, h)
    xx = np.linspace(0, coarse_w - 1.001, w)
    iy = np.floor(yy).astype(np.int32)[:, None]
    ix = np.floor(xx).astype(np.int32)[None, :]
    fine = rng.normal(0.0, amplitude * 0.45, size=(h, w)).astype(np.float32)
    return np.clip(img + coarse[iy, ix] + fine, 0.0, 1.0).astype(np.float32)


def synthesize_reverse_bleed_through(
    front_img: np.ndarray,
    reverse_img: np.ndarray,
    attenuation: float = 0.16,
) -> np.ndarray:
    """Mirror `reverse_img` horizontally and attenuate it across `front_img` to simulate thin paper bleed-through."""
    flipped = np.fliplr(reverse_img)
    h = min(front_img.shape[0], flipped.shape[0])
    w = min(front_img.shape[1], flipped.shape[1])
    out = front_img.copy()
    ink_ghost = np.maximum(0.0, 0.95 - flipped[:h, :w]) * attenuation
    out[:h, :w] = np.clip(out[:h, :w] - ink_ghost, 0.02, 1.0)
    return out.astype(np.float32)


def apply_elastic_handwriting_warp(
    img: np.ndarray,
    alpha: float = 2.4,
    wavelength: float = 22.0,
    seed: int = 19,
) -> np.ndarray:
    """Smooth sinusoidal displacement field modeling natural hand tremors and page curl micro-waves."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    phase_x = float(rng.uniform(0, 2 * np.pi))
    phase_y = float(rng.uniform(0, 2 * np.pi))
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)

    sx = gx + alpha * np.sin(gy / max(4.0, wavelength) + phase_x)
    sy = gy + 0.65 * alpha * np.cos(gx / max(4.0, wavelength) + phase_y)
    ix = np.clip(np.rint(sx).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint(sy).astype(np.int32), 0, h - 1)
    return img[iy, ix].astype(np.float32)
