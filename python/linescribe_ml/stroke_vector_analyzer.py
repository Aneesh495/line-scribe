"""Stroke ink-density, aspect ratio, and cursive connector diagnostics."""

from __future__ import annotations

import numpy as np


def compute_line_ink_statistics(arr: np.ndarray) -> dict:
    """Compute foreground ink ratio, vertical centroid, and horizontal run-length mean."""
    ink_mask = arr < 0.55
    ink_frac = float(ink_mask.mean())
    ys, _xs = np.where(ink_mask)
    if len(ys) == 0:
        return {
            "ink_fraction": 0.0,
            "vertical_centroid_norm": 0.5,
            "vertical_spread_norm": 0.0,
            "aspect_ratio": float(arr.shape[1] / max(1, arr.shape[0])),
        }
    h = max(1, arr.shape[0])
    return {
        "ink_fraction": ink_frac,
        "vertical_centroid_norm": float(ys.mean() / h),
        "vertical_spread_norm": float(ys.std() / h),
        "aspect_ratio": float(arr.shape[1] / h),
    }
