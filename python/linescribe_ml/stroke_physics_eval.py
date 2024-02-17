"""Stroke-physics writer stress evaluation & invariance verification utilities."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .strokes import WriterStyle, render_handwritten_line


@dataclass
class SlantStressMetric:
    slant_deg: float
    mean_ink_density: float
    horizontal_span_px: int
    aspect_ratio: float


def measure_slant_rendering_sweep(
    text: str,
    slants: list[float] | None = None,
    seed: int = 101,
) -> list[SlantStressMetric]:
    """Render identical phrases across negative, upright, and extreme forward italic slants
    and track ink density & glyph-width invariance without clipping strokes."""
    if slants is None:
        slants = [-0.22, 0.0, 0.14, 0.28]
    rng = np.random.default_rng(seed)
    metrics: list[SlantStressMetric] = []

    for sl in slants:
        style = WriterStyle(
            writer_id=f"stress_{sl:.2f}",
            slant=sl,
            stroke_width=1.8,
            cursive_prob=0.80,
            x_scale=1.0,
            y_jitter=0.9,
            ink_darkness=0.14,
            noise_std=0.01,
            blur_radius=0.15,
            ruled_prob=0.0,
        )
        img, _spans = render_handwritten_line(
            text, style, rng, target_height=48, include_ruled_line=False
        )
        ink_mask = img < 0.65
        metrics.append(
            SlantStressMetric(
                slant_deg=float(np.degrees(np.arctan(sl))),
                mean_ink_density=float(ink_mask.mean()),
                horizontal_span_px=int(img.shape[1]),
                aspect_ratio=float(img.shape[1]) / float(max(1, img.shape[0])),
            )
        )
    return metrics


def measure_faded_contrast_snr(ink_darkness: float, noise_std: float, seed: int = 7) -> float:
    """Compute foreground-to-paper signal-to-noise ratio (dB) under simulated paper aging."""
    rng = np.random.default_rng(seed)
    style = WriterStyle(
        writer_id="snr_probe",
        slant=0.10,
        stroke_width=1.8,
        cursive_prob=0.75,
        x_scale=1.0,
        y_jitter=0.8,
        ink_darkness=ink_darkness,
        noise_std=noise_std,
        blur_radius=0.1,
        ruled_prob=0.0,
    )
    img, _ = render_handwritten_line(
        "archive ledger 104", style, rng, target_height=48, include_ruled_line=False
    )
    bg = float(np.percentile(img, 85))
    fg = float(np.percentile(img, 3))
    signal = max(1e-4, bg - fg)
    noise = max(1e-4, float(noise_std))
    return float(20.0 * np.log10(signal / noise))
