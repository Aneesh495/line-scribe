"""Curriculum hardness scheduler & sample weighting for handwriting training."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class CurriculumSampleMeta:
    sample_id: str
    writer_id: str
    slant_abs: float
    cursive_prob: float
    faded_score: float
    ruled: bool
    numeral_density: float

    @property
    def hardness_score(self) -> float:
        """Normalized difficulty in [0.0, 1.0]."""
        s = (
            0.30 * min(1.0, self.slant_abs / 0.35)
            + 0.25 * self.cursive_prob
            + 0.25 * self.faded_score
            + (0.12 if self.ruled else 0.0)
            + 0.08 * min(1.0, self.numeral_density * 3.0)
        )
        return float(max(0.0, min(1.0, s)))


def compute_epoch_sampling_weights(
    samples: list[CurriculumSampleMeta],
    epoch: int,
    total_epochs: int,
    warmup_fraction: float = 0.25,
) -> np.ndarray:
    """Smoothly transition from clean cursive baseline samples in warmup epochs
    toward heavy hard/faded/ruled samples cleanly without dropping hard writers."""
    if not samples:
        return np.zeros((0,), dtype=np.float64)

    progress = min(1.0, float(epoch + 1) / float(max(1, total_epochs)))
    hard_vals = np.array([s.hardness_score for s in samples], dtype=np.float64)

    if progress <= warmup_fraction:
        # Favor easier readable hands during early CTC alignment formation
        raw = np.exp(-2.5 * hard_vals)
    else:
        t = (progress - warmup_fraction) / max(1e-6, 1.0 - warmup_fraction)
        # Gradually increase focus on difficult faded/cursive/ruled samples
        alpha = -1.5 + 3.2 * t
        raw = np.exp(alpha * hard_vals)

    total = float(raw.sum())
    return raw / (total if total > 1e-12 else float(len(samples)))


def cosine_lr_with_linear_warmup(
    step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float = 1e-5
) -> float:
    if step < warmup_steps and warmup_steps > 0:
        return min_lr + (peak_lr - min_lr) * (float(step + 1) / float(warmup_steps))
    rem = max(1, total_steps - warmup_steps)
    prog = min(1.0, float(max(0, step - warmup_steps)) / float(rem))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
