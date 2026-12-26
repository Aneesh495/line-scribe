"""Difficulty-aware curriculum scheduler for handwriting line training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CurriculumStage:
    name: str
    min_epoch: int
    allowed_conditions: tuple[str, ...]
    weight_hard_multiplier: float


DEFAULT_CURRICULUM = [
    CurriculumStage("clean_warmup", 1, ("clean_cursive", "numerals_names"), 1.0),
    CurriculumStage(
        "ruled_and_faded",
        3,
        ("clean_cursive", "numerals_names", "ruled_notebook", "faded_ink"),
        1.25,
    ),
    CurriculumStage(
        "full_degraded",
        5,
        ("clean_cursive", "numerals_names", "ruled_notebook", "faded_ink", "extreme_slant"),
        1.5,
    ),
]


def sample_indices_for_epoch(samples: list[dict], epoch: int) -> list[int]:
    stage = DEFAULT_CURRICULUM[0]
    for st in DEFAULT_CURRICULUM:
        if epoch >= st.min_epoch:
            stage = st
    allowed = set(stage.allowed_conditions)
    idxs = [i for i, s in enumerate(samples) if s.get("condition", "clean_cursive") in allowed]
    return idxs if idxs else list(range(len(samples)))
