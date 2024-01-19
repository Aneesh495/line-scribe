"""Corpus vocabulary coverage, digit/glossary density, and image aspect diagnostics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .alphabet import ALPHABET_CHARS


@dataclass
class DatasetCoverageSummary:
    total_samples: int
    unique_writers: int
    vocab_chars_covered: int
    vocab_coverage_ratio: float
    uncovered_chars: list[str]
    mean_char_length: float
    digit_token_ratio: float
    p95_width_px: int


def audit_dataset_coverage(
    records: Iterable[dict],
) -> DatasetCoverageSummary:
    """Measure character coverage across canonical 83 printable Latin classes + structural balance."""
    char_counts: Counter[str] = Counter()
    writers: set[str] = set()
    widths: list[int] = []
    lengths: list[int] = []
    total_tokens = 0
    digit_tokens = 0
    count = 0

    for rec in records:
        count += 1
        text = str(rec.get("text", ""))
        writers.add(str(rec.get("writer_id", "unknown")))
        widths.append(int(rec.get("width", 160)))
        lengths.append(len(text))
        for ch in text:
            char_counts[ch] += 1
        for tok in text.split():
            total_tokens += 1
            if any(c.isdigit() for c in tok):
                digit_tokens += 1

    printable_set = set(ALPHABET_CHARS)
    covered = sorted(c for c in printable_set if char_counts[c] > 0)
    uncovered = sorted(c for c in printable_set if char_counts[c] == 0)
    widths_sorted = sorted(widths) if widths else [0]
    p95_idx = min(len(widths_sorted) - 1, int(0.95 * len(widths_sorted)))

    return DatasetCoverageSummary(
        total_samples=count,
        unique_writers=len(writers),
        vocab_chars_covered=len(covered),
        vocab_coverage_ratio=float(len(covered)) / float(max(1, len(printable_set))),
        uncovered_chars=uncovered,
        mean_char_length=float(sum(lengths)) / float(max(1, count)),
        digit_token_ratio=float(digit_tokens) / float(max(1, total_tokens)),
        p95_width_px=widths_sorted[p95_idx],
    )
