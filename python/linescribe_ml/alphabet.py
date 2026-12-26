"""Canonical English Latin CTC alphabet matching crates/ls-types/src/alphabet.rs."""

from __future__ import annotations

CTC_BLANK_IDX = 0
ALPHABET_CHARS = (
    " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:'\"!?()-/+&%$#@*="
)
VOCAB_SIZE = len(ALPHABET_CHARS) + 1

CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(ALPHABET_CHARS)}
IDX_TO_CHAR: dict[int, str] = {i + 1: ch for i, ch in enumerate(ALPHABET_CHARS)}


def encode_text(text: str) -> list[int]:
    return [CHAR_TO_IDX[ch] for ch in text if ch in CHAR_TO_IDX]


def decode_ctc_indices(indices: list[int]) -> str:
    out: list[str] = []
    prev = CTC_BLANK_IDX
    for idx in indices:
        if idx != CTC_BLANK_IDX and idx != prev:
            ch = IDX_TO_CHAR.get(idx)
            if ch is not None:
                out.append(ch)
        prev = idx
    return "".join(out)
