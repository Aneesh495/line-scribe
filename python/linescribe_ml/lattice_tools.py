"""CTC shallow-fusion decoder, temperature-scaling calibration optimizer, and leakage checker."""

from __future__ import annotations

import math
from typing import Iterable
import numpy as np

from .alphabet import CTC_BLANK_IDX, IDX_TO_CHAR


def log_sum_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def prefix_beam_decode(
    logits: np.ndarray,
    beam_width: int = 8,
    temperature: float = 1.0,
    lexicon: set[str] | None = None,
    word_bonus: float = 0.20,
) -> list[tuple[str, float]]:
    """Decode `[T, V]` CTC logits into ranked `(text, normalized_prob)` hypotheses."""
    t_steps, vocab = logits.shape
    temp = max(0.05, float(temperature))
    scaled = logits / temp
    max_row = scaled.max(axis=1, keepdims=True)
    log_probs = scaled - (max_row + np.log(np.exp(scaled - max_row).sum(axis=1, keepdims=True)))

    beams: dict[str, tuple[float, float]] = {"": (0.0, -math.inf)}
    for t in range(t_steps):
        lp_row = log_probs[t]
        lp_blank = float(lp_row[CTC_BLANK_IDX])
        non_blank = np.argsort(lp_row[1:])[::-1][:8] + 1
        nxt: dict[str, tuple[float, float]] = {}

        for pref, (pb, pnb) in beams.items():
            ptot = log_sum_exp(pb, pnb)
            cur_b, cur_nb = nxt.get(pref, (-math.inf, -math.inf))
            nxt[pref] = (log_sum_exp(cur_b, ptot + lp_blank), cur_nb)

            last_c = pref[-1] if pref else None
            for idx in non_blank:
                ch = IDX_TO_CHAR.get(int(idx))
                if ch is None:
                    continue
                lpc = float(lp_row[idx])
                if last_c == ch:
                    cb, cnb = nxt.get(pref, (-math.inf, -math.inf))
                    nxt[pref] = (cb, log_sum_exp(cnb, pnb + lpc))

                    ext = pref + ch
                    eb, enb = nxt.get(ext, (-math.inf, -math.inf))
                    bonus = _space_word_bonus(ext, ch, lexicon, word_bonus)
                    nxt[ext] = (eb, log_sum_exp(enb, pb + lpc + bonus))
                else:
                    ext = pref + ch
                    eb, enb = nxt.get(ext, (-math.inf, -math.inf))
                    bonus = _space_word_bonus(ext, ch, lexicon, word_bonus)
                    nxt[ext] = (eb, log_sum_exp(enb, ptot + lpc + bonus))

        ranked = sorted(
            nxt.items(), key=lambda kv: log_sum_exp(kv[1][0], kv[1][1]), reverse=True
        )[:beam_width]
        beams = dict(ranked)

    scored = sorted(
        [(k.strip(), log_sum_exp(v[0], v[1])) for k, v in beams.items()],
        key=lambda kv: kv[1],
        reverse=True,
    )
    if not scored:
        return [("", 1.0)]
    best_lp = scored[0][1]
    exps = [math.exp(lp - best_lp) for _, lp in scored]
    denom = max(1e-12, sum(exps))
    return [(txt, e / denom) for (txt, _), e in zip(scored, exps)]


def _space_word_bonus(
    ext: str, ch: str, lexicon: set[str] | None, bonus: float
) -> float:
    if not lexicon or ch != " " or bonus <= 0.0:
        return 0.0
    words = ext.strip().split()
    if words and words[-1].lower().strip(".,;:'\"!?") in lexicon:
        return bonus
    return 0.0


def fit_temperature_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    """Grid-search positive scalar temperature T in [0.5, 2.5] minimizing cross-entropy NLL."""
    best_t = 1.0
    best_nll = math.inf
    for t in np.linspace(0.5, 2.5, 41):
        s = logits / t
        s = s - s.max(axis=1, keepdims=True)
        lsm = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        nll = float(-np.mean(lsm[np.arange(len(targets)), targets]))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def verify_split_disjointness(records: Iterable[dict]) -> dict[str, list[str]]:
    """Audit train/val/test records for zero shared writer, document, or template IDs."""
    by_split: dict[str, dict[str, set[str]]] = {}
    for rec in records:
        sp = str(rec.get("split", "unknown"))
        bucket = by_split.setdefault(sp, {"writer": set(), "doc": set(), "template": set()})
        bucket["writer"].add(str(rec.get("writer_id", "")))
        bucket["doc"].add(str(rec.get("document_id", "")))
        bucket["template"].add(str(rec.get("template_id", "")))

    overlaps: dict[str, list[str]] = {"writer": [], "doc": [], "template": []}
    splits = sorted(by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            for kind in ("writer", "doc", "template"):
                shared = sorted(by_split[s1][kind] & by_split[s2][kind])
                for item in shared:
                    if item:
                        overlaps[kind].append(f"{s1}<->{s2}:{item}")
    return overlaps
