"""Fine-grained Levenshtein alignment trace and handwriting glyph confusion breakdown."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass
class HandwritingErrorReport:
    total_chars: int
    total_edits: int
    cer: float
    digit_chars: int
    digit_errors: int
    digit_cer: float
    case_only_errors: int
    punctuation_errors: int
    top_confusions: list[tuple[str, str, int]]


def align_strings_with_ops(gt: str, pred: str) -> list[tuple[str, str, str]]:
    """Return sequence of `(op, gt_ch, pred_ch)` where op in {'eq', 'sub', 'ins', 'del'}."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("eq" if cost == 0 else "sub", gt[i - 1], pred[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", gt[i - 1], "<eps>"))
            i -= 1
        else:
            ops.append(("ins", "<eps>", pred[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def analyze_handwriting_errors(pairs: list[tuple[str, str]]) -> HandwritingErrorReport:
    """Aggregate exact CER, digit-subset CER, case/punctuation breakdown, and confusion matrix."""
    total_chars = 0
    total_edits = 0
    digit_chars = 0
    digit_errs = 0
    case_errs = 0
    punct_errs = 0
    conf_counts: Counter[tuple[str, str]] = Counter()

    for gt, pred in pairs:
        total_chars += len(gt)
        digit_chars += sum(1 for c in gt if c.isdigit())
        ops = align_strings_with_ops(gt, pred)
        for op, g, p in ops:
            if op == "eq":
                continue
            total_edits += 1
            if g.isdigit() or (p.isdigit() and op == "sub"):
                digit_errs += 1
            if op == "sub":
                conf_counts[(g, p)] += 1
                if g.lower() == p.lower():
                    case_errs += 1
                if g in ".,;:'\"!?()-/" or p in ".,;:'\"!?()-/":
                    punct_errs += 1

    top = [(g, p, cnt) for (g, p), cnt in conf_counts.most_common(12)]
    return HandwritingErrorReport(
        total_chars=total_chars,
        total_edits=total_edits,
        cer=float(total_edits) / float(max(1, total_chars)),
        digit_chars=digit_chars,
        digit_errors=digit_errs,
        digit_cer=float(digit_errs) / float(max(1, digit_chars)),
        case_only_errors=case_errs,
        punctuation_errors=punct_errs,
        top_confusions=top,
    )
