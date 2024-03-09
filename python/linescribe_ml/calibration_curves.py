"""Reliability calibration bins, Brier score, and multi-seed summary verification."""

from __future__ import annotations

import math
import numpy as np


def compute_calibration_bins_and_metrics(
    confidences: list[float],
    correct: list[bool],
    num_bins: int = 15,
) -> dict:
    """Compute ECE, MCE, Brier score, NLL, and histogram bins cleanly."""
    n = min(len(confidences), len(correct))
    if n == 0:
        return {"ece": 0.0, "mce": 0.0, "brier": 0.0, "nll": 0.0, "bins": []}

    confs = np.clip(np.asarray(confidences[:n], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    ys = np.asarray([1.0 if c else 0.0 for c in correct[:n]], dtype=np.float64)

    brier = float(np.mean((confs - ys) ** 2))
    nll = float(-np.mean(ys * np.log(confs) + (1.0 - ys) * np.log(1.0 - confs)))

    ece = 0.0
    mce = 0.0
    bins_out: list[dict] = []
    for b in range(num_bins):
        lo = b / float(num_bins)
        hi = (b + 1) / float(num_bins)
        if b == num_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_c = float(confs[mask].mean())
            emp_a = float(ys[mask].mean())
            gap = abs(avg_c - emp_a)
            ece += (cnt / float(n)) * gap
            mce = max(mce, gap)
        else:
            avg_c = 0.0
            emp_a = 0.0
        bins_out.append(
            {
                "bin": b,
                "lower": lo,
                "upper": hi,
                "count": cnt,
                "avg_conf": avg_c,
                "accuracy": emp_a,
            }
        )

    return {"ece": float(ece), "mce": float(mce), "brier": brier, "nll": nll, "bins": bins_out}


def compute_aurc_score(confidences: list[float], errors: list[bool], steps: int = 12) -> float:
    """Trapezoidal Area Under Risk-Coverage Curve across confidence abstention thresholds."""
    n = min(len(confidences), len(errors))
    if n == 0:
        return 0.0
    pairs = sorted(zip(confidences[:n], errors[:n]), key=lambda x: x[0], reverse=True)
    covs: list[float] = []
    risks: list[float] = []
    for s in range(1, steps + 1):
        take = max(1, min(n, (s * n) // steps))
        err_cnt = sum(1 for _, e in pairs[:take] if e)
        covs.append(take / float(n))
        risks.append(err_cnt / float(take))
    aurc = 0.0
    for i in range(len(covs) - 1):
        dc = abs(covs[i + 1] - covs[i])
        aurc += 0.5 * (risks[i] + risks[i + 1]) * dc
    return float(aurc)
