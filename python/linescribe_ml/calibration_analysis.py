"""Calibration reliability curves, paired bootstrap CIs, and confusion pair analysis."""

from __future__ import annotations

import json
import pathlib
import numpy as np


def paired_bootstrap_ci(
    vals_a: list[float], vals_b: list[float], n_boot: int = 500, seed: int = 42
) -> dict:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = b - a
    n = len(diffs)
    if n == 0:
        return {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diffs[idx].mean()
    return {
        "mean_delta": float(diffs.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def summarize_training_suite(summary_path: pathlib.Path) -> dict:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    by_arch: dict[str, list[dict]] = {}
    for run in data.get("runs", []):
        by_arch.setdefault(run["architecture"], []).append(run)

    report: dict[str, dict] = {}
    for arch, runs in by_arch.items():
        cers = [r["test_metrics"]["cer"] for r in runs]
        wers = [r["test_metrics"]["wer"] for r in runs]
        eces = [r["test_metrics"]["ece"] for r in runs]
        d_cers = [r["test_metrics"]["digit_cer"] for r in runs]
        lps = [r["test_metrics"]["lines_per_second"] for r in runs]
        report[arch] = {
            "num_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "cer_mean": float(np.mean(cers)),
            "cer_std": float(np.std(cers)),
            "wer_mean": float(np.mean(wers)),
            "wer_std": float(np.std(wers)),
            "digit_cer_mean": float(np.mean(d_cers)),
            "ece_mean": float(np.mean(eces)),
            "lines_per_second_mean": float(np.mean(lps)),
        }
    return report
