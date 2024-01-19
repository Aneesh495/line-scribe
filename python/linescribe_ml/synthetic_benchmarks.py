"""Statistical evaluation helpers and training summary reporter for multi-seed checkpoints."""

from __future__ import annotations

import json
import pathlib
import numpy as np


def paired_bootstrap_ci(
    baseline: list[float],
    treatment: list[float],
    n_resamples: int = 500,
    seed: int = 101,
) -> tuple[float, float, float]:
    """Compute `(mean_delta, ci95_low, ci95_high)` of `treatment - baseline`."""
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(treatment, dtype=np.float64)
    n = min(len(a), len(b))
    if n == 0:
        return (0.0, 0.0, 0.0)
    delta = b[:n] - a[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.sort(delta[idx].mean(axis=1))
    lo = float(boot_means[int(0.025 * n_resamples)])
    hi = float(boot_means[min(n_resamples - 1, int(0.975 * n_resamples))])
    return (float(delta.mean()), lo, hi)


def summarize_training_runs_markdown(summary_json_path: str | pathlib.Path) -> str:
    """Format multi-architecture, multi-seed metrics from `training_summary.json` into plain Markdown."""
    data = json.loads(pathlib.Path(summary_json_path).read_text(encoding="utf-8"))
    runs = data.get("runs", [])
    lines = [
        "# Multi-Seed Training Summary",
        "",
        f"Total checkpoints trained: {len(runs)}",
        "",
        "| Architecture | Seed | Val CER | Test CER | Test WER | Digit CER | ECE |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in runs:
        tm = r.get("test_metrics", r)
        lines.append(
            f"| `{r.get('architecture', '?')}` | {r.get('seed', '?')} | "
            f"{float(r.get('val_cer', 0.0)):.4f} | "
            f"{float(tm.get('cer', r.get('test_cer', 0.0))):.4f} | "
            f"{float(tm.get('wer', r.get('test_wer', 0.0))):.4f} | "
            f"{float(tm.get('digit_cer', r.get('digit_cer', 0.0))):.4f} | "
            f"{float(tm.get('ece', r.get('ece', 0.0))):.4f} |"
        )
    return "\n".join(lines) + "\n"
