"""Post-hoc multi-model logit calibration, ensemble disagreement scoring, and LSWT0001 weight auditing."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


LSWT_MAGIC = b"LSWT0001"


@dataclass
class ReliabilityBin:
    bin_index: int
    lower_conf: float
    upper_conf: float
    count: int
    mean_confidence: float
    empirical_accuracy: float
    abs_gap: float


@dataclass
class CalibrationReport:
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    mce_after: float
    optimal_temperature: float
    bins: List[ReliabilityBin]


@dataclass
class EnsembleEntropyResult:
    mean_predictive_entropy: float
    mean_expected_entropy: float
    mutual_information: float
    mean_jsd: float
    pairwise_agreement_rate: float


@dataclass
class LswtHeaderSummary:
    magic: str
    architecture: str
    seed: int
    vocab_size: int
    tensor_count: int
    tensor_shapes: Dict[str, Tuple[int, ...]]
    total_parameters: int


def softmax_2d(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax along the last axis."""
    temp = max(float(temperature), 1e-4)
    scaled = logits.astype(np.float64) / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    sums = np.sum(exps, axis=-1, keepdims=True)
    return exps / np.maximum(sums, 1e-12)


def compute_multiclass_nll(logits: np.ndarray, targets: np.ndarray, temperature: float = 1.0) -> float:
    """Compute mean negative log-likelihood for shape `(N, C)` logits and integer targets `(N,)`."""
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must have shape (N, C) matching targets (N,)")
    if logits.shape[0] == 0:
        return 0.0
    probs = softmax_2d(logits, temperature=temperature)
    idx = np.arange(targets.shape[0])
    chosen = np.clip(probs[idx, targets.astype(np.int64)], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def compute_ece_and_bins(
    probs: np.ndarray,
    targets: np.ndarray,
    num_bins: int = 10,
) -> Tuple[float, float, List[ReliabilityBin]]:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and per-bin stats."""
    if probs.ndim != 2 or probs.shape[0] != targets.shape[0]:
        raise ValueError("probs must have shape (N, C) matching targets (N,)")
    n = int(probs.shape[0])
    if n == 0:
        return 0.0, 0.0, []

    preds = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)
    correct = (preds == targets).astype(np.float64)

    bins: List[ReliabilityBin] = []
    ece = 0.0
    mce = 0.0
    for b in range(max(1, num_bins)):
        lo = b / float(num_bins)
        hi = (b + 1) / float(num_bins)
        if b == num_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append(
                ReliabilityBin(
                    bin_index=b,
                    lower_conf=lo,
                    upper_conf=hi,
                    count=0,
                    mean_confidence=0.0,
                    empirical_accuracy=0.0,
                    abs_gap=0.0,
                )
            )
            continue
        mean_c = float(np.mean(confs[mask]))
        mean_a = float(np.mean(correct[mask]))
        gap = abs(mean_a - mean_c)
        ece += (cnt / float(n)) * gap
        mce = max(mce, gap)
        bins.append(
            ReliabilityBin(
                bin_index=b,
                lower_conf=lo,
                upper_conf=hi,
                count=cnt,
                mean_confidence=mean_c,
                empirical_accuracy=mean_a,
                abs_gap=gap,
            )
        )
    return float(ece), float(mce), bins


def fit_temperature_grid(
    logits: np.ndarray,
    targets: np.ndarray,
    min_temp: float = 0.35,
    max_temp: float = 3.5,
    steps: int = 80,
    num_bins: int = 10,
) -> CalibrationReport:
    """Find NLL-minimizing scalar temperature over logarithmic grid + fine golden refinement."""
    if logits.shape[0] == 0:
        raise ValueError("cannot fit temperature on empty validation batch")

    p_before = softmax_2d(logits, temperature=1.0)
    nll_before = compute_multiclass_nll(logits, targets, temperature=1.0)
    ece_before, _, _ = compute_ece_and_bins(p_before, targets, num_bins=num_bins)

    grid = np.geomspace(max(min_temp, 1e-2), max_temp, max(steps, 10))
    best_t = 1.0
    best_nll = float("inf")
    for t in grid:
        nll = compute_multiclass_nll(logits, targets, temperature=float(t))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    # Local ternary refinement around grid minimum
    lo = max(1e-2, best_t * 0.85)
    hi = best_t * 1.15
    for _ in range(18):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if compute_multiclass_nll(logits, targets, m1) < compute_multiclass_nll(logits, targets, m2):
            hi = m2
        else:
            lo = m1
    opt_t = 0.5 * (lo + hi)

    p_after = softmax_2d(logits, temperature=opt_t)
    nll_after = compute_multiclass_nll(logits, targets, temperature=opt_t)
    ece_after, mce_after, bins = compute_ece_and_bins(p_after, targets, num_bins=num_bins)

    return CalibrationReport(
        nll_before=nll_before,
        nll_after=nll_after,
        ece_before=ece_before,
        ece_after=ece_after,
        mce_after=mce_after,
        optimal_temperature=float(opt_t),
        bins=bins,
    )


def score_ensemble_disagreement(model_logits_list: Sequence[np.ndarray], temperatures: Sequence[float] | None = None) -> EnsembleEntropyResult:
    """Decompose ensemble predictive uncertainty into aleatoric (expected entropy) and epistemic (JSD / MI)."""
    if len(model_logits_list) < 2:
        raise ValueError("ensemble disagreement requires at least 2 models")

    temps = list(temperatures) if temperatures is not None else [1.0] * len(model_logits_list)
    if len(temps) != len(model_logits_list):
        raise ValueError("temperatures length must match number of models")

    probs_per_model = [softmax_2d(l, temperature=t) for l, t in zip(model_logits_list, temps)]
    stacked = np.stack(probs_per_model, axis=0)  # (M, T, C)
    mean_probs = np.mean(stacked, axis=0)

    def _entropy(p: np.ndarray) -> np.ndarray:
        safe_p = np.clip(p, 1e-12, 1.0)
        return -np.sum(safe_p * np.log(safe_p), axis=-1)

    pred_ent = _entropy(mean_probs)
    model_ents = np.stack([_entropy(p) for p in probs_per_model], axis=0)
    exp_ent = np.mean(model_ents, axis=0)
    mi = np.maximum(0.0, pred_ent - exp_ent)

    # Pairwise argmax agreement rate across frames
    argmaxes = np.argmax(stacked, axis=-1)  # (M, T)
    m_cnt, t_cnt = argmaxes.shape
    agree_sum = 0.0
    pairs = 0
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            agree_sum += float(np.mean(argmaxes[i] == argmaxes[j]))
            pairs += 1

    return EnsembleEntropyResult(
        mean_predictive_entropy=float(np.mean(pred_ent)),
        mean_expected_entropy=float(np.mean(exp_ent)),
        mutual_information=float(np.mean(mi)),
        mean_jsd=float(np.mean(mi)),
        pairwise_agreement_rate=agree_sum / max(pairs, 1),
    )


def compute_risk_coverage_aurc(confidences: np.ndarray, errors: np.ndarray) -> float:
    """Compute Area Under the Risk-Coverage Curve (AURC); lower implies superior selective abstention."""
    if confidences.shape != errors.shape or confidences.ndim != 1:
        raise ValueError("confidences and errors must share 1D shape")
    n = int(confidences.shape[0])
    if n == 0:
        return 0.0
    order = np.argsort(-confidences)
    sorted_err = errors[order].astype(np.float64)
    cum_err = np.cumsum(sorted_err)
    risks = cum_err / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(risks))


def inspect_lswt0001_archive(path: str | Path) -> LswtHeaderSummary:
    """Inspect an `LSWT0001` binary checkpoint without executing torch unpickling, returning exact shapes."""
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:8] != LSWT_MAGIC:
        raise ValueError(f"{path} is not a valid LSWT0001 binary archive")

    hdr_len = struct.unpack_from("<I", data, 8)[0]
    if 12 + hdr_len > len(data):
        raise ValueError(f"{path} has truncated header length {hdr_len}")

    hdr_raw = data[12 : 12 + hdr_len].decode("utf-8")
    hdr = json.loads(hdr_raw)
    tensors_meta = hdr.get("tensors", [])
    shapes: Dict[str, Tuple[int, ...]] = {}
    total_params = 0
    for item in tensors_meta:
        name = str(item["name"])
        shape = tuple(int(d) for d in item["shape"])
        shapes[name] = shape
        prod = 1
        for d in shape:
            prod *= d
        total_params += prod

    return LswtHeaderSummary(
        magic=LSWT_MAGIC.decode("ascii"),
        architecture=str(hdr.get("architecture", "unknown")),
        seed=int(hdr.get("seed", 0)),
        vocab_size=int(hdr.get("vocab_size", 0)),
        tensor_count=len(shapes),
        tensor_shapes=shapes,
        total_parameters=total_params,
    )
