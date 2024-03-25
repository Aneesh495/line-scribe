"""Unit tests for ensemble_calibrator logit calibration, entropy decomposition, and LSWT0001 inspection."""

from pathlib import Path
import numpy as np
import pytest

from linescribe_ml.ensemble_calibrator import (
    compute_ece_and_bins,
    compute_risk_coverage_aurc,
    fit_temperature_grid,
    inspect_lswt0001_archive,
    score_ensemble_disagreement,
)


def test_temperature_scaling_improves_overconfident_nll_and_aurc():
    rng = np.random.default_rng(7)
    n, c = 200, 12
    targets = rng.integers(0, c, size=n)
    # Create overconfident logits scaled by 3.0x
    base = rng.normal(0.0, 0.8, size=(n, c))
    base[np.arange(n), targets] += 1.4
    overconf_logits = base * 3.0

    rep = fit_temperature_grid(overconf_logits, targets, min_temp=0.4, max_temp=4.0)
    assert rep.optimal_temperature > 1.2
    assert rep.nll_after < rep.nll_before
    assert rep.ece_after <= rep.ece_before + 0.01

    confs = np.array([0.95, 0.90, 0.70, 0.30, 0.15])
    errs = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    aurc = compute_risk_coverage_aurc(confs, errs)
    assert 0.0 <= aurc < 0.2

    dis = score_ensemble_disagreement([overconf_logits, overconf_logits * 0.6 + 0.2])
    assert dis.mutual_information >= 0.0
    assert 0.0 <= dis.pairwise_agreement_rate <= 1.0


def test_inspect_trained_lswt0001_archive():
    ckpt = Path("models/trained/conv_bi_gru_ctc_seed101.lsweights")
    assert ckpt.exists(), f"missing trained checkpoint {ckpt}"
    hdr = inspect_lswt0001_archive(ckpt)
    assert hdr.magic == "LSWT0001"
    assert hdr.vocab_size == 84
    assert hdr.total_parameters > 10000
