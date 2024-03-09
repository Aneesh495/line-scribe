from linescribe_ml.calibration_curves import (
    compute_aurc_score,
    compute_calibration_bins_and_metrics,
)


def test_calibration_bins_and_aurc() -> None:
    confs = [0.95, 0.90, 0.85, 0.72, 0.60, 0.45, 0.30]
    corr = [True, True, True, True, False, False, False]
    metrics = compute_calibration_bins_and_metrics(confs, corr, num_bins=5)
    assert metrics["ece"] < 0.25
    assert metrics["brier"] < 0.15
    assert len(metrics["bins"]) == 5

    aurc = compute_aurc_score(confs, [not c for c in corr], steps=7)
    assert 0.0 <= aurc <= 0.5
