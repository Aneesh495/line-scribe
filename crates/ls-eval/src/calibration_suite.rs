use ls_decode::{compute_ece, evaluate_risk_coverage_curve, RiskCoveragePoint};
use ls_types::CalibrationBin;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailedCalibrationSummary {
    pub num_samples: usize,
    pub ece: f64,
    pub mce: f64,
    pub brier_score: f64,
    pub negative_log_likelihood: f64,
    pub aurc: f64,
    pub optimal_abstention_threshold: f32,
    pub bins: Vec<CalibrationBin>,
    pub risk_coverage_curve: Vec<RiskCoveragePoint>,
}

/// Evaluate complete probability calibration diagnostics: 15-bin ECE, Maximum Calibration Error (MCE),
/// Brier score, Negative Log-Likelihood (NLL), and Selective Classification AURC curve.
pub fn compute_detailed_calibration_summary(
    confidences: &[f32],
    correct: &[bool],
    num_bins: usize,
    target_max_error: f64,
) -> DetailedCalibrationSummary {
    let n = confidences.len().min(correct.len());
    let accs: Vec<f32> = correct[..n].iter().map(|&c| if c { 1.0 } else { 0.0 }).collect();
    let errs: Vec<bool> = correct[..n].iter().map(|&c| !c).collect();

    let (ece, bins) = compute_ece(&confidences[..n], &accs, num_bins.max(5));
    let mce = bins
        .iter()
        .filter(|b| b.count > 0)
        .map(|b| ((b.avg_confidence - b.empirical_accuracy).abs()) as f64)
        .fold(0.0f64, f64::max);

    let mut brier_sum = 0.0f64;
    let mut nll_sum = 0.0f64;
    for i in 0..n {
        let p = (confidences[i] as f64).clamp(1e-5, 1.0 - 1e-5);
        let y = if correct[i] { 1.0 } else { 0.0 };
        let d = p - y;
        brier_sum += d * d;
        nll_sum -= y * p.ln() + (1.0 - y) * (1.0 - p).ln();
    }

    let rc = evaluate_risk_coverage_curve(&confidences[..n], &errs, target_max_error, 10);
    let denom = n.max(1) as f64;

    DetailedCalibrationSummary {
        num_samples: n,
        ece,
        mce,
        brier_score: brier_sum / denom,
        negative_log_likelihood: nll_sum / denom,
        aurc: rc.aurc,
        optimal_abstention_threshold: rc.optimal_threshold,
        bins,
        risk_coverage_curve: rc.points,
    }
}
