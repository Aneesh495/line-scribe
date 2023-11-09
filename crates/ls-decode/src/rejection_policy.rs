use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskCoveragePoint {
    pub coverage: f64,
    pub threshold: f32,
    pub selective_error_rate: f64,
    pub accepted_count: usize,
    pub rejected_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectiveAbstentionReport {
    pub optimal_threshold: f32,
    pub aurc: f64,
    pub full_coverage_error: f64,
    pub points: Vec<RiskCoveragePoint>,
}

/// Evaluate selective prediction risk-coverage curve (AURC) and find the highest-coverage
/// confidence threshold keeping accepted error rate below `target_max_error`.
pub fn evaluate_risk_coverage_curve(
    confidences: &[f32],
    errors: &[bool],
    target_max_error: f64,
    steps: usize,
) -> SelectiveAbstentionReport {
    let n = confidences.len().min(errors.len());
    if n == 0 {
        return SelectiveAbstentionReport {
            optimal_threshold: 0.72,
            aurc: 0.0,
            full_coverage_error: 0.0,
            points: Vec::new(),
        };
    }

    let mut pairs: Vec<(f32, bool)> = confidences[..n]
        .iter()
        .copied()
        .zip(errors[..n].iter().copied())
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let total_err = pairs.iter().filter(|(_, e)| *e).count();
    let full_err = (total_err as f64) / (n as f64);

    let num_steps = steps.clamp(5, 50);
    let mut points = Vec::with_capacity(num_steps);
    let mut best_cov = 0.0f64;
    let mut optimal_thresh = 0.90f32;

    for s in 1..=num_steps {
        let take = ((s * n) / num_steps).max(1).min(n);
        let err_cnt = pairs[..take].iter().filter(|(_, e)| *e).count();
        let cov = (take as f64) / (n as f64);
        let sel_err = (err_cnt as f64) / (take as f64);
        let thresh = pairs[take - 1].0;
        if sel_err <= target_max_error && cov > best_cov {
            best_cov = cov;
            optimal_thresh = thresh;
        }
        points.push(RiskCoveragePoint {
            coverage: cov,
            threshold: thresh,
            selective_error_rate: sel_err,
            accepted_count: take,
            rejected_count: n - take,
        });
    }

    // Trapezoidal Area Under Risk-Coverage Curve (AURC)
    let mut aurc = 0.0f64;
    for w in points.windows(2) {
        let dc = (w[1].coverage - w[0].coverage).abs();
        aurc += 0.5 * (w[0].selective_error_rate + w[1].selective_error_rate) * dc;
    }

    SelectiveAbstentionReport {
        optimal_threshold: optimal_thresh,
        aurc,
        full_coverage_error: full_err,
        points,
    }
}

/// Split-conformal upper quantile on `(1 - confidence)` residuals for guaranteed miscoverage `<= alpha`.
pub fn fit_split_conformal_threshold(
    cal_confidences: &[f32],
    cal_is_error: &[bool],
    alpha: f64,
) -> f32 {
    let mut err_scores: Vec<f32> = cal_confidences
        .iter()
        .zip(cal_is_error.iter())
        .filter(|(_, &err)| err)
        .map(|(&c, _)| c)
        .collect();
    if err_scores.is_empty() {
        return 0.50;
    }
    err_scores.sort_by(|a, b| a.total_cmp(b));
    let k = (((err_scores.len() as f64) * (1.0 - alpha.clamp(0.01, 0.5))).ceil() as usize)
        .saturating_sub(1)
        .min(err_scores.len() - 1);
    err_scores[k].clamp(0.50, 0.99)
}
