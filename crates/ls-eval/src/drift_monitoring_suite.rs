use serde::{Deserialize, Serialize};

use crate::drift_detector::compute_psi_drift;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiFeatureDriftReport {
    pub baseline_samples: usize,
    pub observed_samples: usize,
    pub confidence_psi: f64,
    pub line_aspect_psi: f64,
    pub faded_score_psi: f64,
    pub wasserstein_confidence_shift: f64,
    pub drift_status: String,
    pub recommendations: Vec<String>,
}

/// Compute 1D Earth Mover's (Wasserstein-1) distance between two empirical float samples
/// by sorting and quantile-aligning empirical CDFs.
pub fn wasserstein_1d(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));

    let steps = 64usize;
    let mut sum = 0.0f64;
    for i in 0..steps {
        let q = (i as f64 + 0.5) / (steps as f64);
        let va = sa[((q * (sa.len() as f64)) as usize).min(sa.len() - 1)];
        let vb = sb[((q * (sb.len() as f64)) as usize).min(sb.len() - 1)];
        sum += (va - vb).abs();
    }
    sum / (steps as f64)
}

/// Evaluate Population Stability Index (PSI) across confidence, line width/height ratio, and page fading,
/// combined with Wasserstein-1 confidence distribution shift against validation baselines.
fn scaled_psi(metric: &str, a: &[f64], b: &[f64]) -> f64 {
    let max_v = a
        .iter()
        .chain(b.iter())
        .copied()
        .fold(1.0f64, f64::max)
        .max(1.0);
    let sa: Vec<f32> = a.iter().map(|&v| (v / max_v) as f32).collect();
    let sb: Vec<f32> = b.iter().map(|&v| (v / max_v) as f32).collect();
    compute_psi_drift(metric, &sa, &sb, 0.25).psi
}

pub fn evaluate_production_drift(
    baseline_conf: &[f64],
    observed_conf: &[f64],
    baseline_aspect: &[f64],
    observed_aspect: &[f64],
    baseline_faded: &[f64],
    observed_faded: &[f64],
) -> MultiFeatureDriftReport {
    let conf_psi = scaled_psi("confidence", baseline_conf, observed_conf);
    let aspect_psi = scaled_psi("aspect", baseline_aspect, observed_aspect);
    let faded_psi = scaled_psi("faded", baseline_faded, observed_faded);
    let w1 = wasserstein_1d(baseline_conf, observed_conf);

    let max_psi = conf_psi.max(aspect_psi).max(faded_psi);
    let mut recs = Vec::new();
    let status = if max_psi >= 0.25 || w1 >= 0.12 {
        recs.push("significant covariate or confidence shift; sample incoming batch for double annotation".into());
        "ALERT_DRIFT"
    } else if max_psi >= 0.10 || w1 >= 0.05 {
        recs.push("moderate distribution shift; verify calibration temperature and illumination filters".into());
        "WATCH_SHIFT"
    } else {
        recs.push("distributions match validation reference within normal operating variance".into());
        "STABLE"
    };

    MultiFeatureDriftReport {
        baseline_samples: baseline_conf.len(),
        observed_samples: observed_conf.len(),
        confidence_psi: conf_psi,
        line_aspect_psi: aspect_psi,
        faded_score_psi: faded_psi,
        wasserstein_confidence_shift: w1,
        drift_status: status.to_string(),
        recommendations: recs,
    }
}
