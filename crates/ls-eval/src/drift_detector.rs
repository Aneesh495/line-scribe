use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftReport {
    pub metric: String,
    pub psi: f64,
    pub drifted: bool,
    pub baseline_mean: f64,
    pub live_mean: f64,
}

/// Compute Population Stability Index (PSI) between a baseline confidence/score distribution
/// and a live upload batch across 10 equal-width bins in [0.0, 1.0].
pub fn compute_psi_drift(metric: &str, baseline: &[f32], live: &[f32], threshold: f64) -> DriftReport {
    let bins = 10usize;
    let hist = |vals: &[f32]| -> (Vec<f64>, f64) {
        let mut counts = vec![0.0f64; bins];
        let mut sum = 0.0f64;
        for &v in vals {
            let c = v.clamp(0.0, 0.9999);
            let b = (c * (bins as f32)) as usize;
            counts[b] += 1.0;
            sum += v as f64;
        }
        let n = vals.len().max(1) as f64;
        let probs: Vec<f64> = counts.into_iter().map(|c| ((c + 0.5) / (n + 5.0))).collect();
        (probs, sum / n)
    };

    let (p_base, mean_base) = hist(baseline);
    let (p_live, mean_live) = hist(live);
    let mut psi = 0.0f64;
    for (pb, pl) in p_base.iter().zip(p_live.iter()) {
        psi += (pl - pb) * (pl / pb).ln();
    }

    DriftReport {
        metric: metric.to_string(),
        psi,
        drifted: psi >= threshold,
        baseline_mean: mean_base,
        live_mean: mean_live,
    }
}
