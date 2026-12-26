use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapInterval {
    pub metric_name: String,
    pub mean: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub n_samples: usize,
    pub n_resamples: usize,
}

/// Deterministic Xorshift64 PRNG for reproducible paired bootstrap confidence intervals.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

pub fn bootstrap_mean_ci(
    metric_name: &str,
    values: &[f64],
    n_resamples: usize,
    seed: u64,
) -> BootstrapInterval {
    if values.is_empty() {
        return BootstrapInterval {
            metric_name: metric_name.to_string(),
            mean: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
            n_samples: 0,
            n_resamples: 0,
        };
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / (n as f64);
    let mut rng = SplitMix64(seed);
    let k = n_resamples.max(50);
    let mut boot_means = Vec::with_capacity(k);
    for _ in 0..k {
        let mut s = 0.0f64;
        for _ in 0..n {
            s += values[rng.next_usize(n)];
        }
        boot_means.push(s / (n as f64));
    }
    boot_means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo_idx = ((k as f64) * 0.025).floor() as usize;
    let hi_idx = (((k as f64) * 0.975).ceil() as usize).min(k - 1);
    BootstrapInterval {
        metric_name: metric_name.to_string(),
        mean,
        ci95_low: boot_means[lo_idx],
        ci95_high: boot_means[hi_idx],
        n_samples: n,
        n_resamples: k,
    }
}

/// Paired bootstrap test for `mean(b - a)` (e.g. lexicon CER delta).
pub fn paired_bootstrap_delta(
    metric_name: &str,
    baseline: &[f64],
    treatment: &[f64],
    n_resamples: usize,
    seed: u64,
) -> BootstrapInterval {
    let deltas: Vec<f64> = baseline
        .iter()
        .zip(treatment.iter())
        .map(|(a, b)| b - a)
        .collect();
    bootstrap_mean_ci(metric_name, &deltas, n_resamples, seed)
}
