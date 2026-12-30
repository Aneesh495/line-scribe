/// Pool-Adjacent-Violators Algorithm (PAVA) for monotonic isotonic confidence calibration
/// plus Brier score and negative log-likelihood diagnostics.

#[derive(Debug, Clone)]
pub struct IsotonicCalibrator {
    pub thresholds: Vec<f32>,
    pub calibrated_values: Vec<f32>,
}

impl IsotonicCalibrator {
    /// Fit monotonic non-decreasing mapping `raw_conf -> calibrated_accuracy` on validation samples.
    pub fn fit(confidences: &[f32], accuracies: &[f32]) -> Self {
        let mut pairs: Vec<(f32, f32)> = confidences
            .iter()
            .copied()
            .zip(accuracies.iter().copied())
            .collect();
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // PAVA blocks: (sum_y, count, max_x)
        let mut blocks: Vec<(f64, usize, f32)> = Vec::new();
        // Pool equal predictors before enforcing order. Each block represents
        // one function value, so tied inputs must share their weighted mean.
        let mut groups: Vec<(f64, usize, f32)> = Vec::new();
        for (x, y) in pairs {
            if let Some(last) = groups.last_mut() {
                if last.2 == x {
                    last.0 += y as f64;
                    last.1 += 1;
                    continue;
                }
            }
            groups.push((y as f64, 1, x));
        }
        for group in groups {
            blocks.push(group);
            while blocks.len() >= 2 {
                let n = blocks.len();
                let mean_prev = blocks[n - 2].0 / (blocks[n - 2].1 as f64);
                let mean_curr = blocks[n - 1].0 / (blocks[n - 1].1 as f64);
                if mean_prev > mean_curr {
                    let b_last = blocks.pop().unwrap();
                    let b_prev = blocks.last_mut().unwrap();
                    b_prev.0 += b_last.0;
                    b_prev.1 += b_last.1;
                    b_prev.2 = b_last.2;
                } else {
                    break;
                }
            }
        }

        let thresholds = blocks.iter().map(|b| b.2).collect();
        let calibrated_values = blocks
            .iter()
            .map(|b| ((b.0 / (b.1 as f64)) as f32).clamp(0.0, 1.0))
            .collect();
        Self {
            thresholds,
            calibrated_values,
        }
    }

    pub fn predict(&self, raw_conf: f32) -> f32 {
        if self.thresholds.is_empty() {
            return raw_conf.clamp(0.0, 1.0);
        }
        for (i, &th) in self.thresholds.iter().enumerate() {
            if raw_conf <= th {
                return self.calibrated_values[i];
            }
        }
        *self.calibrated_values.last().unwrap_or(&raw_conf)
    }
}

pub fn brier_score(confidences: &[f32], outcomes: &[f32]) -> f64 {
    let n = confidences.len().min(outcomes.len());
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = confidences
        .iter()
        .zip(outcomes.iter())
        .map(|(&c, &y)| {
            let d = (c - y) as f64;
            d * d
        })
        .sum();
    sum / (n as f64)
}

#[cfg(test)]
mod tied_confidence_tests {
    use super::*;

    #[test]
    fn equal_confidences_are_one_weighted_observation_group() {
        let x = [0.2, 0.5, 0.5, 0.9];
        for y in [[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]] {
            let fit = IsotonicCalibrator::fit(&x, &y);
            assert_eq!(fit.thresholds, vec![0.2, 0.5, 0.9]);
            assert_eq!(fit.predict(0.5), 0.5);
            assert_eq!(fit.predict(0.2), 0.0);
            assert_eq!(fit.predict(0.9), 1.0);
        }
        let pooled = IsotonicCalibrator::fit(
            &[0.1, 0.5, 0.5, 0.5, 0.9],
            &[1.0, 0.0, 0.0, 1.0, 1.0],
        );
        assert_eq!(pooled.predict(0.1), 0.5);
        assert_eq!(pooled.predict(0.5), 0.5);
        assert_eq!(pooled.predict(0.9), 1.0);
    }
}
