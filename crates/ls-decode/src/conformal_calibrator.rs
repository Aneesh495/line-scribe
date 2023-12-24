use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VennAbersInterval {
    pub raw_confidence: f32,
    pub lower_prob: f32,
    pub upper_prob: f32,
    pub midpoint_prob: f32,
    pub epistemic_interval_width: f32,
}

/// Inductive Venn-ABERS probability interval calibrator built on Pool Adjacent Violators (PAVA).
/// Guarantees asymptotically calibrated lower/upper empirical accuracy bounds around each score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VennAbersCalibrator {
    cal_scores: Vec<(f32, f32)>,
}

impl VennAbersCalibrator {
    /// Fit calibrator on `(score, accuracy_0_or_1)` validation pairs.
    pub fn fit(scores: &[f32], labels: &[bool]) -> Self {
        let mut pairs: Vec<(f32, f32)> = scores
            .iter()
            .copied()
            .zip(labels.iter().map(|&b| if b { 1.0 } else { 0.0 }))
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { cal_scores: pairs }
    }

    /// Predict `(p0, p1)` Venn-ABERS interval by augmenting calibration set with `(x, 0)` vs `(x, 1)` and running PAVA.
    pub fn predict_interval(&self, score: f32) -> VennAbersInterval {
        if self.cal_scores.is_empty() {
            let s = score.clamp(0.0, 1.0);
            return VennAbersInterval {
                raw_confidence: s,
                lower_prob: s,
                upper_prob: s,
                midpoint_prob: s,
                epistemic_interval_width: 0.0,
            };
        }

        let p0 = run_pava_with_hypothetical(&self.cal_scores, score, 0.0);
        let p1 = run_pava_with_hypothetical(&self.cal_scores, score, 1.0);
        let lower = p0.min(p1).clamp(0.0, 1.0);
        let upper = p0.max(p1).clamp(0.0, 1.0);
        // Bayes optimal regularized Venn midpoint combination: p1 / (1 - p0 + p1)
        let denom = (1.0 - p0 + p1).max(1e-6);
        let mid = (p1 / denom).clamp(lower, upper);

        VennAbersInterval {
            raw_confidence: score,
            lower_prob: lower,
            upper_prob: upper,
            midpoint_prob: mid,
            epistemic_interval_width: (upper - lower).max(0.0),
        }
    }
}

fn run_pava_with_hypothetical(sorted_cal: &[(f32, f32)], x: f32, y_hyp: f32) -> f32 {
    let pos = sorted_cal.partition_point(|&(s, _)| s < x);
    let mut blocks: Vec<(f32, usize, bool)> = Vec::with_capacity(sorted_cal.len() + 1);

    let push_point = |blocks: &mut Vec<(f32, usize, bool)>, y: f32, is_query: bool| {
        blocks.push((y, 1usize, is_query));
        while blocks.len() >= 2 {
            let n = blocks.len();
            let (s_prev, c_prev, q_prev) = blocks[n - 2];
            let (s_cur, c_cur, q_cur) = blocks[n - 1];
            let mean_prev = s_prev / (c_prev as f32);
            let mean_cur = s_cur / (c_cur as f32);
            if mean_prev > mean_cur {
                blocks.pop();
                blocks[n - 2] = (s_prev + s_cur, c_prev + c_cur, q_prev || q_cur);
            } else {
                break;
            }
        }
    };

    for (i, &(_, y)) in sorted_cal.iter().enumerate() {
        if i == pos {
            push_point(&mut blocks, y_hyp, true);
        }
        push_point(&mut blocks, y, false);
    }
    if pos == sorted_cal.len() {
        push_point(&mut blocks, y_hyp, true);
    }

    for (sum_y, count, has_query) in blocks {
        if has_query {
            return sum_y / (count as f32);
        }
    }
    0.5
}
