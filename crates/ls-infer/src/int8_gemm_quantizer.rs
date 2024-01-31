use ls_types::{LineScribeError, LsResult};
use serde::{Deserialize, Serialize};

use crate::quantization_calibrator::{matvec_per_channel_int8, quantize_per_channel_int8};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedEquivalenceAudit {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    pub max_abs_error: f32,
    pub mean_abs_error: f32,
    pub cosine_similarity: f32,
    pub passed: bool,
}

#[derive(Debug, Clone)]
pub struct ActivationRangeObserver {
    pub min_val: f32,
    pub max_val: f32,
    pub samples: usize,
    pub abs_sum: f64,
}

impl Default for ActivationRangeObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivationRangeObserver {
    pub fn new() -> Self {
        Self {
            min_val: f32::INFINITY,
            max_val: f32::NEG_INFINITY,
            samples: 0,
            abs_sum: 0.0,
        }
    }

    pub fn observe(&mut self, activations: &[f32]) {
        for &v in activations {
            if v.is_finite() {
                self.min_val = self.min_val.min(v);
                self.max_val = self.max_val.max(v);
                self.abs_sum += v.abs() as f64;
                self.samples += 1;
            }
        }
    }

    /// Compute symmetric scale `qmax / 127` clamped away from zero.
    pub fn calibrated_sym_scale(&self) -> f32 {
        if self.samples == 0 {
            return 1.0 / 127.0;
        }
        let max_abs = self.min_val.abs().max(self.max_val.abs());
        if max_abs > 1e-8 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        }
    }
}

/// Compare full-precision `f32` matrix-vector outputs against per-channel symmetric `int8` outputs
/// over a test activation vector `x`, computing MAE and cosine similarity.
pub fn verify_int8_linear_equivalence(
    tensor_name: &str,
    weights: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> LsResult<QuantizedEquivalenceAudit> {
    if weights.len() != rows * cols || x.len() != cols {
        return Err(LineScribeError::invalid_input(
            "mismatched matrix/vector dimensions in int8 equivalence audit",
        ));
    }

    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += weights[r * cols + c] * x[c];
        }
        y_ref[r] = acc;
    }

    let qw = quantize_per_channel_int8(weights, rows, cols)?;
    let y_q = matvec_per_channel_int8(&qw, x);

    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut nq = 0.0f64;
    for r in 0..rows {
        let e = (y_ref[r] - y_q[r]).abs();
        max_err = max_err.max(e);
        sum_err += e;
        dot += (y_ref[r] as f64) * (y_q[r] as f64);
        nr += (y_ref[r] as f64).powi(2);
        nq += (y_q[r] as f64).powi(2);
    }

    let denom = (nr.sqrt() * nq.sqrt()).max(1e-12);
    let cos_sim = (dot / denom).clamp(-1.0, 1.0) as f32;
    let mae = sum_err / (rows.max(1) as f32);

    Ok(QuantizedEquivalenceAudit {
        tensor_name: tensor_name.to_string(),
        rows,
        cols,
        max_abs_error: max_err,
        mean_abs_error: mae,
        cosine_similarity: cos_sim,
        passed: cos_sim >= 0.995,
    })
}
