use ls_types::{Alphabet, LineScribeError, LsResult, CTC_BLANK_IDX};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CtcForwardBackwardResult {
    pub negative_log_likelihood: f64,
    pub length_normalized_loss: f64,
    pub num_frames: usize,
    pub target_len: usize,
    /// Per-frame posterior occupation `[T]` indicating non-blank character alignment mass.
    pub frame_character_mass: Vec<f32>,
}

fn log_sum_exp2(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn log_sum_exp3(a: f64, b: f64, c: f64) -> f64 {
    log_sum_exp2(log_sum_exp2(a, b), c)
}

/// Exact log-space CTC forward-backward algorithm over expanded `2*L + 1` blank-interleaved labels,
/// yielding exact NLL loss for target transcripts and per-frame emission posteriors for forced alignment.
pub fn compute_ctc_forward_backward(
    logits: &[Vec<f32>],
    target_text: &str,
    temperature: f32,
) -> LsResult<CtcForwardBackwardResult> {
    let t_len = logits.len();
    if t_len == 0 {
        return Err(LineScribeError::invalid_input("empty logits in CTC forward-backward"));
    }
    let alpha = Alphabet::english_latin();
    let targets: Vec<usize> = target_text
        .chars()
        .filter_map(|c| alpha.index_of(c))
        .collect();
    if targets.is_empty() || targets.len() > t_len {
        return Err(LineScribeError::invalid_input(format!(
            "invalid CTC target length {} for T={t_len} frames",
            targets.len()
        )));
    }

    let temp = temperature.max(0.05) as f64;
    let mut log_probs = Vec::with_capacity(t_len);
    for frame in logits {
        let max_v = frame.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 / temp;
        let mut s_exp = 0.0f64;
        let scaled: Vec<f64> = frame.iter().map(|&v| (v as f64) / temp).collect();
        for &sv in &scaled {
            s_exp += (sv - max_v).exp();
        }
        let lse = max_v + s_exp.max(1e-12).ln();
        log_probs.push(scaled.into_iter().map(|sv| sv - lse).collect::<Vec<f64>>());
    }

    // Build expanded blank-interleaved sequence: [b, c0, b, c1, b, ..., b]
    let s_len = 2 * targets.len() + 1;
    let mut ext = vec![CTC_BLANK_IDX; s_len];
    for (i, &sym) in targets.iter().enumerate() {
        ext[2 * i + 1] = sym;
    }

    // Forward DP alpha[t][s]
    let mut fwd = vec![vec![f64::NEG_INFINITY; s_len]; t_len];
    fwd[0][0] = log_probs[0][ext[0]];
    if s_len > 1 {
        fwd[0][1] = log_probs[0][ext[1]];
    }

    for t in 1..t_len {
        for s in 0..s_len {
            let sym = ext[s];
            let a = fwd[t - 1][s];
            let b = if s > 0 { fwd[t - 1][s - 1] } else { f64::NEG_INFINITY };
            let c = if s >= 2 && sym != CTC_BLANK_IDX && sym != ext[s - 2] {
                fwd[t - 1][s - 2]
            } else {
                f64::NEG_INFINITY
            };
            fwd[t][s] = log_sum_exp3(a, b, c) + log_probs[t][sym];
        }
    }

    let total_log_p = if s_len >= 2 {
        log_sum_exp2(fwd[t_len - 1][s_len - 1], fwd[t_len - 1][s_len - 2])
    } else {
        fwd[t_len - 1][0]
    };

    // Backward DP beta[t][s]
    let mut bwd = vec![vec![f64::NEG_INFINITY; s_len]; t_len];
    bwd[t_len - 1][s_len - 1] = 0.0;
    if s_len >= 2 {
        bwd[t_len - 1][s_len - 2] = 0.0;
    }

    for t in (0..t_len - 1).rev() {
        for s in 0..s_len {
            let a = bwd[t + 1][s] + log_probs[t + 1][ext[s]];
            let b = if s + 1 < s_len {
                bwd[t + 1][s + 1] + log_probs[t + 1][ext[s + 1]]
            } else {
                f64::NEG_INFINITY
            };
            let c = if s + 2 < s_len && ext[s] != CTC_BLANK_IDX && ext[s] != ext[s + 2] {
                bwd[t + 1][s + 2] + log_probs[t + 1][ext[s + 2]]
            } else {
                f64::NEG_INFINITY
            };
            bwd[t][s] = log_sum_exp3(a, b, c);
        }
    }

    let mut frame_char_mass = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let mut char_mass = 0.0f64;
        for s in (1..s_len).step_by(2) {
            let post = (fwd[t][s] + bwd[t][s] - total_log_p).exp();
            if post.is_finite() {
                char_mass += post;
            }
        }
        frame_char_mass.push(char_mass.clamp(0.0, 1.0) as f32);
    }

    let nll = (-total_log_p).max(0.0);
    Ok(CtcForwardBackwardResult {
        negative_log_likelihood: nll,
        length_normalized_loss: nll / (targets.len() as f64),
        num_frames: t_len,
        target_len: targets.len(),
        frame_character_mass: frame_char_mass,
    })
}
