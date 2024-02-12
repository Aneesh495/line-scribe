use ls_types::{LineScribeError, LsResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossAttentionTrace {
    pub decoded_step: usize,
    pub token_char: char,
    pub peak_encoder_frame: usize,
    pub peak_attention_weight: f32,
    pub attention_entropy: f32,
    pub weights_per_frame: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossAttentionDecodeOutput {
    pub text: String,
    pub token_logits: Vec<Vec<f32>>,
    pub traces: Vec<CrossAttentionTrace>,
}

/// Pure-Rust multi-head cross-attention step evaluating query vector `q[d_model]` against encoded
/// image feature memory `mem[T * d_model]` (`K`, `V`), returning attended context + normalized frame attention weights.
pub fn multihead_cross_attend(
    q: &[f32],
    mem_k: &[f32],
    mem_v: &[f32],
    enc_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> LsResult<(Vec<f32>, Vec<f32>)> {
    let d_model = num_heads * head_dim;
    if q.len() != d_model || mem_k.len() != enc_len * d_model || mem_v.len() != enc_len * d_model {
        return Err(LineScribeError::invalid_input(
            "dimension mismatch in multihead_cross_attend",
        ));
    }
    if enc_len == 0 || num_heads == 0 || head_dim == 0 {
        return Err(LineScribeError::invalid_input(
            "zero encoder frames or heads in cross-attention",
        ));
    }

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; d_model];
    let mut mean_attn = vec![0.0f32; enc_len];

    for h in 0..num_heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut logits = vec![0.0f32; enc_len];
        let mut max_l = f32::NEG_INFINITY;

        for t in 0..enc_len {
            let kt = &mem_k[t * d_model + h * head_dim..t * d_model + (h + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qh[d] * kt[d];
            }
            let s = dot * scale;
            logits[t] = s;
            if s > max_l {
                max_l = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        let inv = if sum_exp > 1e-12 { 1.0 / sum_exp } else { 0.0 };
        for t in 0..enc_len {
            let w = logits[t] * inv;
            logits[t] = w;
            mean_attn[t] += w / (num_heads as f32);
            let vt = &mem_v[t * d_model + h * head_dim..t * d_model + (h + 1) * head_dim];
            for d in 0..head_dim {
                out[h * head_dim + d] += w * vt[d];
            }
        }
    }

    Ok((out, mean_attn))
}

/// Summarize cross-attention peak encoder frame and Shannon entropy for one decoded token step.
pub fn summarize_cross_attention_step(
    decoded_step: usize,
    token_char: char,
    attn_weights: &[f32],
) -> CrossAttentionTrace {
    let mut peak_t = 0usize;
    let mut peak_w = -1.0f32;
    let mut ent = 0.0f32;
    for (t, &w) in attn_weights.iter().enumerate() {
        if w > peak_w {
            peak_w = w;
            peak_t = t;
        }
        if w > 1e-8 {
            ent -= w * w.ln();
        }
    }
    CrossAttentionTrace {
        decoded_step,
        token_char,
        peak_encoder_frame: peak_t,
        peak_attention_weight: peak_w.max(0.0),
        attention_entropy: ent,
        weights_per_frame: attn_weights.to_vec(),
    }
}
