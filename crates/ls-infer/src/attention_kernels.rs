use serde::{Deserialize, Serialize};

/// Rotary position embedding (RoPE) frequencies and in-place complex rotation for `head_dim` even vectors.
pub fn apply_rotary_pos_emb(q_or_k: &mut [f32], seq_len: usize, num_heads: usize, head_dim: usize, base: f32) {
    let half = head_dim / 2;
    if half == 0 {
        return;
    }
    let stride = num_heads * head_dim;
    for t in 0..seq_len {
        let pos = t as f32;
        for h in 0..num_heads {
            let offset = t * stride + h * head_dim;
            if offset + head_dim > q_or_k.len() {
                break;
            }
            for i in 0..half {
                let theta = pos * base.powf(-2.0 * (i as f32) / (head_dim as f32));
                let (sin_v, cos_v) = theta.sin_cos();
                let x0 = q_or_k[offset + 2 * i];
                let x1 = q_or_k[offset + 2 * i + 1];
                q_or_k[offset + 2 * i] = x0 * cos_v - x1 * sin_v;
                q_or_k[offset + 2 * i + 1] = x0 * sin_v + x1 * cos_v;
            }
        }
    }
}

/// Factorized 2D sinusoidal positional encoding table (`[H * W * dim]`), supporting variable width line crops.
pub fn build_sinusoidal_pos_encoding_2d(height: usize, width: usize, dim: usize) -> Vec<f32> {
    let half_d = (dim / 2).max(2);
    let mut out = vec![0.0f32; height * width * dim];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * dim;
            for i in 0..(half_d / 2) {
                let freq = 10_000.0f32.powf(-2.0 * (i as f32) / (half_d as f32));
                let ax = (x as f32) * freq;
                let ay = (y as f32) * freq;
                if 2 * i + 1 < half_d {
                    out[base + 2 * i] = ax.sin();
                    out[base + 2 * i + 1] = ax.cos();
                }
                let y_off = half_d + 2 * i;
                if y_off + 1 < dim {
                    out[base + y_off] = ay.sin();
                    out[base + y_off + 1] = ay.cos();
                }
            }
        }
    }
    out
}

/// SwiGLU gated feed-forward evaluation on `[T][d_model]` flattened sequence:
/// `out = W_down( silu(W_gate(x)) * W_up(x) )`.
pub fn swiglu_ffn_seq(
    x: &[f32],
    seq_len: usize,
    d_model: usize,
    d_hidden: usize,
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * d_model];
    let mut gate_buf = vec![0.0f32; d_hidden];
    let mut up_buf = vec![0.0f32; d_hidden];

    for t in 0..seq_len {
        let xt = &x[t * d_model..(t + 1) * d_model];
        for h in 0..d_hidden {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            let row = h * d_model;
            for i in 0..d_model {
                g += w_gate[row + i] * xt[i];
                u += w_up[row + i] * xt[i];
            }
            let silu = g / (1.0 + (-g).exp());
            gate_buf[h] = silu * u;
            up_buf[h] = u;
        }
        let ot = &mut out[t * d_model..(t + 1) * d_model];
        for o in 0..d_model {
            let mut s = 0.0f32;
            let row = o * d_hidden;
            for h in 0..d_hidden {
                s += w_down[row + h] * gate_buf[h];
            }
            ot[o] = s;
        }
    }
    out
}

/// Lightweight attention entropy and head specialization diagnostic summary for ViT CTC layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionHeadStats {
    pub head_index: usize,
    pub mean_attention_entropy: f32,
    pub diagonal_locality_score: f32,
}

/// Compute scaled dot-product attention with optional sliding local window and report per-head focus metrics.
pub fn scaled_dot_product_windowed(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    window_radius: Option<usize>,
) -> (Vec<f32>, Vec<AttentionHeadStats>) {
    let d_model = num_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * d_model];
    let mut stats = Vec::with_capacity(num_heads);
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_heads {
        let mut ent_sum = 0.0f32;
        let mut local_sum = 0.0f32;

        for ti in 0..seq_len {
            let qi = &q[ti * d_model + h * head_dim..ti * d_model + (h + 1) * head_dim];
            let j_start = window_radius.map_or(0, |r| ti.saturating_sub(r));
            let j_end = window_radius.map_or(seq_len, |r| (ti + r + 1).min(seq_len));

            let mut max_s = f32::NEG_INFINITY;
            for tj in j_start..j_end {
                let kj = &k[tj * d_model + h * head_dim..tj * d_model + (h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qi[d] * kj[d];
                }
                let s = dot * scale;
                scores[tj] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for tj in j_start..j_end {
                let e = (scores[tj] - max_s).exp();
                scores[tj] = e;
                sum_exp += e;
            }
            let inv = if sum_exp > 1e-12 { 1.0 / sum_exp } else { 0.0 };
            for tj in j_start..j_end {
                let p = scores[tj] * inv;
                scores[tj] = p;
                if p > 1e-8 {
                    ent_sum -= p * p.ln();
                }
                if ti.abs_diff(tj) <= 3 {
                    local_sum += p;
                }
            }

            let oi = &mut out[ti * d_model + h * head_dim..ti * d_model + (h + 1) * head_dim];
            for tj in j_start..j_end {
                let p = scores[tj];
                let vj = &v[tj * d_model + h * head_dim..tj * d_model + (h + 1) * head_dim];
                for d in 0..head_dim {
                    oi[d] += p * vj[d];
                }
            }
        }

        let denom = (seq_len.max(1)) as f32;
        stats.push(AttentionHeadStats {
            head_index: h,
            mean_attention_entropy: ent_sum / denom,
            diagonal_locality_score: local_sum / denom,
        });
    }
    (out, stats)
}
