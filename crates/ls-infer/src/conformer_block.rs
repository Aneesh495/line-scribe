use crate::ops::{gelu_inplace, layer_norm_seq, linear_seq, mhsa_seq};

/// 1D Depthwise convolution with padding over sequence `[T, d_model]` used inside Conformer blocks.
pub fn depthwise_conv1d_seq(
    x: &[f32],
    t_len: usize,
    d_model: usize,
    kernel_size: usize,
    weight: &[f32], // [d_model, kernel_size]
    bias: &[f32],   // [d_model]
) -> Vec<f32> {
    let pad = kernel_size / 2;
    let mut out = vec![0.0f32; t_len * d_model];
    for t in 0..t_len {
        for d in 0..d_model {
            let mut acc = bias[d];
            let w_d = &weight[d * kernel_size..(d + 1) * kernel_size];
            for k in 0..kernel_size {
                let st = (t as isize) + (k as isize) - (pad as isize);
                if st >= 0 && (st as usize) < t_len {
                    acc += x[(st as usize) * d_model + d] * w_d[k];
                }
            }
            out[t * d_model + d] = acc;
        }
    }
    out
}

/// Macaron-style Conformer block (half FFN -> MHSA -> depthwise 1D conv -> half FFN -> LayerNorm)
/// operating on `[T, d_model]` sequence activations.
#[allow(clippy::too_many_arguments)]
pub fn conformer_block_forward(
    x: &[f32],
    t_len: usize,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    ffn1_w1: &[f32],
    ffn1_b1: &[f32],
    ffn1_w2: &[f32],
    ffn1_b2: &[f32],
    sa_norm_w: &[f32],
    sa_norm_b: &[f32],
    qkv_w: &[f32],
    qkv_b: &[f32],
    sa_out_w: &[f32],
    sa_out_b: &[f32],
    dw_w: &[f32],
    dw_b: &[f32],
    kernel_size: usize,
    out_norm_w: &[f32],
    out_norm_b: &[f32],
) -> Vec<f32> {
    // 1. Half-step Macaron FFN
    let mut f1 = linear_seq(x, t_len, d_model, ffn1_w1, ffn1_b1, d_ff);
    gelu_inplace(&mut f1);
    let f1_proj = linear_seq(&f1, t_len, d_ff, ffn1_w2, ffn1_b2, d_model);
    let mut h = vec![0.0f32; x.len()];
    for i in 0..x.len() {
        h[i] = x[i] + 0.5 * f1_proj[i];
    }

    // 2. Multi-Head Self-Attention
    let n1 = layer_norm_seq(&h, t_len, d_model, sa_norm_w, sa_norm_b);
    let sa = mhsa_seq(&n1, t_len, d_model, n_heads, qkv_w, qkv_b, sa_out_w, sa_out_b);
    for i in 0..h.len() {
        h[i] += sa[i];
    }

    // 3. Depthwise 1D Conv local context
    let conv_out = depthwise_conv1d_seq(&h, t_len, d_model, kernel_size, dw_w, dw_b);
    for i in 0..h.len() {
        h[i] += conv_out[i];
    }

    // 4. Final LayerNorm
    layer_norm_seq(&h, t_len, d_model, out_norm_w, out_norm_b)
}
