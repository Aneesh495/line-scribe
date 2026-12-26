/// Pure-Rust neural tensor primitives matching PyTorch NCHW / sequence layouts.

#[inline]
pub fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

#[inline]
pub fn gelu_inplace(x: &mut [f32]) {
    // Exact GELU matching PyTorch F.gelu(..., approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        let z = *v;
        *v = 0.5 * z * (1.0 + erf_approx(z * INV_SQRT2));
    }
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 approximation (max err < 1.5e-7)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// 2D Convolution over N=1 NCHW input [in_c, h, w] -> [out_c, out_h, out_w].
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    input: &[f32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    weight: &[f32], // [out_c, in_c, kh, kw]
    bias: &[f32],   // [out_c]
    out_c: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> (Vec<f32>, usize, usize) {
    let out_h = (in_h + 2 * pad_h - kh) / stride_h + 1;
    let out_w = (in_w + 2 * pad_w - kw) / stride_w + 1;
    let mut out = vec![0.0f32; out_c * out_h * out_w];

    for oc in 0..out_c {
        let b_val = bias[oc];
        let w_oc = &weight[oc * in_c * kh * kw..(oc + 1) * in_c * kh * kw];
        for oy in 0..out_h {
            let iy0 = (oy * stride_h) as isize - pad_h as isize;
            for ox in 0..out_w {
                let ix0 = (ox * stride_w) as isize - pad_w as isize;
                let mut acc = b_val;
                for ic in 0..in_c {
                    let in_plane = &input[ic * in_h * in_w..(ic + 1) * in_h * in_w];
                    let w_ic = &w_oc[ic * kh * kw..(ic + 1) * kh * kw];
                    for ky in 0..kh {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        let iy_u = iy as usize;
                        for kx in 0..kw {
                            let ix = ix0 + kx as isize;
                            if ix >= 0 && ix < in_w as isize {
                                acc += in_plane[iy_u * in_w + ix as usize] * w_ic[ky * kw + kx];
                            }
                        }
                    }
                }
                out[oc * out_h * out_w + oy * out_w + ox] = acc;
            }
        }
    }
    (out, out_h, out_w)
}

/// Linear projection over [T, in_d] -> [T, out_d] where weight is [out_d, in_d].
pub fn linear_seq(
    x: &[f32],
    t_len: usize,
    in_d: usize,
    weight: &[f32],
    bias: &[f32],
    out_d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * out_d];
    for t in 0..t_len {
        let xt = &x[t * in_d..(t + 1) * in_d];
        let ot = &mut out[t * out_d..(t + 1) * out_d];
        for o in 0..out_d {
            let wo = &weight[o * in_d..(o + 1) * in_d];
            let mut acc = bias[o];
            for i in 0..in_d {
                acc += xt[i] * wo[i];
            }
            ot[o] = acc;
        }
    }
    out
}

/// Single-direction PyTorch-compatible GRU layer over [T, in_d] -> [T, hidden_d].
#[allow(clippy::too_many_arguments)]
pub fn gru_direction(
    x: &[f32],
    t_len: usize,
    in_d: usize,
    hidden_d: usize,
    w_ih: &[f32], // [3*H, in_d]
    w_hh: &[f32], // [3*H, H]
    b_ih: &[f32], // [3*H]
    b_hh: &[f32], // [3*H]
    reverse: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * hidden_d];
    let mut h_prev = vec![0.0f32; hidden_d];
    let mut gi = vec![0.0f32; 3 * hidden_d];
    let mut gh = vec![0.0f32; 3 * hidden_d];

    for step in 0..t_len {
        let t = if reverse { t_len - 1 - step } else { step };
        let xt = &x[t * in_d..(t + 1) * in_d];
        for g in 0..(3 * hidden_d) {
            let row_ih = &w_ih[g * in_d..(g + 1) * in_d];
            let mut s_ih = b_ih[g];
            for i in 0..in_d {
                s_ih += xt[i] * row_ih[i];
            }
            gi[g] = s_ih;

            let row_hh = &w_hh[g * hidden_d..(g + 1) * hidden_d];
            let mut s_hh = b_hh[g];
            for j in 0..hidden_d {
                s_hh += h_prev[j] * row_hh[j];
            }
            gh[g] = s_hh;
        }

        let mut h_new = vec![0.0f32; hidden_d];
        for j in 0..hidden_d {
            let r = sigmoid(gi[j] + gh[j]);
            let z = sigmoid(gi[hidden_d + j] + gh[hidden_d + j]);
            let n = (gi[2 * hidden_d + j] + r * gh[2 * hidden_d + j]).tanh();
            h_new[j] = (1.0 - z) * n + z * h_prev[j];
        }
        out[t * hidden_d..(t + 1) * hidden_d].copy_from_slice(&h_new);
        h_prev = h_new;
    }
    out
}

pub fn concat_bidirectional(fwd: &[f32], bwd: &[f32], t_len: usize, hidden_d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * hidden_d * 2];
    for t in 0..t_len {
        let dst = &mut out[t * hidden_d * 2..(t + 1) * hidden_d * 2];
        dst[..hidden_d].copy_from_slice(&fwd[t * hidden_d..(t + 1) * hidden_d]);
        dst[hidden_d..].copy_from_slice(&bwd[t * hidden_d..(t + 1) * hidden_d]);
    }
    out
}

pub fn layer_norm_seq(x: &[f32], t_len: usize, d_model: usize, gamma: &[f32], beta: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * d_model];
    for t in 0..t_len {
        let row = &x[t * d_model..(t + 1) * d_model];
        let mean = row.iter().sum::<f32>() / (d_model as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d_model as f32);
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        let dst = &mut out[t * d_model..(t + 1) * d_model];
        for i in 0..d_model {
            dst[i] = ((row[i] - mean) * inv_std) * gamma[i] + beta[i];
        }
    }
    out
}

/// Multi-head self-attention matching TransformerBlock in python/linescribe_ml/models.py.
#[allow(clippy::too_many_arguments)]
pub fn mhsa_seq(
    x: &[f32],
    t_len: usize,
    d_model: usize,
    n_heads: usize,
    qkv_w: &[f32],
    qkv_b: &[f32],
    out_w: &[f32],
    out_b: &[f32],
) -> Vec<f32> {
    let head_dim = d_model / n_heads;
    let qkv = linear_seq(x, t_len, d_model, qkv_w, qkv_b, 3 * d_model);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut ctx = vec![0.0f32; t_len * d_model];
    let mut scores = vec![0.0f32; t_len];

    for h in 0..n_heads {
        let h_off = h * head_dim;
        for tq in 0..t_len {
            let q_base = tq * 3 * d_model + h_off;
            let mut max_s = f32::NEG_INFINITY;
            for tk in 0..t_len {
                let k_base = tk * 3 * d_model + d_model + h_off;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qkv[q_base + d] * qkv[k_base + d];
                }
                let s = dot * scale;
                scores[tk] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            let dst = &mut ctx[tq * d_model + h_off..tq * d_model + h_off + head_dim];
            for tk in 0..t_len {
                let w = scores[tk] * inv_sum;
                let v_base = tk * 3 * d_model + 2 * d_model + h_off;
                for d in 0..head_dim {
                    dst[d] += w * qkv[v_base + d];
                }
            }
        }
    }
    linear_seq(&ctx, t_len, d_model, out_w, out_b, d_model)
}
