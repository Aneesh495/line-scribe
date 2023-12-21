/// Cache-blocked 4x4 `f32` GEMM micro-kernel `C[M,N] += A[M,K] * B[K,N]` without unsafe code.
pub fn blocked_matmul_4x4(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let m4 = (m / 4) * 4;
    let n4 = (n / 4) * 4;

    for r in (0..m4).step_by(4) {
        for col in (0..n4).step_by(4) {
            let mut c00 = 0.0f32;
            let mut c01 = 0.0f32;
            let mut c02 = 0.0f32;
            let mut c03 = 0.0f32;
            let mut c10 = 0.0f32;
            let mut c11 = 0.0f32;
            let mut c12 = 0.0f32;
            let mut c13 = 0.0f32;
            let mut c20 = 0.0f32;
            let mut c21 = 0.0f32;
            let mut c22 = 0.0f32;
            let mut c23 = 0.0f32;
            let mut c30 = 0.0f32;
            let mut c31 = 0.0f32;
            let mut c32 = 0.0f32;
            let mut c33 = 0.0f32;

            for kk in 0..k {
                let a0 = a[r * k + kk];
                let a1 = a[(r + 1) * k + kk];
                let a2 = a[(r + 2) * k + kk];
                let a3 = a[(r + 3) * k + kk];

                let b0 = b[kk * n + col];
                let b1 = b[kk * n + col + 1];
                let b2 = b[kk * n + col + 2];
                let b3 = b[kk * n + col + 3];

                c00 += a0 * b0;
                c01 += a0 * b1;
                c02 += a0 * b2;
                c03 += a0 * b3;
                c10 += a1 * b0;
                c11 += a1 * b1;
                c12 += a1 * b2;
                c13 += a1 * b3;
                c20 += a2 * b0;
                c21 += a2 * b1;
                c22 += a2 * b2;
                c23 += a2 * b3;
                c30 += a3 * b0;
                c31 += a3 * b1;
                c32 += a3 * b2;
                c33 += a3 * b3;
            }

            c[r * n + col] += c00;
            c[r * n + col + 1] += c01;
            c[r * n + col + 2] += c02;
            c[r * n + col + 3] += c03;
            c[(r + 1) * n + col] += c10;
            c[(r + 1) * n + col + 1] += c11;
            c[(r + 1) * n + col + 2] += c12;
            c[(r + 1) * n + col + 3] += c13;
            c[(r + 2) * n + col] += c20;
            c[(r + 2) * n + col + 1] += c21;
            c[(r + 2) * n + col + 2] += c22;
            c[(r + 2) * n + col + 3] += c23;
            c[(r + 3) * n + col] += c30;
            c[(r + 3) * n + col + 1] += c31;
            c[(r + 3) * n + col + 2] += c32;
            c[(r + 3) * n + col + 3] += c33;
        }
        // Clean remainder columns
        for col in n4..n {
            for r_off in 0..4 {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a[(r + r_off) * k + kk] * b[kk * n + col];
                }
                c[(r + r_off) * n + col] += acc;
            }
        }
    }
    // Clean remainder rows
    for r in m4..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[r * k + kk] * b[kk * n + col];
            }
            c[r * n + col] += acc;
        }
    }
}

/// Group Normalization over `[C, H, W]` feature maps matching PyTorch GroupNorm semantics.
pub fn group_norm_chw(
    data: &mut [f32],
    channels: usize,
    spatial_hw: usize,
    num_groups: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) {
    let g_cnt = num_groups.max(1).min(channels);
    let ch_per_g = channels / g_cnt;
    let group_elems = (ch_per_g * spatial_hw).max(1) as f32;

    for g in 0..g_cnt {
        let c0 = g * ch_per_g;
        let c1 = if g + 1 == g_cnt { channels } else { c0 + ch_per_g };
        let mut sum = 0.0f32;
        for c in c0..c1 {
            let base = c * spatial_hw;
            for i in 0..spatial_hw {
                sum += data[base + i];
            }
        }
        let mean = sum / group_elems;
        let mut var_sum = 0.0f32;
        for c in c0..c1 {
            let base = c * spatial_hw;
            for i in 0..spatial_hw {
                let d = data[base + i] - mean;
                var_sum += d * d;
            }
        }
        let inv_std = 1.0 / (var_sum / group_elems + eps).sqrt();
        for c in c0..c1 {
            let sc = gamma.get(c).copied().unwrap_or(1.0) * inv_std;
            let sh = beta.get(c).copied().unwrap_or(0.0);
            let base = c * spatial_hw;
            for i in 0..spatial_hw {
                data[base + i] = (data[base + i] - mean) * sc + sh;
            }
        }
    }
}
