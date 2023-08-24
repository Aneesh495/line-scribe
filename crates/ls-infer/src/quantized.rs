/// Symmetric per-row int8 quantization and cache-blocked matrix multiplication utilities
/// for bounded-footprint inference benchmarking and verification.

#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub weights_q8: Vec<i8>,
    pub bias: Vec<f32>,
}

impl QuantizedLinear {
    pub fn quantize(weight_f32: &[f32], bias: &[f32], rows: usize, cols: usize) -> Self {
        let mut scales = Vec::with_capacity(rows);
        let mut weights_q8 = vec![0i8; rows * cols];
        for r in 0..rows {
            let row = &weight_f32[r * cols..(r + 1) * cols];
            let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = if max_abs < 1e-8 { 1.0 } else { max_abs / 127.0 };
            scales.push(scale);
            let inv = 1.0 / scale;
            let dst = &mut weights_q8[r * cols..(r + 1) * cols];
            for (c, &v) in row.iter().enumerate() {
                dst[c] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self {
            rows,
            cols,
            scales,
            weights_q8,
            bias: bias.to_vec(),
        }
    }

    /// Forward pass `[T, cols] -> [T, rows]` using int8 weight accumulators.
    pub fn forward(&self, x: &[f32], t_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * self.rows];
        for t in 0..t_len {
            let xt = &x[t * self.cols..(t + 1) * self.cols];
            let ot = &mut out[t * self.rows..(t + 1) * self.rows];
            for r in 0..self.rows {
                let qw = &self.weights_q8[r * self.cols..(r + 1) * self.cols];
                let mut acc = 0.0f32;
                for c in 0..self.cols {
                    acc += xt[c] * (qw[c] as f32);
                }
                ot[r] = acc * self.scales[r] + self.bias[r];
            }
        }
        out
    }

    pub fn compression_ratio(&self) -> f64 {
        let fp32_bytes = (self.rows * self.cols * 4) as f64;
        let q8_bytes = (self.rows * self.cols + self.rows * 4) as f64;
        fp32_bytes / q8_bytes.max(1.0)
    }
}

/// Cache-blocked GEMM `C[M, N] = A[M, K] * B^T[N, K] + bias[N]` for faster CPU linear projections.
pub fn blocked_linear(
    a: &[f32],
    b_t: &[f32],
    bias: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        c[row * n..(row + 1) * n].copy_from_slice(bias);
    }
    const BK: usize = 32;
    const BN: usize = 32;
    for k0 in (0..k).step_by(BK) {
        let k1 = (k0 + BK).min(k);
        for n0 in (0..n).step_by(BN) {
            let n1 = (n0 + BN).min(n);
            for row in 0..m {
                let a_slice = &a[row * k + k0..row * k + k1];
                let c_row = &mut c[row * n..row * n + n1];
                for col in n0..n1 {
                    let b_slice = &b_t[col * k + k0..col * k + k1];
                    let mut sum = 0.0f32;
                    for kk in 0..(k1 - k0) {
                        sum += a_slice[kk] * b_slice[kk];
                    }
                    c_row[col] += sum;
                }
            }
        }
    }
    c
}
