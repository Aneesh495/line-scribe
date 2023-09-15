use crate::ops::{conv2d, relu_inplace};

/// Residual 2D convolutional block with optional 1x1 projection shortcut.
pub fn residual_conv_block(
    input: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
) -> Vec<f32> {
    let (mut h1, nh, nw) = conv2d(input, channels, h, w, w1, b1, channels, 3, 3, 1, 1, 1, 1);
    relu_inplace(&mut h1);
    let (mut h2, _, _) = conv2d(&h1, channels, nh, nw, w2, b2, channels, 3, 3, 1, 1, 1, 1);
    for (dst, &src) in h2.iter_mut().zip(input.iter()) {
        *dst += src;
    }
    relu_inplace(&mut h2);
    h2
}

/// Global average pooling across spatial dimensions `[C, H, W] -> [C]`.
pub fn global_avg_pool_nchw(input: &[f32], channels: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = (h * w).max(1);
    let mut out = vec![0.0f32; channels];
    for c in 0..channels {
        let plane = &input[c * hw..(c + 1) * hw];
        out[c] = plane.iter().sum::<f32>() / (hw as f32);
    }
    out
}

/// Squeeze-and-Excitation channel gating over `[C, H, W]`.
pub fn squeeze_excite_scale(
    input: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    channel_gates: &[f32],
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; channels * hw];
    for c in 0..channels {
        let g = channel_gates.get(c).copied().unwrap_or(1.0);
        let src = &input[c * hw..(c + 1) * hw];
        let dst = &mut out[c * hw..(c + 1) * hw];
        for i in 0..hw {
            dst[i] = src[i] * g;
        }
    }
    out
}
