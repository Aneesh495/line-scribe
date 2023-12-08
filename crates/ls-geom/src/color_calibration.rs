use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IlluminantGainEstimate {
    pub gain_r: f32,
    pub gain_g: f32,
    pub gain_b: f32,
    pub paper_tint_chroma: f32,
}

/// Shades-of-Gray white balance & ink-preserving luminance projection across interleaved RGB bytes
/// (e.g. phone photos on warm cream/yellow ruled paper under tungsten lighting).
pub fn normalize_color_page_to_gray(rgb_bytes: &[u8], width: u32, height: u32) -> (GrayBuffer, IlluminantGainEstimate) {
    let n = (width as usize) * (height as usize);
    if rgb_bytes.len() < n * 3 || n == 0 {
        return (
            GrayBuffer::new(width.max(1), height.max(1), 1.0),
            IlluminantGainEstimate {
                gain_r: 1.0,
                gain_g: 1.0,
                gain_b: 1.0,
                paper_tint_chroma: 0.0,
            },
        );
    }

    // 85th-percentile bright channel approximation per channel for white-point estimation
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    for i in 0..n {
        let r = (rgb_bytes[i * 3] as f64) / 255.0;
        let g = (rgb_bytes[i * 3 + 1] as f64) / 255.0;
        let b = (rgb_bytes[i * 3 + 2] as f64) / 255.0;
        sum_r += r.powi(6);
        sum_g += g.powi(6);
        sum_b += b.powi(6);
    }
    let nf = n as f64;
    let wp_r = (sum_r / nf).powf(1.0 / 6.0).max(0.05) as f32;
    let wp_g = (sum_g / nf).powf(1.0 / 6.0).max(0.05) as f32;
    let wp_b = (sum_b / nf).powf(1.0 / 6.0).max(0.05) as f32;
    let avg_wp = (wp_r + wp_g + wp_b) / 3.0;

    let gain_r = (avg_wp / wp_r).clamp(0.6, 1.8);
    let gain_g = (avg_wp / wp_g).clamp(0.6, 1.8);
    let gain_b = (avg_wp / wp_b).clamp(0.6, 1.8);
    let chroma = ((wp_r - wp_g).abs() + (wp_g - wp_b).abs() + (wp_r - wp_b).abs()) / 3.0;

    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let r = ((rgb_bytes[i * 3] as f32) / 255.0 * gain_r).clamp(0.0, 1.0);
        let g = ((rgb_bytes[i * 3 + 1] as f32) / 255.0 * gain_g).clamp(0.0, 1.0);
        let b = ((rgb_bytes[i * 3 + 2] as f32) / 255.0 * gain_b).clamp(0.0, 1.0);
        // Minimum channel weighting enhances blue/red ink contrast on cream paper
        let min_c = r.min(g).min(b);
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        data.push((0.55 * lum + 0.45 * min_c).clamp(0.0, 1.0));
    }

    (
        GrayBuffer {
            width,
            height,
            data,
        },
        IlluminantGainEstimate {
            gain_r,
            gain_g,
            gain_b,
            paper_tint_chroma: chroma,
        },
    )
}
