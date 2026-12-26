use crate::image_ops::{box_blur, GrayBuffer};

/// Multi-Scale Retinex (MSR) illumination invariance filter with adaptive gamma
/// normalization for heavily shadowed or yellowed archival pages.
pub fn multiscale_retinex_paper(buf: &GrayBuffer) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 8 || h < 8 {
        return buf.clone();
    }
    let s1 = box_blur(buf, 5);
    let s2 = box_blur(buf, 17);
    let s3 = box_blur(buf, 41);

    let mut raw = vec![0.0f32; w * h];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;

    for i in 0..(w * h) {
        let x = buf.data[i].max(0.02);
        let r1 = (x / s1.data[i].max(0.02)).ln();
        let r2 = (x / s2.data[i].max(0.02)).ln();
        let r3 = (x / s3.data[i].max(0.02)).ln();
        let val = (r1 + r2 + r3) / 3.0;
        raw[i] = val;
        min_v = min_v.min(val);
        max_v = max_v.max(val);
    }

    let span = (max_v - min_v).max(1e-4);
    let out: Vec<f32> = raw
        .into_iter()
        .map(|v| ((v - min_v) / span).powf(0.85).clamp(0.0, 1.0))
        .collect();
    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

#[derive(Debug, Clone)]
pub struct PageQualityMetrics {
    pub sharpness_laplacian_var: f32,
    pub ink_to_paper_snr: f32,
    pub foreground_ink_fraction: f32,
}

/// Measure capture sharpness (Laplacian variance) and ink-to-paper SNR for quality gating.
pub fn measure_page_capture_quality(buf: &GrayBuffer, binarized: &GrayBuffer) -> PageQualityMetrics {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 4 || h < 4 {
        return PageQualityMetrics {
            sharpness_laplacian_var: 0.0,
            ink_to_paper_snr: 0.0,
            foreground_ink_fraction: 0.0,
        };
    }

    let mut lap_vals = Vec::with_capacity((w - 2) * (h - 2));
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = buf.data[y * w + x];
            let lap = buf.data[(y - 1) * w + x]
                + buf.data[(y + 1) * w + x]
                + buf.data[y * w + (x - 1)]
                + buf.data[y * w + (x + 1)]
                - 4.0 * c;
            lap_vals.push(lap);
        }
    }
    let mean_lap = lap_vals.iter().sum::<f32>() / (lap_vals.len().max(1) as f32);
    let var_lap = lap_vals
        .iter()
        .map(|&v| (v - mean_lap) * (v - mean_lap))
        .sum::<f32>()
        / (lap_vals.len().max(1) as f32);

    let mut ink_vals = Vec::new();
    let mut bg_vals = Vec::new();
    for i in 0..(w * h) {
        if binarized.data[i] < 0.5 {
            ink_vals.push(buf.data[i]);
        } else {
            bg_vals.push(buf.data[i]);
        }
    }
    let mean_ink = if ink_vals.is_empty() {
        0.2
    } else {
        ink_vals.iter().sum::<f32>() / (ink_vals.len() as f32)
    };
    let mean_bg = if bg_vals.is_empty() {
        0.95
    } else {
        bg_vals.iter().sum::<f32>() / (bg_vals.len() as f32)
    };
    let bg_std = if bg_vals.is_empty() {
        0.05
    } else {
        (bg_vals
            .iter()
            .map(|&v| (v - mean_bg) * (v - mean_bg))
            .sum::<f32>()
            / (bg_vals.len() as f32))
            .sqrt()
            .max(0.01)
    };

    PageQualityMetrics {
        sharpness_laplacian_var: var_lap,
        ink_to_paper_snr: (mean_bg - mean_ink).max(0.0) / bg_std,
        foreground_ink_fraction: (ink_vals.len() as f32) / ((w * h) as f32),
    }
}
