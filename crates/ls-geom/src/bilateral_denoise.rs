use crate::image_ops::GrayBuffer;

/// Edge-preserving bilateral filter tuned for noisy phone-camera captures of handwriting.
/// Smooths paper grain and compression ringing while preserving sharp ink stroke edges.
pub fn bilateral_denoise(
    buf: &GrayBuffer,
    spatial_radius: usize,
    sigma_spatial: f32,
    sigma_range: f32,
) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 4 || h < 4 || spatial_radius == 0 {
        return buf.clone();
    }
    let r = spatial_radius.min(5);
    let inv_2ss = -0.5 / (sigma_spatial.max(0.1) * sigma_spatial.max(0.1));
    let inv_2sr = -0.5 / (sigma_range.max(0.01) * sigma_range.max(0.01));

    let mut spatial_lut = vec![0.0f32; (2 * r + 1) * (2 * r + 1)];
    for dy in -(r as isize)..=(r as isize) {
        for dx in -(r as isize)..=(r as isize) {
            let d2 = (dx * dx + dy * dy) as f32;
            let idx = ((dy + r as isize) as usize) * (2 * r + 1) + ((dx + r as isize) as usize);
            spatial_lut[idx] = (d2 * inv_2ss).exp();
        }
    }

    let mut out = vec![1.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let center = buf.data[y * w + x];
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut sum_w = 0.0f32;
            let mut sum_v = 0.0f32;

            for ny in y0..=y1 {
                let ky = (ny as isize - y as isize + r as isize) as usize;
                for nx in x0..=x1 {
                    let kx = (nx as isize - x as isize + r as isize) as usize;
                    let val = buf.data[ny * w + nx];
                    let diff = val - center;
                    let rw = (diff * diff * inv_2sr).exp();
                    let weight = spatial_lut[ky * (2 * r + 1) + kx] * rw;
                    sum_w += weight;
                    sum_v += weight * val;
                }
            }
            out[y * w + x] = if sum_w > 1e-8 { sum_v / sum_w } else { center };
        }
    }

    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

/// Suppress verso bleed-through (faint mirrored ink showing from back of thin paper)
/// by modeling the bimodal ink-intensity distribution and lifting weak ghost strokes
/// toward the local paper background while keeping primary recto strokes sharp.
pub fn suppress_bleed_through(normalized: &GrayBuffer) -> (GrayBuffer, f32) {
    let n = normalized.data.len();
    if n == 0 {
        return (normalized.clone(), 0.0);
    }

    // Build 64-bin intensity histogram in [0, 1]
    let mut hist = [0usize; 64];
    for &v in &normalized.data {
        let bin = ((v.clamp(0.0, 0.9999)) * 64.0) as usize;
        hist[bin] += 1;
    }

    // Find paper peak in upper half [0.55, 1.0]
    let mut paper_bin = 60usize;
    let mut paper_count = 0usize;
    for (b, &cnt) in hist.iter().enumerate().skip(35) {
        if cnt > paper_count {
            paper_count = cnt;
            paper_bin = b;
        }
    }
    let paper_level = (paper_bin as f32 + 0.5) / 64.0;

    // Find primary ink peak in lower half [0.0, 0.50]
    let mut ink_bin = 10usize;
    let mut ink_count = 0usize;
    for (b, &cnt) in hist.iter().enumerate().take(32) {
        if cnt > ink_count {
            ink_count = cnt;
            ink_bin = b;
        }
    }
    let ink_level = (ink_bin as f32 + 0.5) / 64.0;

    // Weak bleed-through sits in [ink_level + 0.25, paper_level - 0.06]
    let bleed_lo = (ink_level + 0.22).min(0.62);
    let bleed_hi = (paper_level - 0.06).max(bleed_lo + 0.05);

    let mut bleed_pixels = 0usize;
    let mut out = vec![0.0f32; n];
    for (i, &v) in normalized.data.iter().enumerate() {
        if v > bleed_lo && v < bleed_hi {
            // Check 4-neighbor gradient: primary stroke edges have strong local contrast
            let x = i % (normalized.width as usize);
            let y = i / (normalized.width as usize);
            let mut min_nb = v;
            if x > 0 {
                min_nb = min_nb.min(normalized.data[i - 1]);
            }
            if x + 1 < normalized.width as usize {
                min_nb = min_nb.min(normalized.data[i + 1]);
            }
            if y > 0 {
                min_nb = min_nb.min(normalized.data[i - normalized.width as usize]);
            }
            if y + 1 < normalized.height as usize {
                min_nb = min_nb.min(normalized.data[i + normalized.width as usize]);
            }
            // If not adjacent to dark primary ink, lift softly toward paper_level
            if min_nb > bleed_lo - 0.05 {
                let t = ((v - bleed_lo) / (bleed_hi - bleed_lo)).clamp(0.0, 1.0);
                out[i] = v + (paper_level - v) * (0.45 + 0.45 * t);
                bleed_pixels += 1;
            } else {
                out[i] = v;
            }
        } else {
            out[i] = v;
        }
    }

    let bleed_fraction = (bleed_pixels as f32) / (n.max(1) as f32);
    (
        GrayBuffer {
            width: normalized.width,
            height: normalized.height,
            data: out,
        },
        bleed_fraction,
    )
}

/// Estimate dominant stroke width (in pixels) via horizontal and vertical run-length medians
/// on a Sauvola-binarized crop.
pub fn estimate_stroke_width_px(binarized: &GrayBuffer) -> f32 {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    let mut runs = Vec::new();
    for y in 0..h {
        let mut run = 0usize;
        for x in 0..w {
            if binarized.data[y * w + x] < 0.5 {
                run += 1;
            } else if run > 0 {
                if run <= 14 {
                    runs.push(run);
                }
                run = 0;
            }
        }
    }
    if runs.is_empty() {
        return 2.0;
    }
    runs.sort_unstable();
    runs[runs.len() / 2] as f32
}
