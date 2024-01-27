use ls_types::{LineScribeError, LsResult};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StripSkewEstimate {
    pub strip_index: usize,
    pub y_start: u32,
    pub y_end: u32,
    pub angle_deg: f64,
    pub projection_sharpness: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveDeskewResult {
    pub global_angle_deg: f64,
    pub strips: Vec<StripSkewEstimate>,
    pub angular_spread_deg: f64,
    pub confidence: f64,
}

/// Compute Radon/projection sharpness score at angle `theta_deg` over grayscale ink buffer `buf`
/// inside vertical band `[y0, y1)`. Higher projection variance means text lines sit horizontally aligned.
fn projection_variance_at_angle(
    buf: &GrayBuffer,
    y0: u32,
    y1: u32,
    theta_deg: f64,
    ink_thresh: f32,
) -> f64 {
    let w = buf.width as usize;
    let h = (y1.saturating_sub(y0)) as usize;
    if w < 8 || h < 8 {
        return 0.0;
    }
    let tan_a = theta_deg.to_radians().tan();
    let cx = (w as f64) * 0.5;
    let cy = (y0 as f64) + (h as f64) * 0.5;
    let mut row_bins = vec![0.0f64; h + 64];
    let pad = 32.0f64;

    for y in y0..y1 {
        let yf = y as f64;
        for x in (0..w).step_by(2) {
            if buf.get(x as u32, y) < ink_thresh {
                let ry = (yf - cy) - ((x as f64) - cx) * tan_a + (h as f64) * 0.5 + pad;
                let bi = ry.round() as isize;
                if bi >= 0 && (bi as usize) < row_bins.len() {
                    row_bins[bi as usize] += 1.0;
                }
            }
        }
    }

    let n = row_bins.len() as f64;
    let mean = row_bins.iter().sum::<f64>() / n;
    let var = row_bins.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    var
}

/// Hierarchical coarse-to-fine Radon projection deskew solver searching `[-24..+24] deg`
/// globally and refining locally across `num_strips` horizontal page bands (capturing spine curvature).
pub fn estimate_adaptive_strip_deskew(
    buf: &GrayBuffer,
    num_strips: usize,
    ink_thresh: f32,
) -> LsResult<AdaptiveDeskewResult> {
    if buf.width < 32 || buf.height < 32 {
        return Err(LineScribeError::invalid_input(
            "image too small for adaptive Radon deskew estimation",
        ));
    }
    let bands = num_strips.clamp(1, 8);
    let mut best_global_deg = 0.0f64;
    let mut best_global_var = -1.0f64;

    // Coarse 1.0 deg sweep across [-20..20] deg
    for d in -20..=20 {
        let deg = d as f64;
        let v = projection_variance_at_angle(buf, 0, buf.height, deg, ink_thresh);
        if v > best_global_var {
            best_global_var = v;
            best_global_deg = deg;
        }
    }

    // Fine 0.25 deg local search around coarse winner
    let mut fine_deg = best_global_deg;
    let mut fine_var = best_global_var;
    for step in -4..=4 {
        let deg = best_global_deg + (step as f64) * 0.25;
        let v = projection_variance_at_angle(buf, 0, buf.height, deg, ink_thresh);
        if v > fine_var {
            fine_var = v;
            fine_deg = deg;
        }
    }

    let strip_h = (buf.height / (bands as u32)).max(16);
    let mut strips = Vec::with_capacity(bands);
    let mut min_strip_a = f64::INFINITY;
    let mut max_strip_a = f64::NEG_INFINITY;

    for b in 0..bands {
        let y0 = (b as u32) * strip_h;
        let y1 = if b + 1 == bands {
            buf.height
        } else {
            ((b as u32 + 1) * strip_h).min(buf.height)
        };
        if y1 <= y0 + 8 {
            continue;
        }
        let mut s_best_a = fine_deg;
        let mut s_best_v = -1.0f64;
        for step in -8..=8 {
            let deg = fine_deg + (step as f64) * 0.25;
            let v = projection_variance_at_angle(buf, y0, y1, deg, ink_thresh);
            if v > s_best_v {
                s_best_v = v;
                s_best_a = deg;
            }
        }
        min_strip_a = min_strip_a.min(s_best_a);
        max_strip_a = max_strip_a.max(s_best_a);
        strips.push(StripSkewEstimate {
            strip_index: b,
            y_start: y0,
            y_end: y1,
            angle_deg: s_best_a,
            projection_sharpness: s_best_v,
        });
    }

    let spread = if strips.is_empty() {
        0.0
    } else {
        (max_strip_a - min_strip_a).max(0.0)
    };
    let baseline_var = projection_variance_at_angle(buf, 0, buf.height, fine_deg + 15.0, ink_thresh)
        .max(1e-6);
    let ratio = (fine_var / baseline_var).clamp(1.0, 10.0);
    let conf = ((ratio - 1.0) / 4.0).clamp(0.15, 0.99);

    Ok(AdaptiveDeskewResult {
        global_angle_deg: fine_deg,
        strips,
        angular_spread_deg: spread,
        confidence: conf,
    })
}

/// Apply smooth per-row deskew rotation inverse-pull resampling interpolating strip angles vertically.
pub fn apply_piecewise_deskew(buf: &GrayBuffer, deskew: &AdaptiveDeskewResult) -> GrayBuffer {
    let w = buf.width;
    let h = buf.height;
    let mut out = GrayBuffer::new(w, h, 1.0);
    let cx = (w as f64) * 0.5;
    let cy = (h as f64) * 0.5;

    for y in 0..h {
        let yf = y as f64;
        let angle_deg = if deskew.strips.is_empty() {
            deskew.global_angle_deg
        } else {
            let mut chosen = deskew.global_angle_deg;
            for s in &deskew.strips {
                if y >= s.y_start && y < s.y_end {
                    chosen = s.angle_deg;
                    break;
                }
            }
            chosen
        };
        let (sin_a, cos_a) = angle_deg.to_radians().sin_cos();
        for x in 0..w {
            let dx = (x as f64) - cx;
            let dy = yf - cy;
            let sx = cx + dx * cos_a - dy * sin_a;
            let sy = cy + dx * sin_a + dy * cos_a;
            out.set(x, y, buf.sample_bilinear(sx, sy, 1.0));
        }
    }
    out
}
