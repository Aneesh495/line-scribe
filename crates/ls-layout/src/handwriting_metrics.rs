use ls_geom::GrayBuffer;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalligraphicStyleMetrics {
    pub line_id: String,
    pub estimated_slant_deg: f32,
    pub ink_fill_ratio: f32,
    pub ascender_band_ratio: f32,
    pub core_xheight_ratio: f32,
    pub descender_band_ratio: f32,
    pub horizontal_continuity: f32,
    pub vertical_stroke_variance: f32,
    pub composite_difficulty: f32,
    pub difficult_reasons: Vec<String>,
}

/// Analyze raw grayscale line crop (`0.0=ink, 1.0=paper`) to quantify calligraphic slant angle,
/// tri-zonal vertical ink distribution, cursive ligament connectivity, and handwriting difficulty score.
pub fn analyze_line_calligraphy(
    line_id: &str,
    crop: &GrayBuffer,
    ink_thresh: f32,
) -> CalligraphicStyleMetrics {
    let w = crop.width as usize;
    let h = crop.height as usize;
    if w < 12 || h < 12 {
        return CalligraphicStyleMetrics {
            line_id: line_id.to_string(),
            estimated_slant_deg: 0.0,
            ink_fill_ratio: 0.0,
            ascender_band_ratio: 0.0,
            core_xheight_ratio: 0.0,
            descender_band_ratio: 0.0,
            horizontal_continuity: 0.0,
            vertical_stroke_variance: 0.0,
            composite_difficulty: 0.5,
            difficult_reasons: vec!["tiny line crop bounds".into()],
        };
    }

    let asc_end = (h * 32) / 100;
    let desc_start = (h * 72) / 100;

    let mut total_ink = 0usize;
    let mut asc_ink = 0usize;
    let mut core_ink = 0usize;
    let mut desc_ink = 0usize;
    let mut col_ink_counts = vec![0usize; w];
    let mut horiz_links = 0usize;

    for y in 0..h {
        for x in 0..w {
            let v = crop.get(x as u32, y as u32);
            if v < ink_thresh {
                total_ink += 1;
                col_ink_counts[x] += 1;
                if y < asc_end {
                    asc_ink += 1;
                } else if y < desc_start {
                    core_ink += 1;
                } else {
                    desc_ink += 1;
                }
                if x + 1 < w && crop.get((x + 1) as u32, y as u32) < ink_thresh {
                    horiz_links += 1;
                }
            }
        }
    }

    // Shear projection sweep from -32 deg to +32 deg to maximize vertical stroke column sharpness
    let mut best_deg = 0.0f32;
    let mut best_var = -1.0f64;
    let mid_y = (h as f64) * 0.5;
    for deg in (-32..=32).step_by(4) {
        let tan_a = (deg as f64).to_radians().tan();
        let mut hist = vec![0.0f64; w];
        for y in 0..h {
            let shift = ((y as f64) - mid_y) * tan_a;
            for x in 0..w {
                if crop.get(x as u32, y as u32) < ink_thresh {
                    let sx = ((x as f64) + shift).round() as isize;
                    if sx >= 0 && (sx as usize) < w {
                        hist[sx as usize] += 1.0;
                    }
                }
            }
        }
        let mean = hist.iter().sum::<f64>() / (w as f64);
        let var = hist.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (w as f64);
        if var > best_var {
            best_var = var;
            best_deg = deg as f32;
        }
    }

    let ink_denom = (total_ink.max(1)) as f32;
    let fill = (total_ink as f32) / ((w * h) as f32);
    let asc_r = (asc_ink as f32) / ink_denom;
    let core_r = (core_ink as f32) / ink_denom;
    let desc_r = (desc_ink as f32) / ink_denom;
    let cont = (horiz_links as f32) / ink_denom;

    let mean_col = (total_ink as f32) / (w as f32);
    let col_var = col_ink_counts
        .iter()
        .map(|&c| ((c as f32) - mean_col).powi(2))
        .sum::<f32>()
        / (w as f32);
    let stroke_std = col_var.sqrt();

    let mut diff = 0.0f32;
    let mut reasons = Vec::new();
    if best_deg.abs() >= 16.0 {
        diff += 0.30;
        reasons.push(format!("steep slant {:.0} deg", best_deg));
    }
    if fill < 0.035 {
        diff += 0.25;
        reasons.push("faded or sparse ink signal".into());
    }
    if cont > 0.62 {
        diff += 0.25;
        reasons.push("heavy cursive ligature chaining".into());
    }
    if desc_r > 0.26 || asc_r > 0.32 {
        diff += 0.15;
        reasons.push("pronounced ascender/descender intrusion".into());
    }

    CalligraphicStyleMetrics {
        line_id: line_id.to_string(),
        estimated_slant_deg: best_deg,
        ink_fill_ratio: fill,
        ascender_band_ratio: asc_r,
        core_xheight_ratio: core_r,
        descender_band_ratio: desc_r,
        horizontal_continuity: cont,
        vertical_stroke_variance: stroke_std,
        composite_difficulty: diff.clamp(0.0, 1.0),
        difficult_reasons: reasons,
    }
}
