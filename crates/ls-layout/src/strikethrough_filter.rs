use ls_geom::GrayBuffer;
use ls_types::BBox;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrikethroughAssessment {
    pub line_id: String,
    pub strike_detected: bool,
    pub strike_row_y: Option<f64>,
    pub horizontal_span_ratio: f64,
    pub stroke_thickness_px: f64,
    pub recommendation: String,
}

/// Inspect a normalized grayscale line crop (`0.0 = ink`, `1.0 = paper`) to distinguish genuine
/// handwritten strikethrough bars spanning the mid-band from cursive ascenders, underlines, or clean text.
pub fn inspect_line_strikethrough(
    line_id: &str,
    crop: &GrayBuffer,
    bbox: BBox,
    ink_thresh: f32,
) -> StrikethroughAssessment {
    let w = crop.width as usize;
    let h = crop.height as usize;
    if w < 12 || h < 8 {
        return StrikethroughAssessment {
            line_id: line_id.to_string(),
            strike_detected: false,
            strike_row_y: None,
            horizontal_span_ratio: 0.0,
            stroke_thickness_px: 0.0,
            recommendation: "crop too small for strikethrough analysis".into(),
        };
    }

    let mid_y0 = (h * 30) / 100;
    let mid_y1 = ((h * 70) / 100).max(mid_y0 + 1).min(h - 1);

    let mut row_runs = vec![0.0f64; h];
    let mut row_densities = vec![0.0f64; h];

    for y in 0..h {
        let mut cur_run = 0usize;
        let mut max_run = 0usize;
        let mut dark = 0usize;
        for x in 0..w {
            if crop.get(x as u32, y as u32) < ink_thresh {
                dark += 1;
                cur_run += 1;
                max_run = max_run.max(cur_run);
            } else {
                cur_run = 0;
            }
        }
        row_runs[y] = (max_run as f64) / (w as f64);
        row_densities[y] = (dark as f64) / (w as f64);
    }

    let mut best_y = mid_y0;
    let mut best_score = 0.0f64;
    for y in mid_y0..mid_y1 {
        let s = 0.65 * row_runs[y] + 0.35 * row_densities[y];
        if s > best_score {
            best_score = s;
            best_y = y;
        }
    }

    // Measure continuous band thickness around best_y and check lower underline separately
    let mut thickness = 0usize;
    if row_runs[best_y] >= 0.45 {
        let mut yy = best_y;
        while yy < h && row_runs[yy] >= 0.35 {
            thickness += 1;
            yy += 1;
        }
        let mut yy2 = best_y;
        while yy2 > 0 && row_runs[yy2 - 1] >= 0.35 {
            thickness += 1;
            yy2 -= 1;
        }
    }

    let span_ratio = row_runs[best_y];
    // Reject thick solid smear or ruled-line near bottom edge; strikethrough sits inside mid-height band
    let is_thin_bar = (1..=6).contains(&thickness);
    let strike_detected = span_ratio >= 0.58 && row_densities[best_y] >= 0.62 && is_thin_bar;

    let recommendation = if strike_detected {
        "strikethrough detected; prompt reviewer before excluding or keeping struck text".into()
    } else if span_ratio >= 0.35 {
        "partial horizontal bar; check cursive crossbars (t/f) before flagging".into()
    } else {
        "clean handwritten baseline".into()
    };

    StrikethroughAssessment {
        line_id: line_id.to_string(),
        strike_detected,
        strike_row_y: if strike_detected {
            Some(bbox.y + (best_y as f64))
        } else {
            None
        },
        horizontal_span_ratio: span_ratio,
        stroke_thickness_px: thickness as f64,
        recommendation,
    }
}
