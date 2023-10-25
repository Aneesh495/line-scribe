use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuledLineRemovalSummary {
    pub detected_rule_rows: Vec<u32>,
    pub suppressed_rule_pixels: usize,
    pub preserved_crossing_strokes: usize,
}

/// Adaptive Sauvola binarization using integral images (`O(W*H)` exact window mean and variance).
/// Outputs `0.0` for ink foreground and `1.0` for background paper.
pub fn binarize_sauvola_integral(buf: &GrayBuffer, half_win: usize, k: f64, dynamic_r: f64) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut int_sum = vec![0.0f64; (w + 1) * (h + 1)];
    let mut int_sq = vec![0.0f64; (w + 1) * (h + 1)];
    let stride = w + 1;

    for y in 0..h {
        let mut row_s = 0.0f64;
        let mut row_sq = 0.0f64;
        for x in 0..w {
            let v = buf.get(x as u32, y as u32) as f64;
            row_s += v;
            row_sq += v * v;
            let idx = (y + 1) * stride + (x + 1);
            int_sum[idx] = int_sum[y * stride + (x + 1)] + row_s;
            int_sq[idx] = int_sq[y * stride + (x + 1)] + row_sq;
        }
    }

    let mut out = GrayBuffer::new(buf.width, buf.height, 1.0);
    let hw = half_win.max(2);
    let r_dyn = dynamic_r.max(0.05);

    for y in 0..h {
        let y0 = y.saturating_sub(hw);
        let y1 = (y + hw + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(hw);
            let x1 = (x + hw + 1).min(w);
            let count = ((y1 - y0) * (x1 - x0)).max(1) as f64;

            let sum = int_sum[y1 * stride + x1]
                - int_sum[y0 * stride + x1]
                - int_sum[y1 * stride + x0]
                + int_sum[y0 * stride + x0];
            let sq = int_sq[y1 * stride + x1]
                - int_sq[y0 * stride + x1]
                - int_sq[y1 * stride + x0]
                + int_sq[y0 * stride + x0];

            let mean = sum / count;
            let var = (sq / count - mean * mean).max(0.0);
            let std = var.sqrt();
            let thresh = mean * (1.0 + k * (std / r_dyn - 1.0));
            let val = buf.get(x as u32, y as u32) as f64;
            out.set(x as u32, y as u32, if val <= thresh { 0.0 } else { 1.0 });
        }
    }
    out
}

/// Suppress horizontal ruled-paper lines while preserving vertical/oblique handwritten strokes
/// that cross over them by inspecting local vertical stroke continuity above and below each row.
pub fn suppress_ruled_lines_preserving_strokes(
    buf: &GrayBuffer,
    min_horizontal_coverage: f64,
    ink_thresh: f32,
) -> (GrayBuffer, RuledLineRemovalSummary) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 16 || h < 16 {
        return (
            buf.clone(),
            RuledLineRemovalSummary {
                detected_rule_rows: Vec::new(),
                suppressed_rule_pixels: 0,
                preserved_crossing_strokes: 0,
            },
        );
    }

    let mut row_cov = vec![0usize; h];
    for y in 0..h {
        let mut dark = 0usize;
        for x in 0..w {
            if buf.get(x as u32, y as u32) < ink_thresh {
                dark += 1;
            }
        }
        row_cov[y] = dark;
    }

    let min_px = ((w as f64) * min_horizontal_coverage.clamp(0.25, 0.98)) as usize;
    let mut is_rule = vec![false; h];
    let mut detected_rule_rows = Vec::new();
    for y in 2..h - 2 {
        // Horizontal rule: long horizontal dark run that is significantly thinner vertically than a solid bar
        let above_sparse = row_cov[y - 2] < min_px;
        let below_sparse = row_cov[y + 2] < min_px;
        if row_cov[y] >= min_px && (above_sparse || below_sparse) {
            is_rule[y] = true;
            detected_rule_rows.push(y as u32);
        }
    }

    let mut out = buf.clone();
    let mut suppressed = 0usize;
    let mut preserved = 0usize;

    for y in 2..h - 2 {
        if !is_rule[y] {
            continue;
        }
        for x in 1..w - 1 {
            let cur = buf.get(x as u32, y as u32);
            if cur >= ink_thresh {
                continue;
            }
            // Check 3x2 neighborhood above and below the thin horizontal rule
            let has_above = (x - 1..=x + 1).any(|nx| buf.get(nx as u32, (y - 2) as u32) < ink_thresh);
            let has_below = (x - 1..=x + 1).any(|nx| buf.get(nx as u32, (y + 2) as u32) < ink_thresh);
            if has_above || has_below {
                preserved += 1;
            } else {
                // Interpolate clean local paper value from rows 3 px away
                let paper = 0.5
                    * (buf.get(x as u32, y.saturating_sub(3) as u32)
                        + buf.get(x as u32, (y + 3).min(h - 1) as u32));
                out.set(x as u32, y as u32, paper.clamp(cur, 1.0));
                suppressed += 1;
            }
        }
    }

    (
        out,
        RuledLineRemovalSummary {
            detected_rule_rows,
            suppressed_rule_pixels: suppressed,
            preserved_crossing_strokes: preserved,
        },
    )
}
