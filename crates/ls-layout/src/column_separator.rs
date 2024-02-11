use ls_geom::GrayBuffer;
use ls_types::BBox;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerticalGutterCut {
    pub x_center: f64,
    pub x_start: u32,
    pub x_end: u32,
    pub width_px: u32,
    pub ink_leakage_ratio: f64,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageColumnDecomposition {
    pub column_boxes: Vec<BBox>,
    pub gutters: Vec<VerticalGutterCut>,
    pub left_margin_cut_x: Option<f64>,
    pub right_margin_cut_x: Option<f64>,
}

/// Detect clear vertical whitespace gutters and subtle ink-sparse column boundaries
/// (tolerant of occasional crossed margin lines) across a dewarped binary or grayscale page.
pub fn find_vertical_column_gutters(
    buf: &GrayBuffer,
    ink_thresh: f32,
    min_gutter_width_px: u32,
    max_ink_density: f64,
) -> PageColumnDecomposition {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 32 || h < 16 {
        return PageColumnDecomposition {
            column_boxes: vec![BBox::new(0.0, 0.0, buf.width as f64, buf.height as f64)],
            gutters: Vec::new(),
            left_margin_cut_x: None,
            right_margin_cut_x: None,
        };
    }

    // Vertical projection density across central 80% vertical band (ignoring outer top/bottom page noise)
    let y0 = (h * 10) / 100;
    let y1 = ((h * 90) / 100).max(y0 + 1);
    let y_span = (y1 - y0).max(1) as f64;

    let mut col_density = vec![0.0f64; w];
    for x in 0..w {
        let mut dark = 0usize;
        for y in y0..y1 {
            if buf.get(x as u32, y as u32) < ink_thresh {
                dark += 1;
            }
        }
        col_density[x] = (dark as f64) / y_span;
    }

    // Locate contiguous ink-active bounding range [active_x0, active_x1]
    let active_x0 = col_density.iter().position(|&d| d > 0.015).unwrap_or(0);
    let active_x1 = col_density
        .iter()
        .rposition(|&d| d > 0.015)
        .unwrap_or(w.saturating_sub(1));

    if active_x1 <= active_x0 + 16 {
        return PageColumnDecomposition {
            column_boxes: vec![BBox::new(0.0, 0.0, buf.width as f64, buf.height as f64)],
            gutters: Vec::new(),
            left_margin_cut_x: None,
            right_margin_cut_x: None,
        };
    }

    // Identify interior whitespace runs wider than `min_gutter_width_px`
    let min_w = min_gutter_width_px.max(10) as usize;
    let mut runs: Vec<VerticalGutterCut> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut sum_leak = 0.0f64;

    for x in active_x0..=active_x1 {
        if col_density[x] <= max_ink_density {
            if cur_start.is_none() {
                cur_start = Some(x);
                sum_leak = 0.0;
            }
            sum_leak += col_density[x];
        } else if let Some(s) = cur_start.take() {
            let run_w = x - s;
            if run_w >= min_w {
                let mean_leak = sum_leak / (run_w as f64);
                let conf = ((run_w as f32) / 48.0 * (1.0 - (mean_leak as f32) * 3.0)).clamp(0.2, 0.99);
                runs.push(VerticalGutterCut {
                    x_center: 0.5 * ((s + x) as f64),
                    x_start: s as u32,
                    x_end: x as u32,
                    width_px: run_w as u32,
                    ink_leakage_ratio: mean_leak,
                    confidence: conf,
                });
            }
        }
    }

    // Build column boxes split at high-confidence central gutters (ignoring small edge indentations < 25% of width)
    let page_span = (active_x1 - active_x0) as f64;
    let mut cuts: Vec<f64> = runs
        .iter()
        .filter(|g| {
            let rel_x = (g.x_center - (active_x0 as f64)) / page_span.max(1.0);
            rel_x > 0.20 && rel_x < 0.85
        })
        .map(|g| g.x_center)
        .collect();
    cuts.sort_by(|a, b| a.total_cmp(b));

    let mut column_boxes = Vec::new();
    let mut prev_x = active_x0 as f64;
    for cut in &cuts {
        if *cut - prev_x >= 32.0 {
            column_boxes.push(BBox::new(prev_x, 0.0, *cut - prev_x, buf.height as f64));
        }
        prev_x = *cut;
    }
    if (active_x1 as f64) - prev_x >= 24.0 {
        column_boxes.push(BBox::new(
            prev_x,
            0.0,
            ((active_x1 + 1) as f64) - prev_x,
            buf.height as f64,
        ));
    }
    if column_boxes.is_empty() {
        column_boxes.push(BBox::new(
            active_x0 as f64,
            0.0,
            ((active_x1 - active_x0) as f64).max(1.0),
            buf.height as f64,
        ));
    }

    let left_m = runs
        .first()
        .filter(|g| (g.x_center - (active_x0 as f64)) / page_span.max(1.0) <= 0.20)
        .map(|g| g.x_center);
    let right_m = runs
        .last()
        .filter(|g| (g.x_center - (active_x0 as f64)) / page_span.max(1.0) >= 0.80)
        .map(|g| g.x_center);

    PageColumnDecomposition {
        column_boxes,
        gutters: runs,
        left_margin_cut_x: left_m,
        right_margin_cut_x: right_m,
    }
}
