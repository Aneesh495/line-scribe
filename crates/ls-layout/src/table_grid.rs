use ls_geom::GrayBuffer;
use ls_types::BBox;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerTableGrid {
    pub bounds: BBox,
    pub horizontal_rules: Vec<usize>,
    pub vertical_rules: Vec<usize>,
    pub cells: Vec<LedgerCell>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerCell {
    pub row: usize,
    pub col: usize,
    pub bbox: BBox,
}

/// Detect hand-drawn or printed ledger tables by identifying continuous horizontal
/// and vertical ruling lines in binarized pages and partitioning their intersection cells.
pub fn detect_ledger_table_grid(binarized: &GrayBuffer) -> Option<LedgerTableGrid> {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    if w < 64 || h < 64 {
        return None;
    }

    let mut h_rules = Vec::new();
    for y in 4..(h - 4) {
        let mut run = 0usize;
        let mut max_run = 0usize;
        for x in 0..w {
            if binarized.get(x as u32, y as u32) < 0.5 {
                run += 1;
                max_run = max_run.max(run);
            } else {
                run = 0;
            }
        }
        if (max_run as f64) / (w as f64) >= 0.45 {
            if h_rules.last().is_none_or(|&prev| y - prev >= 10) {
                h_rules.push(y);
            }
        }
    }

    let mut v_rules = Vec::new();
    for x in 4..(w - 4) {
        let mut run = 0usize;
        let mut max_run = 0usize;
        for y in 0..h {
            if binarized.get(x as u32, y as u32) < 0.5 {
                run += 1;
                max_run = max_run.max(run);
            } else {
                run = 0;
            }
        }
        if (max_run as f64) / (h as f64) >= 0.35 {
            if v_rules.last().is_none_or(|&prev| x - prev >= 14) {
                v_rules.push(x);
            }
        }
    }

    if h_rules.len() < 2 || v_rules.len() < 2 {
        return None;
    }

    let mut cells = Vec::new();
    for (r, rw) in h_rules.windows(2).enumerate() {
        for (c, cw) in v_rules.windows(2).enumerate() {
            let x = cw[0] as f64;
            let y = rw[0] as f64;
            let cell_w = (cw[1] - cw[0]) as f64;
            let cell_h = (rw[1] - rw[0]) as f64;
            if cell_w >= 10.0 && cell_h >= 10.0 {
                cells.push(LedgerCell {
                    row: r,
                    col: c,
                    bbox: BBox::new(x, y, cell_w, cell_h),
                });
            }
        }
    }

    let bounds = BBox::new(
        *v_rules.first()? as f64,
        *h_rules.first()? as f64,
        (*v_rules.last()? - *v_rules.first()?) as f64,
        (*h_rules.last()? - *h_rules.first()?) as f64,
    );

    Some(LedgerTableGrid {
        bounds,
        horizontal_rules: h_rules,
        vertical_rules: v_rules,
        cells,
    })
}
