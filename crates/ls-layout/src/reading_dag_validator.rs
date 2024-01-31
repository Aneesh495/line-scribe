use std::collections::{HashMap, HashSet};

use ls_types::{BBox, LineSegment, PageLayout};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutGeometryAudit {
    pub page_id: String,
    pub overlapping_line_pairs: Vec<(String, String, f64)>,
    pub out_of_order_vertical_pairs: Vec<(String, String)>,
    pub duplicate_reading_orders: usize,
    pub dangling_margin_anchors: Vec<String>,
    pub passed: bool,
}

/// Deep geometry & reading-order invariant audit for `PageLayout`:
/// checks intersecting line bounding boxes (high IoU conflicts), column vertical monotonicity,
/// reading order uniqueness, and valid margin callout anchor targets.
pub fn audit_page_layout_geometry(layout: &PageLayout) -> LayoutGeometryAudit {
    let active: Vec<&LineSegment> = layout.lines.iter().filter(|l| !l.excluded).collect();
    let mut overlaps = Vec::new();
    for i in 0..active.len() {
        for j in (i + 1)..active.len() {
            let iou = box_iou(&active[i].dewarped_bbox, &active[j].dewarped_bbox);
            if iou > 0.35 {
                overlaps.push((active[i].id.clone(), active[j].id.clone(), iou));
            }
        }
    }

    // Check monotonic vertical baseline ordering inside each non-margin column
    let mut by_col: HashMap<&str, Vec<&LineSegment>> = HashMap::new();
    for l in &active {
        if !l.is_margin_annotation {
            by_col.entry(l.column_id.as_str()).or_default().push(l);
        }
    }
    let mut vertical_inversions = Vec::new();
    for (_col, mut col_lines) in by_col {
        col_lines.sort_by_key(|l| l.reading_order);
        for pair in col_lines.windows(2) {
            if pair[1].baseline_y + 12.0 < pair[0].baseline_y {
                vertical_inversions.push((pair[0].id.clone(), pair[1].id.clone()));
            }
        }
    }

    let mut seen_orders = HashSet::new();
    let mut dup_orders = 0usize;
    for l in &active {
        if !seen_orders.insert(l.reading_order) {
            dup_orders += 1;
        }
    }

    let valid_ids: HashSet<&str> = layout.lines.iter().map(|l| l.id.as_str()).collect();
    let mut dangling = Vec::new();
    for ma in &layout.margin_annotations {
        if let Some(anchor) = &ma.anchor_line_id {
            if !valid_ids.contains(anchor.as_str()) {
                dangling.push(format!("{}:{}", ma.id, anchor));
            }
        }
    }

    let passed = overlaps.is_empty()
        && vertical_inversions.is_empty()
        && dup_orders == 0
        && dangling.is_empty();

    LayoutGeometryAudit {
        page_id: layout.page_id.clone(),
        overlapping_line_pairs: overlaps,
        out_of_order_vertical_pairs: vertical_inversions,
        duplicate_reading_orders: dup_orders,
        dangling_margin_anchors: dangling,
        passed,
    }
}

/// Separate vertically overlapping sibling line bounding boxes within the same column
/// without shrinking total vertical ink span past 12 px.
pub fn resolve_vertical_line_overlaps(lines: &mut [LineSegment], min_gap_px: f64) -> usize {
    let mut fixed = 0usize;
    let gap = min_gap_px.max(1.0);
    lines.sort_by(|a, b| {
        a.column_id
            .cmp(&b.column_id)
            .then_with(|| a.dewarped_bbox.y.total_cmp(&b.dewarped_bbox.y))
    });

    for i in 1..lines.len() {
        if lines[i].excluded || lines[i - 1].excluded {
            continue;
        }
        if lines[i].column_id != lines[i - 1].column_id || lines[i].is_margin_annotation {
            continue;
        }
        let prev_bot = lines[i - 1].dewarped_bbox.y2();
        let cur_top = lines[i].dewarped_bbox.y;
        let overlap = prev_bot - cur_top;
        if overlap > gap {
            let cut_y = 0.5 * (prev_bot + cur_top);
            let h_prev = (cut_y - lines[i - 1].dewarped_bbox.y).max(12.0);
            lines[i - 1].dewarped_bbox.height = h_prev;
            let orig_bot = lines[i].dewarped_bbox.y2();
            lines[i].dewarped_bbox.y = cut_y;
            lines[i].dewarped_bbox.height = (orig_bot - cut_y).max(12.0);
            fixed += 1;
        }
    }
    fixed
}

fn box_iou(a: &BBox, b: &BBox) -> f64 {
    let ix0 = a.x.max(b.x);
    let iy0 = a.y.max(b.y);
    let ix1 = a.x2().min(b.x2());
    let iy1 = a.y2().min(b.y2());
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = (ix1 - ix0) * (iy1 - iy0);
    let union = (a.width * a.height) + (b.width * b.height) - inter;
    if union <= 1e-9 {
        0.0
    } else {
        inter / union
    }
}
