use ls_geom::GrayBuffer;
use ls_types::{BBox, ExclusionMask, LayoutColumn, MarginAnnotation, MarginSide, TransformChain};

/// Check if point (x, y) is masked by any exclusion zone.
pub fn is_excluded(x: f64, y: f64, masks: &[ExclusionMask]) -> bool {
    masks.iter().any(|m| {
        x >= m.bbox.x && x <= m.bbox.x2() && y >= m.bbox.y && y <= m.bbox.y2()
    })
}

/// Detect active foreground columns and margin annotation zones via vertical ink projection.
pub fn detect_columns_and_margins(
    binarized: &GrayBuffer,
    masks: &[ExclusionMask],
    chain: &TransformChain,
) -> (Vec<LayoutColumn>, Vec<MarginAnnotation>) {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    if w < 16 || h < 16 {
        return (Vec::new(), Vec::new());
    }

    // Build masked vertical ink density profile (column counts of foreground ink pixels).
    let mut v_proj = vec![0usize; w];
    let margin_ignore = 4usize.min(w / 16);
    for x in margin_ignore..(w - margin_ignore) {
        let mut cnt = 0usize;
        for y in margin_ignore..(h - margin_ignore) {
            if binarized.get(x as u32, y as u32) < 0.5 && !is_excluded(x as f64, y as f64, masks) {
                cnt += 1;
            }
        }
        v_proj[x] = cnt;
    }

    // Smooth vertical projection with radius 4 to bridge inter-letter/inter-word gaps inside a column,
    // while keeping genuine inter-column gutters >= 16 px wide clearly visible.
    let mut smooth = vec![0.0f64; w];
    let r = 4usize;
    for x in 0..w {
        let x0 = x.saturating_sub(r);
        let x1 = (x + r + 1).min(w);
        let s: usize = v_proj[x0..x1].iter().sum();
        smooth[x] = (s as f64) / ((x1 - x0) as f64);
    }

    let max_v = smooth.iter().copied().fold(0.0f64, f64::max);
    if max_v < 2.0 {
        return (Vec::new(), Vec::new());
    }
    let active_thresh = (max_v * 0.06).max(1.2);
    let min_gutter_w = (w / 45).clamp(14, 48);

    // Segment contiguous active horizontal spans separated by gutters >= min_gutter_w.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut in_span = false;
    let mut span_start = 0usize;
    let mut gap = 0usize;

    for x in 0..w {
        if smooth[x] >= active_thresh {
            if !in_span {
                in_span = true;
                span_start = x;
            }
            gap = 0;
        } else if in_span {
            gap += 1;
            if gap >= min_gutter_w {
                let end = x + 1 - gap;
                if end > span_start + 10 {
                    spans.push((span_start, end));
                }
                in_span = false;
                gap = 0;
            }
        }
    }
    if in_span {
        let end = w.saturating_sub(gap);
        if end > span_start + 10 {
            spans.push((span_start, end));
        }
    }

    if spans.is_empty() {
        spans.push((margin_ignore, w - margin_ignore));
    }

    // Compute vertical extent and ink mass of each horizontal span.
    struct RawSpan {
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        ink: usize,
    }

    let mut raw_spans = Vec::new();
    for (x0, x1) in spans {
        let mut y_min = h;
        let mut y_max = 0usize;
        let mut ink = 0usize;
        for y in 0..h {
            for x in x0..x1 {
                if binarized.get(x as u32, y as u32) < 0.5 && !is_excluded(x as f64, y as f64, masks) {
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                    ink += 1;
                }
            }
        }
        if ink >= 25 && y_max > y_min + 6 {
            raw_spans.push(RawSpan {
                x0,
                x1,
                y0: y_min,
                y1: y_max + 1,
                ink,
            });
        }
    }

    if raw_spans.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let max_span_w = raw_spans.iter().map(|s| s.x1 - s.x0).max().unwrap_or(1);
    let max_span_ink = raw_spans.iter().map(|s| s.ink).max().unwrap_or(1);

    let mut columns = Vec::new();
    let mut margins = Vec::new();

    for (idx, sp) in raw_spans.iter().enumerate() {
        let sw = sp.x1 - sp.x0;
        let is_narrow_margin = raw_spans.len() >= 2
            && (sw as f64) < (max_span_w as f64) * 0.42
            && (sp.ink as f64) < (max_span_ink as f64) * 0.35
            && (sp.x0 < w / 5 || sp.x1 > (4 * w) / 5);

        let pad = 6.0;
        let bbox = BBox::new(
            (sp.x0 as f64 - pad).max(0.0),
            (sp.y0 as f64 - pad).max(0.0),
            ((sp.x1 - sp.x0) as f64 + 2.0 * pad).min(w as f64),
            ((sp.y1 - sp.y0) as f64 + 2.0 * pad).min(h as f64),
        );
        let original_bbox = chain
            .inverse_bbox_to_polygon_and_bbox(bbox)
            .map(|(_, b)| b)
            .unwrap_or(bbox);

        if is_narrow_margin {
            let side = if sp.x0 < w / 2 {
                MarginSide::Left
            } else {
                MarginSide::Right
            };
            margins.push(MarginAnnotation {
                id: format!("margin-{}", margins.len() + 1),
                side,
                bbox,
                original_bbox,
                anchor_line_id: None,
                overlaps_main_text: false,
                confidence: 0.85,
            });
        } else {
            columns.push(LayoutColumn {
                id: format!("col-{}", columns.len() + 1),
                column_index: idx,
                bbox,
                original_bbox,
                reading_rank: columns.len(),
                line_ids: Vec::new(),
            });
        }
    }

    // Fallback: if all spans were classified as margins, promote widest to col-1.
    if columns.is_empty() && !margins.is_empty() {
        let m = margins.remove(0);
        columns.push(LayoutColumn {
            id: "col-1".into(),
            column_index: 0,
            bbox: m.bbox,
            original_bbox: m.original_bbox,
            reading_rank: 0,
            line_ids: Vec::new(),
        });
    }

    // Re-index column reading ranks left-to-right.
    columns.sort_by(|a, b| a.bbox.x.partial_cmp(&b.bbox.x).unwrap_or(std::cmp::Ordering::Equal));
    for (i, c) in columns.iter_mut().enumerate() {
        c.column_index = i;
        c.reading_rank = i;
        c.id = format!("col-{}", i + 1);
    }

    (columns, margins)
}
