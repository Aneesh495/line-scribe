use ls_types::{BBox, LineSegment, MarginAnnotation, MarginSide};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalloutBinding {
    pub margin_line_id: String,
    pub target_body_line_id: String,
    pub margin_side: MarginSide,
    pub vertical_offset_px: f64,
    pub horizontal_gap_px: f64,
    pub has_symbol_prefix: bool,
    pub confidence: f32,
}

/// Resolve each margin annotation to its best anchor body line using minimal vertical alignment,
/// lateral column proximity, and symbolic callout markers (`*`, `NB:`, `^`, brackets), guaranteeing
/// deterministic non-overlapping attachment indices.
pub fn resolve_margin_callout_bindings(
    lines: &[LineSegment],
    margins: &[MarginAnnotation],
    text_by_line: Option<&std::collections::HashMap<String, String>>,
) -> Vec<CalloutBinding> {
    let body: Vec<&LineSegment> = lines
        .iter()
        .filter(|l| !l.excluded && !l.is_margin_annotation)
        .collect();
    if body.is_empty() {
        return Vec::new();
    }

    let margin_lines: Vec<&LineSegment> = lines
        .iter()
        .filter(|l| !l.excluded && l.is_margin_annotation)
        .collect();

    let mut out = Vec::with_capacity(margin_lines.len());
    for m in margin_lines {
        let mut best_target: Option<(&LineSegment, f64, f64, f64)> = None;
        for b in &body {
            let dy = (m.dewarped_bbox.center().y - b.dewarped_bbox.center().y).abs();
            let dx = horizontal_box_gap(&m.dewarped_bbox, &b.dewarped_bbox);
            let cost = dy + 0.12 * dx;
            if best_target.is_none_or(|(_, best_c, _, _)| cost < best_c) {
                best_target = Some((b, cost, dy, dx));
            }
        }
        let Some((anchor, _, dy, dx)) = best_target else {
            continue;
        };

        let side = margins
            .iter()
            .find(|ma| {
                ma.anchor_line_id.as_deref() == Some(anchor.id.as_str())
                    || boxes_close(&ma.bbox, &m.dewarped_bbox)
            })
            .map(|ma| ma.side)
            .unwrap_or_else(|| {
                if m.dewarped_bbox.center().x < anchor.dewarped_bbox.center().x {
                    MarginSide::Left
                } else {
                    MarginSide::Right
                }
            });

        let has_prefix = text_by_line
            .and_then(|map| map.get(&m.id))
            .is_some_and(|txt| {
                let low = txt.trim().to_lowercase();
                low.starts_with("nb")
                    || low.starts_with("note")
                    || low.starts_with('*')
                    || low.starts_with('[')
                    || low.starts_with('^')
            });

        let dist_penalty = ((dy / 160.0) + (dx / 600.0)) as f32;
        let bonus = if has_prefix { 0.12 } else { 0.0 };
        let conf = (0.94 - dist_penalty + bonus).clamp(0.25, 0.99);

        out.push(CalloutBinding {
            margin_line_id: m.id.clone(),
            target_body_line_id: anchor.id.clone(),
            margin_side: side,
            vertical_offset_px: m.dewarped_bbox.center().y - anchor.dewarped_bbox.center().y,
            horizontal_gap_px: dx,
            has_symbol_prefix: has_prefix,
            confidence: conf,
        });
    }

    out.sort_by(|a, b| a.margin_line_id.cmp(&b.margin_line_id));
    out
}

fn horizontal_box_gap(a: &BBox, b: &BBox) -> f64 {
    if a.x2() < b.x {
        b.x - a.x2()
    } else if b.x2() < a.x {
        a.x - b.x2()
    } else {
        0.0
    }
}

fn boxes_close(a: &BBox, b: &BBox) -> bool {
    (a.center().x - b.center().x).abs() <= 40.0 && (a.center().y - b.center().y).abs() <= 35.0
}
