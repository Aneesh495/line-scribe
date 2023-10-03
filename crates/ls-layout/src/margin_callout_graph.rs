use ls_types::{LineSegment, MarginAnnotation};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalloutLinkScore {
    pub margin_id: String,
    pub anchor_line_id: String,
    pub vertical_distance_px: f64,
    pub horizontal_gap_px: f64,
    pub link_confidence: f32,
}

/// Score candidate main-line anchors for each detected margin annotation using
/// vertical alignment proximity and horizontal gutter gap.
pub fn score_margin_callout_anchors(
    margins: &[MarginAnnotation],
    lines: &[LineSegment],
) -> Vec<CalloutLinkScore> {
    let main_lines: Vec<&LineSegment> = lines
        .iter()
        .filter(|l| !l.is_margin_annotation && !l.excluded)
        .collect();
    let mut links = Vec::new();

    for m in margins {
        let mc = m.bbox.center();
        let mut best: Option<(&LineSegment, f64, f64, f64)> = None;
        for &l in &main_lines {
            let lc = l.dewarped_bbox.center();
            let dy = (mc.y - lc.y).abs();
            let dx = if m.bbox.x >= l.dewarped_bbox.x2() {
                m.bbox.x - l.dewarped_bbox.x2()
            } else if l.dewarped_bbox.x >= m.bbox.x2() {
                l.dewarped_bbox.x - m.bbox.x2()
            } else {
                0.0
            };
            let score = dy + dx * 0.2;
            if best.is_none_or(|(_, _, _, bs)| score < bs) {
                best = Some((l, dy, dx, score));
            }
        }
        if let Some((anchor, dy, dx, _)) = best {
            let conf = (1.0 / (1.0 + (dy / 48.0))).clamp(0.15, 0.99) as f32;
            links.push(CalloutLinkScore {
                margin_id: m.id.clone(),
                anchor_line_id: anchor.id.clone(),
                vertical_distance_px: dy,
                horizontal_gap_px: dx,
                link_confidence: conf,
            });
        }
    }
    links
}
