use ls_geom::GrayBuffer;
use ls_types::{BBox, ExclusionMask, LineSegment, MarginAnnotation, MarginSide};

#[derive(Debug, Clone)]
pub struct StrikethroughCandidate {
    pub line_id: String,
    pub horizontal_continuity: f32,
    pub diagonal_energy: f32,
    pub flagged_crossed_out: bool,
}

/// Detect horizontal strikethroughs or dense diagonal cross-outs over existing segmented lines
/// so the workbench can prompt exclusion rather than emitting garbled glyphs.
pub fn detect_strikethroughs(
    binarized: &GrayBuffer,
    lines: &[LineSegment],
) -> Vec<StrikethroughCandidate> {
    let mut out = Vec::new();
    for seg in lines {
        let x0 = (seg.dewarped_bbox.x.max(0.0) as usize).min(binarized.width as usize);
        let x1 = (seg.dewarped_bbox.x2().ceil() as usize).min(binarized.width as usize);
        let y0 = (seg.dewarped_bbox.y.max(0.0) as usize).min(binarized.height as usize);
        let y1 = (seg.dewarped_bbox.y2().ceil() as usize).min(binarized.height as usize);
        let lw = x1.saturating_sub(x0);
        let lh = y1.saturating_sub(y0);
        if lw < 16 || lh < 10 {
            continue;
        }

        // Check mid-band row occupancy: a pen strikethrough creates > 72% horizontal continuity
        // through the x-height center band.
        let mid_lo = y0 + lh / 3;
        let mid_hi = y0 + (2 * lh) / 3;
        let mut max_row_ratio = 0.0f32;
        for y in mid_lo..=mid_hi.min(y1 - 1) {
            let mut ink = 0usize;
            for x in x0..x1 {
                if binarized.get(x as u32, y as u32) < 0.5 {
                    ink += 1;
                }
            }
            let ratio = (ink as f32) / (lw as f32);
            if ratio > max_row_ratio {
                max_row_ratio = ratio;
            }
        }

        // Check diagonal cross-stroke density
        let mut diag_hits = 0usize;
        let mut total_ink = 0usize;
        for y in (y0 + 1)..y1.saturating_sub(1) {
            for x in (x0 + 1)..x1.saturating_sub(1) {
                if binarized.get(x as u32, y as u32) < 0.5 {
                    total_ink += 1;
                    if binarized.get((x + 1) as u32, (y + 1) as u32) < 0.5
                        && binarized.get((x - 1) as u32, (y + 1) as u32) < 0.5
                    {
                        diag_hits += 1;
                    }
                }
            }
        }
        let diag_ratio = (diag_hits as f32) / (total_ink.max(1) as f32);
        let flagged = max_row_ratio > 0.78 || (max_row_ratio > 0.55 && diag_ratio > 0.25);

        out.push(StrikethroughCandidate {
            line_id: seg.id.clone(),
            horizontal_continuity: max_row_ratio,
            diagonal_energy: diag_ratio,
            flagged_crossed_out: flagged,
        });
    }
    out
}

/// Flag margin annotations that spatially intersect or collide with main column regions.
pub fn mark_overlapping_annotations(
    margins: &mut [MarginAnnotation],
    main_boxes: &[BBox],
) {
    for m in margins.iter_mut() {
        if main_boxes.iter().any(|b| b.intersects(&m.bbox)) {
            m.overlaps_main_text = true;
            m.side = MarginSide::Overlapping;
        }
    }
}

/// Filter lines against user exclusion masks by IoU or containment threshold.
pub fn apply_exclusion_masks(lines: &mut [LineSegment], masks: &[ExclusionMask]) {
    for seg in lines.iter_mut() {
        for m in masks {
            let inter_x0 = seg.dewarped_bbox.x.max(m.bbox.x);
            let inter_y0 = seg.dewarped_bbox.y.max(m.bbox.y);
            let inter_x1 = seg.dewarped_bbox.x2().min(m.bbox.x2());
            let inter_y1 = seg.dewarped_bbox.y2().min(m.bbox.y2());
            let iw = (inter_x1 - inter_x0).max(0.0);
            let ih = (inter_y1 - inter_y0).max(0.0);
            let area_seg = (seg.dewarped_bbox.width * seg.dewarped_bbox.height).max(1.0);
            if (iw * ih) / area_seg >= 0.35 {
                seg.excluded = true;
            }
        }
    }
}
