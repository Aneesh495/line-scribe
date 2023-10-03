use ls_geom::GrayBuffer;
use ls_types::{BBox, LineSegment};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordProposal {
    pub line_id: String,
    pub word_index: usize,
    pub bbox: BBox,
    pub ink_density: f32,
}

/// Segment an individual line region into candidate word bounding boxes using
/// smoothed vertical ink-projection valleys (`min_gap_px` whitespace threshold).
pub fn propose_word_boxes_in_line(
    binarized: &GrayBuffer,
    line: &LineSegment,
    min_gap_px: usize,
) -> Vec<WordProposal> {
    let x0 = (line.dewarped_bbox.x.floor().max(0.0) as usize).min(binarized.width as usize);
    let y0 = (line.dewarped_bbox.y.floor().max(0.0) as usize).min(binarized.height as usize);
    let x1 = (line.dewarped_bbox.x2().ceil() as usize).min(binarized.width as usize);
    let y1 = (line.dewarped_bbox.y2().ceil() as usize).min(binarized.height as usize);
    let lw = x1.saturating_sub(x0);
    let lh = y1.saturating_sub(y0);
    if lw < 8 || lh < 4 {
        return Vec::new();
    }

    let mut col_ink = vec![0usize; lw];
    for dx in 0..lw {
        let mut cnt = 0usize;
        for y in y0..y1 {
            if binarized.get((x0 + dx) as u32, y as u32) < 0.5 {
                cnt += 1;
            }
        }
        col_ink[dx] = cnt;
    }

    let mut proposals = Vec::new();
    let mut in_word = false;
    let mut w_start = 0usize;
    let mut gap = 0usize;
    let gap_thresh = min_gap_px.max(4);

    for (dx, &ink) in col_ink.iter().enumerate() {
        if ink > 0 {
            if !in_word {
                in_word = true;
                w_start = dx;
            }
            gap = 0;
        } else if in_word {
            gap += 1;
            if gap >= gap_thresh {
                let w_end = dx + 1 - gap;
                if w_end > w_start + 3 {
                    let sum_ink: usize = col_ink[w_start..w_end].iter().sum();
                    let area = ((w_end - w_start) * lh).max(1);
                    proposals.push(WordProposal {
                        line_id: line.id.clone(),
                        word_index: proposals.len(),
                        bbox: BBox::new(
                            (x0 + w_start) as f64,
                            y0 as f64,
                            (w_end - w_start) as f64,
                            lh as f64,
                        ),
                        ink_density: (sum_ink as f32) / (area as f32),
                    });
                }
                in_word = false;
                gap = 0;
            }
        }
    }
    if in_word {
        let w_end = lw.saturating_sub(gap);
        if w_end > w_start + 3 {
            let sum_ink: usize = col_ink[w_start..w_end].iter().sum();
            let area = ((w_end - w_start) * lh).max(1);
            proposals.push(WordProposal {
                line_id: line.id.clone(),
                word_index: proposals.len(),
                bbox: BBox::new(
                    (x0 + w_start) as f64,
                    y0 as f64,
                    (w_end - w_start) as f64,
                    lh as f64,
                ),
                ink_density: (sum_ink as f32) / (area as f32),
            });
        }
    }

    proposals
}
