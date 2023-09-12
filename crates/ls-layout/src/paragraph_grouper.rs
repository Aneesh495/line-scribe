use ls_types::LineSegment;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParagraphKind {
    BodyParagraph,
    IndentedLead,
    HeadingCandidate,
    ListBlock,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParagraphGroup {
    pub paragraph_id: String,
    pub column_id: String,
    pub kind: ParagraphKind,
    pub line_ids: Vec<String>,
    pub mean_line_spacing_px: f64,
    pub left_margin_px: f64,
}

/// Group reading-ordered lines inside each column into paragraphs using vertical
/// inter-line gap distribution and left-margin indentation jumps.
pub fn group_lines_into_paragraphs(lines: &[LineSegment]) -> Vec<ParagraphGroup> {
    let main_lines: Vec<&LineSegment> = lines
        .iter()
        .filter(|l| !l.is_margin_annotation && !l.excluded)
        .collect();
    if main_lines.is_empty() {
        return Vec::new();
    }

    // Group by column preserving reading order
    let mut by_col: Vec<(String, Vec<&LineSegment>)> = Vec::new();
    for seg in main_lines {
        if let Some((_, list)) = by_col.iter_mut().find(|(cid, _)| cid == &seg.column_id) {
            list.push(seg);
        } else {
            by_col.push((seg.column_id.clone(), vec![seg]));
        }
    }

    let mut groups = Vec::new();
    for (col_id, mut col_lines) in by_col {
        col_lines.sort_by_key(|l| l.reading_order);
        let col_left = col_lines
            .iter()
            .map(|l| l.dewarped_bbox.x)
            .fold(f64::INFINITY, f64::min);

        let mut gaps = Vec::new();
        for w in col_lines.windows(2) {
            let g = (w[1].dewarped_bbox.y - w[0].dewarped_bbox.y2()).max(0.0);
            gaps.push(g);
        }
        gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_gap = if gaps.is_empty() {
            16.0
        } else {
            gaps[gaps.len() / 2].max(8.0)
        };

        let mut cur_ids = vec![col_lines[0].id.clone()];
        let mut cur_left = col_lines[0].dewarped_bbox.x;
        let mut cur_gaps = Vec::new();

        for i in 1..col_lines.len() {
            let prev = col_lines[i - 1];
            let curr = col_lines[i];
            let gap = (curr.dewarped_bbox.y - prev.dewarped_bbox.y2()).max(0.0);
            let indent_jump = curr.dewarped_bbox.x - col_left;
            let prev_short = prev.dewarped_bbox.width < curr.dewarped_bbox.width * 0.68;

            if gap > median_gap * 1.65 || indent_jump > 22.0 || prev_short {
                let kind = if cur_left - col_left > 20.0 {
                    ParagraphKind::IndentedLead
                } else if cur_ids.len() == 1 && prev.x_height_px > 18.0 {
                    ParagraphKind::HeadingCandidate
                } else {
                    ParagraphKind::BodyParagraph
                };
                let mean_sp = if cur_gaps.is_empty() {
                    median_gap
                } else {
                    cur_gaps.iter().sum::<f64>() / (cur_gaps.len() as f64)
                };
                groups.push(ParagraphGroup {
                    paragraph_id: format!("{col_id}-p-{}", groups.len() + 1),
                    column_id: col_id.clone(),
                    kind,
                    line_ids: cur_ids,
                    mean_line_spacing_px: mean_sp,
                    left_margin_px: cur_left,
                });
                cur_ids = vec![curr.id.clone()];
                cur_left = curr.dewarped_bbox.x;
                cur_gaps.clear();
            } else {
                cur_ids.push(curr.id.clone());
                cur_gaps.push(gap);
            }
        }

        if !cur_ids.is_empty() {
            let kind = if cur_left - col_left > 20.0 {
                ParagraphKind::IndentedLead
            } else {
                ParagraphKind::BodyParagraph
            };
            let mean_sp = if cur_gaps.is_empty() {
                median_gap
            } else {
                cur_gaps.iter().sum::<f64>() / (cur_gaps.len() as f64)
            };
            groups.push(ParagraphGroup {
                paragraph_id: format!("{col_id}-p-{}", groups.len() + 1),
                column_id: col_id,
                kind,
                line_ids: cur_ids,
                mean_line_spacing_px: mean_sp,
                left_margin_px: cur_left,
            });
        }
    }
    groups
}
