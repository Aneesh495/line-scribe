use ls_types::{LayoutColumn, LineSegment, MarginAnnotation, ReadingOrderEdge};

/// Construct reading-order DAG and assign sequential reading_order indices across
/// main columns (left-to-right, top-to-bottom) and anchored margin annotations.
pub fn build_reading_order(
    columns: &mut [LayoutColumn],
    margins: &mut [MarginAnnotation],
    lines: &mut [LineSegment],
) -> Vec<ReadingOrderEdge> {
    let mut edges = Vec::new();
    let mut main_lines: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.is_margin_annotation)
        .map(|(i, _)| i)
        .collect();

    // Sort main lines by column reading_rank then vertical y.
    main_lines.sort_by(|&a, &b| {
        let rank_a = columns
            .iter()
            .find(|c| c.id == lines[a].column_id)
            .map(|c| c.reading_rank)
            .unwrap_or(999);
        let rank_b = columns
            .iter()
            .find(|c| c.id == lines[b].column_id)
            .map(|c| c.reading_rank)
            .unwrap_or(999);
        rank_a.cmp(&rank_b).then_with(|| {
            lines[a]
                .dewarped_bbox
                .y
                .partial_cmp(&lines[b].dewarped_bbox.y)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    for (order, &idx) in main_lines.iter().enumerate() {
        lines[idx].reading_order = order;
        if let Some(col) = columns.iter_mut().find(|c| c.id == lines[idx].column_id) {
            col.line_ids.push(lines[idx].id.clone());
        }
        if order > 0 {
            let prev = &lines[main_lines[order - 1]];
            let curr = &lines[idx];
            let relation = if prev.column_id == curr.column_id {
                "next_in_column"
            } else {
                "next_column"
            };
            edges.push(ReadingOrderEdge {
                from_line_id: prev.id.clone(),
                to_line_id: curr.id.clone(),
                relation: relation.to_string(),
            });
        }
    }

    // Anchor margin annotation lines to nearest main text line vertically.
    let mut margin_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.is_margin_annotation)
        .map(|(i, _)| i)
        .collect();
    margin_indices.sort_by(|&a, &b| {
        lines[a]
            .dewarped_bbox
            .y
            .partial_cmp(&lines[b].dewarped_bbox.y)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let base_order = main_lines.len();
    for (m_off, &idx) in margin_indices.iter().enumerate() {
        lines[idx].reading_order = base_order + m_off;
        let my = lines[idx].dewarped_bbox.center().y;
        let mx = lines[idx].dewarped_bbox.center().x;

        let anchor = main_lines.iter().copied().min_by(|&a, &b| {
            let da = (lines[a].dewarped_bbox.center().y - my).abs()
                + (lines[a].dewarped_bbox.center().x - mx).abs() * 0.15;
            let db = (lines[b].dewarped_bbox.center().y - my).abs()
                + (lines[b].dewarped_bbox.center().x - mx).abs() * 0.15;
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });

        if let Some(anchor_idx) = anchor {
            let anchor_id = lines[anchor_idx].id.clone();
            if let Some(m) = margins.iter_mut().find(|m| m.id == lines[idx].column_id) {
                m.anchor_line_id = Some(anchor_id.clone());
            }
            edges.push(ReadingOrderEdge {
                from_line_id: anchor_id,
                to_line_id: lines[idx].id.clone(),
                relation: "margin_callout_for".to_string(),
            });
        }
    }

    // Finally sort lines vector in reading order.
    lines.sort_by_key(|l| l.reading_order);
    edges
}
