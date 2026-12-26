use ls_geom::DewarpedPage;
use ls_types::{ErrorCode, ExclusionMask, LineScribeConfig, LineScribeError, LsResult, PageLayout};

use crate::columns::detect_columns_and_margins;
use crate::lines::segment_lines_in_region;
use crate::reading_order::build_reading_order;

/// Segment columns, margin annotations, lines, and reading order on a dewarped page.
pub fn segment_page_layout(
    page_id: &str,
    dewarped: &DewarpedPage,
    exclusion_masks: &[ExclusionMask],
    config: &LineScribeConfig,
) -> LsResult<PageLayout> {
    config.validate()?;
    let (mut columns, mut margins) = detect_columns_and_margins(
        &dewarped.binarized,
        exclusion_masks,
        &dewarped.transform_chain,
    );

    let mut all_lines = Vec::new();
    for col in &columns {
        let mut col_lines = segment_lines_in_region(
            &col.id,
            false,
            col.bbox,
            &dewarped.binarized,
            &dewarped.line_suppressed_gray,
            exclusion_masks,
            &dewarped.transform_chain,
            all_lines.len(),
        );
        all_lines.append(&mut col_lines);
    }

    for m in &margins {
        let mut m_lines = segment_lines_in_region(
            &m.id,
            true,
            m.bbox,
            &dewarped.binarized,
            &dewarped.line_suppressed_gray,
            exclusion_masks,
            &dewarped.transform_chain,
            all_lines.len(),
        );
        all_lines.append(&mut m_lines);
    }

    if all_lines.len() > config.bounds.max_lines_per_page {
        return Err(LineScribeError::ResourceBoundExceeded {
            code: ErrorCode::ResourceBoundExceeded,
            resource: "lines_per_page".into(),
            observed: all_lines.len() as u64,
            limit: config.bounds.max_lines_per_page as u64,
        });
    }

    let reading_order_edges = build_reading_order(&mut columns, &mut margins, &mut all_lines);

    Ok(PageLayout {
        page_id: page_id.to_string(),
        columns,
        margin_annotations: margins,
        exclusion_masks: exclusion_masks.to_vec(),
        lines: all_lines,
        reading_order_edges,
        ruled_lines_detected: dewarped.ruled_lines_detected,
        faded_paper_score: dewarped.faded_paper_score,
        detected_rotation_deg: dewarped.detected_rotation_deg,
    })
}
