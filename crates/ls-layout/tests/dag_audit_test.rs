use ls_layout::*;
use ls_types::{BBox, LineSegment, PageLayout, Polygon};

fn seg_box(id: &str, order: usize, x: f64, y: f64, w: f64, h: f64) -> LineSegment {
    let b = BBox::new(x, y, w, h);
    LineSegment {
        id: id.into(),
        column_id: "col-0".into(),
        reading_order: order,
        is_margin_annotation: false,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: y + h * 0.7,
        x_height_px: h * 0.45,
        ascender_y: y,
        descender_y: y + h,
        dewarped_bbox: b,
        original_bbox: b,
        original_polygon: Polygon::from_bbox(b),
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.9,
        slant_deg: 0.0,
        difficulty_score: 0.1,
    }
}

#[test]
fn layout_geometry_audit_and_overlap_repair_work() {
    let mut lines = vec![
        seg_box("l1", 0, 20.0, 40.0, 200.0, 40.0),
        seg_box("l2", 1, 20.0, 56.0, 200.0, 40.0), // heavy overlap
    ];
    let layout = PageLayout {
        page_id: "p1".into(),
        columns: vec![],
        margin_annotations: vec![],
        exclusion_masks: vec![],
        lines: lines.clone(),
        reading_order_edges: vec![],
        ruled_lines_detected: false,
        faded_paper_score: 0.1,
        detected_rotation_deg: 0.0,
    };
    let a1 = audit_page_layout_geometry(&layout);
    assert!(!a1.passed);

    let fixed = resolve_vertical_line_overlaps(&mut lines, 2.0);
    assert_eq!(fixed, 1);
    let mut layout2 = layout;
    layout2.lines = lines;
    assert!(audit_page_layout_geometry(&layout2).passed);
}
