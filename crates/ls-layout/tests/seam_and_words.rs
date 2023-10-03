use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::*;

#[test]
fn seam_polyline_word_proposals_and_callout_scoring_work() {
    let mut buf = GrayBuffer::new(280, 120, 0.96);
    // Word 1 (x=20..70), Word 2 (x=90..150), Word 3 (x=175..220)
    for y in 40..62 {
        for x in 20..70 {
            buf.set(x, y, 0.12);
        }
        for x in 90..150 {
            buf.set(x, y, 0.12);
        }
        for x in 175..220 {
            buf.set(x, y, 0.12);
        }
    }
    let bin = ls_geom::sauvola_binarize(&buf, 11, 0.20);
    let top = optimize_line_seam_polyline(&bin, 10, 230, 25, 36);
    let bot = optimize_line_seam_polyline(&bin, 10, 230, 66, 78);
    let poly = build_seam_polygon(&top, &bot, BBox::new(10.0, 25.0, 220.0, 55.0));
    assert!(poly.points.len() >= 6);

    let line = LineSegment {
        id: "l1".into(),
        column_id: "col-1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: 60.0,
        x_height_px: 14.0,
        ascender_y: 38.0,
        descender_y: 66.0,
        dewarped_bbox: BBox::new(15.0, 36.0, 215.0, 32.0),
        original_bbox: BBox::new(15.0, 36.0, 215.0, 32.0),
        original_polygon: poly,
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.9,
        slant_deg: 2.0,
        difficulty_score: 0.1,
    };
    let words = propose_word_boxes_in_line(&bin, &line, 6);
    assert_eq!(words.len(), 3);

    let skews = profile_local_line_skews(&bin, &[line.clone()]);
    assert!(skews[0].local_angle_deg.abs() < 2.0);

    let margin = MarginAnnotation {
        id: "m1".into(),
        side: MarginSide::Right,
        bbox: BBox::new(240.0, 38.0, 32.0, 28.0),
        original_bbox: BBox::new(240.0, 38.0, 32.0, 28.0),
        anchor_line_id: None,
        overlaps_main_text: false,
        confidence: 0.9,
    };
    let scores = score_margin_callout_anchors(&[margin], &[line]);
    assert_eq!(scores.len(), 1);
    assert!(scores[0].link_confidence > 0.8);
}
