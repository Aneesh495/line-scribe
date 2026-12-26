use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::*;

#[test]
fn component_clustering_strikethrough_and_baseline_fit() {
    let mut buf = GrayBuffer::new(360, 160, 0.96);
    // Line 1: disjoint letter strokes plus diacritic dot
    for x in 30..45 {
        for y in 30..44 {
            buf.set(x, y, 0.12);
        }
    }
    for x in 55..70 {
        for y in 30..44 {
            buf.set(x, y, 0.12);
        }
    }
    // Detached i-dot above second block
    for x in 60..63 {
        for y in 20..23 {
            buf.set(x, y, 0.12);
        }
    }
    // Line 2: horizontal strikethrough bar across full line
    for x in 30..240 {
        buf.set(x, 102, 0.10);
        buf.set(x, 103, 0.10);
    }

    let bin = ls_geom::sauvola_binarize(&buf, 11, 0.20);
    let clusters = cluster_components_into_lines(&bin);
    assert!(clusters.len() >= 2);
    assert!(!clusters[0].diacritic_ids.is_empty(), "expected i-dot attached");

    let seg = LineSegment {
        id: "l-strike".into(),
        column_id: "col-1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: 108.0,
        x_height_px: 14.0,
        ascender_y: 90.0,
        descender_y: 116.0,
        dewarped_bbox: BBox::new(25.0, 90.0, 220.0, 26.0),
        original_bbox: BBox::new(25.0, 90.0, 220.0, 26.0),
        original_polygon: Polygon::from_bbox(BBox::new(25.0, 90.0, 220.0, 26.0)),
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.85,
        slant_deg: 12.0,
        difficulty_score: 0.2,
    };
    let strikes = detect_strikethroughs(&bin, &[seg.clone()]);
    assert!(strikes[0].flagged_crossed_out);

    let prof = fit_line_baseline(&bin, &seg);
    assert!(prof.slope.abs() < 0.25);

    let crop = extract_normalized_line_crop(&buf, &seg, 48);
    let deslanted = deslant_crop(&crop, 12.0);
    assert_eq!(deslanted.height, 48);
}
