use std::collections::HashMap;

use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::{BBox, LineSegment, MarginAnnotation, MarginSide, Polygon};

fn mk_line(id: &str, margin: bool, x: f64, y: f64, w: f64, h: f64) -> LineSegment {
    let b = BBox::new(x, y, w, h);
    LineSegment {
        id: id.into(),
        column_id: if margin { "margin".into() } else { "col-0".into() },
        reading_order: 0,
        is_margin_annotation: margin,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: y + h * 0.72,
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
fn calligraphy_profiler_and_margin_callout_resolver_work() {
    let mut crop = GrayBuffer::new(140, 48, 0.95);
    // Draw slanted strokes (~18 deg) across core x-height
    for i in 0..8 {
        let bx = 14 + i * 14;
        for y in 12..38 {
            let x = (bx as f64 + (38.0 - y as f64) * 0.35).round() as u32;
            if x < crop.width {
                crop.set(x, y, 0.12);
            }
        }
    }
    let metrics = analyze_line_calligraphy("l1", &crop, 0.5);
    assert!(metrics.estimated_slant_deg >= 8.0, "metrics={metrics:?}");
    assert!(metrics.ink_fill_ratio > 0.01);

    let lines = vec![
        mk_line("b1", false, 40.0, 50.0, 260.0, 32.0),
        mk_line("b2", false, 40.0, 120.0, 260.0, 32.0),
        mk_line("m1", true, 340.0, 118.0, 110.0, 30.0),
    ];
    let margins = vec![MarginAnnotation {
        id: "ma1".into(),
        side: MarginSide::Right,
        bbox: BBox::new(340.0, 118.0, 110.0, 30.0),
        original_bbox: BBox::new(340.0, 118.0, 110.0, 30.0),
        anchor_line_id: Some("b2".into()),
        overlaps_main_text: false,
        confidence: 0.9,
    }];
    let mut text_map = HashMap::new();
    text_map.insert("m1".into(), "NB: verify".into());
    let bindings = resolve_margin_callout_bindings(&lines, &margins, Some(&text_map));
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].target_body_line_id, "b2");
    assert!(bindings[0].has_symbol_prefix);
}
