use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::{BBox, LineSegment, Point2D, Polygon};

fn make_line(id: &str, col: &str, margin: bool, x: f64, y: f64, w: f64, h: f64) -> LineSegment {
    let b = BBox::new(x, y, w, h);
    LineSegment {
        id: id.into(),
        column_id: col.into(),
        reading_order: 0,
        is_margin_annotation: margin,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: y + h * 0.75,
        x_height_px: h * 0.45,
        ascender_y: y,
        descender_y: y + h,
        dewarped_bbox: b,
        original_bbox: b,
        original_polygon: Polygon { points: vec![] },
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.9,
        slant_deg: 0.0,
        difficulty_score: 0.1,
    }
}

#[test]
fn spatial_quadtree_xycut_reading_order_and_strikethrough_work() {
    let mut tree = SpatialQuadTree::new(BBox::new(0.0, 0.0, 800.0, 1000.0), 4, 5);
    for i in 0..8 {
        tree.insert(IndexedBox {
            id: format!("c1-l{i}"),
            bbox: BBox::new(50.0, 60.0 + (i as f64) * 55.0, 280.0, 32.0),
            column_idx: 0,
            is_margin: false,
        });
        tree.insert(IndexedBox {
            id: format!("c2-l{i}"),
            bbox: BBox::new(400.0, 60.0 + (i as f64) * 55.0, 280.0, 32.0),
            column_idx: 1,
            is_margin: false,
        });
    }
    let hits = tree.query_intersecting(&BBox::new(45.0, 55.0, 290.0, 90.0));
    assert_eq!(hits.len(), 2);
    let knn = tree.k_nearest(Point2D::new(420.0, 175.0), 2);
    assert_eq!(knn[0].0, "c2-l2");

    let lines = vec![
        make_line("b1", "col-1", false, 60.0, 60.0, 240.0, 30.0),
        make_line("b2", "col-1", false, 60.0, 120.0, 240.0, 30.0),
        make_line("b3", "col-2", false, 410.0, 60.0, 240.0, 30.0),
        make_line("m1", "margin-right", true, 700.0, 118.0, 80.0, 32.0),
    ];
    let zones = recursive_xy_cut_zones(&lines, BBox::new(0.0, 0.0, 800.0, 600.0), 24.0);
    assert!(zones.len() >= 3);

    let plan = solve_acyclic_reading_order(&lines);
    assert_eq!(plan.broken_cycles, 0);
    assert_eq!(plan.ordered_line_ids.len(), 4);
    assert_eq!(plan.margin_attachments, vec![("m1".to_string(), "b2".to_string())]);

    let mut struck = GrayBuffer::new(140, 36, 0.96);
    for x in 10..130 {
        struck.set(x, 18, 0.08);
        struck.set(x, 19, 0.08);
    }
    let res = inspect_line_strikethrough("b2", &struck, BBox::new(60.0, 120.0, 140.0, 36.0), 0.5);
    assert!(res.strike_detected, "res={res:?}");
}
