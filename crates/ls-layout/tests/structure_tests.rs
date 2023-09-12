use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::*;

fn mk_line(id: &str, order: usize, x: f64, y: f64, w: f64) -> LineSegment {
    let b = BBox::new(x, y, w, 24.0);
    LineSegment {
        id: id.into(),
        column_id: "col-1".into(),
        reading_order: order,
        is_margin_annotation: false,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: y + 18.0,
        x_height_px: 12.0,
        ascender_y: y + 2.0,
        descender_y: y + 24.0,
        dewarped_bbox: b,
        original_bbox: b,
        original_polygon: Polygon::from_bbox(b),
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.85,
        slant_deg: 0.0,
        difficulty_score: 0.1,
    }
}

#[test]
fn paragraphs_table_grid_and_dag_validation_work() {
    let lines = vec![
        mk_line("l1", 0, 40.0, 20.0, 200.0),
        mk_line("l2", 1, 40.0, 56.0, 200.0),
        mk_line("l3", 2, 72.0, 120.0, 200.0), // indented + larger vertical gap -> new paragraph
    ];
    let groups = group_lines_into_paragraphs(&lines);
    assert_eq!(groups.len(), 2);

    let edges = vec![
        ReadingOrderEdge {
            from_line_id: "l1".into(),
            to_line_id: "l2".into(),
            relation: "next_in_column".into(),
        },
        ReadingOrderEdge {
            from_line_id: "l2".into(),
            to_line_id: "l3".into(),
            relation: "next_in_column".into(),
        },
    ];
    assert!(validate_reading_order_dag(&lines, &edges).is_ok());

    let mut cyclic = edges.clone();
    cyclic.push(ReadingOrderEdge {
        from_line_id: "l3".into(),
        to_line_id: "l1".into(),
        relation: "cycle".into(),
    });
    assert!(validate_reading_order_dag(&lines, &cyclic).is_err());

    let mut grid_buf = GrayBuffer::new(220, 160, 0.96);
    for &ry in &[20u32, 70, 120] {
        for x in 20..200 {
            grid_buf.set(x, ry, 0.1);
        }
    }
    for &cx in &[20u32, 110, 200] {
        for y in 20..120 {
            grid_buf.set(cx, y, 0.1);
        }
    }
    let table = detect_ledger_table_grid(&grid_buf).unwrap();
    assert_eq!(table.cells.len(), 4);
}
