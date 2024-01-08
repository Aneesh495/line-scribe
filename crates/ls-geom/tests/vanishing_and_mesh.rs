use ls_geom::*;
use ls_types::Point2D;

#[test]
fn manhattan_vanishing_grid_and_coons_mesh_work() {
    let mut page = GrayBuffer::new(240, 180, 0.2); // dark desk
    for y in 20..160 {
        for x in 24..216 {
            let is_rule = y % 30 == 12;
            page.set(x, y, if is_rule { 0.45 } else { 0.94 });
        }
    }
    let analysis = analyze_manhattan_page_grid(&page).unwrap();
    assert!(analysis.refined_quad[0].x >= 20.0 && analysis.refined_quad[1].x <= 220.0);

    let cols = 6usize;
    let rows = 5usize;
    let top: Vec<Point2D> = (0..cols)
        .map(|c| {
            let x = (c as f64) * 40.0;
            Point2D::new(x, 6.0 * ((c as f64) / 5.0 * std::f64::consts::PI).sin())
        })
        .collect();
    let bot: Vec<Point2D> = (0..cols)
        .map(|c| {
            let x = (c as f64) * 40.0;
            Point2D::new(x, 120.0 + 4.0 * ((c as f64) / 5.0 * std::f64::consts::PI).sin())
        })
        .collect();
    let left: Vec<Point2D> = (0..rows).map(|r| Point2D::new(0.0, (r as f64) * 30.0)).collect();
    let right: Vec<Point2D> = (0..rows).map(|r| Point2D::new(200.0, (r as f64) * 30.0)).collect();

    let mesh = CoonsPageMesh::from_four_boundaries(200, 120, &top, &bot, &left, &right, 4).unwrap();
    let audit = mesh.audit_quality(0.5);
    assert!(audit.valid, "mesh audit failed: {audit:?}");
    assert!(audit.max_round_trip_px < 0.05);
}
