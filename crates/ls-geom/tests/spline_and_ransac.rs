use ls_geom::*;
use ls_types::Point2D;

#[test]
fn cubic_spline_invertibility_ransac_homography_and_ruled_removal_work() {
    let top_x = vec![0.0, 100.0, 200.0, 300.0];
    let top_dy = vec![0.0, 6.0, 8.0, 1.0];
    let bot_dy = vec![0.0, 4.0, 5.0, 0.5];
    let side_y = vec![0.0, 100.0, 200.0];
    let left_dx = vec![0.0, 2.0, 0.0];
    let right_dx = vec![0.0, -2.0, 0.0];

    let warp = SeparableSpineWarp::from_border_profiles(
        300,
        200,
        &top_x,
        &top_dy,
        &bot_dy,
        &side_y,
        &left_dx,
        &right_dx,
    )
    .unwrap();
    let report = warp.audit_invertibility(9);
    assert!(report.invertible, "report={report:?}");
    assert!(report.max_round_trip_px < 0.05);

    // Build src/dst correspondences for an affine/perspective transform + 1 outlier
    let src = vec![
        Point2D::new(20.0, 20.0),
        Point2D::new(280.0, 25.0),
        Point2D::new(290.0, 210.0),
        Point2D::new(15.0, 200.0),
        Point2D::new(150.0, 110.0),
        Point2D::new(120.0, 60.0), // clean inlier
        Point2D::new(90.0, 90.0),  // outlier injected on dst
    ];
    let true_src4 = [src[0], src[1], src[2], src[3]];
    let true_dst4 = [
        Point2D::new(0.0, 0.0),
        Point2D::new(300.0, 0.0),
        Point2D::new(300.0, 200.0),
        Point2D::new(0.0, 200.0),
    ];
    let h_true = fit_homography_four_points(&true_src4, &true_dst4).unwrap();
    let mut dst: Vec<Point2D> = src.iter().map(|p| apply_homography(&h_true, *p).unwrap()).collect();
    dst[6] = Point2D::new(250.0, 180.0); // corrupt one pair

    let ransac = estimate_homography_ransac(&src, &dst, 1.0, 128).unwrap();
    assert!(ransac.inliers >= 6, "inliers={}", ransac.inliers);
    assert!(ransac.max_inlier_reprojection_px < 0.5);

    // Test Sauvola integral binarization & ruled-line suppression preserving crossing stroke
    let mut page = GrayBuffer::new(120, 60, 0.96);
    for x in 5..115 {
        page.set(x, 30, 0.35); // horizontal ruled line
    }
    for y in 18..42 {
        page.set(50, y, 0.10); // vertical stroke crossing ruled line
        page.set(51, y, 0.10);
    }
    let bin = binarize_sauvola_integral(&page, 10, 0.15, 0.5);
    assert!(bin.get(50, 24) < 0.5);

    let (cleaned, rule_sum) = suppress_ruled_lines_preserving_strokes(&page, 0.70, 0.65);
    assert!(!rule_sum.detected_rule_rows.is_empty());
    assert!(rule_sum.suppressed_rule_pixels > 50);
    assert!(rule_sum.preserved_crossing_strokes > 0);
    assert!(cleaned.get(20, 30) > 0.80); // ruled background healed
    assert!(cleaned.get(50, 30) < 0.25); // crossing stroke preserved
}
