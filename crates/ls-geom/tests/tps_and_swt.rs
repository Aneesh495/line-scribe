use ls_geom::*;
use ls_types::Point2D;

#[test]
fn tps_warp_euclidean_edt_and_color_calibration_work() {
    let dst = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(200.0, 0.0),
        Point2D::new(200.0, 120.0),
        Point2D::new(0.0, 120.0),
        Point2D::new(100.0, 0.0),
        Point2D::new(100.0, 120.0),
    ];
    let src = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(200.0, 0.0),
        Point2D::new(200.0, 120.0),
        Point2D::new(0.0, 120.0),
        Point2D::new(100.0, 8.0),  // gentle spine bow in middle
        Point2D::new(100.0, 126.0),
    ];

    let tps = ThinPlateWarp2D::fit(&dst, &src, 1e-4).unwrap();
    let audit = tps.audit(&src, 200, 120);
    assert!(audit.passed, "TPS audit failed: {audit:?}");
    assert!(audit.max_inverse_round_trip_px < 0.05);

    // Draw a 5px-wide stroke bar inside paper and measure EDT half-width
    let mut img = GrayBuffer::new(60, 40, 0.96);
    for y in 15..20 {
        for x in 10..50 {
            img.set(x, y, 0.12);
        }
    }
    let (_dist, swt) = compute_euclidean_ink_distance_map(&img, 0.5);
    assert_eq!(swt.ink_pixel_count, 5 * 40);
    assert!(swt.mean_stroke_radius_px >= 1.5 && swt.mean_stroke_radius_px <= 3.0);

    // Yellow-tinted paper RGB with blue ballpoint ink stroke
    let mut rgb = vec![0u8; 32 * 24 * 3];
    for y in 0..24 {
        for x in 0..32 {
            let idx = (y * 32 + x) * 3;
            let is_ink = y == 12 && x >= 6 && x <= 26;
            if is_ink {
                rgb[idx] = 30;
                rgb[idx + 1] = 45;
                rgb[idx + 2] = 175;
            } else {
                rgb[idx] = 245;
                rgb[idx + 1] = 235;
                rgb[idx + 2] = 190;
            }
        }
    }
    let (gray, gain) = normalize_color_page_to_gray(&rgb, 32, 24);
    assert!(gain.paper_tint_chroma > 0.05);
    assert!(gray.get(15, 12) < gray.get(15, 5) - 0.35);
}
