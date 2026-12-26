use ls_geom::*;
use ls_types::*;

#[test]
fn dewarp_oblique_shaded_ruled_page_and_round_trip() {
    let w = 640u32;
    let h = 480u32;
    let mut buf = GrayBuffer::new(w, h, 0.25);

    // Draw an oblique quadrilateral white paper region on dark desk background
    let quad = [
        Point2D::new(70.0, 40.0),
        Point2D::new(580.0, 65.0),
        Point2D::new(605.0, 435.0),
        Point2D::new(45.0, 420.0),
    ];
    let dst = [
        Point2D::new(0.0, 0.0),
        Point2D::new(500.0, 0.0),
        Point2D::new(500.0, 380.0),
        Point2D::new(0.0, 380.0),
    ];
    let h_mat = compute_homography(quad, dst).unwrap();
    let h_inv = h_mat.inverse().unwrap();

    // Render synthetic paper + ruled lines + 5 rotated handwriting-like strokes inside quad
    for py in 0..380 {
        for px in 0..500 {
            let mut val = 0.92 - 0.15 * ((px as f32) / 500.0); // uneven illumination
            if py % 55 == 25 {
                val -= 0.16; // faint ruled line
            }
            for row in 0..5 {
                let ly = 55 + row * 55;
                if (py as i32 - ly).abs() <= 4 && px >= 40 && px <= 440 && (px % 17) < 11 {
                    val = 0.18;
                }
            }
            if let Ok(sp) = h_inv.apply(Point2D::new(px as f64, py as f64)) {
                let ix = sp.x.round() as i32;
                let iy = sp.y.round() as i32;
                if ix >= 0 && iy >= 0 && ix < w as i32 && iy < h as i32 {
                    buf.set(ix as u32, iy as u32, val.clamp(0.0, 1.0));
                }
            }
        }
    }

    let cfg = LineScribeConfig::default();
    let dewarped = dewarp_page(&buf, &cfg, None).unwrap();
    assert!(dewarped.round_trip_audit.passed);
    assert!(dewarped.round_trip_audit.max_error_px <= cfg.round_trip_tolerance_px);
    assert!(!dewarped.transform_chain.steps.is_empty());

    // Round-trip test for an interior word box back to original photo coordinates
    let word_box = BBox::new(40.0, 50.0, 120.0, 24.0);
    let (poly, orig_box) = dewarped
        .transform_chain
        .inverse_bbox_to_polygon_and_bbox(word_box)
        .unwrap();
    assert_eq!(poly.points.len(), 4);
    assert!(orig_box.is_valid());
    let re_fwd = dewarped.transform_chain.forward_bbox(orig_box).unwrap();
    assert!(re_fwd.iou(&word_box) > 0.75);
}
