use ls_geom::*;
use ls_types::Point2D;

#[test]
fn levenberg_marquardt_homography_refines_perturbed_corners() {
    let src = vec![
        Point2D::new(20.0, 20.0),
        Point2D::new(220.0, 20.0),
        Point2D::new(230.0, 180.0),
        Point2D::new(15.0, 175.0),
        Point2D::new(120.0, 95.0),
        Point2D::new(175.0, 60.0),
    ];
    let dst = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(240.0, 0.0),
        Point2D::new(240.0, 180.0),
        Point2D::new(0.0, 180.0),
        Point2D::new(112.0, 82.0),
        Point2D::new(178.0, 44.0),
    ];
    let init_h = fit_homography_four_points(
        &[src[0], src[1], src[2], src[3]],
        &[dst[0], dst[1], dst[2], dst[3]],
    )
    .unwrap();
    let res = refine_homography_levenberg_marquardt(init_h, &src, &dst, 3.0, 20).unwrap();
    assert!(res.final_rms_px <= res.initial_rms_px + 1e-6);
    assert!(res.converged);
}
