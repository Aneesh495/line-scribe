use ls_geom::*;
use ls_types::Point2D;

#[test]
fn radial_lens_round_trip_rdp_and_retinex_quality() {
    let lens = RadialLensModel::new(800, 600, -0.14, 0.04);
    let max_err = lens.verify_round_trip(800, 600, 1e-4).unwrap();
    assert!(max_err < 1e-4);

    let pts = vec![
        Point2D::new(0.0, 0.0),
        Point2D::new(5.0, 0.2),
        Point2D::new(10.0, 0.0),
        Point2D::new(10.0, 10.0),
    ];
    let simp = rdp_simplify(&pts, 0.5);
    assert_eq!(simp.len(), 3);

    let mut buf = GrayBuffer::new(120, 80, 0.92);
    for y in 25..35 {
        for x in 20..95 {
            buf.set(x, y, 0.14);
        }
    }
    let msr = multiscale_retinex_paper(&buf);
    let bin = sauvola_binarize(&msr, 11, 0.20);
    let q = measure_page_capture_quality(&msr, &bin);
    assert!(q.ink_to_paper_snr > 1.0);
    assert!(q.sharpness_laplacian_var > 0.0);
}
