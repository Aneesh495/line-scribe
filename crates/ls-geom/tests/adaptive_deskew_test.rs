use ls_geom::*;

#[test]
fn adaptive_strip_deskew_recovers_tilted_baselines() {
    let mut img = GrayBuffer::new(260, 140, 0.96);
    // Render 3 horizontal lines tilted by +6 deg
    let slope = 6.0f64.to_radians().tan();
    for &y0 in &[30.0, 65.0, 100.0] {
        for x in 20..240 {
            let y = (y0 + ((x as f64) - 130.0) * slope).round() as u32;
            if y + 1 < img.height {
                img.set(x, y, 0.12);
                img.set(x, y + 1, 0.12);
            }
        }
    }
    let deskew = estimate_adaptive_strip_deskew(&img, 3, 0.5).unwrap();
    assert!((deskew.global_angle_deg - 6.0).abs() <= 1.5, "got {}", deskew.global_angle_deg);
    let fixed = apply_piecewise_deskew(&img, &deskew);
    assert_eq!(fixed.width, img.width);
}
