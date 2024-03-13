use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::Point2D;

#[test]
fn cubic_bezier_baseline_flattens_curled_line_strip() {
    let mut page = GrayBuffer::new(240, 100, 0.96);
    for xi in 20u32..=218 {
        let t = ((xi - 20) as f64) / 198.0;
        let y = 55.0 - 12.0 * (std::f64::consts::PI * t).sin();
        let yi = y.round() as u32;
        page.set(xi, yi, 0.1);
        page.set(xi, yi.saturating_sub(1), 0.25);
        page.set(xi, (yi + 1).min(99), 0.25);
    }
    let pts: Vec<Point2D> = (0..12)
        .map(|i| {
            let x = 20.0 + (i as f64) * 18.0;
            let t = (i as f64) / 11.0;
            let y = 55.0 - 12.0 * (std::f64::consts::PI * t).sin();
            Point2D::new(x, y)
        })
        .collect();

    let fit = fit_cubic_bezier_baseline(&pts).unwrap();
    assert!(fit.mean_abs_deviation_px < 1.5);
    assert!(fit.max_curl_deflection_px > 5.0);

    let flat = flatten_curved_line_strip(&page, &fit, 48, 36.0);
    assert_eq!(flat.height, 48);
    // Flattened baseline sits cleanly around row ~34 (= 0.72 * 48)
    let mut min_val = 1.0f32;
    for y in 30..39 {
        min_val = min_val.min(flat.get(flat.width / 2, y));
    }
    assert!(min_val < 0.45);
}
