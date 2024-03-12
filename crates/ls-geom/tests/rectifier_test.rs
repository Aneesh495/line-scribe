use ls_geom::*;
use ls_types::Point2D;

#[test]
fn aspect_rectifier_handles_tilted_page_cleanly() {
    let mut img = GrayBuffer::new(300, 220, 0.22);
    for y in 20..200 {
        for x in 25..275 {
            img.set(x, y, 0.95);
        }
    }
    let quad = [
        Point2D::new(25.0, 20.0),
        Point2D::new(275.0, 20.0),
        Point2D::new(275.0, 200.0),
        Point2D::new(25.0, 200.0),
    ];
    let (rect, spec) = rectify_page_with_aspect(&img, Some(quad)).unwrap();
    assert_eq!(rect.width, 250);
    assert_eq!(rect.height, 180);
    assert!(spec.round_trip_rms_px < 0.05);
}
