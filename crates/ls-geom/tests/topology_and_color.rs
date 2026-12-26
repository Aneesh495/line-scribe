use image::{DynamicImage, Rgb, RgbImage};
use ls_geom::*;
use ls_types::Point2D;

#[test]
fn shadow_healing_radon_skeleton_and_color_ink_separation() {
    let mut rgb = RgbImage::from_pixel(160, 80, Rgb([242, 238, 225]));
    // Black cursive bar + red margin mark + yellow highlight
    for x in 20..100 {
        for y in 30..35 {
            rgb.put_pixel(x, y, Rgb([28, 30, 34]));
        }
        rgb.put_pixel(x, 32, Rgb([240, 235, 60])); // highlight strip over line
    }
    for x in 120..145 {
        for y in 20..50 {
            rgb.put_pixel(x, y, Rgb([210, 35, 35]));
        }
    }
    let dyn_img = DynamicImage::ImageRgb8(rgb);
    let sep = separate_color_ink_channels(&dyn_img);
    assert!(sep.red_ink_fraction > 0.03);

    let (healed, diag) = heal_cast_shadows(&sep.dark_ink);
    assert!(diag.mean_paper_luminance > 0.5);

    let bin = sauvola_binarize(&healed, 9, 0.18);
    let skel = zhang_suen_skeleton(&bin, 12);
    assert!(skel.skeleton_pixels > 10);

    let ori = radon_dominant_angle(&bin, -10.0, 10.0, 1.0);
    assert!(ori.angle_deg.abs() <= 10.0);

    let inter = intersect_lines(
        Point2D::new(0.0, 0.0),
        Point2D::new(10.0, 10.0),
        Point2D::new(0.0, 10.0),
        Point2D::new(10.0, 0.0),
    )
    .unwrap();
    assert!((inter.x - 5.0).abs() < 1e-6);
}
