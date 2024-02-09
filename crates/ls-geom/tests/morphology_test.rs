use ls_geom::*;
use ls_types::BBox;

#[test]
fn morphological_background_normalization_and_speck_cleanup_work() {
    let mut page = GrayBuffer::new(120, 80, 0.90);
    // Gradient shadow darker on right
    for y in 0..80 {
        for x in 0..120 {
            let base = 0.94 - 0.30 * ((x as f32) / 120.0);
            page.set(x, y, base);
        }
    }
    // Stroke across gradient
    for x in 20..100 {
        page.set(x, 40, 0.12);
        page.set(x, 41, 0.12);
    }
    let (norm, unev) = normalize_via_black_tophat(&page, 5);
    assert!(unev > 0.05);
    assert!(norm.get(95, 10) > 0.85); // shadowed paper healed flat white
    assert!(norm.get(50, 40) < 0.35); // ink contrast preserved

    // Test binary speck & pinhole cleanup
    let mut bin = GrayBuffer::new(30, 30, 1.0);
    bin.set(10, 10, 0.0); // isolated 1px speck
    let (cleaned, st) = clean_binary_specks_and_pinholes(&bin, 0.5);
    assert_eq!(st.removed_speck_pixels, 1);
    assert!(cleaned.get(10, 10) > 0.5);

    let mut roi_buf = GrayBuffer::new(50, 50, 1.0);
    roi_buf.set(22, 18, 0.1);
    roi_buf.set(28, 24, 0.1);
    let tight = tighten_ink_roi_bbox(&roi_buf, BBox::new(0.0, 0.0, 50.0, 50.0), 0.5).unwrap();
    assert!((tight.x - 22.0).abs() < 1e-6 && (tight.y - 18.0).abs() < 1e-6);
}
