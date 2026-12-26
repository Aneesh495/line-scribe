use ls_geom::*;
use ls_types::*;

#[test]
fn bilateral_bleed_morphology_and_clahe_preserve_ink_and_extract_components() {
    let mut buf = GrayBuffer::new(160, 90, 0.94);
    // Add simulated verso bleed-through faint ghost stroke
    for x in 20..60 {
        buf.set(x, 20, 0.72);
    }
    // Add two dark primary ink blocks
    for y in 40..54 {
        for x in 20..50 {
            buf.set(x, y, 0.14);
        }
        for x in 70..110 {
            buf.set(x, y, 0.16);
        }
    }
    // Add 1-pixel speckle
    buf.set(140, 12, 0.10);

    let denoised = bilateral_denoise(&buf, 2, 1.2, 0.15);
    let (cleaned, bleed_frac) = suppress_bleed_through(&denoised);
    assert!(bleed_frac >= 0.0);

    let enhanced = clahe_enhance_faded(&cleaned, 4, 3, 2.5);
    let bin = sauvola_binarize(&enhanced, 11, 0.20);
    let despeckled = despeckle_binary(&bin, 8);
    let comps = extract_connected_components(&despeckled, 10, 5000);
    assert_eq!(comps.len(), 2, "expected 2 primary ink components, got {:?}", comps);
    let sw = estimate_stroke_width_px(&despeckled);
    assert!(sw >= 2.0);
}
