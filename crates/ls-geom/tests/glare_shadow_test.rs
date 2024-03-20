use ls_geom::*;

#[test]
fn glare_detection_harmonic_inpaint_shadow_flattening_and_dog_ears_work() {
    let w = 160u32;
    let h = 120u32;
    let mut img = GrayBuffer::new(w, h, 0.92);

    // Smooth diagonal shadow darkening toward bottom-right plus dark handwriting stroke band
    for y in 0..h {
        for x in 0..w {
            let shadow = 0.28 * (((x as f32) / (w as f32)) * 0.6 + ((y as f32) / (h as f32)) * 0.4);
            img.set(x, y, (0.94 - shadow).clamp(0.25, 0.98));
        }
    }
    for x in 30..130 {
        for dy in 0..3 {
            img.set(x, 60 + dy, 0.12);
        }
    }

    // Inject specular glare plateau of radius 6 around (45, 30)
    for y in 24..37 {
        for x in 39..52 {
            if ((x as isize - 45).pow(2) + (y as isize - 30).pow(2)) <= 36 {
                img.set(x, y, 0.99);
            }
        }
    }

    // Inject a dark folded dog-ear corner in top-left triangle (x + y <= 18)
    for y in 0..22 {
        for x in 0..22 {
            if x + y <= 18 {
                img.set(x, y, 0.18);
            }
        }
    }

    let (repaired, report) = run_full_illumination_repair(
        &img,
        &GlareSuppressionConfig::default(),
        &ShadowSurfaceConfig::default(),
    )
    .unwrap();

    assert!(report.glare_stats.component_count >= 1);
    assert!(report.glare_stats.raw_glare_pixels >= 40);
    assert!(report.shadow_metrics.background_uniformity_gain > 1.2);
    assert!(report.shadow_metrics.ink_contrast_preserved > 0.7);
    assert!(
        report
            .detected_dog_ears
            .iter()
            .any(|d| d.corner_name == "top_left"),
        "expected top_left dog ear, got {:?}",
        report.detected_dog_ears
    );
    // Inpainted glare center should relax toward neighboring paper luminance (< 0.95)
    assert!(repaired.get(45, 30) < 0.96);
    // Ink band remains dark and crisp
    assert!(repaired.get(80, 61) < 0.35);
}
