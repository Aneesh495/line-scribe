use crate::image_ops::{box_blur, GrayBuffer};
use crate::morphology::morphological_paper_background;

#[derive(Debug, Clone)]
pub struct ShadowFieldDiagnostics {
    pub mean_paper_luminance: f32,
    pub min_paper_luminance: f32,
    pub vignette_drop: f32,
    pub shadow_gradient_strength: f32,
}

/// Multi-scale background illumination model combining morphological closing
/// and separable box smoothing to heal cast hand/phone shadows without halo artifacts.
pub fn heal_cast_shadows(buf: &GrayBuffer) -> (GrayBuffer, ShadowFieldDiagnostics) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 16 || h < 16 {
        return (
            buf.clone(),
            ShadowFieldDiagnostics {
                mean_paper_luminance: 0.9,
                min_paper_luminance: 0.9,
                vignette_drop: 0.0,
                shadow_gradient_strength: 0.0,
            },
        );
    }

    let bg_morph = morphological_paper_background(buf, 4);
    let smooth_r = (w.min(h) / 18).clamp(8, 42);
    let bg_smooth = box_blur(&bg_morph, smooth_r);

    let mut out = vec![1.0f32; w * h];
    let mut sum_bg = 0.0f64;
    let mut min_bg = 1.0f32;
    let mut max_bg = 0.0f32;

    for i in 0..(w * h) {
        let local_bg = bg_smooth.data[i].max(0.15);
        sum_bg += local_bg as f64;
        min_bg = min_bg.min(local_bg);
        max_bg = max_bg.max(local_bg);
        // White-preserving illumination division
        let ratio = (buf.data[i] / local_bg).clamp(0.0, 1.05);
        out[i] = ratio.clamp(0.0, 1.0);
    }

    // Measure radial vignette drop (center vs corners)
    let center_bg = bg_smooth.get((w / 2) as u32, (h / 2) as u32);
    let corner_bg = 0.25
        * (bg_smooth.get(4, 4)
            + bg_smooth.get((w - 5) as u32, 4)
            + bg_smooth.get(4, (h - 5) as u32)
            + bg_smooth.get((w - 5) as u32, (h - 5) as u32));

    let diag = ShadowFieldDiagnostics {
        mean_paper_luminance: (sum_bg / ((w * h) as f64)) as f32,
        min_paper_luminance: min_bg,
        vignette_drop: (center_bg - corner_bg).max(0.0),
        shadow_gradient_strength: (max_bg - min_bg).max(0.0),
    };
    (
        GrayBuffer {
            width: buf.width,
            height: buf.height,
            data: out,
        },
        diag,
    )
}
