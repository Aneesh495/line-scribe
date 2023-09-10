use image::DynamicImage;

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone)]
pub struct InkChannelSeparation {
    pub dark_ink: GrayBuffer,
    pub red_annotation_mask: GrayBuffer,
    pub red_ink_fraction: f32,
}

/// Separate primary dark pen/pencil ink from red/orange margin annotations and yellow
/// highlighter marks in RGB captures, preserving annotation masks for separate review.
pub fn separate_color_ink_channels(img: &DynamicImage) -> InkChannelSeparation {
    let rgb = img.to_rgb8();
    let w = rgb.width();
    let h = rgb.height();
    let n = (w as usize) * (h as usize);

    let mut dark = vec![1.0f32; n];
    let mut red_mask = vec![1.0f32; n];
    let mut red_hits = 0usize;

    for y in 0..h {
        for x in 0..w {
            let px = rgb.get_pixel(x, y);
            let r = (px[0] as f32) / 255.0;
            let g = (px[1] as f32) / 255.0;
            let b = (px[2] as f32) / 255.0;
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let idx = (y as usize) * (w as usize) + (x as usize);

            // Detect red/crimson margin annotation ink (high R minus G/B)
            let red_excess = r - g.max(b);
            if red_excess > 0.22 && luma < 0.85 {
                red_mask[idx] = 0.0;
                red_hits += 1;
            }
            // Suppress yellow highlighter (high R and G, moderate-low B, high luma)
            let is_highlighter = r > 0.72 && g > 0.68 && (r.min(g) - b) > 0.28;
            dark[idx] = if is_highlighter {
                (luma + 0.18).min(0.96)
            } else {
                luma
            };
        }
    }

    InkChannelSeparation {
        dark_ink: GrayBuffer {
            width: w,
            height: h,
            data: dark,
        },
        red_annotation_mask: GrayBuffer {
            width: w,
            height: h,
            data: red_mask,
        },
        red_ink_fraction: (red_hits as f32) / (n.max(1) as f32),
    }
}
