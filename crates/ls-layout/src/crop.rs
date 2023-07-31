use ls_geom::GrayBuffer;
use ls_types::LineSegment;

/// Extract a height-normalized grayscale line crop (0.0 = ink, 1.0 = paper) preserving aspect ratio,
/// padded with white paper margin on left and right for clean CTC boundary frames.
pub fn extract_normalized_line_crop(
    gray: &GrayBuffer,
    line: &LineSegment,
    target_height: u32,
) -> GrayBuffer {
    let x = line.dewarped_bbox.x.floor().max(0.0) as u32;
    let y = line.dewarped_bbox.y.floor().max(0.0) as u32;
    let w = (line.dewarped_bbox.width.ceil() as u32)
        .max(8)
        .min(gray.width.saturating_sub(x));
    let h = (line.dewarped_bbox.height.ceil() as u32)
        .max(8)
        .min(gray.height.saturating_sub(y));

    let cropped = gray.crop(x, y, w, h);
    let scale = (target_height as f64) / (h as f64);
    let inner_w = ((w as f64) * scale).round().max(16.0) as u32;
    let resized = cropped.resize_bilinear(inner_w, target_height);

    let pad_lr = 8u32;
    let total_w = inner_w + 2 * pad_lr;
    let mut padded = GrayBuffer::new(total_w, target_height, 1.0);
    for py in 0..target_height {
        for px in 0..inner_w {
            padded.set(px + pad_lr, py, resized.get(px, py));
        }
    }
    padded
}
