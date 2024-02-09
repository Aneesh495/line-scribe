use ls_types::{BBox, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphologyCleanupStats {
    pub removed_speck_pixels: usize,
    pub filled_pinhole_pixels: usize,
    pub estimated_bg_unevenness: f32,
}

/// Separable horizontal + vertical grayscale erosion (minimum filter over `(2r+1)x(2r+1)` window).
/// Remember in paper=1.0, ink=0.0 buffers, grayscale erosion thickens dark strokes & bridges tiny pen skips.
pub fn separable_erode_gray(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let r = radius.max(1);
    let mut temp = vec![1.0f32; w * h];

    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 1.0f32;
            for nx in x0..=x1 {
                m = m.min(buf.get(nx as u32, y as u32));
            }
            temp[y * w + x] = m;
        }
    }

    let mut out = GrayBuffer::new(buf.width, buf.height, 1.0);
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 1.0f32;
            for ny in y0..=y1 {
                m = m.min(temp[ny * w + x]);
            }
            out.set(x as u32, y as u32, m);
        }
    }
    out
}

/// Separable horizontal + vertical grayscale dilation (maximum filter over `(2r+1)x(2r+1)` window).
/// In paper=1.0, ink=0.0 buffers, dilation shrinks dark specks while estimating local paper brightness.
pub fn separable_dilate_gray(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let r = radius.max(1);
    let mut temp = vec![0.0f32; w * h];

    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 0.0f32;
            for nx in x0..=x1 {
                m = m.max(buf.get(nx as u32, y as u32));
            }
            temp[y * w + x] = m;
        }
    }

    let mut out = GrayBuffer::new(buf.width, buf.height, 1.0);
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 0.0f32;
            for ny in y0..=y1 {
                m = m.max(temp[ny * w + x]);
            }
            out.set(x as u32, y as u32, m);
        }
    }
    out
}

/// Morphological opening (`dilate(erode(x))`) closing small ink gaps while suppressing narrow bright reflections.
pub fn morph_open_gray(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let er = separable_erode_gray(buf, radius);
    separable_dilate_gray(&er, radius)
}

/// Morphological closing (`erode(dilate(x))`): estimates bright paper illumination surface invariant
/// to thin foreground pen strokes (`paper = 1.0, ink = 0.0`).
pub fn morph_close_paper_background(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let dl = separable_dilate_gray(buf, radius);
    separable_erode_gray(&dl, radius)
}

/// Subtract uneven background lighting using inverted black-tophat transform (`bg_estimate - img`),
/// flattening shadows and yellowed paper into crisp clean white background (`~0.98`) with preserved ink.
pub fn normalize_via_black_tophat(buf: &GrayBuffer, bg_radius: usize) -> (GrayBuffer, f32) {
    let bg = morph_close_paper_background(buf, bg_radius.max(4));
    let n = buf.data.len();
    let mut out = Vec::with_capacity(n);
    let mut diff_sum = 0.0f64;

    for i in 0..n {
        let b = bg.data[i];
        let v = buf.data[i];
        let ink_contrast = (b - v).max(0.0);
        diff_sum += (1.0 - b).abs() as f64;
        // Stretch foreground ink cleanly against flat white reference (0.98)
        let norm_val = (0.98 - ink_contrast * 1.15).clamp(0.02, 1.0);
        out.push(norm_val);
    }

    (
        GrayBuffer {
            width: buf.width,
            height: buf.height,
            data: out,
        },
        (diff_sum / (n.max(1) as f64)) as f32,
    )
}

/// Clean isolated 1px binary salt-and-pepper noise speckles while preserving genuine strokes
/// via 8-neighbor majority voting (`0=ink, 1=paper`).
pub fn clean_binary_specks_and_pinholes(
    bin: &GrayBuffer,
    ink_thresh: f32,
) -> (GrayBuffer, MorphologyCleanupStats) {
    let w = bin.width as usize;
    let h = bin.height as usize;
    if w < 4 || h < 4 {
        return (
            bin.clone(),
            MorphologyCleanupStats {
                removed_speck_pixels: 0,
                filled_pinhole_pixels: 0,
                estimated_bg_unevenness: 0.0,
            },
        );
    }

    let mut out = bin.clone();
    let mut removed = 0usize;
    let mut filled = 0usize;

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let center_ink = bin.get(x as u32, y as u32) < ink_thresh;
            let mut ink_nbrs = 0usize;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = ((x as isize) + dx) as u32;
                    let ny = ((y as isize) + dy) as u32;
                    if bin.get(nx, ny) < ink_thresh {
                        ink_nbrs += 1;
                    }
                }
            }
            if center_ink && ink_nbrs == 0 {
                out.set(x as u32, y as u32, 1.0);
                removed += 1;
            } else if !center_ink && ink_nbrs >= 7 {
                out.set(x as u32, y as u32, 0.0);
                filled += 1;
            }
        }
    }

    (
        out,
        MorphologyCleanupStats {
            removed_speck_pixels: removed,
            filled_pinhole_pixels: filled,
            estimated_bg_unevenness: 0.0,
        },
    )
}

/// Compute tight axis-aligned bounding box around all foreground pixels inside ROI `roi`.
pub fn tighten_ink_roi_bbox(buf: &GrayBuffer, roi: BBox, ink_thresh: f32) -> Option<BBox> {
    let x0 = (roi.x.floor().max(0.0) as u32).min(buf.width);
    let y0 = (roi.y.floor().max(0.0) as u32).min(buf.height);
    let x1 = (roi.x2().ceil().max(0.0) as u32).min(buf.width);
    let y1 = (roi.y2().ceil().max(0.0) as u32).min(buf.height);

    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;

    for y in y0..y1 {
        for x in x0..x1 {
            if buf.get(x, y) < ink_thresh {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }

    if found {
        let p0 = Point2D::new(min_x as f64, min_y as f64);
        let p1 = Point2D::new((max_x + 1) as f64, (max_y + 1) as f64);
        Some(BBox::new(p0.x, p0.y, (p1.x - p0.x).max(1.0), (p1.y - p0.y).max(1.0)))
    } else {
        None
    }
}
