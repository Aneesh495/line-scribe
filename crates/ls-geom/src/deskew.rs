use ls_types::{Point2D, TransformStep};

use crate::image_ops::GrayBuffer;

/// Compute variance of horizontal ink projection at a given rotation angle (radians).
fn projection_variance_at_angle(binarized: &GrayBuffer, angle_rad: f64, step: usize) -> f64 {
    let w = binarized.width as f64;
    let h = binarized.height as f64;
    let cx = w * 0.5;
    let cy = h * 0.5;
    let cos_a = angle_rad.cos();
    let sin_a = angle_rad.sin();

    let buckets = (binarized.height as usize).max(16);
    let mut profile = vec![0.0f64; buckets];
    let mut total = 0.0f64;

    for y in (0..binarized.height).step_by(step) {
        let dy = (y as f64) - cy;
        for x in (0..binarized.width).step_by(step) {
            if binarized.get(x, y) < 0.5 {
                let dx = (x as f64) - cx;
                let ry = cy + sin_a * dx + cos_a * dy;
                let by = ry.round() as isize;
                if by >= 0 && (by as usize) < buckets {
                    profile[by as usize] += 1.0;
                    total += 1.0;
                }
            }
        }
    }
    if total < 5.0 {
        return 0.0;
    }
    let mean = total / (buckets as f64);
    profile
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / (buckets as f64)
}

/// Estimate fine deskew angle in degrees within [-14.0, +14.0] via coarse-to-fine search.
pub fn estimate_deskew_angle_deg(binarized: &GrayBuffer) -> f64 {
    let step = ((binarized.width.max(binarized.height) as usize) / 360).clamp(1, 3);
    let mut best_deg = 0.0f64;
    let mut best_score = projection_variance_at_angle(binarized, 0.0, step);

    // Coarse 0.5 deg grid
    let mut deg: f64 = -14.0;
    while deg <= 14.0 {
        let score = projection_variance_at_angle(binarized, deg.to_radians(), step);
        if score > best_score {
            best_score = score;
            best_deg = deg;
        }
        deg += 0.5;
    }

    // Fine 0.05 deg refinement around best_deg
    let start = (best_deg - 0.6).max(-14.5);
    let end = (best_deg + 0.6).min(14.5);
    let mut fine = start;
    let mut fine_best = best_deg;
    while fine <= end {
        let score = projection_variance_at_angle(binarized, fine.to_radians(), 1.max(step / 2));
        if score > best_score {
            best_score = score;
            fine_best = fine;
        }
        fine += 0.05;
    }
    if fine_best.abs() < 0.15 {
        0.0
    } else {
        fine_best
    }
}

/// Rotate image around center by `angle_rad` (forward coordinate transform) and return
/// rectified image + exact invertible AffineRotation step.
pub fn apply_affine_rotation(buf: &GrayBuffer, angle_rad: f64) -> (GrayBuffer, TransformStep) {
    let cx = (buf.width as f64) * 0.5;
    let cy = (buf.height as f64) * 0.5;
    let step = TransformStep::AffineRotation {
        angle_rad,
        cx,
        cy,
        scale: 1.0,
    };
    if angle_rad.abs() < 1e-5 {
        return (buf.clone(), step);
    }
    let mut out = GrayBuffer::new(buf.width, buf.height, 1.0);
    for y in 0..buf.height {
        for x in 0..buf.width {
            if let Ok(src) = step.inverse_point(Point2D::new(x as f64, y as f64)) {
                out.set(x, y, buf.sample_bilinear(src.x, src.y, 1.0));
            }
        }
    }
    (out, step)
}
