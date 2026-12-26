use ls_types::Point2D;

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone)]
pub struct DominantLineOrientation {
    pub angle_deg: f64,
    pub confidence: f64,
    pub peak_energy: f64,
}

/// Radon/Hough-style angular accumulator over edge gradients to detect dominant
/// ruled-line or text-baseline angle even under heavy shadow clutter.
pub fn radon_dominant_angle(binarized: &GrayBuffer, min_deg: f64, max_deg: f64, step_deg: f64) -> DominantLineOrientation {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    if w < 16 || h < 16 {
        return DominantLineOrientation {
            angle_deg: 0.0,
            confidence: 0.0,
            peak_energy: 0.0,
        };
    }

    let cx = (w as f64) * 0.5;
    let cy = (h as f64) * 0.5;
    let diag = ((w * w + h * h) as f64).sqrt().ceil() as usize;
    let stride = ((w.max(h)) / 320).clamp(1, 3);

    let mut scores: Vec<(f64, f64)> = Vec::new();
    let mut deg = min_deg;
    while deg <= max_deg + 1e-9 {
        let rad = deg.to_radians();
        let sin_a = rad.sin();
        let cos_a = rad.cos();
        let mut bins = vec![0.0f64; diag + 2];
        let mut count = 0.0f64;
        for y in (0..h).step_by(stride) {
            let dy = (y as f64) - cy;
            for x in (0..w).step_by(stride) {
                if binarized.get(x as u32, y as u32) < 0.5 {
                    let dx = (x as f64) - cx;
                    let rho = dx * sin_a + dy * cos_a + (diag as f64) * 0.5;
                    let b = rho.round() as isize;
                    if b >= 0 && (b as usize) < bins.len() {
                        bins[b as usize] += 1.0;
                        count += 1.0;
                    }
                }
            }
        }
        let energy = if count > 1.0 {
            let mean = count / (bins.len() as f64);
            bins.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (bins.len() as f64)
        } else {
            0.0
        };
        scores.push((deg, energy));
        deg += step_deg.max(0.05);
    }

    let mut best = (0.0, 0.0);
    let mut sum_e = 0.0;
    for &(d, e) in &scores {
        sum_e += e;
        if e > best.1 {
            best = (d, e);
        }
    }
    let mean_e = sum_e / (scores.len().max(1) as f64);
    let conf = if mean_e > 1e-9 {
        ((best.1 / mean_e - 1.0) / 3.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    DominantLineOrientation {
        angle_deg: best.0,
        confidence: conf,
        peak_energy: best.1,
    }
}

/// Compute 2D intersection of two lines `(p1, p2)` and `(p3, p4)` for vanishing-point geometry.
pub fn intersect_lines(p1: Point2D, p2: Point2D, p3: Point2D, p4: Point2D) -> Option<Point2D> {
    let a1 = p2.y - p1.y;
    let b1 = p1.x - p2.x;
    let c1 = a1 * p1.x + b1 * p1.y;

    let a2 = p4.y - p3.y;
    let b2 = p3.x - p4.x;
    let c2 = a2 * p3.x + b2 * p3.y;

    let det = a1 * b2 - a2 * b1;
    if det.abs() < 1e-9 {
        None
    } else {
        Some(Point2D::new(
            (b2 * c1 - b1 * c2) / det,
            (a1 * c2 - a2 * c1) / det,
        ))
    }
}
