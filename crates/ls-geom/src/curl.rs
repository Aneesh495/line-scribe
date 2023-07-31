use ls_types::{Point2D, TransformStep};

use crate::image_ops::GrayBuffer;

/// Solve a 3x3 linear system for quadratic baseline curl fit y = c0 + c1*u + c2*u^2.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..3 {
            if a[row][col].abs() > best {
                best = a[row][col].abs();
                pivot = row;
            }
        }
        if best < 1e-9 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let f = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut s = b[row];
        for k in (row + 1)..3 {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    Some(x)
}

/// Estimate smooth vertical page curl across horizontal strips by tracking the median
/// ink centroid of dominant text bands, returning an invertible VerticalCurl TransformStep.
pub fn estimate_and_remove_vertical_curl(
    gray: &GrayBuffer,
    binarized: &GrayBuffer,
) -> (GrayBuffer, Option<TransformStep>) {
    let w = gray.width as usize;
    let h = gray.height as usize;
    if w < 120 || h < 80 {
        return (gray.clone(), None);
    }

    // Find the strongest horizontal text band around the vertical center to trace curvature.
    let mut row_ink = vec![0usize; h];
    for y in 0..h {
        let mut cnt = 0usize;
        for x in 0..w {
            if binarized.get(x as u32, y as u32) < 0.5 {
                cnt += 1;
            }
        }
        row_ink[y] = cnt;
    }

    // Locate the peak ink band near middle 60% of page.
    let y_lo = h / 5;
    let y_hi = (4 * h) / 5;
    let mut best_band_y = h / 2;
    let mut best_band_sum = 0usize;
    let band_half = (h / 24).clamp(10, 32);
    for yc in (y_lo + band_half)..(y_hi.saturating_sub(band_half)) {
        let s: usize = row_ink[(yc - band_half)..=(yc + band_half)].iter().sum();
        if s > best_band_sum {
            best_band_sum = s;
            best_band_y = yc;
        }
    }
    if best_band_sum < 40 {
        return (gray.clone(), None);
    }

    let x_offset = (w as f64) * 0.5;
    let x_scale = (w as f64) * 0.5;
    let slices = 12usize;
    let slice_w = (w / slices).max(8);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    let search_lo = best_band_y.saturating_sub(band_half * 2);
    let search_hi = (best_band_y + band_half * 2).min(h - 1);

    for s in 0..slices {
        let xs = s * slice_w;
        let xe = ((s + 1) * slice_w).min(w);
        let mut y_sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for y in search_lo..=search_hi {
            for x in xs..xe {
                if binarized.get(x as u32, y as u32) < 0.5 {
                    y_sum += y as f64;
                    w_sum += 1.0;
                }
            }
        }
        if w_sum >= 12.0 {
            let cx = ((xs + xe) as f64) * 0.5;
            let u = (cx - x_offset) / x_scale;
            pts.push((u, y_sum / w_sum));
        }
    }
    if pts.len() < 6 {
        return (gray.clone(), None);
    }

    // Fit y(u) = c0 + c1*u + c2*u^2 via normal equations.
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for &(u, yv) in &pts {
        let powers = [1.0, u, u * u];
        for r in 0..3 {
            b[r] += powers[r] * yv;
            for c in 0..3 {
                a[r][c] += powers[r] * powers[c];
            }
        }
    }
    let Some([_c0, c1, c2]) = solve_3x3(a, b) else {
        return (gray.clone(), None);
    };
    // Only apply quadratic curl correction if curvature amplitude is noticeable (>= 2.0 px)
    // and bounded (< 40 px) so noise never distorts straight pages.
    if c2.abs() < 2.0 || c2.abs() > 40.0 || c1.abs() > 30.0 {
        return (gray.clone(), None);
    }

    let step = TransformStep::VerticalCurl {
        coeffs: vec![0.0, c1 * 0.5, c2],
        x_offset,
        x_scale,
    };
    let mut out = GrayBuffer::new(gray.width, gray.height, 1.0);
    for y in 0..gray.height {
        for x in 0..gray.width {
            if let Ok(sp) = step.inverse_point(Point2D::new(x as f64, y as f64)) {
                out.set(x, y, gray.sample_bilinear(sp.x, sp.y, 1.0));
            }
        }
    }
    (out, Some(step))
}
