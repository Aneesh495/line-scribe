use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrokeWidthProfile {
    pub width: u32,
    pub height: u32,
    pub mean_stroke_radius_px: f64,
    pub median_stroke_radius_px: f64,
    pub p90_stroke_radius_px: f64,
    pub ink_pixel_count: usize,
}

/// Exact O(W*H) 1D squared Euclidean distance transform lower-envelope helper (Felzenszwalb-Huttenlocher).
fn edt_1d(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    if n == 0 {
        return Vec::new();
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let mut s = intersection(f, q, v[k]);
        while k > 0 && s <= z[k] {
            k -= 1;
            s = intersection(f, q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    let mut out = vec![0.0f64; n];
    let mut idx = 0usize;
    for q in 0..n {
        while z[idx + 1] < (q as f64) {
            idx += 1;
        }
        let d = (q as f64) - (v[idx] as f64);
        out[q] = d * d + f[v[idx]];
    }
    out
}

fn intersection(f: &[f64], q: usize, r: usize) -> f64 {
    let fq = f[q];
    let fr = f[r];
    if fq.is_infinite() && fr.is_infinite() {
        return f64::INFINITY;
    }
    if fq.is_infinite() {
        return f64::INFINITY;
    }
    if fr.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let qf = q as f64;
    let rf = r as f64;
    ((fq + qf * qf) - (fr + rf * rf)) / (2.0 * (qf - rf))
}

/// Compute exact 2D Euclidean distance to the nearest background paper pixel (`val >= ink_thresh`)
/// for every foreground ink pixel (`val < ink_thresh`), yielding half-stroke width estimates.
pub fn compute_euclidean_ink_distance_map(buf: &GrayBuffer, ink_thresh: f32) -> (Vec<f64>, StrokeWidthProfile) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    const INF: f64 = 1e12;
    let mut temp = vec![INF; w * h];

    // Vertical pass
    let mut col_in = vec![0.0f64; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = if buf.get(x as u32, y as u32) < ink_thresh {
                INF
            } else {
                0.0
            };
        }
        let col_out = edt_1d(&col_in);
        for y in 0..h {
            temp[y * w + x] = col_out[y];
        }
    }

    // Horizontal pass + sqrt distances
    let mut dist = vec![0.0f64; w * h];
    let mut ink_radii = Vec::new();
    for y in 0..h {
        let row_in = &temp[y * w..(y + 1) * w];
        let row_out = edt_1d(row_in);
        for x in 0..w {
            let d = row_out[x].max(0.0).sqrt();
            dist[y * w + x] = d;
            if buf.get(x as u32, y as u32) < ink_thresh && d > 0.0 {
                ink_radii.push(d);
            }
        }
    }

    let ink_count = ink_radii.len();
    let (mean_r, med_r, p90_r) = if ink_radii.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        let mean = ink_radii.iter().sum::<f64>() / (ink_count as f64);
        ink_radii.sort_by(|a, b| a.total_cmp(b));
        let med = ink_radii[ink_count / 2];
        let p90 = ink_radii[((ink_count * 9) / 10).min(ink_count - 1)];
        (mean, med, p90)
    };

    (
        dist,
        StrokeWidthProfile {
            width: buf.width,
            height: buf.height,
            mean_stroke_radius_px: mean_r,
            median_stroke_radius_px: med_r,
            p90_stroke_radius_px: p90_r,
            ink_pixel_count: ink_count,
        },
    )
}
