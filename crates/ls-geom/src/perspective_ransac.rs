use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

/// Normalized Direct Linear Transform (DLT) + 4-point RANSAC homography estimator and page border auditor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomographyRansacResult {
    /// Row-major 3x3 matrix mapping source -> destination `[h00..h22]` with `h22 = 1.0`.
    pub matrix: [f64; 9],
    pub inliers: usize,
    pub total_correspondences: usize,
    pub mean_reprojection_px: f64,
    pub max_inlier_reprojection_px: f64,
    pub condition_number_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureQualityMetrics {
    pub sharpness_laplacian_var: f64,
    pub edge_clipping_ratio: f64,
    pub glare_saturated_ratio: f64,
    pub dark_shadow_ratio: f64,
    pub quality_ok: bool,
    pub advisories: Vec<String>,
}

/// Apply 3x3 projective homography to `Point2D`.
pub fn apply_homography(h: &[f64; 9], p: Point2D) -> LsResult<Point2D> {
    let w = h[6] * p.x + h[7] * p.y + h[8];
    if w.abs() < 1e-9 || !w.is_finite() {
        return Err(LineScribeError::verification(
            "projective homography hit horizon singularity (w ~ 0)",
        ));
    }
    Ok(Point2D::new(
        (h[0] * p.x + h[1] * p.y + h[2]) / w,
        (h[3] * p.x + h[4] * p.y + h[5]) / w,
    ))
}

/// Order an arbitrary 4-corner polygon clockwise starting from top-left `(TL, TR, BR, BL)`.
pub fn order_quad_corners_cw(pts: [Point2D; 4]) -> [Point2D; 4] {
    let mut best_tl = pts[0];
    let mut best_br = pts[0];
    let mut best_tr = pts[0];
    let mut best_bl = pts[0];
    let mut min_sum = f64::INFINITY;
    let mut max_sum = f64::NEG_INFINITY;
    let mut max_diff = f64::NEG_INFINITY;
    let mut min_diff = f64::INFINITY;

    for p in pts {
        let sum = p.x + p.y;
        let diff = p.x - p.y;
        if sum < min_sum {
            min_sum = sum;
            best_tl = p;
        }
        if sum > max_sum {
            max_sum = sum;
            best_br = p;
        }
        if diff > max_diff {
            max_diff = diff;
            best_tr = p;
        }
        if diff < min_diff {
            min_diff = diff;
            best_bl = p;
        }
    }
    [best_tl, best_tr, best_br, best_bl]
}

/// Solve 4-point projective homography `H` mapping `src[i] -> dst[i]` via Gaussian elimination on normalized coordinates.
pub fn fit_homography_four_points(src: &[Point2D; 4], dst: &[Point2D; 4]) -> LsResult<[f64; 9]> {
    let (nsrc, ts) = normalize_points(src);
    let (ndst, td) = normalize_points(dst);

    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let x = nsrc[i].x;
        let y = nsrc[i].y;
        let u = ndst[i].x;
        let v = ndst[i].y;
        a[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];
    }

    // Solve 8x8 linear system A_0..7 * h = -A_8 using partial-pivot Gaussian elimination
    let mut m = [[0.0f64; 8]; 8];
    let mut rhs = [0.0f64; 8];
    for r in 0..8 {
        rhs[r] = -a[r][8];
        m[r].copy_from_slice(&a[r][..8]);
    }
    let sol = solve_8x8(&mut m, &mut rhs)?;
    let hn = [sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6], sol[7], 1.0];

    // Denormalize: H = inv(Td) * Hn * Ts
    let td_inv = invert_norm_matrix(&td);
    let temp = matmul3(&hn, &ts);
    let mut h = matmul3(&td_inv, &temp);
    if h[8].abs() < 1e-12 {
        return Err(LineScribeError::verification("degenerate denormalized homography"));
    }
    let scale = 1.0 / h[8];
    for v in &mut h {
        *v *= scale;
    }
    Ok(h)
}

/// Robust 4-point RANSAC homography estimator with deterministic LCG sampling and least-squares inlier scoring.
pub fn estimate_homography_ransac(
    src: &[Point2D],
    dst: &[Point2D],
    inlier_thresh_px: f64,
    max_iters: usize,
) -> LsResult<HomographyRansacResult> {
    if src.len() != dst.len() || src.len() < 4 {
        return Err(LineScribeError::invalid_input(
            "RANSAC homography requires >= 4 matching point pairs",
        ));
    }
    let n = src.len();
    if n == 4 {
        let h = fit_homography_four_points(
            &[src[0], src[1], src[2], src[3]],
            &[dst[0], dst[1], dst[2], dst[3]],
        )?;
        let (inliers, mean_err, max_inlier_err) = score_homography(&h, src, dst, inlier_thresh_px);
        return Ok(HomographyRansacResult {
            matrix: h,
            inliers,
            total_correspondences: n,
            mean_reprojection_px: mean_err,
            max_inlier_reprojection_px: max_inlier_err,
            condition_number_ok: true,
        });
    }

    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut best_h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut best_inliers = 0usize;
    let mut best_mean_err = f64::INFINITY;
    let mut best_max_err = f64::INFINITY;

    for _ in 0..max_iters.max(32) {
        let mut idx = [0usize; 4];
        let mut picked = 0usize;
        let mut attempts = 0usize;
        while picked < 4 && attempts < 32 {
            attempts += 1;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let cand = ((state >> 32) as usize) % n;
            if !idx[..picked].contains(&cand) {
                idx[picked] = cand;
                picked += 1;
            }
        }
        if picked < 4 {
            continue;
        }
        let s4 = [src[idx[0]], src[idx[1]], src[idx[2]], src[idx[3]]];
        let d4 = [dst[idx[0]], dst[idx[1]], dst[idx[2]], dst[idx[3]]];
        if quad_area(&s4) < 25.0 || quad_area(&d4) < 25.0 {
            continue;
        }
        if let Ok(h) = fit_homography_four_points(&s4, &d4) {
            let (inliers, mean_err, max_inlier_err) = score_homography(&h, src, dst, inlier_thresh_px);
            if inliers > best_inliers || (inliers == best_inliers && mean_err < best_mean_err) {
                best_inliers = inliers;
                best_mean_err = mean_err;
                best_max_err = max_inlier_err;
                best_h = h;
            }
        }
    }

    if best_inliers < 4 {
        return Err(LineScribeError::verification(
            "RANSAC failed to find a valid 4-inlier homography",
        ));
    }

    Ok(HomographyRansacResult {
        matrix: best_h,
        inliers: best_inliers,
        total_correspondences: n,
        mean_reprojection_px: best_mean_err,
        max_inlier_reprojection_px: best_max_err,
        condition_number_ok: best_mean_err.is_finite(),
    })
}

/// Inspect a captured grayscale page buffer for focus sharpness, clipped text borders,
/// specular glare patches, and severe shadow occlusion.
pub fn assess_capture_quality(buf: &GrayBuffer) -> CaptureQualityMetrics {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 8 || h < 8 {
        return CaptureQualityMetrics {
            sharpness_laplacian_var: 0.0,
            edge_clipping_ratio: 1.0,
            glare_saturated_ratio: 0.0,
            dark_shadow_ratio: 0.0,
            quality_ok: false,
            advisories: vec!["image dimensions too small for page capture".into()],
        };
    }

    let mut sum_lap = 0.0f64;
    let mut sum_lap_sq = 0.0f64;
    let mut lap_n = 0usize;
    let mut glare_cnt = 0usize;
    let mut shadow_cnt = 0usize;
    let mut total_cnt = 0usize;

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let c = buf.get(x as u32, y as u32) as f64;
            let lap = -4.0 * c
                + buf.get((x - 1) as u32, y as u32) as f64
                + buf.get((x + 1) as u32, y as u32) as f64
                + buf.get(x as u32, (y - 1) as u32) as f64
                + buf.get(x as u32, (y + 1) as u32) as f64;
            sum_lap += lap;
            sum_lap_sq += lap * lap;
            lap_n += 1;
            if c > 0.992 {
                glare_cnt += 1;
            } else if c < 0.22 {
                shadow_cnt += 1;
            }
            total_cnt += 1;
        }
    }

    // Check dark ink pixels directly touching the outermost 2-px frame
    let mut border_dark = 0usize;
    let mut border_total = 0usize;
    for x in 0..w {
        for &y in &[0usize, 1, h - 2, h - 1] {
            border_total += 1;
            if (buf.get(x as u32, y as u32) as f64) < 0.45 {
                border_dark += 1;
            }
        }
    }
    for y in 2..h - 2 {
        for &x in &[0usize, 1, w - 2, w - 1] {
            border_total += 1;
            if (buf.get(x as u32, y as u32) as f64) < 0.45 {
                border_dark += 1;
            }
        }
    }

    let mean_lap = sum_lap / (lap_n.max(1) as f64);
    let lap_var = (sum_lap_sq / (lap_n.max(1) as f64) - mean_lap * mean_lap).max(0.0);
    let edge_clip = (border_dark as f64) / (border_total.max(1) as f64);
    let glare = (glare_cnt as f64) / (total_cnt.max(1) as f64);
    let shadow = (shadow_cnt as f64) / (total_cnt.max(1) as f64);

    let mut advisories = Vec::new();
    if lap_var < 0.0005 {
        advisories.push("low Laplacian variance suggests motion blur or soft focus".into());
    }
    if edge_clip > 0.18 {
        advisories.push("ink detected on outer frame perimeter; check for cropped margins".into());
    }
    if glare > 0.85 {
        advisories.push("high highlight saturation suggests flash glare or blank exposure".into());
    }
    if shadow > 0.45 {
        advisories.push("heavy dark regions detected across page".into());
    }

    CaptureQualityMetrics {
        sharpness_laplacian_var: lap_var,
        edge_clipping_ratio: edge_clip,
        glare_saturated_ratio: glare,
        dark_shadow_ratio: shadow,
        quality_ok: advisories.is_empty(),
        advisories,
    }
}

fn score_homography(h: &[f64; 9], src: &[Point2D], dst: &[Point2D], thresh: f64) -> (usize, f64, f64) {
    let mut inliers = 0usize;
    let mut sum_inlier = 0.0f64;
    let mut max_inlier = 0.0f64;
    for (s, d) in src.iter().zip(dst.iter()) {
        if let Ok(proj) = apply_homography(h, *s) {
            let err = proj.dist(d);
            if err <= thresh {
                inliers += 1;
                sum_inlier += err;
                max_inlier = max_inlier.max(err);
            }
        }
    }
    let mean = if inliers > 0 { sum_inlier / (inliers as f64) } else { f64::INFINITY };
    (inliers, mean, max_inlier)
}

fn quad_area(q: &[Point2D; 4]) -> f64 {
    let mut area = 0.0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        area += q[i].x * q[j].y - q[j].x * q[i].y;
    }
    0.5 * area.abs()
}

fn normalize_points(pts: &[Point2D; 4]) -> ([Point2D; 4], [f64; 9]) {
    let mx = pts.iter().map(|p| p.x).sum::<f64>() * 0.25;
    let my = pts.iter().map(|p| p.y).sum::<f64>() * 0.25;
    let mean_dist = pts
        .iter()
        .map(|p| ((p.x - mx).powi(2) + (p.y - my).powi(2)).sqrt())
        .sum::<f64>()
        * 0.25;
    let s = if mean_dist > 1e-6 { 2.0f64.sqrt() / mean_dist } else { 1.0 };
    let t = [s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0];
    let norm = [
        Point2D::new((pts[0].x - mx) * s, (pts[0].y - my) * s),
        Point2D::new((pts[1].x - mx) * s, (pts[1].y - my) * s),
        Point2D::new((pts[2].x - mx) * s, (pts[2].y - my) * s),
        Point2D::new((pts[3].x - mx) * s, (pts[3].y - my) * s),
    ];
    (norm, t)
}

fn invert_norm_matrix(t: &[f64; 9]) -> [f64; 9] {
    let inv_s = if t[0].abs() > 1e-12 { 1.0 / t[0] } else { 1.0 };
    [inv_s, 0.0, -t[2] * inv_s, 0.0, inv_s, -t[5] * inv_s, 0.0, 0.0, 1.0]
}

fn matmul3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut c = [0.0f64; 9];
    for r in 0..3 {
        for col in 0..3 {
            c[r * 3 + col] = a[r * 3] * b[col] + a[r * 3 + 1] * b[3 + col] + a[r * 3 + 2] * b[6 + col];
        }
    }
    c
}

fn solve_8x8(a: &mut [[f64; 8]; 8], b: &mut [f64; 8]) -> LsResult<[f64; 8]> {
    for col in 0..8 {
        let mut pivot = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..8 {
            if a[r][col].abs() > max_v {
                max_v = a[r][col].abs();
                pivot = r;
            }
        }
        if max_v < 1e-11 {
            return Err(LineScribeError::verification("collinear points in homography DLT"));
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let inv = 1.0 / a[col][col];
        for c in col..8 {
            a[col][c] *= inv;
        }
        b[col] *= inv;
        for r in 0..8 {
            if r != col {
                let factor = a[r][col];
                if factor.abs() > 1e-15 {
                    for c in col..8 {
                        a[r][c] -= factor * a[col][c];
                    }
                    b[r] -= factor * b[col];
                }
            }
        }
    }
    Ok(*b)
}
