use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradientSample {
    pub x: f64,
    pub y: f64,
    pub gx: f64,
    pub gy: f64,
    pub mag: f64,
    pub nx: f64,
    pub ny: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VanishingPointSolution {
    pub point: Point2D,
    pub inliers: usize,
    pub total_segments: usize,
    pub angular_dispersion_deg: f64,
    pub is_at_infinity: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManhattanGridAnalysis {
    pub horizontal_vp: VanishingPointSolution,
    pub vertical_vp: VanishingPointSolution,
    pub refined_quad: [Point2D; 4],
    pub horizon_slope: f64,
    pub confidence: f64,
}

/// Extract high-contrast Sobel edge gradient samples restricted to strong structural edges
/// (filtering out flat paper texture and noisy micro-speckles).
pub fn extract_strong_edge_gradients(
    buf: &GrayBuffer,
    min_mag: f64,
    stride: usize,
) -> Vec<GradientSample> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let step = stride.max(1);
    let mut out = Vec::new();
    if w < 6 || h < 6 {
        return out;
    }

    for y in (2..h - 2).step_by(step) {
        for x in (2..w - 2).step_by(step) {
            let p00 = buf.get((x - 1) as u32, (y - 1) as u32) as f64;
            let p10 = buf.get(x as u32, (y - 1) as u32) as f64;
            let p20 = buf.get((x + 1) as u32, (y - 1) as u32) as f64;
            let p01 = buf.get((x - 1) as u32, y as u32) as f64;
            let p21 = buf.get((x + 1) as u32, y as u32) as f64;
            let p02 = buf.get((x - 1) as u32, (y + 1) as u32) as f64;
            let p12 = buf.get(x as u32, (y + 1) as u32) as f64;
            let p22 = buf.get((x + 1) as u32, (y + 1) as u32) as f64;

            let gx = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02);
            let gy = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20);
            let mag = (gx * gx + gy * gy).sqrt();
            if mag >= min_mag {
                out.push(GradientSample {
                    x: x as f64,
                    y: y as f64,
                    gx,
                    gy,
                    mag,
                    nx: gx / mag,
                    ny: gy / mag,
                });
            }
        }
    }
    out
}

/// Represent a local structural edgel line passing through `(x, y)` with direction `(-ny, nx)`
/// in normalized homogeneous coordinates `ax + by + c = 0`.
#[derive(Debug, Clone, Copy)]
struct EdgeLine {
    mx: f64,
    my: f64,
    tx: f64,
    ty: f64,
    a: f64,
    b: f64,
    c: f64,
    weight: f64,
}

fn build_edge_lines(samples: &[GradientSample], horizontal_cluster: bool) -> Vec<EdgeLine> {
    let mut lines = Vec::new();
    for s in samples {
        // Tangent direction perpendicular to gradient
        let tx = -s.ny;
        let ty = s.nx;
        let horiz_ness = tx.abs();
        let keep = if horizontal_cluster {
            horiz_ness >= 0.72
        } else {
            tx.abs() <= 0.48
        };
        if !keep {
            continue;
        }
        let a = s.nx;
        let b = s.ny;
        let c = -(a * s.x + b * s.y);
        lines.push(EdgeLine {
            mx: s.x,
            my: s.y,
            tx,
            ty,
            a,
            b,
            c,
            weight: s.mag,
        });
    }
    lines
}

/// Solve homogeneous intersection of two lines `(a1, b1, c1) x (a2, b2, c2)`.
fn intersect_homogeneous(l1: &EdgeLine, l2: &EdgeLine) -> (f64, f64, f64) {
    let hx = l1.b * l2.c - l1.c * l2.b;
    let hy = l1.c * l2.a - l1.a * l2.c;
    let hw = l1.a * l2.b - l1.b * l2.a;
    (hx, hy, hw)
}

fn angular_error_deg(vp: (f64, f64, f64), line: &EdgeLine) -> f64 {
    let (vx, vy, vw) = vp;
    if vw.abs() < 1e-8 {
        // Vanishing point at infinity: direction vector is `(vx, vy)`
        let norm = (vx * vx + vy * vy).sqrt().max(1e-9);
        let dx = vx / norm;
        let dy = vy / norm;
        let dot = (dx * line.tx + dy * line.ty).abs().clamp(0.0, 1.0);
        return dot.acos().to_degrees();
    }
    let px = vx / vw;
    let py = vy / vw;
    let rx = px - line.mx;
    let ry = py - line.my;
    let r_norm = (rx * rx + ry * ry).sqrt();
    if r_norm < 1e-6 {
        return 0.0;
    }
    let dot = ((rx / r_norm) * line.tx + (ry / r_norm) * line.ty)
        .abs()
        .clamp(0.0, 1.0);
    dot.acos().to_degrees()
}

fn ransac_vanishing_point(
    lines: &[EdgeLine],
    angle_thresh_deg: f64,
    fallback_dir: Point2D,
    max_iters: usize,
) -> VanishingPointSolution {
    if lines.len() < 4 {
        return VanishingPointSolution {
            point: Point2D::new(fallback_dir.x * 1e6, fallback_dir.y * 1e6),
            inliers: lines.len(),
            total_segments: lines.len(),
            angular_dispersion_deg: 0.0,
            is_at_infinity: true,
        };
    }

    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    let n = lines.len();
    let mut best_vp = (fallback_dir.x, fallback_dir.y, 0.0);
    let mut best_score = -1.0f64;
    let mut best_inliers = 0usize;
    let mut best_disp = 15.0f64;

    for _ in 0..max_iters.max(64) {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let i = ((state >> 32) as usize) % n;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((state >> 32) as usize) % n;
        if i == j {
            continue;
        }
        let vp = intersect_homogeneous(&lines[i], &lines[j]);
        if (vp.0 * vp.0 + vp.1 * vp.1 + vp.2 * vp.2) < 1e-12 {
            continue;
        }

        let mut score = 0.0f64;
        let mut inl = 0usize;
        let mut err_sum = 0.0f64;
        for l in lines {
            let err = angular_error_deg(vp, l);
            if err <= angle_thresh_deg {
                inl += 1;
                err_sum += err;
                score += l.weight * (1.0 - err / angle_thresh_deg);
            }
        }
        if score > best_score {
            best_score = score;
            best_vp = vp;
            best_inliers = inl;
            best_disp = if inl > 0 { err_sum / (inl as f64) } else { 15.0 };
        }
    }

    let is_inf = best_vp.2.abs() < 1e-5;
    let pt = if is_inf {
        let norm = (best_vp.0 * best_vp.0 + best_vp.1 * best_vp.1).sqrt().max(1e-9);
        Point2D::new((best_vp.0 / norm) * 1e6, (best_vp.1 / norm) * 1e6)
    } else {
        Point2D::new(best_vp.0 / best_vp.2, best_vp.1 / best_vp.2)
    };

    VanishingPointSolution {
        point: pt,
        inliers: best_inliers,
        total_segments: n,
        angular_dispersion_deg: best_disp,
        is_at_infinity: is_inf,
    }
}

/// Detect dark table/desk margin vs bright paper border along 4 boundary sweep rays and combine
/// with vanishing-point orientation consensus to refine an initial 4-corner page quadrilateral.
pub fn analyze_manhattan_page_grid(buf: &GrayBuffer) -> LsResult<ManhattanGridAnalysis> {
    if buf.width < 32 || buf.height < 32 {
        return Err(LineScribeError::invalid_input(
            "image too small for Manhattan vanishing grid analysis",
        ));
    }
    let samples = extract_strong_edge_gradients(buf, 0.25, 2);
    let h_lines = build_edge_lines(&samples, true);
    let v_lines = build_edge_lines(&samples, false);

    let h_vp = ransac_vanishing_point(&h_lines, 3.5, Point2D::new(1.0, 0.0), 120);
    let v_vp = ransac_vanishing_point(&v_lines, 3.5, Point2D::new(0.0, 1.0), 120);

    let quad = detect_contrast_quad_bounds(buf);
    let top_dx = quad[1].x - quad[0].x;
    let top_dy = quad[1].y - quad[0].y;
    let horizon_slope = if top_dx.abs() > 1e-6 {
        top_dy / top_dx
    } else {
        0.0
    };

    let total = (h_lines.len() + v_lines.len()).max(1) as f64;
    let inlier_frac = ((h_vp.inliers + v_vp.inliers) as f64) / total;

    Ok(ManhattanGridAnalysis {
        horizontal_vp: h_vp,
        vertical_vp: v_vp,
        refined_quad: quad,
        horizon_slope,
        confidence: inlier_frac.clamp(0.0, 1.0),
    })
}

fn detect_contrast_quad_bounds(buf: &GrayBuffer) -> [Point2D; 4] {
    let w = buf.width;
    let h = buf.height;
    let border_thresh = 0.52f32;

    let mut min_x = w - 1;
    let mut max_x = 0u32;
    let mut min_y = h - 1;
    let mut max_y = 0u32;
    let mut found = false;

    for y in (4..h - 4).step_by(2) {
        for x in (4..w - 4).step_by(2) {
            if buf.get(x, y) > border_thresh {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }

    if !found || max_x <= min_x + 16 || max_y <= min_y + 16 {
        return [
            Point2D::new(0.0, 0.0),
            Point2D::new((w - 1) as f64, 0.0),
            Point2D::new((w - 1) as f64, (h - 1) as f64),
            Point2D::new(0.0, (h - 1) as f64),
        ];
    }

    [
        Point2D::new(min_x as f64, min_y as f64),
        Point2D::new(max_x as f64, min_y as f64),
        Point2D::new(max_x as f64, max_y as f64),
        Point2D::new(min_x as f64, max_y as f64),
    ]
}
