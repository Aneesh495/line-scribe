use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

/// 2D Thin-Plate Spline (TPS) non-rigid page rectification solver mapping target `(u, v)`
/// coordinates to warped source `(x, y)` coordinates using `U(r) = r^2 * ln(r^2)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinPlateWarp2D {
    pub ctrl_dst: Vec<Point2D>,
    pub weights_x: Vec<f64>,
    pub weights_y: Vec<f64>,
    pub affine_x: [f64; 3],
    pub affine_y: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TpsAuditStats {
    pub max_landmark_residual_px: f64,
    pub max_inverse_round_trip_px: f64,
    pub min_jacobian_det: f64,
    pub passed: bool,
}

impl ThinPlateWarp2D {
    /// Fit a regularized TPS warp mapping `dst` (rectified plane) -> `src` (photographed page).
    pub fn fit(dst: &[Point2D], src: &[Point2D], regularization: f64) -> LsResult<Self> {
        let n = dst.len();
        if n < 3 || src.len() != n || n > 64 {
            return Err(LineScribeError::invalid_input(
                "TPS requires 3..=64 matching landmark correspondences",
            ));
        }
        let dim = n + 3;
        let mut mat = vec![vec![0.0f64; dim]; dim];
        let mut rhs_x = vec![0.0f64; dim];
        let mut rhs_y = vec![0.0f64; dim];

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    mat[i][j] = regularization.max(1e-6);
                } else {
                    let dx = dst[i].x - dst[j].x;
                    let dy = dst[i].y - dst[j].y;
                    let r2 = dx * dx + dy * dy;
                    mat[i][j] = tps_kernel_r2(r2);
                }
            }
            mat[i][n] = 1.0;
            mat[i][n + 1] = dst[i].x;
            mat[i][n + 2] = dst[i].y;
            mat[n][i] = 1.0;
            mat[n + 1][i] = dst[i].x;
            mat[n + 2][i] = dst[i].y;

            rhs_x[i] = src[i].x;
            rhs_y[i] = src[i].y;
        }

        let sol_x = solve_dense(&mat, &rhs_x)?;
        let sol_y = solve_dense(&mat, &rhs_y)?;

        Ok(Self {
            ctrl_dst: dst.to_vec(),
            weights_x: sol_x[..n].to_vec(),
            weights_y: sol_y[..n].to_vec(),
            affine_x: [sol_x[n], sol_x[n + 1], sol_x[n + 2]],
            affine_y: [sol_y[n], sol_y[n + 1], sol_y[n + 2]],
        })
    }

    /// Evaluate forward map `(u, v) -> (x, y)` in captured image coordinates.
    pub fn forward(&self, pt: Point2D) -> Point2D {
        let mut x = self.affine_x[0] + self.affine_x[1] * pt.x + self.affine_x[2] * pt.y;
        let mut y = self.affine_y[0] + self.affine_y[1] * pt.x + self.affine_y[2] * pt.y;
        for (i, c) in self.ctrl_dst.iter().enumerate() {
            let dx = pt.x - c.x;
            let dy = pt.y - c.y;
            let k = tps_kernel_r2(dx * dx + dy * dy);
            x += self.weights_x[i] * k;
            y += self.weights_y[i] * k;
        }
        Point2D::new(x, y)
    }

    /// Analytic 2x2 Jacobian `d(src_x, src_y) / d(dst_u, dst_v)` for Newton-Raphson inversion.
    pub fn jacobian(&self, pt: Point2D) -> [[f64; 2]; 2] {
        let mut dx_du = self.affine_x[1];
        let mut dx_dv = self.affine_x[2];
        let mut dy_du = self.affine_y[1];
        let mut dy_dv = self.affine_y[2];

        for (i, c) in self.ctrl_dst.iter().enumerate() {
            let ux = pt.x - c.x;
            let vy = pt.y - c.y;
            let r2 = ux * ux + vy * vy;
            if r2 > 1e-12 {
                // d/dr^2 (r^2 ln r^2) = ln(r^2) + 1; d/du = 2 * ux * (ln(r^2) + 1)
                let factor = 2.0 * (r2.ln() + 1.0);
                dx_du += self.weights_x[i] * ux * factor;
                dx_dv += self.weights_x[i] * vy * factor;
                dy_du += self.weights_y[i] * ux * factor;
                dy_dv += self.weights_y[i] * vy * factor;
            }
        }
        [[dx_du, dx_dv], [dy_du, dy_dv]]
    }

    /// Invert `forward` via damped Newton iterations to locate rectified coordinates `(u, v)`.
    pub fn inverse(&self, target_src: Point2D) -> LsResult<Point2D> {
        let mut guess = target_src;
        for _ in 0..24 {
            let f = self.forward(guess);
            let rx = target_src.x - f.x;
            let ry = target_src.y - f.y;
            if rx * rx + ry * ry < 1e-10 {
                return Ok(guess);
            }
            let j = self.jacobian(guess);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() < 1e-7 || !det.is_finite() {
                return Err(LineScribeError::verification(format!(
                    "TPS inverse singular Jacobian det={det:.6}"
                )));
            }
            let du = (j[1][1] * rx - j[0][1] * ry) / det;
            let dv = (-j[1][0] * rx + j[0][0] * ry) / det;
            guess.x += du.clamp(-24.0, 24.0);
            guess.y += dv.clamp(-24.0, 24.0);
        }
        Ok(guess)
    }

    /// Verify landmark reproduction and uniform-grid round-trip invertibility.
    pub fn audit(&self, expected_src: &[Point2D], width: u32, height: u32) -> TpsAuditStats {
        let mut max_lm = 0.0f64;
        for (d, s) in self.ctrl_dst.iter().zip(expected_src.iter()) {
            let p = self.forward(*d);
            max_lm = max_lm.max(p.dist(s));
        }
        let mut max_rt = 0.0f64;
        let mut min_det = f64::INFINITY;
        for gy in 1..6 {
            for gx in 1..6 {
                let u = (gx as f64) * (width as f64) / 6.0;
                let v = (gy as f64) * (height as f64) / 6.0;
                let pt = Point2D::new(u, v);
                let j = self.jacobian(pt);
                min_det = min_det.min(j[0][0] * j[1][1] - j[0][1] * j[1][0]);
                let fwd = self.forward(pt);
                if let Ok(back) = self.inverse(fwd) {
                    max_rt = max_rt.max(pt.dist(&back));
                } else {
                    max_rt = f64::INFINITY;
                }
            }
        }
        TpsAuditStats {
            max_landmark_residual_px: max_lm,
            max_inverse_round_trip_px: max_rt,
            min_jacobian_det: min_det,
            passed: min_det > 0.1 && max_rt <= 1.0 && max_lm <= 1.0,
        }
    }

    /// Pull-resample captured `src` onto a clean `width x height` dewarped buffer.
    pub fn rectify_image(&self, src: &GrayBuffer, width: u32, height: u32) -> GrayBuffer {
        let mut out = GrayBuffer::new(width, height, 1.0);
        for y in 0..height {
            for x in 0..width {
                let s = self.forward(Point2D::new(x as f64, y as f64));
                out.set(x, y, src.sample_bilinear(s.x, s.y, 1.0));
            }
        }
        out
    }
}

fn tps_kernel_r2(r2: f64) -> f64 {
    if r2 <= 1e-12 {
        0.0
    } else {
        r2 * r2.ln()
    }
}

fn solve_dense(mat_in: &[Vec<f64>], rhs_in: &[f64]) -> LsResult<Vec<f64>> {
    let n = rhs_in.len();
    let mut a = mat_in.to_vec();
    let mut b = rhs_in.to_vec();

    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..n {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                pivot = r;
            }
        }
        if best < 1e-11 {
            return Err(LineScribeError::invalid_input(
                "singular or collinear control point geometry in TPS fit",
            ));
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let inv = 1.0 / a[col][col];
        for c in col..n {
            a[col][c] *= inv;
        }
        b[col] *= inv;
        for r in 0..n {
            if r != col {
                let f = a[r][col];
                if f.abs() > 1e-15 {
                    for c in col..n {
                        a[r][c] -= f * a[col][c];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
    }
    Ok(b)
}
