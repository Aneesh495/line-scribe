use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

/// Natural cubic spline segment (`a + b*(t-x_i) + c*(t-x_i)^2 + d*(t-x_i)^3`) over sorted knots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CubicSpline1D {
    pub xs: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
}

impl CubicSpline1D {
    /// Fit a C2 natural cubic spline through strictly increasing `xs` and corresponding `ys`.
    pub fn fit_natural(xs: &[f64], ys: &[f64]) -> LsResult<Self> {
        let n = xs.len();
        if n < 2 || ys.len() != n {
            return Err(LineScribeError::invalid_input(
                "cubic spline requires at least 2 matching knot points",
            ));
        }
        for i in 1..n {
            if !(xs[i].is_finite() && ys[i].is_finite() && xs[i] > xs[i - 1]) {
                return Err(LineScribeError::invalid_input(
                    "cubic spline x knots must be strictly increasing and finite",
                ));
            }
        }
        if !xs[0].is_finite() || !ys[0].is_finite() {
            return Err(LineScribeError::invalid_input("non-finite knot at index 0"));
        }

        if n == 2 {
            let slope = (ys[1] - ys[0]) / (xs[1] - xs[0]);
            return Ok(Self {
                xs: xs.to_vec(),
                a: ys.to_vec(),
                b: vec![slope, slope],
                c: vec![0.0, 0.0],
                d: vec![0.0, 0.0],
            });
        }

        let mut h = vec![0.0; n - 1];
        for i in 0..n - 1 {
            h[i] = xs[i + 1] - xs[i];
        }

        let mut alpha = vec![0.0; n];
        for i in 1..n - 1 {
            alpha[i] = (3.0 / h[i]) * (ys[i + 1] - ys[i]) - (3.0 / h[i - 1]) * (ys[i] - ys[i - 1]);
        }

        let mut l = vec![1.0; n];
        let mut mu = vec![0.0; n];
        let mut z = vec![0.0; n];

        for i in 1..n - 1 {
            l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
            if l[i].abs() < 1e-12 {
                return Err(LineScribeError::invalid_input(
                    "degenerate tridiagonal pivot during cubic spline solve",
                ));
            }
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }

        let mut c = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut d = vec![0.0; n];
        for j in (0..n - 1).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }

        Ok(Self {
            xs: xs.to_vec(),
            a: ys.to_vec(),
            b,
            c,
            d,
        })
    }

    /// Evaluate spline value `S(x)` with linear extrapolation beyond endpoints.
    pub fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.a[0] + self.b[0] * (x - self.xs[0]);
        }
        if x >= self.xs[n - 1] {
            let last = n - 2;
            let dx_end = self.xs[n - 1] - self.xs[last];
            let end_slope = self.b[last] + 2.0 * self.c[last] * dx_end + 3.0 * self.d[last] * dx_end * dx_end;
            return self.a[n - 1] + end_slope * (x - self.xs[n - 1]);
        }
        let idx = match self.xs.binary_search_by(|v| v.total_cmp(&x)) {
            Ok(i) => i.min(n - 2),
            Err(i) => (i.saturating_sub(1)).min(n - 2),
        };
        let dx = x - self.xs[idx];
        self.a[idx] + dx * (self.b[idx] + dx * (self.c[idx] + dx * self.d[idx]))
    }

    /// Evaluate first derivative `S'(x)`.
    pub fn derivative(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.b[0];
        }
        if x >= self.xs[n - 1] {
            let last = n - 2;
            let dx_end = self.xs[n - 1] - self.xs[last];
            return self.b[last] + 2.0 * self.c[last] * dx_end + 3.0 * self.d[last] * dx_end * dx_end;
        }
        let idx = match self.xs.binary_search_by(|v| v.total_cmp(&x)) {
            Ok(i) => i.min(n - 2),
            Err(i) => (i.saturating_sub(1)).min(n - 2),
        };
        let dx = x - self.xs[idx];
        self.b[idx] + dx * (2.0 * self.c[idx] + 3.0 * self.d[idx] * dx)
    }
}

/// Separable thin-plate/cubic spine warp model describing smooth bound-book curl & wave.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeparableSpineWarp {
    pub width: u32,
    pub height: u32,
    pub top_y_profile: CubicSpline1D,
    pub bottom_y_profile: CubicSpline1D,
    pub left_x_profile: CubicSpline1D,
    pub right_x_profile: CubicSpline1D,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInvertibilityReport {
    pub samples_checked: usize,
    pub min_jacobian_det: f64,
    pub max_round_trip_px: f64,
    pub mean_round_trip_px: f64,
    pub folded_cells: usize,
    pub invertible: bool,
}

impl SeparableSpineWarp {
    /// Construct a warp model mapping normalized Coons patch / rectilinear dewarped coordinates
    /// `(u, v)` into curled captured page coordinates `(x, y)`.
    pub fn from_border_profiles(
        width: u32,
        height: u32,
        top_x: &[f64],
        top_dy: &[f64],
        bot_dy: &[f64],
        side_y: &[f64],
        left_dx: &[f64],
        right_dx: &[f64],
    ) -> LsResult<Self> {
        Ok(Self {
            width,
            height,
            top_y_profile: CubicSpline1D::fit_natural(top_x, top_dy)?,
            bottom_y_profile: CubicSpline1D::fit_natural(top_x, bot_dy)?,
            left_x_profile: CubicSpline1D::fit_natural(side_y, left_dx)?,
            right_x_profile: CubicSpline1D::fit_natural(side_y, right_dx)?,
        })
    }

    /// Map dewarped `(u, v)` to warped source `(x, y)` using bilinearly blended border splines.
    pub fn dewarped_to_warped(&self, pt: Point2D) -> Point2D {
        let w = (self.width as f64).max(1.0);
        let h = (self.height as f64).max(1.0);
        let alpha_x = (pt.x / w).clamp(0.0, 1.0);
        let alpha_y = (pt.y / h).clamp(0.0, 1.0);

        let dx = (1.0 - alpha_x) * self.left_x_profile.eval(pt.y)
            + alpha_x * self.right_x_profile.eval(pt.y);
        let dy = (1.0 - alpha_y) * self.top_y_profile.eval(pt.x)
            + alpha_y * self.bottom_y_profile.eval(pt.x);

        Point2D::new(pt.x + dx, pt.y + dy)
    }

    /// Compute numerical 2x2 Jacobian `d(x, y) / d(u, v)` via analytic spline derivatives.
    pub fn jacobian(&self, pt: Point2D) -> [[f64; 2]; 2] {
        let w = (self.width as f64).max(1.0);
        let h = (self.height as f64).max(1.0);
        let alpha_x = (pt.x / w).clamp(0.0, 1.0);
        let alpha_y = (pt.y / h).clamp(0.0, 1.0);

        let dx_du = 1.0
            + (self.right_x_profile.eval(pt.y) - self.left_x_profile.eval(pt.y)) / w;
        let dx_dv = (1.0 - alpha_x) * self.left_x_profile.derivative(pt.y)
            + alpha_x * self.right_x_profile.derivative(pt.y);

        let dy_du = (1.0 - alpha_y) * self.top_y_profile.derivative(pt.x)
            + alpha_y * self.bottom_y_profile.derivative(pt.x);
        let dy_dv = 1.0
            + (self.bottom_y_profile.eval(pt.x) - self.top_y_profile.eval(pt.x)) / h;

        [[dx_du, dx_dv], [dy_du, dy_dv]]
    }

    /// Invert `dewarped_to_warped` at query warped point `(x, y)` using damped Newton-Raphson iterations.
    pub fn warped_to_dewarped(&self, target: Point2D) -> LsResult<Point2D> {
        let mut guess = target;
        for _ in 0..16 {
            let f = self.dewarped_to_warped(guess);
            let rx = target.x - f.x;
            let ry = target.y - f.y;
            if rx * rx + ry * ry < 1e-10 {
                return Ok(guess);
            }
            let j = self.jacobian(guess);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() < 1e-6 || !det.is_finite() {
                return Err(LineScribeError::verification(format!(
                    "non-invertible Jacobian det={det:.6} at ({:.1}, {:.1})",
                    guess.x, guess.y
                )));
            }
            let du = (j[1][1] * rx - j[0][1] * ry) / det;
            let dv = (-j[1][0] * rx + j[0][0] * ry) / det;
            guess.x += du.clamp(-16.0, 16.0);
            guess.y += dv.clamp(-16.0, 16.0);
        }
        Ok(guess)
    }

    /// Audit bijectivity across an interior `grid_n x grid_n` lattice.
    pub fn audit_invertibility(&self, grid_n: usize) -> MeshInvertibilityReport {
        let gn = grid_n.max(3);
        let mut min_det = f64::INFINITY;
        let mut max_err = 0.0f64;
        let mut sum_err = 0.0f64;
        let mut folded = 0usize;
        let mut count = 0usize;

        for iy in 0..gn {
            let v = (iy as f64 + 0.5) * (self.height as f64) / (gn as f64);
            for ix in 0..gn {
                let u = (ix as f64 + 0.5) * (self.width as f64) / (gn as f64);
                let orig = Point2D::new(u, v);
                let j = self.jacobian(orig);
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                min_det = min_det.min(det);
                if det <= 0.05 {
                    folded += 1;
                }
                let warped = self.dewarped_to_warped(orig);
                if let Ok(rec) = self.warped_to_dewarped(warped) {
                    let err = orig.dist(&rec);
                    max_err = max_err.max(err);
                    sum_err += err;
                } else {
                    folded += 1;
                    max_err = f64::INFINITY;
                }
                count += 1;
            }
        }

        let mean_err = if count > 0 { sum_err / (count as f64) } else { 0.0 };
        MeshInvertibilityReport {
            samples_checked: count,
            min_jacobian_det: min_det,
            max_round_trip_px: max_err,
            mean_round_trip_px: mean_err,
            folded_cells: folded,
            invertible: folded == 0 && max_err <= 0.75,
        }
    }

    /// Resample `src` onto a clean dewarped buffer using `dewarped_to_warped` pull mapping.
    pub fn dewarp_image(&self, src: &GrayBuffer) -> GrayBuffer {
        let mut out = GrayBuffer::new(self.width, self.height, 1.0);
        for y in 0..self.height {
            for x in 0..self.width {
                let s = self.dewarped_to_warped(Point2D::new(x as f64, y as f64));
                out.set(x, y, src.sample_bilinear(s.x, s.y, 1.0));
            }
        }
        out
    }
}
