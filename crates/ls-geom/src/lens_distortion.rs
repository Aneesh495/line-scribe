use ls_types::{ErrorCode, LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

/// Invertible radial Brown-Conrady lens distortion model (k1, k2) around optical center `(cx, cy)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RadialLensModel {
    pub cx: f64,
    pub cy: f64,
    pub norm_radius: f64,
    pub k1: f64,
    pub k2: f64,
}

impl RadialLensModel {
    pub fn new(width: u32, height: u32, k1: f64, k2: f64) -> Self {
        let cx = (width as f64) * 0.5;
        let cy = (height as f64) * 0.5;
        let norm_radius = cx.hypot(cy).max(1.0);
        Self {
            cx,
            cy,
            norm_radius,
            k1,
            k2,
        }
    }

    /// Map undistorted rectilinear coordinates `(xu, yu)` -> distorted camera coordinates `(xd, yd)`.
    pub fn distort_point(&self, p: Point2D) -> Point2D {
        let dx = (p.x - self.cx) / self.norm_radius;
        let dy = (p.y - self.cy) / self.norm_radius;
        let r2 = dx * dx + dy * dy;
        let factor = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        Point2D::new(self.cx + dx * factor * self.norm_radius, self.cy + dy * factor * self.norm_radius)
    }

    /// Invert radial distortion via damped fixed-point / Newton iteration to recover rectilinear coordinates.
    pub fn undistort_point(&self, p: Point2D) -> LsResult<Point2D> {
        let xd = (p.x - self.cx) / self.norm_radius;
        let yd = (p.y - self.cy) / self.norm_radius;
        let mut xu = xd;
        let mut yu = yd;

        for _ in 0..16 {
            let r2 = xu * xu + yu * yu;
            let factor = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
            if factor.abs() < 0.2 {
                return Err(LineScribeError::CoordinateRoundTripViolation {
                    code: ErrorCode::CoordinateRoundTripViolation,
                    x: p.x,
                    y: p.y,
                    error_px: 999.0,
                    tolerance_px: 1.5,
                });
            }
            let nx = xd / factor;
            let ny = yd / factor;
            let diff = (nx - xu).hypot(ny - yu);
            xu = nx;
            yu = ny;
            if diff < 1e-10 {
                break;
            }
        }
        Ok(Point2D::new(
            self.cx + xu * self.norm_radius,
            self.cy + yu * self.norm_radius,
        ))
    }

    pub fn verify_round_trip(&self, width: u32, height: u32, tol_px: f64) -> LsResult<f64> {
        let mut max_err = 0.0f64;
        for gx in 0..=6 {
            for gy in 0..=6 {
                let p = Point2D::new(
                    (width as f64) * (gx as f64) / 6.0,
                    (height as f64) * (gy as f64) / 6.0,
                );
                let dist = self.distort_point(p);
                let rec = self.undistort_point(dist)?;
                let err = p.dist(&rec);
                if err > tol_px {
                    return Err(LineScribeError::CoordinateRoundTripViolation {
                        code: ErrorCode::CoordinateRoundTripViolation,
                        x: p.x,
                        y: p.y,
                        error_px: err,
                        tolerance_px: tol_px,
                    });
                }
                max_err = max_err.max(err);
            }
        }
        Ok(max_err)
    }
}

/// Rectify radial lens distortion across a grayscale page buffer using bilinear resampling.
pub fn undistort_gray_buffer(buf: &GrayBuffer, model: &RadialLensModel) -> GrayBuffer {
    let mut out = GrayBuffer::new(buf.width, buf.height, 1.0);
    for y in 0..buf.height {
        for x in 0..buf.width {
            let src = model.distort_point(Point2D::new(x as f64, y as f64));
            out.set(x, y, buf.sample_bilinear(src.x, src.y, 1.0));
        }
    }
    out
}
