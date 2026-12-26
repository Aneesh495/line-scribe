use serde::{Deserialize, Serialize};

use crate::error::{ErrorCode, LineScribeError, LsResult};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn dist(&self, other: &Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl BBox {
    pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self { x, y, width, height }
    }

    pub fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }

    pub fn x2(&self) -> f64 {
        self.x + self.width
    }

    pub fn y2(&self) -> f64 {
        self.y + self.height
    }

    pub fn center(&self) -> Point2D {
        Point2D::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn corners(&self) -> [Point2D; 4] {
        [
            Point2D::new(self.x, self.y),
            Point2D::new(self.x2(), self.y),
            Point2D::new(self.x2(), self.y2()),
            Point2D::new(self.x, self.y2()),
        ]
    }

    pub fn from_points(pts: &[Point2D]) -> Self {
        if pts.is_empty() {
            return Self::new(0.0, 0.0, 0.0, 0.0);
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in pts {
            if p.x < min_x {
                min_x = p.x;
            }
            if p.y < min_y {
                min_y = p.y;
            }
            if p.x > max_x {
                max_x = p.x;
            }
            if p.y > max_y {
                max_y = p.y;
            }
        }
        Self::new(min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
    }

    pub fn iou(&self, other: &Self) -> f64 {
        let ix1 = self.x.max(other.x);
        let iy1 = self.y.max(other.y);
        let ix2 = self.x2().min(other.x2());
        let iy2 = self.y2().min(other.y2());
        let iw = (ix2 - ix1).max(0.0);
        let ih = (iy2 - iy1).max(0.0);
        let inter = iw * ih;
        let union = self.width * self.height + other.width * other.height - inter;
        if union <= 1e-12 {
            0.0
        } else {
            inter / union
        }
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.x < other.x2() && self.x2() > other.x && self.y < other.y2() && self.y2() > other.y
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Polygon {
    pub points: Vec<Point2D>,
}

impl Polygon {
    pub fn from_bbox(b: BBox) -> Self {
        Self {
            points: b.corners().to_vec(),
        }
    }

    pub fn bounding_box(&self) -> BBox {
        BBox::from_points(&self.points)
    }
}

/// 3x3 projective homography matrix with exact analytical inverse.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HomographyMatrix {
    pub m: [[f64; 3]; 3],
}

impl HomographyMatrix {
    pub fn identity() -> Self {
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    pub fn apply(&self, p: Point2D) -> LsResult<Point2D> {
        let w = self.m[2][0] * p.x + self.m[2][1] * p.y + self.m[2][2];
        if !w.is_finite() || w.abs() < 1e-12 {
            return Err(LineScribeError::invalid_input(
                "homography projection hit singular projective plane (w ~ 0)",
            ));
        }
        let x = (self.m[0][0] * p.x + self.m[0][1] * p.y + self.m[0][2]) / w;
        let y = (self.m[1][0] * p.x + self.m[1][1] * p.y + self.m[1][2]) / w;
        Ok(Point2D::new(x, y))
    }

    pub fn inverse(&self) -> LsResult<Self> {
        let a = &self.m;
        let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
        let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
        let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
        let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
        let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
        let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
        let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
        let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];

        let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
        if !det.is_finite() || det.abs() < 1e-14 {
            return Err(LineScribeError::invalid_input(
                "homography matrix is singular and cannot be inverted",
            ));
        }
        let inv_det = 1.0 / det;
        Ok(Self {
            m: [
                [c00 * inv_det, c10 * inv_det, c20 * inv_det],
                [c01 * inv_det, c11 * inv_det, c21 * inv_det],
                [c02 * inv_det, c12 * inv_det, c22 * inv_det],
            ],
        })
    }
}

/// Invertible geometric step between original photographed page coordinates and dewarped canvas coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TransformStep {
    /// Forward maps original photo -> rectified quad using homography H.
    PerspectiveHomography {
        forward: HomographyMatrix,
        inverse: HomographyMatrix,
    },
    /// Clockwise rotation around (cx, cy) in radians plus uniform scale.
    AffineRotation {
        angle_rad: f64,
        cx: f64,
        cy: f64,
        scale: f64,
    },
    /// Pure translation (e.g., crop offset).
    Translate { dx: f64, dy: f64 },
    /// Vertical page curl removal y' = y - sum_k coeffs[k] * ((x - x_offset)/x_scale)^k.
    /// Exact inverse: y = y' + sum_k coeffs[k] * ((x - x_offset)/x_scale)^k.
    VerticalCurl {
        coeffs: Vec<f64>,
        x_offset: f64,
        x_scale: f64,
    },
}

impl TransformStep {
    fn eval_curl(coeffs: &[f64], x_offset: f64, x_scale: f64, x: f64) -> f64 {
        let s = if x_scale.abs() < 1e-9 { 1.0 } else { x_scale };
        let u = (x - x_offset) / s;
        let mut val = 0.0;
        let mut pow = 1.0;
        for &c in coeffs {
            val += c * pow;
            pow *= u;
        }
        val
    }

    pub fn forward_point(&self, p: Point2D) -> LsResult<Point2D> {
        match self {
            Self::PerspectiveHomography { forward, .. } => forward.apply(p),
            Self::AffineRotation {
                angle_rad,
                cx,
                cy,
                scale,
            } => {
                let cos_a = angle_rad.cos() * scale;
                let sin_a = angle_rad.sin() * scale;
                let dx = p.x - cx;
                let dy = p.y - cy;
                Ok(Point2D::new(
                    cx + cos_a * dx - sin_a * dy,
                    cy + sin_a * dx + cos_a * dy,
                ))
            }
            Self::Translate { dx, dy } => Ok(Point2D::new(p.x + dx, p.y + dy)),
            Self::VerticalCurl {
                coeffs,
                x_offset,
                x_scale,
            } => {
                let dy = Self::eval_curl(coeffs, *x_offset, *x_scale, p.x);
                Ok(Point2D::new(p.x, p.y - dy))
            }
        }
    }

    pub fn inverse_point(&self, p: Point2D) -> LsResult<Point2D> {
        match self {
            Self::PerspectiveHomography { inverse, .. } => inverse.apply(p),
            Self::AffineRotation {
                angle_rad,
                cx,
                cy,
                scale,
            } => {
                if scale.abs() < 1e-12 {
                    return Err(LineScribeError::invalid_input(
                        "affine scale is zero and cannot be inverted",
                    ));
                }
                let inv_s = 1.0 / scale;
                let cos_a = (-angle_rad).cos() * inv_s;
                let sin_a = (-angle_rad).sin() * inv_s;
                let dx = p.x - cx;
                let dy = p.y - cy;
                Ok(Point2D::new(
                    cx + cos_a * dx - sin_a * dy,
                    cy + sin_a * dx + cos_a * dy,
                ))
            }
            Self::Translate { dx, dy } => Ok(Point2D::new(p.x - dx, p.y - dy)),
            Self::VerticalCurl {
                coeffs,
                x_offset,
                x_scale,
            } => {
                let dy = Self::eval_curl(coeffs, *x_offset, *x_scale, p.x);
                Ok(Point2D::new(p.x, p.y + dy))
            }
        }
    }
}

/// Ordered sequence of invertible geometric transforms mapping original photo <-> dewarped page.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TransformChain {
    pub original_width: u32,
    pub original_height: u32,
    pub dewarped_width: u32,
    pub dewarped_height: u32,
    pub steps: Vec<TransformStep>,
}

impl TransformChain {
    pub fn identity(width: u32, height: u32) -> Self {
        Self {
            original_width: width,
            original_height: height,
            dewarped_width: width,
            dewarped_height: height,
            steps: Vec::new(),
        }
    }

    pub fn forward_point(&self, mut p: Point2D) -> LsResult<Point2D> {
        for step in &self.steps {
            p = step.forward_point(p)?;
        }
        Ok(p)
    }

    pub fn inverse_point(&self, mut p: Point2D) -> LsResult<Point2D> {
        for step in self.steps.iter().rev() {
            p = step.inverse_point(p)?;
        }
        Ok(p)
    }

    pub fn forward_polygon(&self, poly: &Polygon) -> LsResult<Polygon> {
        let mut pts = Vec::with_capacity(poly.points.len());
        for &p in &poly.points {
            pts.push(self.forward_point(p)?);
        }
        Ok(Polygon { points: pts })
    }

    pub fn inverse_polygon(&self, poly: &Polygon) -> LsResult<Polygon> {
        let mut pts = Vec::with_capacity(poly.points.len());
        for &p in &poly.points {
            pts.push(self.inverse_point(p)?);
        }
        Ok(Polygon { points: pts })
    }

    /// Map a dewarped bounding box back to original photo polygon and enclosing bbox.
    pub fn inverse_bbox_to_polygon_and_bbox(&self, dewarped: BBox) -> LsResult<(Polygon, BBox)> {
        let poly = self.inverse_polygon(&Polygon::from_bbox(dewarped))?;
        let orig_bbox = poly.bounding_box();
        Ok((poly, orig_bbox))
    }

    /// Map an original photo bounding box into dewarped space.
    pub fn forward_bbox(&self, orig: BBox) -> LsResult<BBox> {
        let poly = self.forward_polygon(&Polygon::from_bbox(orig))?;
        Ok(poly.bounding_box())
    }

    /// Independently verify forward -> inverse round-trip error across a dense grid.
    pub fn verify_round_trip(&self, tolerance_px: f64) -> LsResult<RoundTripAudit> {
        let w = self.original_width.max(1) as f64;
        let h = self.original_height.max(1) as f64;
        let mut max_err = 0.0f64;
        let mut sum_err = 0.0f64;
        let mut samples = 0usize;
        for gx in 0..=8 {
            for gy in 0..=8 {
                let p = Point2D::new(w * (gx as f64) / 8.0, h * (gy as f64) / 8.0);
                let fwd = self.forward_point(p)?;
                let back = self.inverse_point(fwd)?;
                let err = p.dist(&back);
                if !err.is_finite() || err > tolerance_px {
                    return Err(LineScribeError::CoordinateRoundTripViolation {
                        code: ErrorCode::CoordinateRoundTripViolation,
                        x: p.x,
                        y: p.y,
                        error_px: err,
                        tolerance_px,
                    });
                }
                max_err = max_err.max(err);
                sum_err += err;
                samples += 1;
            }
        }
        Ok(RoundTripAudit {
            samples,
            max_error_px: max_err,
            mean_error_px: sum_err / (samples as f64),
            tolerance_px,
            passed: max_err <= tolerance_px,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundTripAudit {
    pub samples: usize,
    pub max_error_px: f64,
    pub mean_error_px: f64,
    pub tolerance_px: f64,
    pub passed: bool,
}
