use ls_geom::GrayBuffer;
use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BezierBaselineFit {
    pub p0: Point2D,
    pub p1: Point2D,
    pub p2: Point2D,
    pub p3: Point2D,
    pub mean_abs_deviation_px: f64,
    pub max_curl_deflection_px: f64,
}

impl BezierBaselineFit {
    /// Evaluate cubic Bezier point `B(t)` for normalized curve parameter `t in [0, 1]`.
    pub fn eval(&self, t: f64) -> Point2D {
        let u = t.clamp(0.0, 1.0);
        let omt = 1.0 - u;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * u;
        let b2 = 3.0 * omt * u * u;
        let b3 = u * u * u;
        Point2D::new(
            b0 * self.p0.x + b1 * self.p1.x + b2 * self.p2.x + b3 * self.p3.x,
            b0 * self.p0.y + b1 * self.p1.y + b2 * self.p2.y + b3 * self.p3.y,
        )
    }

    /// Approximate `B(t).y` at horizontal pixel coordinate `x` using binary search on monotonic `B(t).x`.
    pub fn eval_y_at_x(&self, x: f64) -> f64 {
        let mut lo = 0.0f64;
        let mut hi = 1.0f64;
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            let px = self.eval(mid).x;
            if px < x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.eval(0.5 * (lo + hi)).y
    }
}

/// Fit a least-squares cubic Bezier curve `B(t)` through ordered ink-baseline points `(x_i, y_i)`.
pub fn fit_cubic_bezier_baseline(points: &[Point2D]) -> LsResult<BezierBaselineFit> {
    if points.len() < 4 {
        return Err(LineScribeError::invalid_input(
            "cubic Bezier baseline fit requires >= 4 sample points",
        ));
    }
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x));

    let p0 = sorted[0];
    let p3 = sorted[sorted.len() - 1];
    let x_span = (p3.x - p0.x).max(1.0);

    // Solve 2x2 normal equations for interior control point heights (p1.y, p2.y) while placing x at 1/3, 2/3
    let p1x = p0.x + x_span / 3.0;
    let p2x = p0.x + (2.0 * x_span) / 3.0;
    let mut ata = [[0.0f64; 2]; 2];
    let mut atb = [0.0f64; 2];

    for pt in &sorted {
        let t = ((pt.x - p0.x) / x_span).clamp(0.0, 1.0);
        let omt = 1.0 - t;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * t;
        let b2 = 3.0 * omt * t * t;
        let b3 = t * t * t;

        let target_y = pt.y - (b0 * p0.y + b3 * p3.y);
        ata[0][0] += b1 * b1;
        ata[0][1] += b1 * b2;
        ata[1][0] += b1 * b2;
        ata[1][1] += b2 * b2;
        atb[0] += b1 * target_y;
        atb[1] += b2 * target_y;
    }

    let det = ata[0][0] * ata[1][1] - ata[0][1] * ata[1][0];
    let (p1y, p2y) = if det.abs() > 1e-9 {
        (
            (atb[0] * ata[1][1] - atb[1] * ata[0][1]) / det,
            (ata[0][0] * atb[1] - ata[1][0] * atb[0]) / det,
        )
    } else {
        (p0.y + (p3.y - p0.y) / 3.0, p0.y + (2.0 * (p3.y - p0.y)) / 3.0)
    };

    let mut fit = BezierBaselineFit {
        p0,
        p1: Point2D::new(p1x, p1y),
        p2: Point2D::new(p2x, p2y),
        p3,
        mean_abs_deviation_px: 0.0,
        max_curl_deflection_px: 0.0,
    };

    let mut sum_dev = 0.0f64;
    let mut max_deflect = 0.0f64;
    for pt in &sorted {
        let t = ((pt.x - p0.x) / x_span).clamp(0.0, 1.0);
        let y_curve = fit.eval(t).y;
        let y_chord = p0.y + t * (p3.y - p0.y);
        sum_dev += (pt.y - y_curve).abs();
        max_deflect = max_deflect.max((y_curve - y_chord).abs());
    }
    fit.mean_abs_deviation_px = sum_dev / (sorted.len() as f64);
    fit.max_curl_deflection_px = max_deflect;

    Ok(fit)
}

/// Flatten a curled handwritten text line strip onto a normalized `target_h` buffer by shifting
/// each pixel column vertically so the fitted Bezier baseline sits cleanly at `0.72 * target_h`.
pub fn flatten_curved_line_strip(
    page: &GrayBuffer,
    curve: &BezierBaselineFit,
    target_height: u32,
    strip_height_src: f64,
) -> GrayBuffer {
    let x_start = curve.p0.x.floor().max(0.0) as u32;
    let x_end = curve.p3.x.ceil().min(page.width as f64) as u32;
    let w = x_end.saturating_sub(x_start).max(16);
    let h = target_height.clamp(24, 128);
    let scale = strip_height_src.max(12.0) / (h as f64);
    let baseline_target = (h as f64) * 0.72;

    let mut out = GrayBuffer::new(w, h, 1.0);
    for x in 0..w {
        let src_x = (x_start + x) as f64;
        let base_y = curve.eval_y_at_x(src_x);
        for y in 0..h {
            let src_y = base_y + ((y as f64) - baseline_target) * scale;
            out.set(x, y, page.sample_bilinear(src_x, src_y, 1.0));
        }
    }
    out
}
