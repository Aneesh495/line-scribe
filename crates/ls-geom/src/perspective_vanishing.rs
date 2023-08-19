use ls_types::{LsResult, Point2D, TransformChain, TransformStep};

use crate::image_ops::GrayBuffer;
use crate::perspective::compute_homography;

#[derive(Debug, Clone)]
pub struct RuledSlopeEstimate {
    pub top_slope: f64,
    pub bottom_slope: f64,
    pub left_y_top: f64,
    pub right_y_top: f64,
    pub left_y_bottom: f64,
    pub right_y_bottom: f64,
    pub keystone_convergence_deg: f64,
}

/// Estimate keystone convergence from the top-most and bottom-most ink or ruled line slopes
/// across left vs right halves of an oblique page without requiring dark desk borders.
pub fn estimate_internal_keystone_slopes(binarized: &GrayBuffer) -> Option<RuledSlopeEstimate> {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    if w < 120 || h < 80 {
        return None;
    }

    let x_left = w / 5;
    let x_right = (4 * w) / 5;
    let slice_w = (w / 10).max(12);

    let find_extrema_y = |xc: usize| -> Option<(f64, f64)> {
        let xs = xc.saturating_sub(slice_w / 2);
        let xe = (xc + slice_w / 2).min(w);
        let mut ys = Vec::new();
        for y in 4..(h - 4) {
            let mut cnt = 0usize;
            for x in xs..xe {
                if binarized.get(x as u32, y as u32) < 0.5 {
                    cnt += 1;
                }
            }
            if cnt >= 3 {
                ys.push(y as f64);
            }
        }
        if ys.len() < 4 {
            return None;
        }
        Some((ys[0], ys[ys.len() - 1]))
    };

    let (lt, lb) = find_extrema_y(x_left)?;
    let (rt, rb) = find_extrema_y(x_right)?;
    let dx = (x_right - x_left) as f64;
    let top_slope = (rt - lt) / dx;
    let bottom_slope = (rb - lb) / dx;
    let angle_diff = (top_slope.atan() - bottom_slope.atan()).to_degrees().abs();

    Some(RuledSlopeEstimate {
        top_slope,
        bottom_slope,
        left_y_top: lt,
        right_y_top: rt,
        left_y_bottom: lb,
        right_y_bottom: rb,
        keystone_convergence_deg: angle_diff,
    })
}

/// Build an explicit projective TransformStep from four observed interior anchor points
/// mapped onto target upright coordinates, checking analytical invertibility.
pub fn refine_quad_homography(
    src_anchors: [Point2D; 4],
    dst_anchors: [Point2D; 4],
) -> LsResult<TransformStep> {
    let forward = compute_homography(src_anchors, dst_anchors)?;
    let inverse = forward.inverse()?;
    Ok(TransformStep::PerspectiveHomography { forward, inverse })
}

/// Measure local Jacobian determinant / area distortion across a TransformChain grid.
pub fn measure_chain_area_distortion(chain: &TransformChain) -> (f64, f64) {
    let w = chain.original_width.max(4) as f64;
    let h = chain.original_height.max(4) as f64;
    let eps = 2.0f64;
    let mut min_j = f64::INFINITY;
    let mut max_j = 0.0f64;
    for gx in 1..7 {
        for gy in 1..7 {
            let p = Point2D::new(w * (gx as f64) / 7.0, h * (gy as f64) / 7.0);
            if let (Ok(p0), Ok(px), Ok(py)) = (
                chain.forward_point(p),
                chain.forward_point(Point2D::new(p.x + eps, p.y)),
                chain.forward_point(Point2D::new(p.x, p.y + eps)),
            ) {
                let dx1 = (px.x - p0.x) / eps;
                let dy1 = (px.y - p0.y) / eps;
                let dx2 = (py.x - p0.x) / eps;
                let dy2 = (py.y - p0.y) / eps;
                let det = (dx1 * dy2 - dy1 * dx2).abs();
                min_j = min_j.min(det);
                max_j = max_j.max(det);
            }
        }
    }
    if !min_j.is_finite() {
        (1.0, 1.0)
    } else {
        (min_j, max_j)
    }
}
