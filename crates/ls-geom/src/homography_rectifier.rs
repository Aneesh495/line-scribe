use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::homography_bundle_adj::refine_homography_levenberg_marquardt;
use crate::image_ops::GrayBuffer;
use crate::perspective_ransac::{apply_homography, estimate_homography_ransac, order_quad_corners_cw};
use crate::ransac_vanishing_grid::analyze_manhattan_page_grid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AspectRectificationSpec {
    pub src_quad: [Point2D; 4],
    pub target_width: u32,
    pub target_height: u32,
    pub homography_src_to_dst: [f64; 9],
    pub homography_dst_to_src: [f64; 9],
    pub round_trip_rms_px: f64,
}

/// Estimate natural rectified `(width, height)` directly from opposing quad edge lengths
/// (geometric mean of top/bottom widths and left/right heights) so aspect ratios aren't squashed.
pub fn compute_natural_quad_dimensions(quad: &[Point2D; 4]) -> (u32, u32) {
    let top_w = quad[0].dist(&quad[1]);
    let bot_w = quad[3].dist(&quad[2]);
    let left_h = quad[0].dist(&quad[3]);
    let right_h = quad[1].dist(&quad[2]);
    let nat_w = (0.5 * (top_w + bot_w)).round().clamp(64.0, 4096.0) as u32;
    let nat_h = (0.5 * (left_h + right_h)).round().clamp(64.0, 4096.0) as u32;
    (nat_w, nat_h)
}

/// Invert a 3x3 matrix using cofactors for sub-pixel projective round-trip inversion.
pub fn invert_matrix3(m: &[f64; 9]) -> LsResult<[f64; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];

    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if det.abs() < 1e-12 || !det.is_finite() {
        return Err(LineScribeError::verification("singular 3x3 homography matrix"));
    }
    let inv = 1.0 / det;
    Ok([
        c00 * inv, c10 * inv, c20 * inv, c01 * inv, c11 * inv, c21 * inv, c02 * inv, c12 * inv,
        c22 * inv,
    ])
}

/// Automatically detect (or refine supplied) 4-corner quad on a photographed document,
/// solve aspect-preserving RANSAC + Levenberg-Marquardt homography, and rectify cleanly.
pub fn rectify_page_with_aspect(
    buf: &GrayBuffer,
    explicit_quad: Option<[Point2D; 4]>,
) -> LsResult<(GrayBuffer, AspectRectificationSpec)> {
    let quad = match explicit_quad {
        Some(q) => order_quad_corners_cw(q),
        None => {
            let manhattan = analyze_manhattan_page_grid(buf)?;
            order_quad_corners_cw(manhattan.refined_quad)
        }
    };

    let (tw, th) = compute_natural_quad_dimensions(&quad);
    let dst = [
        Point2D::new(0.0, 0.0),
        Point2D::new((tw - 1) as f64, 0.0),
        Point2D::new((tw - 1) as f64, (th - 1) as f64),
        Point2D::new(0.0, (th - 1) as f64),
    ];

    let ransac = estimate_homography_ransac(&quad, &dst, 1.5, 64)?;
    let lm = refine_homography_levenberg_marquardt(ransac.matrix, &quad, &dst, 2.5, 16)?;
    let inv_h = invert_matrix3(&lm.refined_homography)?;

    let mut out = GrayBuffer::new(tw, th, 1.0);
    for y in 0..th {
        for x in 0..tw {
            if let Ok(sp) = apply_homography(&inv_h, Point2D::new(x as f64, y as f64)) {
                out.set(x, y, buf.sample_bilinear(sp.x, sp.y, 1.0));
            }
        }
    }

    Ok((
        out,
        AspectRectificationSpec {
            src_quad: quad,
            target_width: tw,
            target_height: th,
            homography_src_to_dst: lm.refined_homography,
            homography_dst_to_src: inv_h,
            round_trip_rms_px: lm.final_rms_px,
        },
    ))
}
