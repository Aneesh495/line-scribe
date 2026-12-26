use ls_types::{HomographyMatrix, LineScribeError, LsResult, Point2D, TransformStep};

use crate::image_ops::GrayBuffer;

/// Solve an 8x8 linear system Ax = b via Gaussian elimination with partial pivoting.
fn solve_linear_8x8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> LsResult<[f64; 8]> {
    for col in 0..8 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..8 {
            if a[row][col].abs() > best {
                best = a[row][col].abs();
                pivot = row;
            }
        }
        if best < 1e-12 {
            return Err(LineScribeError::invalid_input(
                "degenerate quad corners: cannot solve perspective homography",
            ));
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..8 {
            let factor = a[row][col] / diag;
            if factor.abs() < 1e-15 {
                continue;
            }
            for k in col..8 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut sum = b[row];
        for k in (row + 1)..8 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Ok(x)
}

/// Compute 3x3 homography mapping 4 source points -> 4 destination points.
pub fn compute_homography(src: [Point2D; 4], dst: [Point2D; 4]) -> LsResult<HomographyMatrix> {
    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];
    for i in 0..4 {
        let sx = src[i].x;
        let sy = src[i].y;
        let dx = dst[i].x;
        let dy = dst[i].y;

        let r0 = 2 * i;
        a[r0] = [sx, sy, 1.0, 0.0, 0.0, 0.0, -dx * sx, -dx * sy];
        b[r0] = dx;

        let r1 = 2 * i + 1;
        a[r1] = [0.0, 0.0, 0.0, sx, sy, 1.0, -dy * sx, -dy * sy];
        b[r1] = dy;
    }
    let h = solve_linear_8x8(a, b)?;
    Ok(HomographyMatrix {
        m: [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
    })
}

/// Estimate page quad corners when a photographed page sits on a darker desk/background
/// or shows strong keystone trapezoid geometry. Returns None if page fills frame cleanly.
pub fn detect_page_quad(buf: &GrayBuffer) -> Option<[Point2D; 4]> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 64 || h < 64 {
        return None;
    }
    // Check border brightness: a phone photo of paper on a desk has darker border pixels.
    let mut border_sum = 0.0f64;
    let mut border_n = 0usize;
    for x in 0..w {
        border_sum += buf.get(x as u32, 1) as f64 + buf.get(x as u32, (h - 2) as u32) as f64;
        border_n += 2;
    }
    for y in 0..h {
        border_sum += buf.get(1, y as u32) as f64 + buf.get((w - 2) as u32, y as u32) as f64;
        border_n += 2;
    }
    let border_mean = border_sum / (border_n.max(1) as f64);
    let mut center_sum = 0.0f64;
    let mut center_n = 0usize;
    for y in (h / 4)..(3 * h / 4) {
        for x in (w / 4)..(3 * w / 4) {
            center_sum += buf.get(x as u32, y as u32) as f64;
            center_n += 1;
        }
    }
    let center_mean = center_sum / (center_n.max(1) as f64);
    // If border isn't significantly darker than paper interior, skip keystone crop.
    if center_mean - border_mean < 0.14 {
        return None;
    }

    let thresh = ((border_mean + center_mean) * 0.52) as f32;
    // Find extremal paper points minimizing/maximizing (x+y) and (x-y).
    let mut tl = (0.0f64, 0.0f64, f64::INFINITY);
    let mut br = (0.0f64, 0.0f64, f64::NEG_INFINITY);
    let mut tr = (0.0f64, 0.0f64, f64::NEG_INFINITY);
    let mut bl = (0.0f64, 0.0f64, f64::INFINITY);
    let mut count = 0usize;

    for y in (2..(h - 2)).step_by(2) {
        for x in (2..(w - 2)).step_by(2) {
            if buf.get(x as u32, y as u32) > thresh {
                let fx = x as f64;
                let fy = y as f64;
                count += 1;
                if fx + fy < tl.2 {
                    tl = (fx, fy, fx + fy);
                }
                if fx + fy > br.2 {
                    br = (fx, fy, fx + fy);
                }
                if fx - fy > tr.2 {
                    tr = (fx, fy, fx - fy);
                }
                if fx - fy < bl.2 {
                    bl = (fx, fy, fx - fy);
                }
            }
        }
    }

    if count < (w * h) / 24 {
        return None;
    }
    let quad = [
        Point2D::new(tl.0, tl.1),
        Point2D::new(tr.0, tr.1),
        Point2D::new(br.0, br.1),
        Point2D::new(bl.0, bl.1),
    ];
    let top_w = quad[0].dist(&quad[1]);
    let bot_w = quad[3].dist(&quad[2]);
    let left_h = quad[0].dist(&quad[3]);
    let right_h = quad[1].dist(&quad[2]);
    if top_w < (w as f64) * 0.25
        || bot_w < (w as f64) * 0.25
        || left_h < (h as f64) * 0.25
        || right_h < (h as f64) * 0.25
    {
        return None;
    }
    // Check if quad is meaningfully oblique compared to full image frame.
    let skew_ratio = (top_w - bot_w).abs() / top_w.max(bot_w);
    let inset_x = quad[0].x.max((w as f64) - quad[1].x);
    if skew_ratio < 0.015 && inset_x < (w as f64) * 0.03 {
        return None;
    }
    Some(quad)
}

/// Rectify a perspective quad to an upright rectangle using bilinear interpolation.
pub fn warp_perspective(
    buf: &GrayBuffer,
    src_quad: [Point2D; 4],
    dst_w: u32,
    dst_h: u32,
) -> LsResult<(GrayBuffer, TransformStep)> {
    let dst_quad = [
        Point2D::new(0.0, 0.0),
        Point2D::new((dst_w - 1) as f64, 0.0),
        Point2D::new((dst_w - 1) as f64, (dst_h - 1) as f64),
        Point2D::new(0.0, (dst_h - 1) as f64),
    ];
    let forward = compute_homography(src_quad, dst_quad)?;
    let inverse = forward.inverse()?;
    let mut out = GrayBuffer::new(dst_w, dst_h, 1.0);
    for y in 0..dst_h {
        for x in 0..dst_w {
            if let Ok(sp) = inverse.apply(Point2D::new(x as f64, y as f64)) {
                out.set(x, y, buf.sample_bilinear(sp.x, sp.y, 1.0));
            }
        }
    }
    Ok((
        out,
        TransformStep::PerspectiveHomography { forward, inverse },
    ))
}
