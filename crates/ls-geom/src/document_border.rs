use ls_types::Point2D;

use crate::image_ops::GrayBuffer;

/// Compute Sobel gradient magnitude `[0, 1]` across a grayscale page.
pub fn sobel_gradient_magnitude(buf: &GrayBuffer) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 3 || h < 3 {
        return GrayBuffer::new(buf.width, buf.height, 0.0);
    }
    let mut out = vec![0.0f32; w * h];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let tl = buf.data[(y - 1) * w + (x - 1)];
            let tc = buf.data[(y - 1) * w + x];
            let tr = buf.data[(y - 1) * w + (x + 1)];
            let ml = buf.data[y * w + (x - 1)];
            let mr = buf.data[y * w + (x + 1)];
            let bl = buf.data[(y + 1) * w + (x - 1)];
            let bc = buf.data[(y + 1) * w + x];
            let br = buf.data[(y + 1) * w + (x + 1)];

            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            out[y * w + x] = (gx * gx + gy * gy).sqrt().clamp(0.0, 1.0);
        }
    }
    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

/// Ramer-Douglas-Peucker polyline simplification for page borders and seam polygons.
pub fn rdp_simplify(points: &[Point2D], epsilon: f64) -> Vec<Point2D> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let first = points[0];
    let last = points[points.len() - 1];
    let mut max_dist = 0.0f64;
    let mut index = 0usize;

    for (i, &p) in points.iter().enumerate().skip(1).take(points.len() - 2) {
        let d = point_line_distance(p, first, last);
        if d > max_dist {
            max_dist = d;
            index = i;
        }
    }

    if max_dist > epsilon {
        let mut left = rdp_simplify(&points[..=index], epsilon);
        let right = rdp_simplify(&points[index..], epsilon);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![first, last]
    }
}

fn point_line_distance(p: Point2D, a: Point2D, b: Point2D) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = dx.hypot(dy);
    if len < 1e-9 {
        return p.dist(&a);
    }
    ((dy * p.x - dx * p.y + b.x * a.y - b.y * a.x).abs()) / len
}

/// Score candidate quadrilateral `[TL, TR, BR, BL]` by interior paper brightness vs exterior gradient.
pub fn score_page_quad_contrast(buf: &GrayBuffer, quad: &[Point2D; 4]) -> f64 {
    let cx = 0.25 * (quad[0].x + quad[1].x + quad[2].x + quad[3].x);
    let cy = 0.25 * (quad[0].y + quad[1].y + quad[2].y + quad[3].y);
    let mut interior = 0.0f64;
    let mut n_in = 0usize;
    for &p in quad {
        let ix = (0.5 * (p.x + cx)).round() as u32;
        let iy = (0.5 * (p.y + cy)).round() as u32;
        interior += buf.get(ix, iy) as f64;
        n_in += 1;
    }
    let mean_in = interior / (n_in.max(1) as f64);
    let aspect = quad[0].dist(&quad[1]) / quad[0].dist(&quad[3]).max(1.0);
    let aspect_score = if (0.35..=2.8).contains(&aspect) { 1.0 } else { 0.3 };
    mean_in * aspect_score
}
