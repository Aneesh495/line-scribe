use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

/// Parametric 2D Coons surface grid mapping regular rectified grid indices `[0..cols-1] x [0..rows-1]`
/// to curved captured coordinates `(src_x, src_y)`, plus Laplacian interior relaxation and piecewise inverse projection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoonsPageMesh {
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub target_width: u32,
    pub target_height: u32,
    /// Flattened `(row * grid_cols + col)` source coordinate control vertices.
    pub vertices: Vec<Point2D>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshQualityAudit {
    pub min_cell_area: f64,
    pub inverted_triangles: usize,
    pub max_round_trip_px: f64,
    pub mean_round_trip_px: f64,
    pub valid: bool,
}

impl CoonsPageMesh {
    /// Construct a discrete Coons patch mesh from top, bottom, left, and right boundary polylines,
    /// then run `smooth_iters` Gauss-Seidel interior harmonic smoothing passes.
    pub fn from_four_boundaries(
        target_width: u32,
        target_height: u32,
        top: &[Point2D],
        bottom: &[Point2D],
        left: &[Point2D],
        right: &[Point2D],
        smooth_iters: usize,
    ) -> LsResult<Self> {
        let cols = top.len();
        let rows = left.len();
        if cols < 3 || rows < 3 || bottom.len() != cols || right.len() != rows {
            return Err(LineScribeError::invalid_input(
                "Coons mesh requires >=3 samples per side with matching opposing edge lengths",
            ));
        }

        let c00 = top[0];
        let c10 = top[cols - 1];
        let c01 = bottom[0];
        let c11 = bottom[cols - 1];

        let mut verts = vec![Point2D::new(0.0, 0.0); rows * cols];
        for r in 0..rows {
            let v = (r as f64) / ((rows - 1) as f64);
            for c in 0..cols {
                let u = (c as f64) / ((cols - 1) as f64);

                let lx = (1.0 - v) * top[c].x + v * bottom[c].x;
                let ly = (1.0 - v) * top[c].y + v * bottom[c].y;
                let rx = (1.0 - u) * left[r].x + u * right[r].x;
                let ry = (1.0 - u) * left[r].y + u * right[r].y;
                let bx = (1.0 - u) * (1.0 - v) * c00.x
                    + u * (1.0 - v) * c10.x
                    + (1.0 - u) * v * c01.x
                    + u * v * c11.x;
                let by = (1.0 - u) * (1.0 - v) * c00.y
                    + u * (1.0 - v) * c10.y
                    + (1.0 - u) * v * c01.y
                    + u * v * c11.y;

                verts[r * cols + c] = Point2D::new(lx + rx - bx, ly + ry - by);
            }
        }

        for _ in 0..smooth_iters {
            for r in 1..rows - 1 {
                for c in 1..cols - 1 {
                    let up = verts[(r - 1) * cols + c];
                    let dn = verts[(r + 1) * cols + c];
                    let lf = verts[r * cols + (c - 1)];
                    let rt = verts[r * cols + (c + 1)];
                    let cur = verts[r * cols + c];
                    let avg_x = 0.25 * (up.x + dn.x + lf.x + rt.x);
                    let avg_y = 0.25 * (up.y + dn.y + lf.y + rt.y);
                    verts[r * cols + c] = Point2D::new(0.5 * cur.x + 0.5 * avg_x, 0.5 * cur.y + 0.5 * avg_y);
                }
            }
        }

        Ok(Self {
            grid_cols: cols,
            grid_rows: rows,
            target_width,
            target_height,
            vertices: verts,
        })
    }

    /// Map target rectified `(u_px, v_px)` into photographed image coordinates `(x, y)`
    /// via bilinear interpolation on the enclosing grid quad.
    pub fn dewarped_to_warped(&self, pt: Point2D) -> Point2D {
        let cell_w = (self.target_width as f64) / ((self.grid_cols - 1) as f64);
        let cell_h = (self.target_height as f64) / ((self.grid_rows - 1) as f64);
        let gx = (pt.x / cell_w).clamp(0.0, (self.grid_cols - 1) as f64 - 1e-6);
        let gy = (pt.y / cell_h).clamp(0.0, (self.grid_rows - 1) as f64 - 1e-6);

        let c0 = gx.floor() as usize;
        let r0 = gy.floor() as usize;
        let c1 = (c0 + 1).min(self.grid_cols - 1);
        let r1 = (r0 + 1).min(self.grid_rows - 1);
        let fx = gx - (c0 as f64);
        let fy = gy - (r0 as f64);

        let p00 = self.vertices[r0 * self.grid_cols + c0];
        let p10 = self.vertices[r0 * self.grid_cols + c1];
        let p01 = self.vertices[r1 * self.grid_cols + c0];
        let p11 = self.vertices[r1 * self.grid_cols + c1];

        let top_x = (1.0 - fx) * p00.x + fx * p10.x;
        let top_y = (1.0 - fx) * p00.y + fx * p10.y;
        let bot_x = (1.0 - fx) * p01.x + fx * p11.x;
        let bot_y = (1.0 - fx) * p01.y + fx * p11.y;

        Point2D::new((1.0 - fy) * top_x + fy * bot_x, (1.0 - fy) * top_y + fy * bot_y)
    }

    /// Invert captured source `(x, y)` back to dewarped `(u_px, v_px)` by barycentric search
    /// across mesh quad triangles (falling back to closest quad cell if slightly outside margin).
    pub fn warped_to_dewarped(&self, src: Point2D) -> LsResult<Point2D> {
        let cell_w = (self.target_width as f64) / ((self.grid_cols - 1) as f64);
        let cell_h = (self.target_height as f64) / ((self.grid_rows - 1) as f64);

        let mut best_dist = f64::INFINITY;
        let mut best_pt = Point2D::new(0.0, 0.0);

        for r in 0..self.grid_rows - 1 {
            for c in 0..self.grid_cols - 1 {
                let p00 = self.vertices[r * self.grid_cols + c];
                let p10 = self.vertices[r * self.grid_cols + c + 1];
                let p01 = self.vertices[(r + 1) * self.grid_cols + c];
                let p11 = self.vertices[(r + 1) * self.grid_cols + c + 1];

                // Test triangle 1: (p00, p10, p11) -> u=(0,1,1), v=(0,0,1)
                if let Some((b0, b1, b2)) = barycentric(src, p00, p10, p11) {
                    if b0 >= -1e-4 && b1 >= -1e-4 && b2 >= -1e-4 {
                        let (u_cell, v_cell) = refine_bilinear_uv(src, p00, p10, p01, p11, b1 + b2, b2);
                        return Ok(Point2D::new(
                            ((c as f64) + u_cell) * cell_w,
                            ((r as f64) + v_cell) * cell_h,
                        ));
                    }
                }
                // Test triangle 2: (p00, p11, p01) -> u=(0,1,0), v=(0,1,1)
                if let Some((b0, b1, b2)) = barycentric(src, p00, p11, p01) {
                    if b0 >= -1e-4 && b1 >= -1e-4 && b2 >= -1e-4 {
                        let (u_cell, v_cell) = refine_bilinear_uv(src, p00, p10, p01, p11, b1, b1 + b2);
                        return Ok(Point2D::new(
                            ((c as f64) + u_cell) * cell_w,
                            ((r as f64) + v_cell) * cell_h,
                        ));
                    }
                }

                let cx = 0.25 * (p00.x + p10.x + p01.x + p11.x);
                let cy = 0.25 * (p00.y + p10.y + p01.y + p11.y);
                let d = (src.x - cx).powi(2) + (src.y - cy).powi(2);
                if d < best_dist {
                    best_dist = d;
                    best_pt = Point2D::new(((c as f64) + 0.5) * cell_w, ((r as f64) + 0.5) * cell_h);
                }
            }
        }
        Ok(best_pt)
    }

    /// Verify non-folded oriented cell triangles and round-trip error across interior samples.
    pub fn audit_quality(&self, tolerance_px: f64) -> MeshQualityAudit {
        let mut min_area = f64::INFINITY;
        let mut inverted = 0usize;

        for r in 0..self.grid_rows - 1 {
            for c in 0..self.grid_cols - 1 {
                let p00 = self.vertices[r * self.grid_cols + c];
                let p10 = self.vertices[r * self.grid_cols + c + 1];
                let p01 = self.vertices[(r + 1) * self.grid_cols + c];
                let p11 = self.vertices[(r + 1) * self.grid_cols + c + 1];
                let a1 = signed_tri_area(p00, p10, p11);
                let a2 = signed_tri_area(p00, p11, p01);
                min_area = min_area.min(a1).min(a2);
                if a1 <= 0.0 {
                    inverted += 1;
                }
                if a2 <= 0.0 {
                    inverted += 1;
                }
            }
        }

        let mut max_rt = 0.0f64;
        let mut sum_rt = 0.0f64;
        let mut count = 0usize;
        for gy in 1..7 {
            for gx in 1..7 {
                let pt = Point2D::new(
                    (gx as f64) * (self.target_width as f64) / 7.0,
                    (gy as f64) * (self.target_height as f64) / 7.0,
                );
                let warped = self.dewarped_to_warped(pt);
                if let Ok(rec) = self.warped_to_dewarped(warped) {
                    let e = pt.dist(&rec);
                    max_rt = max_rt.max(e);
                    sum_rt += e;
                } else {
                    max_rt = f64::INFINITY;
                }
                count += 1;
            }
        }

        let mean_rt = sum_rt / (count.max(1) as f64);
        MeshQualityAudit {
            min_cell_area: min_area,
            inverted_triangles: inverted,
            max_round_trip_px: max_rt,
            mean_round_trip_px: mean_rt,
            valid: inverted == 0 && max_rt <= tolerance_px,
        }
    }

    /// Rectify source image `src` onto clean target canvas `(target_width, target_height)`.
    pub fn dewarp_image(&self, src: &GrayBuffer) -> GrayBuffer {
        let mut out = GrayBuffer::new(self.target_width, self.target_height, 1.0);
        for y in 0..self.target_height {
            for x in 0..self.target_width {
                let s = self.dewarped_to_warped(Point2D::new(x as f64, y as f64));
                out.set(x, y, src.sample_bilinear(s.x, s.y, 1.0));
            }
        }
        out
    }
}

fn signed_tri_area(a: Point2D, b: Point2D, c: Point2D) -> f64 {
    0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
}

fn barycentric(p: Point2D, a: Point2D, b: Point2D, c: Point2D) -> Option<(f64, f64, f64)> {
    let v0x = b.x - a.x;
    let v0y = b.y - a.y;
    let v1x = c.x - a.x;
    let v1y = c.y - a.y;
    let v2x = p.x - a.x;
    let v2y = p.y - a.y;
    let det = v0x * v1y - v1x * v0y;
    if det.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / det;
    let u = (v2x * v1y - v1x * v2y) * inv;
    let v = (v0x * v2y - v2x * v0y) * inv;
    Some((1.0 - u - v, u, v))
}

fn refine_bilinear_uv(
    target: Point2D,
    p00: Point2D,
    p10: Point2D,
    p01: Point2D,
    p11: Point2D,
    mut u: f64,
    mut v: f64,
) -> (f64, f64) {
    for _ in 0..8 {
        let fx = (1.0 - v) * ((1.0 - u) * p00.x + u * p10.x)
            + v * ((1.0 - u) * p01.x + u * p11.x);
        let fy = (1.0 - v) * ((1.0 - u) * p00.y + u * p10.y)
            + v * ((1.0 - u) * p01.y + u * p11.y);
        let rx = target.x - fx;
        let ry = target.y - fy;
        if rx * rx + ry * ry < 1e-12 {
            break;
        }
        let dx_du = (1.0 - v) * (p10.x - p00.x) + v * (p11.x - p01.x);
        let dx_dv = (1.0 - u) * (p01.x - p00.x) + u * (p11.x - p10.x);
        let dy_du = (1.0 - v) * (p10.y - p00.y) + v * (p11.y - p01.y);
        let dy_dv = (1.0 - u) * (p01.y - p00.y) + u * (p11.y - p10.y);
        let det = dx_du * dy_dv - dx_dv * dy_du;
        if det.abs() < 1e-9 {
            break;
        }
        u = (u + (dy_dv * rx - dx_dv * ry) / det).clamp(-0.05, 1.05);
        v = (v + (-dy_du * rx + dx_du * ry) / det).clamp(-0.05, 1.05);
    }
    (u, v)
}
