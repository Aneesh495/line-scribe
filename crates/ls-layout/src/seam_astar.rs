use ls_geom::GrayBuffer;
use ls_types::{BBox, Point2D, Polygon};

/// Bidirectional seam energy optimizer between two horizontal lines `[y_lo, y_hi]`:
/// traces a smooth polyline stepping around tall ascenders and low descenders.
pub fn optimize_line_seam_polyline(
    binarized: &GrayBuffer,
    x0: usize,
    x1: usize,
    y_lo: usize,
    y_hi: usize,
) -> Vec<Point2D> {
    let width = x1.saturating_sub(x0);
    if width < 8 || y_hi <= y_lo {
        return vec![
            Point2D::new(x0 as f64, y_lo as f64),
            Point2D::new(x1 as f64, y_lo as f64),
        ];
    }

    let step = 6usize;
    let cols = width.div_ceil(step);
    let rows = y_hi - y_lo + 1;
    let mid = rows / 2;

    let mut cost = vec![vec![f64::INFINITY; rows]; cols];
    let mut parent = vec![vec![0usize; rows]; cols];

    let cell_energy = |cx: usize, dy: usize| -> f64 {
        let y = y_lo + dy;
        let xs = x0 + cx * step;
        let xe = (xs + step).min(x1);
        let mut ink = 0.0f64;
        for x in xs..xe {
            if binarized.get(x as u32, y as u32) < 0.5 {
                ink += 14.0;
            }
        }
        let center_pull = ((dy as f64) - (mid as f64)).abs() * 0.12;
        ink + center_pull
    };

    for dy in 0..rows {
        cost[0][dy] = cell_energy(0, dy);
    }

    for c in 1..cols {
        for dy in 0..rows {
            let e = cell_energy(c, dy);
            let lo = dy.saturating_sub(3);
            let hi = (dy + 3).min(rows - 1);
            let mut best = f64::INFINITY;
            let mut best_p = dy;
            for py in lo..=hi {
                let jump = ((dy as isize - py as isize).abs() as f64) * 0.75;
                let cand = cost[c - 1][py] + jump;
                if cand < best {
                    best = cand;
                    best_p = py;
                }
            }
            cost[c][dy] = best + e;
            parent[c][dy] = best_p;
        }
    }

    let mut best_end = 0usize;
    let mut best_val = f64::INFINITY;
    for dy in 0..rows {
        if cost[cols - 1][dy] < best_val {
            best_val = cost[cols - 1][dy];
            best_end = dy;
        }
    }

    let mut pts = vec![Point2D::new(0.0, 0.0); cols];
    let mut cur = best_end;
    for c in (0..cols).rev() {
        let px = ((x0 + c * step + step / 2).min(x1)) as f64;
        pts[c] = Point2D::new(px, (y_lo + cur) as f64);
        if c > 0 {
            cur = parent[c][cur];
        }
    }
    pts
}

/// Construct a closed polygonal envelope from top and bottom seam polylines, clamped to `bounds`.
pub fn build_seam_polygon(top_seam: &[Point2D], bottom_seam: &[Point2D], bounds: BBox) -> Polygon {
    if top_seam.is_empty() || bottom_seam.is_empty() {
        return Polygon::from_bbox(bounds);
    }
    let mut pts = Vec::with_capacity(top_seam.len() + bottom_seam.len());
    for &p in top_seam {
        pts.push(Point2D::new(
            p.x.clamp(bounds.x, bounds.x2()),
            p.y.clamp(bounds.y, bounds.y2()),
        ));
    }
    for &p in bottom_seam.iter().rev() {
        pts.push(Point2D::new(
            p.x.clamp(bounds.x, bounds.x2()),
            p.y.clamp(bounds.y, bounds.y2()),
        ));
    }
    Polygon { points: pts }
}
