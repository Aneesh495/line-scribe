use ls_geom::GrayBuffer;
use ls_types::{BBox, ExclusionMask, LineSegment, Polygon, Point2D, TransformChain};

use crate::columns::is_excluded;

/// Compute Viterbi minimum-energy horizontal seam separating two consecutive lines between y_lo and y_hi.
fn viterbi_seam(binarized: &GrayBuffer, x0: usize, x1: usize, y_lo: usize, y_hi: usize) -> Vec<f64> {
    let width = x1.saturating_sub(x0);
    if width == 0 || y_hi <= y_lo {
        return vec![y_lo as f64; width.max(1)];
    }
    let height = y_hi - y_lo + 1;
    let mid = height / 2;

    // Sample in horizontal blocks of 4 px for speed and smoothness, then interpolate.
    let step = 4usize;
    let cols = width.div_ceil(step);
    let mut dp = vec![vec![f64::INFINITY; height]; cols];
    let mut back = vec![vec![0usize; height]; cols];

    let col_cost = |cx: usize, dy: usize| -> f64 {
        let y = y_lo + dy;
        let x_start = x0 + cx * step;
        let x_end = (x_start + step).min(x1);
        let mut ink = 0.0f64;
        for x in x_start..x_end {
            if binarized.get(x as u32, y as u32) < 0.5 {
                ink += 10.0;
            }
        }
        let center_bias = ((dy as f64) - (mid as f64)).abs() * 0.08;
        ink + center_bias
    };

    for dy in 0..height {
        dp[0][dy] = col_cost(0, dy);
    }

    for c in 1..cols {
        for dy in 0..height {
            let cost_here = col_cost(c, dy);
            let prev_lo = dy.saturating_sub(2);
            let prev_hi = (dy + 2).min(height - 1);
            let mut best_prev = f64::INFINITY;
            let mut best_p = dy;
            for py in prev_lo..=prev_hi {
                let pen = ((dy as isize - py as isize).abs() as f64) * 0.65;
                let cand = dp[c - 1][py] + pen;
                if cand < best_prev {
                    best_prev = cand;
                    best_p = py;
                }
            }
            dp[c][dy] = best_prev + cost_here;
            back[c][dy] = best_p;
        }
    }

    let mut best_last = 0usize;
    let mut best_val = f64::INFINITY;
    for dy in 0..height {
        if dp[cols - 1][dy] < best_val {
            best_val = dp[cols - 1][dy];
            best_last = dy;
        }
    }

    let mut coarse = vec![0.0f64; cols];
    let mut cur = best_last;
    for c in (0..cols).rev() {
        coarse[c] = (y_lo + cur) as f64;
        if c > 0 {
            cur = back[c][cur];
        }
    }

    let mut seam = Vec::with_capacity(width);
    for dx in 0..width {
        let c = (dx / step).min(cols - 1);
        seam.push(coarse[c]);
    }
    seam
}

/// Estimate dominant cursive/handwriting slant angle in degrees using ink-edge directional differences.
fn estimate_line_slant_deg(binarized: &GrayBuffer, bbox: BBox) -> f32 {
    let x0 = (bbox.x.max(0.0) as usize).min(binarized.width as usize);
    let y0 = (bbox.y.max(0.0) as usize).min(binarized.height as usize);
    let x1 = (bbox.x2().ceil() as usize).min(binarized.width as usize);
    let y1 = (bbox.y2().ceil() as usize).min(binarized.height as usize);

    let mut sum_dx = 0.0f64;
    let mut sum_dy = 0.0f64;
    for y in y0..y1.saturating_sub(2) {
        for x in (x0 + 1)..x1.saturating_sub(1) {
            if binarized.get(x as u32, y as u32) < 0.5 {
                if binarized.get((x + 1) as u32, (y + 1) as u32) < 0.5 {
                    sum_dx += 1.0;
                    sum_dy += 1.0;
                }
                if binarized.get((x - 1) as u32, (y + 1) as u32) < 0.5 {
                    sum_dx -= 1.0;
                    sum_dy += 1.0;
                }
            }
        }
    }
    if sum_dy < 10.0 {
        0.0
    } else {
        (sum_dx / sum_dy).atan().to_degrees().clamp(-35.0, 35.0) as f32
    }
}

/// Segment all text lines inside a column or margin region using smoothed horizontal projections
/// and Viterbi seam carving, projecting polygons back to original photo coordinates.
pub fn segment_lines_in_region(
    region_id: &str,
    is_margin_annotation: bool,
    region_bbox: BBox,
    binarized: &GrayBuffer,
    gray: &GrayBuffer,
    masks: &[ExclusionMask],
    chain: &TransformChain,
    starting_order: usize,
) -> Vec<LineSegment> {
    let x0 = (region_bbox.x.floor().max(0.0) as usize).min(binarized.width as usize);
    let y0 = (region_bbox.y.floor().max(0.0) as usize).min(binarized.height as usize);
    let x1 = (region_bbox.x2().ceil() as usize).min(binarized.width as usize);
    let y1 = (region_bbox.y2().ceil() as usize).min(binarized.height as usize);

    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return Vec::new();
    }

    let rh = y1 - y0;
    let mut h_proj = vec![0usize; rh];
    for dy in 0..rh {
        let y = y0 + dy;
        let mut cnt = 0usize;
        for x in x0..x1 {
            if binarized.get(x as u32, y as u32) < 0.5 && !is_excluded(x as f64, y as f64, masks) {
                cnt += 1;
            }
        }
        h_proj[dy] = cnt;
    }

    // Smooth horizontal projection
    let mut smooth = vec![0.0f64; rh];
    for dy in 0..rh {
        let a = dy.saturating_sub(2);
        let b = (dy + 3).min(rh);
        let s: usize = h_proj[a..b].iter().sum();
        smooth[dy] = (s as f64) / ((b - a) as f64);
    }

    let max_h = smooth.iter().copied().fold(0.0f64, f64::max);
    if max_h < 2.0 {
        return Vec::new();
    }
    let thresh = (max_h * 0.08).max(1.2);

    // Find vertical line bands
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut in_band = false;
    let mut b_start = 0usize;
    let mut gap = 0usize;
    let min_gap = 4usize;

    for dy in 0..rh {
        if smooth[dy] >= thresh {
            if !in_band {
                in_band = true;
                b_start = dy;
            }
            gap = 0;
        } else if in_band {
            gap += 1;
            if gap >= min_gap {
                let b_end = dy + 1 - gap;
                if b_end > b_start + 5 {
                    bands.push((y0 + b_start, y0 + b_end));
                }
                in_band = false;
                gap = 0;
            }
        }
    }
    if in_band {
        let b_end = rh.saturating_sub(gap);
        if b_end > b_start + 5 {
            bands.push((y0 + b_start, y0 + b_end));
        }
    }

    // Split merged tall bands if one band is >1.9x the median band height.
    if bands.len() >= 2 {
        let mut heights: Vec<usize> = bands.iter().map(|(a, b)| b - a).collect();
        heights.sort_unstable();
        let median_h = heights[heights.len() / 2].max(16);
        let mut refined = Vec::with_capacity(bands.len());
        for (a, b) in bands {
            let bh = b - a;
            if bh > (median_h * 19) / 10 && bh >= 32 {
                // Find lowest projection valley inside the middle [30%, 70%] of the merged band.
                let mid_lo = (a - y0) + (bh * 3) / 10;
                let mid_hi = (a - y0) + (bh * 7) / 10;
                let mut best_y = (a + b) / 2;
                let mut best_val = f64::INFINITY;
                for dy in mid_lo..mid_hi.min(rh) {
                    if smooth[dy] < best_val {
                        best_val = smooth[dy];
                        best_y = y0 + dy;
                    }
                }
                refined.push((a, best_y));
                refined.push((best_y, b));
            } else {
                refined.push((a, b));
            }
        }
        bands = refined;
    }

    let mut segments = Vec::new();
    for (idx, &(by0, by1)) in bands.iter().enumerate() {
        let top_lo = if idx == 0 {
            by0.saturating_sub(6).max(y0)
        } else {
            (bands[idx - 1].1 + by0) / 2
        };
        let bot_hi = if idx + 1 == bands.len() {
            (by1 + 6).min(y1 - 1)
        } else {
            (by1 + bands[idx + 1].0) / 2
        };

        let seam_top = if idx == 0 {
            vec![top_lo as f64; x1 - x0]
        } else {
            viterbi_seam(binarized, x0, x1, bands[idx - 1].1.min(by0), by0.max(top_lo))
        };
        let seam_bottom = if idx + 1 == bands.len() {
            vec![bot_hi as f64; x1 - x0]
        } else {
            viterbi_seam(binarized, x0, x1, by1.min(bot_hi), bands[idx + 1].0.max(by1))
        };

        // Compute tight horizontal ink bounds within [by0, by1]
        let mut lx0 = x1;
        let mut lx1 = x0;
        let mut ink_count = 0usize;
        let mut ink_sum = 0.0f64;
        let mut bg_sum = 0.0f64;
        let mut bg_count = 0usize;
        let mut y_ink_sum = 0.0f64;
        let mut y_ink_sq = 0.0f64;

        for y in by0..by1 {
            for x in x0..x1 {
                let g = gray.get(x as u32, y as u32) as f64;
                if binarized.get(x as u32, y as u32) < 0.5 && !is_excluded(x as f64, y as f64, masks) {
                    lx0 = lx0.min(x);
                    lx1 = lx1.max(x + 1);
                    ink_count += 1;
                    ink_sum += g;
                    y_ink_sum += y as f64;
                    y_ink_sq += (y as f64) * (y as f64);
                } else {
                    bg_sum += g;
                    bg_count += 1;
                }
            }
        }
        if ink_count < 12 || lx1 <= lx0 + 4 {
            continue;
        }

        let pad_x = 5.0;
        let pad_y = 3.0;
        let dewarped_bbox = BBox::new(
            (lx0 as f64 - pad_x).max(0.0),
            (by0 as f64 - pad_y).max(0.0),
            ((lx1 - lx0) as f64 + 2.0 * pad_x).min((binarized.width as f64) - (lx0 as f64 - pad_x).max(0.0)),
            ((by1 - by0) as f64 + 2.0 * pad_y).min((binarized.height as f64) - (by0 as f64 - pad_y).max(0.0)),
        );
        if !dewarped_bbox.is_valid() {
            continue;
        }

        // Build polygonal contour from top/bottom seams cropped to [lx0, lx1]
        let s_off = lx0.saturating_sub(x0);
        let s_end = (lx1.saturating_sub(x0)).min(seam_top.len());
        let mut poly_pts = Vec::new();
        if s_end > s_off {
            let step = ((s_end - s_off) / 8).max(1);
            for k in (s_off..s_end).step_by(step) {
                poly_pts.push(Point2D::new((x0 + k) as f64, seam_top[k]));
            }
            for k in (s_off..s_end).step_by(step).rev() {
                poly_pts.push(Point2D::new((x0 + k) as f64, seam_bottom[k]));
            }
        }
        let dewarped_poly = if poly_pts.len() >= 4 {
            Polygon { points: poly_pts }
        } else {
            Polygon::from_bbox(dewarped_bbox)
        };
        let original_polygon = chain
            .inverse_polygon(&dewarped_poly)
            .unwrap_or_else(|_| dewarped_poly.clone());
        let (_, original_bbox) = chain
            .inverse_bbox_to_polygon_and_bbox(dewarped_bbox)
            .unwrap_or_else(|_| (original_polygon.clone(), dewarped_bbox));

        let y_mean = y_ink_sum / (ink_count as f64);
        let y_std = ((y_ink_sq / (ink_count as f64)) - y_mean * y_mean).max(4.0).sqrt();
        let baseline_y = y_mean + y_std * 0.65;
        let x_height_px = (y_std * 1.9).clamp(6.0, dewarped_bbox.height);
        let ascender_y = (baseline_y - x_height_px * 1.45).max(dewarped_bbox.y);
        let descender_y = (baseline_y + x_height_px * 0.45).min(dewarped_bbox.y2());

        let mean_ink = ink_sum / (ink_count as f64);
        let mean_bg = if bg_count > 0 { bg_sum / (bg_count as f64) } else { 0.95 };
        let contrast_score = (mean_bg - mean_ink).clamp(0.0, 1.0) as f32;
        let slant_deg = estimate_line_slant_deg(binarized, dewarped_bbox);
        let difficulty_score = ((1.0 - contrast_score) * 0.6 + (slant_deg.abs() / 35.0) * 0.4).clamp(0.0, 1.0);

        segments.push(LineSegment {
            id: format!("{}-line-{}", region_id, segments.len() + 1),
            column_id: region_id.to_string(),
            reading_order: starting_order + segments.len(),
            is_margin_annotation,
            is_difficult_hand: difficulty_score > 0.45,
            excluded: false,
            baseline_y,
            x_height_px,
            ascender_y,
            descender_y,
            dewarped_bbox,
            original_bbox,
            original_polygon,
            seam_top,
            seam_bottom,
            contrast_score,
            slant_deg,
            difficulty_score,
        });
    }

    segments
}
