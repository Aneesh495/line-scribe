use std::collections::VecDeque;

use ls_types::{BBox, LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlareSuppressionConfig {
    pub luminance_threshold: f32,
    pub max_gradient_magnitude: f32,
    pub min_region_pixels: usize,
    pub mask_dilation_radius: usize,
    pub inpaint_iterations: usize,
}

impl Default for GlareSuppressionConfig {
    fn default() -> Self {
        Self {
            luminance_threshold: 0.965,
            max_gradient_magnitude: 0.035,
            min_region_pixels: 24,
            mask_dilation_radius: 2,
            inpaint_iterations: 48,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowSurfaceConfig {
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub paper_quantile: f32,
    pub target_paper_level: f32,
    pub ink_protection_slope: f32,
}

impl Default for ShadowSurfaceConfig {
    fn default() -> Self {
        Self {
            grid_cols: 12,
            grid_rows: 16,
            paper_quantile: 0.85,
            target_paper_level: 0.95,
            ink_protection_slope: 0.82,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlareMaskStats {
    pub raw_glare_pixels: usize,
    pub component_count: usize,
    pub dilated_pixels: usize,
    pub glare_fraction: f64,
    pub mean_boundary_residual: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowFlatteningMetrics {
    pub min_estimated_paper: f32,
    pub max_estimated_paper: f32,
    pub background_uniformity_gain: f64,
    pub ink_contrast_preserved: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DogEarDetectionResult {
    pub corner_name: String,
    pub corner_point: Point2D,
    pub fold_legs_px: (f64, f64),
    pub triangle_bbox: BBox,
    pub interior_darkness: f64,
    pub edge_contrast: f64,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IlluminationRepairReport {
    pub glare_stats: GlareMaskStats,
    pub shadow_metrics: ShadowFlatteningMetrics,
    pub detected_dog_ears: Vec<DogEarDetectionResult>,
}

/// Compute central-difference gradient magnitude per pixel for detecting flat washed-out glare zones.
pub fn compute_gradient_magnitude_field(buf: &GrayBuffer) -> Vec<f32> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut grad = vec![0.0f32; w * h];
    if w < 3 || h < 3 {
        return grad;
    }

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let xm = buf.data[y * w + (x - 1)];
            let xp = buf.data[y * w + (x + 1)];
            let ym = buf.data[(y - 1) * w + x];
            let yp = buf.data[(y + 1) * w + x];
            let gx = 0.5 * (xp - xm);
            let gy = 0.5 * (yp - ym);
            grad[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    grad
}

/// Detect contiguous specular-highlight plateaus (saturated high luminance + near-zero local gradient)
/// and dilate by `mask_dilation_radius` pixels to cover fringe halos around shiny paper glare.
pub fn detect_specular_glare_mask(
    buf: &GrayBuffer,
    cfg: &GlareSuppressionConfig,
) -> LsResult<(Vec<bool>, GlareMaskStats)> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w == 0 || h == 0 {
        return Err(LineScribeError::invalid_input(
            "cannot detect glare on an empty buffer",
        ));
    }
    let grad = compute_gradient_magnitude_field(buf);
    let mut candidate = vec![false; w * h];
    for idx in 0..(w * h) {
        if buf.data[idx] >= cfg.luminance_threshold && grad[idx] <= cfg.max_gradient_magnitude {
            candidate[idx] = true;
        }
    }

    // Connected-component BFS to keep only sustained specular glare patches >= min_region_pixels
    let mut visited = vec![false; w * h];
    let mut filtered = vec![false; w * h];
    let mut component_count = 0usize;
    let mut raw_glare_pixels = 0usize;
    let mut queue = VecDeque::new();
    let mut component_pixels = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let start = sy * w + sx;
            if !candidate[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back((sx, sy));
            component_pixels.clear();

            while let Some((cx, cy)) = queue.pop_front() {
                component_pixels.push(cy * w + cx);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let nidx = (ny as usize) * w + (nx as usize);
                        if candidate[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }

            if component_pixels.len() >= cfg.min_region_pixels.max(1) {
                component_count += 1;
                raw_glare_pixels += component_pixels.len();
                for &pidx in &component_pixels {
                    filtered[pidx] = true;
                }
            }
        }
    }

    let r = cfg.mask_dilation_radius as isize;
    let mut dilated = filtered.clone();
    if r > 0 && raw_glare_pixels > 0 {
        for y in 0..h {
            for x in 0..w {
                if !filtered[y * w + x] {
                    continue;
                }
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx * dx + dy * dy > r * r {
                            continue;
                        }
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                            dilated[(ny as usize) * w + (nx as usize)] = true;
                        }
                    }
                }
            }
        }
    }

    let dilated_pixels = dilated.iter().filter(|&&b| b).count();
    let stats = GlareMaskStats {
        raw_glare_pixels,
        component_count,
        dilated_pixels,
        glare_fraction: (dilated_pixels as f64) / ((w * h) as f64),
        mean_boundary_residual: 0.0,
    };
    Ok((dilated, stats))
}

/// Harmonically inpaint pixels inside `mask` using Successive Over-Relaxation (SOR) Laplace solver,
/// pulling natural surrounding paper luminance inward while leaving unmasked pixels untouched.
pub fn inpaint_glare_harmonic(
    buf: &GrayBuffer,
    mask: &[bool],
    iterations: usize,
) -> LsResult<(GrayBuffer, f64)> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if mask.len() != w * h {
        return Err(LineScribeError::invalid_input(
            "glare mask size does not match GrayBuffer dimensions",
        ));
    }

    let mut out = buf.clone();
    let masked_indices: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| if m { Some(i) } else { None })
        .collect();

    if masked_indices.is_empty() {
        return Ok((out, 0.0));
    }

    // Seed masked interiors with mean luminance of immediate unmasked 1-ring boundary
    let mut ring_sum = 0.0f64;
    let mut ring_cnt = 0usize;
    for &idx in &masked_indices {
        let x = idx % w;
        let y = idx / w;
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let nidx = (ny as usize) * w + (nx as usize);
                if !mask[nidx] {
                    ring_sum += buf.data[nidx] as f64;
                    ring_cnt += 1;
                }
            }
        }
    }
    let init_fill = if ring_cnt > 0 {
        (ring_sum / (ring_cnt as f64)) as f32
    } else {
        0.92
    };
    for &idx in &masked_indices {
        out.data[idx] = init_fill;
    }

    // 4-neighbor SOR Laplace updates (omega = 1.65 accelerates convergence on flat holes)
    let omega = 1.65f32;
    let mut last_residual = 0.0f64;
    let n_iters = iterations.max(8);

    for _ in 0..n_iters {
        let mut iter_res = 0.0f64;
        for &idx in &masked_indices {
            let x = idx % w;
            let y = idx / w;
            let mut acc = 0.0f32;
            let mut deg = 0.0f32;
            if x > 0 {
                acc += out.data[idx - 1];
                deg += 1.0;
            }
            if x + 1 < w {
                acc += out.data[idx + 1];
                deg += 1.0;
            }
            if y > 0 {
                acc += out.data[idx - w];
                deg += 1.0;
            }
            if y + 1 < h {
                acc += out.data[idx + w];
                deg += 1.0;
            }
            if deg > 0.0 {
                let target = acc / deg;
                let updated = out.data[idx] + omega * (target - out.data[idx]);
                iter_res += (updated - out.data[idx]).abs() as f64;
                out.data[idx] = updated.clamp(0.0, 1.0);
            }
        }
        last_residual = iter_res / (masked_indices.len() as f64);
    }

    Ok((out, last_residual))
}

/// Estimate smooth 2D paper illumination surface across `grid_rows x grid_cols` cells by sampling
/// the upper quantile (`paper_quantile`, default 0.85) in each block to resist dark foreground ink.
pub fn estimate_local_paper_surface(
    buf: &GrayBuffer,
    grid_cols: usize,
    grid_rows: usize,
    quantile: f32,
) -> LsResult<Vec<Vec<f32>>> {
    let cols = grid_cols.max(2);
    let rows = grid_rows.max(2);
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < cols || h < rows {
        return Err(LineScribeError::invalid_input(
            "image dimensions smaller than requested shadow grid",
        ));
    }

    let q = quantile.clamp(0.5, 0.99);
    let mut surface = vec![vec![0.92f32; cols]; rows];
    let mut scratch = Vec::with_capacity((w / cols + 2) * (h / rows + 2));

    for (gy, row_vec) in surface.iter_mut().enumerate() {
        let y0 = (gy * h) / rows;
        let y1 = (((gy + 1) * h) / rows).max(y0 + 1).min(h);
        for (gx, cell_out) in row_vec.iter_mut().enumerate() {
            let x0 = (gx * w) / cols;
            let x1 = (((gx + 1) * w) / cols).max(x0 + 1).min(w);
            scratch.clear();
            for y in y0..y1 {
                let off = y * w;
                scratch.extend_from_slice(&buf.data[(off + x0)..(off + x1)]);
            }
            if !scratch.is_empty() {
                scratch.sort_by(|a, b| a.total_cmp(b));
                let pos = ((scratch.len() - 1) as f32 * q).round() as usize;
                *cell_out = scratch[pos.min(scratch.len() - 1)].clamp(0.18, 1.0);
            }
        }
    }

    Ok(surface)
}

fn sample_surface_bilinear(surface: &[Vec<f32>], x: usize, y: usize, w: usize, h: usize) -> f32 {
    let rows = surface.len();
    let cols = surface[0].len();
    let fx = ((x as f32 + 0.5) / (w as f32)) * (cols as f32) - 0.5;
    let fy = ((y as f32 + 0.5) / (h as f32)) * (rows as f32) - 0.5;

    let gx0 = fx.floor().clamp(0.0, (cols - 1) as f32) as usize;
    let gy0 = fy.floor().clamp(0.0, (rows - 1) as f32) as usize;
    let gx1 = (gx0 + 1).min(cols - 1);
    let gy1 = (gy0 + 1).min(rows - 1);
    let tx = (fx - (gx0 as f32)).clamp(0.0, 1.0);
    let ty = (fy - (gy0 as f32)).clamp(0.0, 1.0);

    let top = surface[gy0][gx0] * (1.0 - tx) + surface[gy0][gx1] * tx;
    let bot = surface[gy1][gx0] * (1.0 - tx) + surface[gy1][gx1] * tx;
    top * (1.0 - ty) + bot * ty
}

/// Normalize cast shadows and illumination falloff across a handwritten page while attenuating
/// boost on dark ink strokes so thin cursive ascenders/descenders retain sharp local contrast.
pub fn flatten_shadow_field_ink_preserving(
    buf: &GrayBuffer,
    cfg: &ShadowSurfaceConfig,
) -> LsResult<(GrayBuffer, ShadowFlatteningMetrics)> {
    let surface =
        estimate_local_paper_surface(buf, cfg.grid_cols, cfg.grid_rows, cfg.paper_quantile)?;
    let w = buf.width as usize;
    let h = buf.height as usize;

    let mut min_est = 1.0f32;
    let mut max_est = 0.0f32;
    for row in &surface {
        for &v in row {
            min_est = min_est.min(v);
            max_est = max_est.max(v);
        }
    }

    let mut out = GrayBuffer::new(buf.width, buf.height, cfg.target_paper_level);
    let mut raw_bg_vals = Vec::new();
    let mut out_bg_vals = Vec::new();
    let mut raw_ink_vals = Vec::new();
    let mut out_ink_vals = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let orig = buf.data[idx];
            let local_paper = sample_surface_bilinear(&surface, x, y, w, h).max(0.18);
            let normalized = (orig / local_paper) * cfg.target_paper_level;

            // Relative darkness weight avoids amplifying noise inside dense dark ink strokes
            let ink_weight = ((local_paper - orig) / local_paper).clamp(0.0, 1.0);
            let blend = if ink_weight > 0.35 {
                let damped = normalized * cfg.ink_protection_slope
                    + orig * (1.0 - cfg.ink_protection_slope);
                damped.clamp(0.0, 1.0)
            } else {
                normalized.clamp(0.0, 1.0)
            };
            out.data[idx] = blend;

            if ((x + y) & 3) == 0 {
                if ink_weight > 0.35 {
                    raw_ink_vals.push(orig as f64);
                    out_ink_vals.push(blend as f64);
                } else {
                    raw_bg_vals.push(orig as f64);
                    out_bg_vals.push(blend as f64);
                }
            }
        }
    }

    let std_raw = slice_stddev(&raw_bg_vals).max(1e-6);
    let std_out = slice_stddev(&out_bg_vals).max(1e-6);
    let bg_gain = std_raw / std_out;

    let raw_contrast = (slice_mean(&raw_bg_vals) - slice_mean(&raw_ink_vals)).max(1e-5);
    let out_contrast = (slice_mean(&out_bg_vals) - slice_mean(&out_ink_vals)).max(0.0);

    Ok((
        out,
        ShadowFlatteningMetrics {
            min_estimated_paper: min_est,
            max_estimated_paper: max_est,
            background_uniformity_gain: bg_gain,
            ink_contrast_preserved: out_contrast / raw_contrast,
        },
    ))
}

fn slice_mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / (vals.len() as f64)
    }
}

fn slice_stddev(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let m = slice_mean(vals);
    let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (vals.len() as f64);
    var.sqrt()
}

/// Inspect the 4 page corners for folded "dog-ear" triangles or dark lens vignetting corners
/// by scoring right-triangle region intensity differentials across candidate leg lengths.
pub fn detect_corner_dog_ears(
    buf: &GrayBuffer,
    min_edge_contrast: f64,
    max_corner_frac: f64,
) -> Vec<DogEarDetectionResult> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 48 || h < 48 {
        return Vec::new();
    }

    let max_leg = ((w.min(h) as f64) * max_corner_frac.clamp(0.06, 0.35)).round() as usize;
    let step = (max_leg / 6).max(6);
    let mut detections = Vec::new();

    let corners = [
        ("top_left", 0usize, 0usize, 1isize, 1isize),
        ("top_right", w - 1, 0usize, -1isize, 1isize),
        ("bottom_left", 0usize, h - 1, 1isize, -1isize),
        ("bottom_right", w - 1, h - 1, -1isize, -1isize),
    ];

    for (name, ox, oy, sx, sy) in corners {
        let mut best_conf = 0.0f64;
        let mut best_res: Option<DogEarDetectionResult> = None;

        let mut leg = step;
        while leg <= max_leg {
            let mut inner_vals = Vec::new();
            let mut outer_vals = Vec::new();

            for dy in 0..=(leg * 5 / 4) {
                for dx in 0..=(leg * 5 / 4) {
                    let px = ox as isize + (dx as isize) * sx;
                    let py = oy as isize + (dy as isize) * sy;
                    if px < 0 || py < 0 || (px as usize) >= w || (py as usize) >= h {
                        continue;
                    }
                    let v = buf.get(px as u32, py as u32) as f64;
                    if dx + dy <= leg {
                        inner_vals.push(v);
                    } else if dx + dy <= leg + 10 {
                        outer_vals.push(v);
                    }
                }
            }

            if inner_vals.len() >= 12 && outer_vals.len() >= 12 {
                let inner_m = slice_mean(&inner_vals);
                let outer_m = slice_mean(&outer_vals);
                let contrast = outer_m - inner_m;
                if contrast >= min_edge_contrast && contrast > best_conf {
                    best_conf = contrast;
                    let x0 = if sx > 0 { 0.0 } else { (w - leg) as f64 };
                    let y0 = if sy > 0 { 0.0 } else { (h - leg) as f64 };
                    best_res = Some(DogEarDetectionResult {
                        corner_name: name.into(),
                        corner_point: Point2D::new(ox as f64, oy as f64),
                        fold_legs_px: (leg as f64, leg as f64),
                        triangle_bbox: BBox::new(x0, y0, leg as f64, leg as f64),
                        interior_darkness: 1.0 - inner_m,
                        edge_contrast: contrast,
                        confidence: (contrast / 0.5).clamp(0.0, 1.0),
                    });
                }
            }

            leg += step;
        }

        if let Some(det) = best_res {
            detections.push(det);
        }
    }

    detections
}

/// Complete illumination restoration pass: detect + harmonically inpaint glare plateaus,
/// apply ink-preserving background surface flattening, and scan corner folds.
pub fn run_full_illumination_repair(
    buf: &GrayBuffer,
    glare_cfg: &GlareSuppressionConfig,
    shadow_cfg: &ShadowSurfaceConfig,
) -> LsResult<(GrayBuffer, IlluminationRepairReport)> {
    let (mask, mut glare_stats) = detect_specular_glare_mask(buf, glare_cfg)?;
    let (glare_repaired, residual) =
        inpaint_glare_harmonic(buf, &mask, glare_cfg.inpaint_iterations)?;
    glare_stats.mean_boundary_residual = residual;

    let (flattened, shadow_metrics) =
        flatten_shadow_field_ink_preserving(&glare_repaired, shadow_cfg)?;
    let detected_dog_ears = detect_corner_dog_ears(&flattened, 0.22, 0.18);

    Ok((
        flattened,
        IlluminationRepairReport {
            glare_stats,
            shadow_metrics,
            detected_dog_ears,
        },
    ))
}
