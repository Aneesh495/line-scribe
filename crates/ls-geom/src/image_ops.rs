use image::{DynamicImage, GrayImage, Luma};
use ls_types::{ErrorCode, LineScribeError, LsResult, ResourceBounds};
use std::path::Path;

/// Floating-point grayscale image buffer where 0.0 = black ink, 1.0 = white paper.
#[derive(Debug, Clone)]
pub struct GrayBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl GrayBuffer {
    pub fn new(width: u32, height: u32, fill: f32) -> Self {
        Self {
            width,
            height,
            data: vec![fill; (width as usize) * (height as usize)],
        }
    }

    pub fn from_vec(width: u32, height: u32, data: Vec<f32>) -> LsResult<Self> {
        let expected = (width as usize) * (height as usize);
        if data.len() != expected {
            return Err(LineScribeError::invalid_input(format!(
                "gray buffer length {} does not match {}x{}",
                data.len(),
                width,
                height
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> f32 {
        if x < self.width && y < self.height {
            self.data[(y as usize) * (self.width as usize) + (x as usize)]
        } else {
            1.0
        }
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, val: f32) {
        if x < self.width && y < self.height {
            self.data[(y as usize) * (self.width as usize) + (x as usize)] = val;
        }
    }

    /// Bilinear sampling with clamped/white paper border outside bounds.
    pub fn sample_bilinear(&self, x: f64, y: f64, default_val: f32) -> f32 {
        if x < 0.0 || y < 0.0 || x >= (self.width as f64) - 1.0 || y >= (self.height as f64) - 1.0 {
            if x >= -0.5
                && y >= -0.5
                && x <= (self.width as f64) - 0.5
                && y <= (self.height as f64) - 0.5
            {
                let cx = x.clamp(0.0, (self.width.saturating_sub(1)) as f64).round() as u32;
                let cy = y.clamp(0.0, (self.height.saturating_sub(1)) as f64).round() as u32;
                return self.get(cx, cy);
            }
            return default_val;
        }
        let x0 = x.floor() as u32;
        let y0 = y.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = (x - x0 as f64) as f32;
        let fy = (y - y0 as f64) as f32;

        let v00 = self.get(x0, y0);
        let v10 = self.get(x1, y0);
        let v01 = self.get(x0, y1);
        let v11 = self.get(x1, y1);
        let top = v00 * (1.0 - fx) + v10 * fx;
        let bot = v01 * (1.0 - fx) + v11 * fx;
        top * (1.0 - fy) + bot * fy
    }

    pub fn from_dynamic_image(img: &DynamicImage, bounds: &ResourceBounds) -> LsResult<Self> {
        let w = img.width();
        let h = img.height();
        if w == 0 || h == 0 {
            return Err(LineScribeError::invalid_input("empty image"));
        }
        if w > bounds.max_image_width {
            return Err(LineScribeError::ResourceBoundExceeded {
                code: ErrorCode::ResourceBoundExceeded,
                resource: "image_width".into(),
                observed: w as u64,
                limit: bounds.max_image_width as u64,
            });
        }
        if h > bounds.max_image_height {
            return Err(LineScribeError::ResourceBoundExceeded {
                code: ErrorCode::ResourceBoundExceeded,
                resource: "image_height".into(),
                observed: h as u64,
                limit: bounds.max_image_height as u64,
            });
        }
        let luma = img.to_luma8();
        let data = luma
            .as_raw()
            .iter()
            .map(|&v| (v as f32) / 255.0)
            .collect();
        Ok(Self {
            width: w,
            height: h,
            data,
        })
    }

    pub fn to_gray_image(&self) -> GrayImage {
        let mut out = GrayImage::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let v = (self.get(x, y).clamp(0.0, 1.0) * 255.0).round() as u8;
                out.put_pixel(x, y, Luma([v]));
            }
        }
        out
    }

    pub fn crop(&self, x: u32, y: u32, w: u32, h: u32) -> Self {
        let cw = w.max(1);
        let ch = h.max(1);
        let mut out = Self::new(cw, ch, 1.0);
        for dy in 0..ch {
            for dx in 0..cw {
                let sx = (x + dx).min(self.width.saturating_sub(1));
                let sy = (y + dy).min(self.height.saturating_sub(1));
                out.set(dx, dy, self.get(sx, sy));
            }
        }
        out
    }

    /// Resize bilinearly to target dimensions.
    pub fn resize_bilinear(&self, target_w: u32, target_h: u32) -> Self {
        let tw = target_w.max(1);
        let th = target_h.max(1);
        let mut out = Self::new(tw, th, 1.0);
        let sx_scale = (self.width as f64) / (tw as f64);
        let sy_scale = (self.height as f64) / (th as f64);
        for y in 0..th {
            let sy = ((y as f64) + 0.5) * sy_scale - 0.5;
            for x in 0..tw {
                let sx = ((x as f64) + 0.5) * sx_scale - 0.5;
                out.set(x, y, self.sample_bilinear(sx, sy, 1.0));
            }
        }
        out
    }
}

pub fn load_gray_file(path: &Path, bounds: &ResourceBounds) -> LsResult<(GrayBuffer, Vec<u8>)> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > bounds.max_image_bytes {
        return Err(LineScribeError::ResourceBoundExceeded {
            code: ErrorCode::ResourceBoundExceeded,
            resource: "image_bytes".into(),
            observed: meta.len(),
            limit: bounds.max_image_bytes,
        });
    }
    let raw_bytes = std::fs::read(path)?;
    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| LineScribeError::invalid_input(format!("failed to decode image {}: {}", path.display(), e)))?;
    let gray = GrayBuffer::from_dynamic_image(&img, bounds)?;
    Ok((gray, raw_bytes))
}

/// Separable box-filter mean of radius r using prefix sums (O(W * H)).
pub fn box_blur(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w == 0 || h == 0 || radius == 0 {
        return buf.clone();
    }
    let r = radius.min(w.max(h));
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &buf.data[y * w..(y + 1) * w];
        let mut prefix = vec![0.0f64; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + row[x] as f64;
        }
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            horiz[y * w + x] = ((prefix[x1] - prefix[x0]) / ((x1 - x0) as f64)) as f32;
        }
    }

    let mut out = vec![0.0f32; w * h];
    let mut col_prefix = vec![0.0f64; h + 1];
    for x in 0..w {
        col_prefix[0] = 0.0;
        for y in 0..h {
            col_prefix[y + 1] = col_prefix[y] + horiz[y * w + x] as f64;
        }
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r + 1).min(h);
            out[y * w + x] = ((col_prefix[y1] - col_prefix[y0]) / ((y1 - y0) as f64)) as f32;
        }
    }
    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

/// Remove uneven lighting, shadows, and paper yellowing while boosting faded ink contrast.
/// Returns (normalized_gray, faded_paper_score in [0, 1]).
pub fn normalize_illumination_and_contrast(buf: &GrayBuffer) -> (GrayBuffer, f32) {
    let radius = ((buf.width.min(buf.height) as usize) / 22).clamp(15, 65);
    // Estimate local bright paper background via local max-smoothed field.
    let bg = box_blur(buf, radius);
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut ratios = Vec::with_capacity(w * h);
    let mut dark_deltas = Vec::new();
    for i in 0..w * h {
        let local_bg = bg.data[i].max(0.14);
        let ratio = (buf.data[i] / local_bg).clamp(0.0, 1.15);
        ratios.push(ratio);
        if ratio < 0.88 {
            dark_deltas.push(1.0 - ratio);
        }
    }
    // Stretch contrast gently when paper/ink contrast is weak (faded paper).
    let mean_ink_strength = if dark_deltas.is_empty() {
        0.5
    } else {
        dark_deltas.iter().sum::<f32>() / (dark_deltas.len() as f32)
    };
    let faded_score = (1.0 - (mean_ink_strength / 0.55).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let gain = if faded_score > 0.35 {
        1.0 + faded_score * 1.15
    } else {
        1.05
    };
    let out_data: Vec<f32> = ratios
        .into_iter()
        .map(|r| {
            let centered = 1.0 - (1.0 - r.min(1.0)) * gain;
            centered.clamp(0.0, 1.0)
        })
        .collect();
    (
        GrayBuffer {
            width: buf.width,
            height: buf.height,
            data: out_data,
        },
        faded_score,
    )
}

/// Integral-image Sauvola adaptive binarization returning binary buffer (0.0 = ink, 1.0 = paper).
pub fn sauvola_binarize(buf: &GrayBuffer, window_radius: usize, k: f32) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut sum = vec![0.0f64; (w + 1) * (h + 1)];
    let mut sum_sq = vec![0.0f64; (w + 1) * (h + 1)];

    for y in 0..h {
        let mut row_s = 0.0f64;
        let mut row_sq = 0.0f64;
        for x in 0..w {
            let v = buf.data[y * w + x] as f64;
            row_s += v;
            row_sq += v * v;
            let idx = (y + 1) * (w + 1) + (x + 1);
            sum[idx] = sum[y * (w + 1) + (x + 1)] + row_s;
            sum_sq[idx] = sum_sq[y * (w + 1) + (x + 1)] + row_sq;
        }
    }

    let r = window_radius.max(3);
    let mut out = vec![1.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let stride = w + 1;
            let s = sum[y1 * stride + x1] - sum[y0 * stride + x1] - sum[y1 * stride + x0] + sum[y0 * stride + x0];
            let sq = sum_sq[y1 * stride + x1]
                - sum_sq[y0 * stride + x1]
                - sum_sq[y1 * stride + x0]
                + sum_sq[y0 * stride + x0];
            let mean = s / area;
            let var = (sq / area - mean * mean).max(0.0);
            let std = var.sqrt();
            let thresh = mean * (1.0 + (k as f64) * ((std / 0.5) - 1.0));
            let val = buf.data[y * w + x] as f64;
            out[y * w + x] = if val < thresh && val < 0.88 { 0.0 } else { 1.0 };
        }
    }
    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

/// Detect and softly suppress periodic ruled notebook lines without erasing crossing pen strokes.
pub fn suppress_ruled_lines(buf: &GrayBuffer) -> (GrayBuffer, bool) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 32 || h < 32 {
        return (buf.clone(), false);
    }
    let mut out = buf.clone();
    let mut ruled_rows = Vec::new();
    for y in 1..h - 1 {
        let mut line_pixels = 0usize;
        for x in 0..w {
            let v = buf.data[y * w + x];
            let above = buf.data[(y - 1) * w + x];
            let below = buf.data[(y + 1) * w + x];
            // A ruled line pixel is darker than its vertical neighbors by at least 0.06,
            // and typically lighter than bold pen ink or continuous across >60% of the row.
            if v < 0.86 && (above - v > 0.05) && (below - v > 0.05) {
                line_pixels += 1;
            }
        }
        if (line_pixels as f32) / (w as f32) > 0.52 {
            ruled_rows.push(y);
        }
    }

    let detected = ruled_rows.len() >= 3;
    if !detected {
        return (out, false);
    }

    for &y in &ruled_rows {
        for x in 0..w {
            let v = buf.data[y * w + x];
            let above = buf.data[(y - 1) * w + x];
            let below = buf.data[(y + 1) * w + x];
            // Only suppress if there is no vertical stroke crossing at x.
            if above > 0.72 && below > 0.72 && v > 0.25 {
                out.data[y * w + x] = (above + below) * 0.5;
            }
        }
    }
    (out, true)
}
