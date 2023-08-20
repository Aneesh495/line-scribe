use ls_geom::GrayBuffer;
use ls_types::LineSegment;

#[derive(Debug, Clone)]
pub struct BaselineProfile {
    pub line_id: String,
    pub slope: f64,
    pub intercept_y: f64,
    pub ascender_ratio: f64,
    pub descender_ratio: f64,
}

/// Fit a robust trimmed-mean linear baseline across horizontal slices of a segmented line,
/// and return shear-deslanted grayscale crop for cursive normalization.
pub fn fit_line_baseline(binarized: &GrayBuffer, seg: &LineSegment) -> BaselineProfile {
    let x0 = (seg.dewarped_bbox.x.max(0.0) as usize).min(binarized.width as usize);
    let x1 = (seg.dewarped_bbox.x2().ceil() as usize).min(binarized.width as usize);
    let y0 = (seg.dewarped_bbox.y.max(0.0) as usize).min(binarized.height as usize);
    let y1 = (seg.dewarped_bbox.y2().ceil() as usize).min(binarized.height as usize);

    let lw = x1.saturating_sub(x0);
    if lw < 16 || y1 <= y0 + 4 {
        return BaselineProfile {
            line_id: seg.id.clone(),
            slope: 0.0,
            intercept_y: seg.baseline_y,
            ascender_ratio: 0.25,
            descender_ratio: 0.20,
        };
    }

    let buckets = 8usize;
    let bw = (lw / buckets).max(4);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for b in 0..buckets {
        let xs = x0 + b * bw;
        let xe = (xs + bw).min(x1);
        let mut ys = Vec::new();
        for y in y0..y1 {
            for x in xs..xe {
                if binarized.get(x as u32, y as u32) < 0.5 {
                    ys.push(y as f64);
                }
            }
        }
        if ys.len() >= 4 {
            ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            // 75th percentile approximates baseline bottom of x-height body
            let p75 = ys[(ys.len() * 3) / 4];
            pts.push((((xs + xe) as f64) * 0.5, p75));
        }
    }

    let (slope, intercept) = if pts.len() >= 3 {
        let mx = pts.iter().map(|p| p.0).sum::<f64>() / (pts.len() as f64);
        let my = pts.iter().map(|p| p.1).sum::<f64>() / (pts.len() as f64);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for &(px, py) in &pts {
            num += (px - mx) * (py - my);
            den += (px - mx) * (px - mx);
        }
        let s = if den > 1e-6 { (num / den).clamp(-0.2, 0.2) } else { 0.0 };
        (s, my - s * mx)
    } else {
        (0.0, seg.baseline_y)
    };

    let h = seg.dewarped_bbox.height.max(1.0);
    BaselineProfile {
        line_id: seg.id.clone(),
        slope,
        intercept_y: intercept,
        ascender_ratio: ((seg.baseline_y - seg.ascender_y) / h).clamp(0.0, 1.0),
        descender_ratio: ((seg.descender_y - seg.baseline_y) / h).clamp(0.0, 1.0),
    }
}

/// Apply horizontal shear normalization (`x_src = x + (y - y_mid) * tan(slant_rad)`)
/// to upright slanted cursive crops before inspection or downstream normalization.
pub fn deslant_crop(crop: &GrayBuffer, slant_deg: f32) -> GrayBuffer {
    if slant_deg.abs() < 2.0 {
        return crop.clone();
    }
    let tan_s = (slant_deg.clamp(-35.0, 35.0) as f64).to_radians().tan();
    let y_mid = (crop.height as f64) * 0.5;
    let mut out = GrayBuffer::new(crop.width, crop.height, 1.0);
    for y in 0..crop.height {
        let dx = ((y as f64) - y_mid) * tan_s;
        for x in 0..crop.width {
            out.set(x, y, crop.sample_bilinear((x as f64) + dx, y as f64, 1.0));
        }
    }
    out
}
