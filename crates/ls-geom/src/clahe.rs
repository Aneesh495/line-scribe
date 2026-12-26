use crate::image_ops::GrayBuffer;

/// Tile-based Contrast Limited Adaptive Histogram Equalization (CLAHE) tuned for faded
/// pencil or aged ink manuscripts. Enhances local stroke contrast without amplifying noise.
pub fn clahe_enhance_faded(buf: &GrayBuffer, grid_x: usize, grid_y: usize, clip_limit: f32) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let gx = grid_x.clamp(2, 16);
    let gy = grid_y.clamp(2, 16);
    if w < gx * 4 || h < gy * 4 {
        return buf.clone();
    }

    let tile_w = w / gx;
    let tile_h = h / gy;
    let bins = 64usize;
    let mut cdfs = vec![vec![0.0f32; bins]; gx * gy];

    for ty in 0..gy {
        let y0 = ty * tile_h;
        let y1 = if ty + 1 == gy { h } else { (ty + 1) * tile_h };
        for tx in 0..gx {
            let x0 = tx * tile_w;
            let x1 = if tx + 1 == gx { w } else { (tx + 1) * tile_w };
            let area = ((x1 - x0) * (y1 - y0)).max(1) as f32;
            let mut hist = vec![0.0f32; bins];
            for y in y0..y1 {
                for x in x0..x1 {
                    let b = ((buf.data[y * w + x].clamp(0.0, 0.9999)) * (bins as f32)) as usize;
                    hist[b] += 1.0;
                }
            }
            // Clip histogram counts and redistribute excess uniformly
            let max_cnt = (clip_limit.max(1.0) * area) / (bins as f32);
            let mut excess = 0.0f32;
            for count in &mut hist {
                if *count > max_cnt {
                    excess += *count - max_cnt;
                    *count = max_cnt;
                }
            }
            let bonus = excess / (bins as f32);
            let mut cdf = 0.0f32;
            let cdf_vec = &mut cdfs[ty * gx + tx];
            for (b, &count) in hist.iter().enumerate() {
                cdf += (count + bonus) / area;
                cdf_vec[b] = cdf.clamp(0.0, 1.0);
            }
        }
    }

    let sample_cdf = |tx: usize, ty: usize, bin: usize| -> f32 { cdfs[ty * gx + tx][bin] };

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let fy = ((y as f32) + 0.5) / (tile_h as f32) - 0.5;
        let ty0 = (fy.floor() as isize).clamp(0, (gy - 1) as isize) as usize;
        let ty1 = (ty0 + 1).min(gy - 1);
        let wy = (fy - (ty0 as f32)).clamp(0.0, 1.0);

        for x in 0..w {
            let fx = ((x as f32) + 0.5) / (tile_w as f32) - 0.5;
            let tx0 = (fx.floor() as isize).clamp(0, (gx - 1) as isize) as usize;
            let tx1 = (tx0 + 1).min(gx - 1);
            let wx = (fx - (tx0 as f32)).clamp(0.0, 1.0);

            let v = buf.data[y * w + x].clamp(0.0, 0.9999);
            let bin = (v * (bins as f32)) as usize;
            let c00 = sample_cdf(tx0, ty0, bin);
            let c10 = sample_cdf(tx1, ty0, bin);
            let c01 = sample_cdf(tx0, ty1, bin);
            let c11 = sample_cdf(tx1, ty1, bin);

            let top = c00 * (1.0 - wx) + c10 * wx;
            let bot = c01 * (1.0 - wx) + c11 * wx;
            let eq = top * (1.0 - wy) + bot * wy;
            // Blend 50% with original normalized intensity to preserve natural paper tone
            out[y * w + x] = (0.5 * v + 0.5 * eq).clamp(0.0, 1.0);
        }
    }

    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}
