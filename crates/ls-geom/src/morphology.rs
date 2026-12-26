use crate::image_ops::GrayBuffer;
use ls_types::BBox;

/// Morphological erosion (minimum filter over `(2r+1)x(2r+1)` window, dark ink expands).
pub fn erode_gray(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let r = radius.min(4);
    if w == 0 || h == 0 || r == 0 {
        return buf.clone();
    }
    let mut horiz = vec![1.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 1.0f32;
            for nx in x0..=x1 {
                m = m.min(buf.data[y * w + nx]);
            }
            horiz[y * w + x] = m;
        }
    }
    let mut out = vec![1.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 1.0f32;
            for ny in y0..=y1 {
                m = m.min(horiz[ny * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

/// Morphological dilation (maximum filter over `(2r+1)x(2r+1)` window, paper expands).
pub fn dilate_gray(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let r = radius.min(4);
    if w == 0 || h == 0 || r == 0 {
        return buf.clone();
    }
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 0.0f32;
            for nx in x0..=x1 {
                m = m.max(buf.data[y * w + nx]);
            }
            horiz[y * w + x] = m;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 0.0f32;
            for ny in y0..=y1 {
                m = m.max(horiz[ny * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    GrayBuffer {
        width: buf.width,
        height: buf.height,
        data: out,
    }
}

/// Morphological closing on paper field (dilate then erode) to extract smooth page background.
pub fn morphological_paper_background(buf: &GrayBuffer, radius: usize) -> GrayBuffer {
    let dilated = dilate_gray(buf, radius);
    erode_gray(&dilated, radius)
}

#[derive(Debug, Clone)]
pub struct ConnectedComponent {
    pub id: usize,
    pub bbox: BBox,
    pub area: usize,
    pub centroid_x: f64,
    pub centroid_y: f64,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            let lo = ra.min(rb);
            let hi = ra.max(rb);
            self.parent[hi] = lo;
        }
    }
}

/// Two-pass 8-connected component labeling on a binarized page (0.0 = foreground ink, 1.0 = paper).
pub fn extract_connected_components(
    binarized: &GrayBuffer,
    min_area: usize,
    max_area: usize,
) -> Vec<ConnectedComponent> {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let mut labels = vec![0usize; w * h];
    let mut dsu = DisjointSet::new(1);
    let mut next_label = 1usize;

    for y in 0..h {
        for x in 0..w {
            if binarized.data[y * w + x] >= 0.5 {
                continue;
            }
            let mut neighbors = [0usize; 4];
            let mut n_cnt = 0usize;
            if x > 0 && labels[y * w + x - 1] > 0 {
                neighbors[n_cnt] = labels[y * w + x - 1];
                n_cnt += 1;
            }
            if y > 0 {
                if x > 0 && labels[(y - 1) * w + x - 1] > 0 {
                    neighbors[n_cnt] = labels[(y - 1) * w + x - 1];
                    n_cnt += 1;
                }
                if labels[(y - 1) * w + x] > 0 {
                    neighbors[n_cnt] = labels[(y - 1) * w + x];
                    n_cnt += 1;
                }
                if x + 1 < w && labels[(y - 1) * w + x + 1] > 0 {
                    neighbors[n_cnt] = labels[(y - 1) * w + x + 1];
                    n_cnt += 1;
                }
            }
            if n_cnt == 0 {
                let lbl = next_label;
                next_label += 1;
                dsu.parent.push(lbl);
                labels[y * w + x] = lbl;
            } else {
                let min_lbl = *neighbors[..n_cnt].iter().min().unwrap();
                labels[y * w + x] = min_lbl;
                for &nb in &neighbors[..n_cnt] {
                    dsu.union(min_lbl, nb);
                }
            }
        }
    }

    let mut stats: std::collections::HashMap<usize, (usize, usize, usize, usize, usize, f64, f64)> =
        std::collections::HashMap::new();
    for y in 0..h {
        for x in 0..w {
            let l = labels[y * w + x];
            if l == 0 {
                continue;
            }
            let root = dsu.find(l);
            let e = stats.entry(root).or_insert((x, y, x, y, 0, 0.0, 0.0));
            e.0 = e.0.min(x);
            e.1 = e.1.min(y);
            e.2 = e.2.max(x + 1);
            e.3 = e.3.max(y + 1);
            e.4 += 1;
            e.5 += x as f64;
            e.6 += y as f64;
        }
    }

    let mut out = Vec::new();
    let mut keys: Vec<usize> = stats.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let (x0, y0, x1, y1, area, sx, sy) = stats[&k];
        if area < min_area || area > max_area {
            continue;
        }
        out.push(ConnectedComponent {
            id: out.len() + 1,
            bbox: BBox::new(x0 as f64, y0 as f64, (x1 - x0) as f64, (y1 - y0) as f64),
            area,
            centroid_x: sx / (area as f64),
            centroid_y: sy / (area as f64),
        });
    }
    out
}

/// Remove isolated speckle noise smaller than `min_area` pixels from a binary buffer.
pub fn despeckle_binary(binarized: &GrayBuffer, min_area: usize) -> GrayBuffer {
    let comps = extract_connected_components(binarized, 1, min_area.saturating_sub(1));
    if comps.is_empty() {
        return binarized.clone();
    }
    let mut out = binarized.clone();
    for c in comps {
        let x0 = c.bbox.x as u32;
        let y0 = c.bbox.y as u32;
        let x1 = c.bbox.x2().ceil() as u32;
        let y1 = c.bbox.y2().ceil() as u32;
        for y in y0..y1.min(out.height) {
            for x in x0..x1.min(out.width) {
                out.set(x, y, 1.0);
            }
        }
    }
    out
}
