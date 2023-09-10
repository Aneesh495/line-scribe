use crate::image_ops::GrayBuffer;

#[derive(Debug, Clone)]
pub struct SkeletonTopology {
    pub skeleton: GrayBuffer,
    pub skeleton_pixels: usize,
    pub endpoints: usize,
    pub branch_junctions: usize,
}

/// Zhang-Suen iterative binary thinning extracting 1-pixel topological stroke skeletons
/// and counting endpoints + cursive connector branch junctions.
pub fn zhang_suen_skeleton(binarized: &GrayBuffer, max_iters: usize) -> SkeletonTopology {
    let w = binarized.width as usize;
    let h = binarized.height as usize;
    if w < 4 || h < 4 {
        return SkeletonTopology {
            skeleton: binarized.clone(),
            skeleton_pixels: 0,
            endpoints: 0,
            branch_junctions: 0,
        };
    }

    // 1 = ink foreground, 0 = paper background
    let mut grid = vec![0u8; w * h];
    for i in 0..(w * h) {
        if binarized.data[i] < 0.5 {
            grid[i] = 1;
        }
    }

    let get = |g: &[u8], x: usize, y: usize| -> u8 { g[y * w + x] };

    for _ in 0..max_iters.max(1) {
        let mut changed = false;
        for step in 0..2 {
            let mut to_clear = Vec::new();
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    if get(&grid, x, y) != 1 {
                        continue;
                    }
                    let p2 = get(&grid, x, y - 1);
                    let p3 = get(&grid, x + 1, y - 1);
                    let p4 = get(&grid, x + 1, y);
                    let p5 = get(&grid, x + 1, y + 1);
                    let p6 = get(&grid, x, y + 1);
                    let p7 = get(&grid, x - 1, y + 1);
                    let p8 = get(&grid, x - 1, y);
                    let p9 = get(&grid, x - 1, y - 1);

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let a = ring.windows(2).filter(|w| w[0] == 0 && w[1] == 1).count();
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if cond {
                        to_clear.push(y * w + x);
                    }
                }
            }
            if !to_clear.is_empty() {
                changed = true;
                for idx in to_clear {
                    grid[idx] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut skel_px = 0usize;
    let mut endpoints = 0usize;
    let mut junctions = 0usize;
    let mut out_data = vec![1.0f32; w * h];

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            if grid[y * w + x] == 1 {
                out_data[y * w + x] = 0.0;
                skel_px += 1;
                let nb = grid[(y - 1) * w + x]
                    + grid[(y - 1) * w + x + 1]
                    + grid[y * w + x + 1]
                    + grid[(y + 1) * w + x + 1]
                    + grid[(y + 1) * w + x]
                    + grid[(y + 1) * w + x - 1]
                    + grid[y * w + x - 1]
                    + grid[(y - 1) * w + x - 1];
                if nb == 1 {
                    endpoints += 1;
                } else if nb >= 3 {
                    junctions += 1;
                }
            }
        }
    }

    SkeletonTopology {
        skeleton: GrayBuffer {
            width: binarized.width,
            height: binarized.height,
            data: out_data,
        },
        skeleton_pixels: skel_px,
        endpoints,
        branch_junctions: junctions,
    }
}
