use ls_geom::{extract_connected_components, ConnectedComponent, GrayBuffer};
use ls_types::BBox;

#[derive(Debug, Clone)]
pub struct ComponentLineCluster {
    pub cluster_id: usize,
    pub bbox: BBox,
    pub component_ids: Vec<usize>,
    pub diacritic_ids: Vec<usize>,
    pub baseline_y: f64,
}

/// Group 8-connected foreground ink components into horizontal line clusters using
/// vertical overlap and baseline proximity, attaching detached i/j diacritic dots
/// and punctuation marks to their parent lines.
pub fn cluster_components_into_lines(binarized: &GrayBuffer) -> Vec<ComponentLineCluster> {
    let comps = extract_connected_components(binarized, 3, 40_000);
    if comps.is_empty() {
        return Vec::new();
    }

    // Separate normal glyph bodies from tiny diacritic/punctuation speckles.
    let mut bodies: Vec<&ConnectedComponent> = Vec::new();
    let mut dots: Vec<&ConnectedComponent> = Vec::new();
    for c in &comps {
        if c.area <= 28 && c.bbox.height <= 9.0 && c.bbox.width <= 9.0 {
            dots.push(c);
        } else {
            bodies.push(c);
        }
    }

    bodies.sort_by(|a, b| {
        a.centroid_y
            .partial_cmp(&b.centroid_y)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.bbox.x.partial_cmp(&b.bbox.x).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut clusters: Vec<ComponentLineCluster> = Vec::new();
    for comp in bodies {
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::INFINITY;
        for (idx, cl) in clusters.iter().enumerate() {
            let y_overlap = (comp.bbox.y2().min(cl.bbox.y2()) - comp.bbox.y.max(cl.bbox.y)).max(0.0);
            let min_h = comp.bbox.height.min(cl.bbox.height).max(1.0);
            let dy = (comp.centroid_y - cl.baseline_y).abs();
            // Require substantial vertical overlap or tight baseline alignment + reasonable horizontal span
            if (y_overlap / min_h >= 0.28 || dy <= 11.0) && dy < best_score {
                best_score = dy;
                best_idx = Some(idx);
            }
        }

        if let Some(ci) = best_idx {
            let cl = &mut clusters[ci];
            let x1 = cl.bbox.x.min(comp.bbox.x);
            let y1 = cl.bbox.y.min(comp.bbox.y);
            let x2 = cl.bbox.x2().max(comp.bbox.x2());
            let y2 = cl.bbox.y2().max(comp.bbox.y2());
            cl.bbox = BBox::new(x1, y1, x2 - x1, y2 - y1);
            let n = cl.component_ids.len() as f64;
            cl.baseline_y = (cl.baseline_y * n + comp.bbox.y2()) / (n + 1.0);
            cl.component_ids.push(comp.id);
        } else {
            clusters.push(ComponentLineCluster {
                cluster_id: clusters.len() + 1,
                bbox: comp.bbox,
                component_ids: vec![comp.id],
                diacritic_ids: Vec::new(),
                baseline_y: comp.bbox.y2(),
            });
        }
    }

    // Attach detached diacritic dots (e.g., i/j dots, punctuation) to nearest parent cluster
    for dot in dots {
        let mut best_idx: Option<usize> = None;
        let mut best_dist = f64::INFINITY;
        for (idx, cl) in clusters.iter().enumerate() {
            let dx = if dot.centroid_x < cl.bbox.x {
                cl.bbox.x - dot.centroid_x
            } else if dot.centroid_x > cl.bbox.x2() {
                dot.centroid_x - cl.bbox.x2()
            } else {
                0.0
            };
            let dy = if dot.centroid_y < cl.bbox.y {
                cl.bbox.y - dot.centroid_y
            } else if dot.centroid_y > cl.bbox.y2() {
                dot.centroid_y - cl.bbox.y2()
            } else {
                0.0
            };
            let dist = dx * 2.0 + dy;
            if dx <= 14.0 && dy <= 18.0 && dist < best_dist {
                best_dist = dist;
                best_idx = Some(idx);
            }
        }
        if let Some(ci) = best_idx {
            let cl = &mut clusters[ci];
            let x1 = cl.bbox.x.min(dot.bbox.x);
            let y1 = cl.bbox.y.min(dot.bbox.y);
            let x2 = cl.bbox.x2().max(dot.bbox.x2());
            let y2 = cl.bbox.y2().max(dot.bbox.y2());
            cl.bbox = BBox::new(x1, y1, x2 - x1, y2 - y1);
            cl.diacritic_ids.push(dot.id);
        }
    }

    clusters
}
