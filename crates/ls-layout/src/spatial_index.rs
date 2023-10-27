use ls_types::{BBox, Point2D};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedBox {
    pub id: String,
    pub bbox: BBox,
    pub column_idx: usize,
    pub is_margin: bool,
}

/// Recursive 2D spatial quadtree for fast page layout intersection and nearest-neighbor queries.
#[derive(Debug, Clone)]
pub struct SpatialQuadTree {
    bounds: BBox,
    capacity: usize,
    max_depth: usize,
    items: Vec<IndexedBox>,
    children: Option<Box<[SpatialQuadTree; 4]>>,
}

impl SpatialQuadTree {
    pub fn new(bounds: BBox, capacity: usize, max_depth: usize) -> Self {
        Self {
            bounds,
            capacity: capacity.max(2),
            max_depth,
            items: Vec::new(),
            children: None,
        }
    }

    pub fn insert(&mut self, item: IndexedBox) -> bool {
        if !boxes_intersect(&self.bounds, &item.bbox) {
            return false;
        }
        if self.children.is_none() && (self.items.len() < self.capacity || self.max_depth == 0) {
            self.items.push(item);
            return true;
        }
        if self.children.is_none() {
            self.subdivide();
        }
        if let Some(ch) = &mut self.children {
            let mut placed = false;
            for node in ch.iter_mut() {
                if node.insert(item.clone()) {
                    placed = true;
                }
            }
            if !placed {
                self.items.push(item);
            }
        }
        true
    }

    fn subdivide(&mut self) {
        let mx = self.bounds.x + self.bounds.width * 0.5;
        let my = self.bounds.y + self.bounds.height * 0.5;
        let hw = (self.bounds.width * 0.5).max(1.0);
        let hh = (self.bounds.height * 0.5).max(1.0);
        let d = self.max_depth - 1;
        let cap = self.capacity;

        let nw = SpatialQuadTree::new(BBox::new(self.bounds.x, self.bounds.y, hw, hh), cap, d);
        let ne = SpatialQuadTree::new(BBox::new(mx, self.bounds.y, hw, hh), cap, d);
        let sw = SpatialQuadTree::new(BBox::new(self.bounds.x, my, hw, hh), cap, d);
        let se = SpatialQuadTree::new(BBox::new(mx, my, hw, hh), cap, d);

        let mut ch = Box::new([nw, ne, sw, se]);
        let drained: Vec<IndexedBox> = self.items.drain(..).collect();
        for it in drained {
            let mut pushed = false;
            for c in ch.iter_mut() {
                if boxes_intersect(&c.bounds, &it.bbox) && c.insert(it.clone()) {
                    pushed = true;
                }
            }
            if !pushed {
                self.items.push(it);
            }
        }
        self.children = Some(ch);
    }

    /// Return deduplicated IDs of all indexed boxes overlapping `query`.
    pub fn query_intersecting(&self, query: &BBox) -> Vec<IndexedBox> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        self.collect_intersecting(query, &mut out, &mut seen);
        out
    }

    fn collect_intersecting(
        &self,
        query: &BBox,
        out: &mut Vec<IndexedBox>,
        seen: &mut std::collections::HashSet<String>,
    ) {
        if !boxes_intersect(&self.bounds, query) {
            return;
        }
        for it in &self.items {
            if boxes_intersect(&it.bbox, query) && seen.insert(it.id.clone()) {
                out.push(it.clone());
            }
        }
        if let Some(ch) = &self.children {
            for node in ch.iter() {
                node.collect_intersecting(query, out, seen);
            }
        }
    }

    /// Find k nearest boxes to a query coordinate by minimum Euclidean box-to-point distance.
    pub fn k_nearest(&self, target: Point2D, k: usize) -> Vec<(String, f64)> {
        let mut all = Vec::new();
        let mut seen = std::collections::HashSet::new();
        self.collect_all(&mut all, &mut seen);
        let mut scored: Vec<(String, f64)> = all
            .into_iter()
            .map(|b| (b.id, point_to_bbox_distance(target, &b.bbox)))
            .collect();
        scored.sort_by(|a, b| a.1.total_cmp(&b.1));
        scored.truncate(k);
        scored
    }

    fn collect_all(&self, out: &mut Vec<IndexedBox>, seen: &mut std::collections::HashSet<String>) {
        for it in &self.items {
            if seen.insert(it.id.clone()) {
                out.push(it.clone());
            }
        }
        if let Some(ch) = &self.children {
            for node in ch.iter() {
                node.collect_all(out, seen);
            }
        }
    }
}

pub fn boxes_intersect(a: &BBox, b: &BBox) -> bool {
    a.x <= b.x2() && a.x2() >= b.x && a.y <= b.y2() && a.y2() >= b.y
}

pub fn point_to_bbox_distance(p: Point2D, b: &BBox) -> f64 {
    let dx = if p.x < b.x {
        b.x - p.x
    } else if p.x > b.x2() {
        p.x - b.x2()
    } else {
        0.0
    };
    let dy = if p.y < b.y {
        b.y - p.y
    } else if p.y > b.y2() {
        p.y - b.y2()
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}
