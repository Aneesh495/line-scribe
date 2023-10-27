use std::collections::{HashMap, HashSet, VecDeque};

use ls_types::{BBox, LineSegment};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadingOrderPlan {
    pub ordered_line_ids: Vec<String>,
    pub edges: Vec<(String, String, String)>,
    pub broken_cycles: usize,
    pub margin_attachments: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XyCutZone {
    pub zone_id: usize,
    pub bounds: BBox,
    pub line_ids: Vec<String>,
}

/// Recursive XY-cut layout analyzer splitting dense two-column/multi-zone pages
/// at clear vertical or horizontal gutters.
pub fn recursive_xy_cut_zones(lines: &[LineSegment], page_bounds: BBox, min_gutter_px: f64) -> Vec<XyCutZone> {
    if lines.is_empty() {
        return Vec::new();
    }
    let refs: Vec<&LineSegment> = lines.iter().filter(|l| !l.excluded).collect();
    let mut zones = Vec::new();
    split_xy_recursive(&refs, page_bounds, min_gutter_px.max(8.0), 0, &mut zones);
    for (idx, z) in zones.iter_mut().enumerate() {
        z.zone_id = idx;
    }
    zones
}

fn split_xy_recursive(
    lines: &[&LineSegment],
    bounds: BBox,
    min_gutter: f64,
    depth: usize,
    out: &mut Vec<XyCutZone>,
) {
    if lines.len() <= 1 || depth >= 6 {
        let mut sorted = lines.to_vec();
        sorted.sort_by(|a, b| a.dewarped_bbox.y.total_cmp(&b.dewarped_bbox.y));
        let ids = sorted.into_iter().map(|l| l.id.clone()).collect();
        out.push(XyCutZone {
            zone_id: 0,
            bounds,
            line_ids: ids,
        });
        return;
    }

    // Try vertical gutter split (for columns / wide margin)
    let mut xs: Vec<(f64, f64)> = lines
        .iter()
        .map(|l| (l.dewarped_bbox.x, l.dewarped_bbox.x2()))
        .collect();
    xs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut max_right = xs[0].1;
    let mut best_v_split: Option<(f64, f64)> = None;
    for (x0, x1) in xs.iter().skip(1) {
        let gap = *x0 - max_right;
        if gap >= min_gutter {
            let cut = 0.5 * (max_right + *x0);
            if best_v_split.is_none_or(|(_, g)| gap > g) {
                best_v_split = Some((cut, gap));
            }
        }
        max_right = max_right.max(*x1);
    }

    if let Some((cut_x, _)) = best_v_split {
        let left: Vec<&LineSegment> = lines
            .iter()
            .copied()
            .filter(|l| l.dewarped_bbox.center().x < cut_x)
            .collect();
        let right: Vec<&LineSegment> = lines
            .iter()
            .copied()
            .filter(|l| l.dewarped_bbox.center().x >= cut_x)
            .collect();
        if !left.is_empty() && !right.is_empty() {
            let lw = (cut_x - bounds.x).max(1.0);
            let rw = (bounds.x2() - cut_x).max(1.0);
            split_xy_recursive(&left, BBox::new(bounds.x, bounds.y, lw, bounds.height), min_gutter, depth + 1, out);
            split_xy_recursive(&right, BBox::new(cut_x, bounds.y, rw, bounds.height), min_gutter, depth + 1, out);
            return;
        }
    }

    // Fallback: horizontal gutter split
    let mut ys: Vec<(f64, f64)> = lines
        .iter()
        .map(|l| (l.dewarped_bbox.y, l.dewarped_bbox.y2()))
        .collect();
    ys.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut max_bot = ys[0].1;
    let mut best_h_split: Option<(f64, f64)> = None;
    for (y0, y1) in ys.iter().skip(1) {
        let gap = *y0 - max_bot;
        if gap >= min_gutter * 0.9 {
            let cut = 0.5 * (max_bot + *y0);
            if best_h_split.is_none_or(|(_, g)| gap > g) {
                best_h_split = Some((cut, gap));
            }
        }
        max_bot = max_bot.max(*y1);
    }

    if let Some((cut_y, _)) = best_h_split {
        let top: Vec<&LineSegment> = lines
            .iter()
            .copied()
            .filter(|l| l.dewarped_bbox.center().y < cut_y)
            .collect();
        let bot: Vec<&LineSegment> = lines
            .iter()
            .copied()
            .filter(|l| l.dewarped_bbox.center().y >= cut_y)
            .collect();
        if !top.is_empty() && !bot.is_empty() {
            let th = (cut_y - bounds.y).max(1.0);
            let bh = (bounds.y2() - cut_y).max(1.0);
            split_xy_recursive(&top, BBox::new(bounds.x, bounds.y, bounds.width, th), min_gutter, depth + 1, out);
            split_xy_recursive(&bot, BBox::new(bounds.x, cut_y, bounds.width, bh), min_gutter, depth + 1, out);
            return;
        }
    }

    let mut sorted = lines.to_vec();
    sorted.sort_by(|a, b| a.dewarped_bbox.y.total_cmp(&b.dewarped_bbox.y));
    out.push(XyCutZone {
        zone_id: 0,
        bounds,
        line_ids: sorted.into_iter().map(|l| l.id.clone()).collect(),
    });
}

/// Build an acyclic topological reading order combining main columns top-to-bottom left-to-right,
/// while attaching margin callouts right after their closest body anchor line.
pub fn solve_acyclic_reading_order(lines: &[LineSegment]) -> ReadingOrderPlan {
    let active: Vec<&LineSegment> = lines.iter().filter(|l| !l.excluded).collect();
    if active.is_empty() {
        return ReadingOrderPlan {
            ordered_line_ids: Vec::new(),
            edges: Vec::new(),
            broken_cycles: 0,
            margin_attachments: Vec::new(),
        };
    }

    let mut body: Vec<&LineSegment> = active.iter().copied().filter(|l| !l.is_margin_annotation).collect();
    let mut margins: Vec<&LineSegment> = active.iter().copied().filter(|l| l.is_margin_annotation).collect();

    body.sort_by(|a, b| {
        a.column_id
            .cmp(&b.column_id)
            .then_with(|| a.dewarped_bbox.y.total_cmp(&b.dewarped_bbox.y))
            .then_with(|| a.dewarped_bbox.x.total_cmp(&b.dewarped_bbox.x))
    });
    margins.sort_by(|a, b| a.dewarped_bbox.y.total_cmp(&b.dewarped_bbox.y));

    let mut attachments: Vec<(String, String)> = Vec::new();
    let mut attached_by_anchor: HashMap<String, Vec<String>> = HashMap::new();
    let mut orphan_margins = Vec::new();

    for m in margins {
        let mut best: Option<(&LineSegment, f64)> = None;
        for b in &body {
            let dy = (m.dewarped_bbox.center().y - b.dewarped_bbox.center().y).abs();
            let dx = (m.dewarped_bbox.center().x - b.dewarped_bbox.center().x).abs();
            let score = dy + 0.15 * dx;
            if best.is_none_or(|(_, s)| score < s) {
                best = Some((b, score));
            }
        }
        if let Some((anchor, _)) = best {
            attachments.push((m.id.clone(), anchor.id.clone()));
            attached_by_anchor
                .entry(anchor.id.clone())
                .or_default()
                .push(m.id.clone());
        } else {
            orphan_margins.push(m.id.clone());
        }
    }

    let mut edges: Vec<(String, String, String)> = Vec::new();
    for pair in body.windows(2) {
        let reason = if pair[0].column_id == pair[1].column_id {
            "column_vertical".into()
        } else {
            "column_transition".into()
        };
        edges.push((pair[0].id.clone(), pair[1].id.clone(), reason));
    }
    for (anchor, ms) in &attached_by_anchor {
        for m_id in ms {
            edges.push((anchor.clone(), m_id.clone(), "margin_callout".into()));
        }
    }

    // Verify topological order via Kahn's algorithm
    let mut indeg: HashMap<String, usize> = HashMap::new();
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();
    for l in &active {
        indeg.insert(l.id.clone(), 0);
        adj.insert(l.id.clone(), Vec::new());
    }
    let mut seen_edge = HashSet::new();
    for (u, v, _) in &edges {
        if u != v && seen_edge.insert((u.clone(), v.clone())) {
            adj.entry(u.clone()).or_default().push(v.clone());
            *indeg.entry(v.clone()).or_insert(0) += 1;
        }
    }

    let mut q: VecDeque<String> = indeg
        .iter()
        .filter(|(_, d)| **d == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut topo = Vec::new();
    while let Some(u) = q.pop_front() {
        topo.push(u.clone());
        if let Some(nbrs) = adj.get(&u) {
            for v in nbrs {
                if let Some(d) = indeg.get_mut(v) {
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }
    }

    let broken = active.len().saturating_sub(topo.len());
    if broken > 0 {
        for b in &body {
            if !topo.contains(&b.id) {
                topo.push(b.id.clone());
            }
        }
        for m in orphan_margins {
            if !topo.contains(&m) {
                topo.push(m);
            }
        }
    }

    ReadingOrderPlan {
        ordered_line_ids: topo,
        edges,
        broken_cycles: broken,
        margin_attachments: attachments,
    }
}
