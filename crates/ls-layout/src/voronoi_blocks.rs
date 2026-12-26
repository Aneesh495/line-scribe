use ls_types::{BBox, LayoutColumn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockRole {
    BodyColumn,
    PageHeader,
    PageFooter,
    SideMargin,
    ListIndented,
}

#[derive(Debug, Clone)]
pub struct StructuralBlock {
    pub id: String,
    pub role: BlockRole,
    pub bbox: BBox,
    pub indentation_px: f64,
    pub gutter_right_px: Option<f64>,
}

/// Analyze whitespace gutters and vertical page band proportions to classify blocks
/// into body columns, headers, footers, and side margins.
pub fn classify_structural_blocks(
    columns: &[LayoutColumn],
    page_w: u32,
    page_h: u32,
) -> Vec<StructuralBlock> {
    let pw = page_w.max(1) as f64;
    let ph = page_h.max(1) as f64;
    let min_x = columns
        .iter()
        .map(|c| c.bbox.x)
        .fold(pw, f64::min);

    let mut out = Vec::with_capacity(columns.len());
    for (i, col) in columns.iter().enumerate() {
        let gutter_right = columns
            .get(i + 1)
            .map(|nxt| (nxt.bbox.x - col.bbox.x2()).max(0.0));
        let role = if col.bbox.y2() < ph * 0.12 && col.bbox.height < ph * 0.08 {
            BlockRole::PageHeader
        } else if col.bbox.y > ph * 0.88 && col.bbox.height < ph * 0.08 {
            BlockRole::PageFooter
        } else if col.bbox.width < pw * 0.22 && (col.bbox.x < pw * 0.15 || col.bbox.x2() > pw * 0.85) {
            BlockRole::SideMargin
        } else if col.bbox.x - min_x > 24.0 && columns.len() == 1 {
            BlockRole::ListIndented
        } else {
            BlockRole::BodyColumn
        };
        out.push(StructuralBlock {
            id: col.id.clone(),
            role,
            bbox: col.bbox,
            indentation_px: (col.bbox.x - min_x).max(0.0),
            gutter_right_px: gutter_right,
        });
    }
    out
}

/// Compute maximal empty vertical whitespace rivers (gutters) across a list of bounding boxes.
pub fn find_whitespace_rivers(boxes: &[BBox], page_w: u32, min_river_w: f64) -> Vec<(f64, f64)> {
    if boxes.is_empty() || page_w < 32 {
        return Vec::new();
    }
    let w = page_w as usize;
    let mut covered = vec![false; w];
    for b in boxes {
        let x0 = (b.x.floor().max(0.0) as usize).min(w);
        let x1 = (b.x2().ceil().max(0.0) as usize).min(w);
        for flag in &mut covered[x0..x1] {
            *flag = true;
        }
    }

    let mut rivers = Vec::new();
    let mut start: Option<usize> = None;
    for (x, &cov) in covered.iter().enumerate() {
        if !cov {
            if start.is_none() {
                start = Some(x);
            }
        } else if let Some(s) = start.take() {
            let rw = (x - s) as f64;
            if rw >= min_river_w && s > 4 && x + 4 < w {
                rivers.push((s as f64, x as f64));
            }
        }
    }
    rivers
}
