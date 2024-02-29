use ls_types::{BBox, PageDocument};

use crate::alto::CoordinateSpace;

fn svg_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Generate a rich vector diagnostic SVG inspecting columns, margin callouts, uncertain words,
/// human-corrected chips, and reading-order trajectory arrows in either `Original` or `Dewarped` space.
pub fn render_annotated_layout_svg(doc: &PageDocument, space: CoordinateSpace) -> String {
    let (w, h, space_lbl) = match space {
        CoordinateSpace::Original => (doc.original_width.max(100), doc.original_height.max(100), "original"),
        CoordinateSpace::Dewarped => (doc.dewarped_width.max(100), doc.dewarped_height.max(100), "dewarped"),
    };

    let mut out = String::new();
    out.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\">\n"
    ));
    out.push_str(&format!(
        "  <title>Line Scribe Annotated Geometry: {} ({})</title>\n",
        svg_esc(&doc.source_filename),
        space_lbl
    ));
    out.push_str(&format!(
        "  <rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"#f8fafc\"/>\n"
    ));

    // 1. Column regions
    for col in &doc.layout.columns {
        let b: BBox = match space {
            CoordinateSpace::Original => col.original_bbox,
            CoordinateSpace::Dewarped => col.bbox,
        };
        out.push_str(&format!(
            "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"rgba(15,118,110,0.05)\" stroke=\"#0f766e\" stroke-dasharray=\"8 4\" stroke-width=\"1.5\"/>\n",
            b.x, b.y, b.width, b.height
        ));
    }

    // 2. Lines & word boxes
    let mut lines = doc.lines.clone();
    lines.sort_by_key(|l| l.reading_order);
    let mut prev_center: Option<(f64, f64)> = None;

    for l in &lines {
        let lb = match space {
            CoordinateSpace::Original => l.original_bbox,
            CoordinateSpace::Dewarped => l.dewarped_bbox,
        };
        let stroke = if l.is_margin_annotation { "#d97706" } else { "#2563eb" };
        out.push_str(&format!(
            "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"1.4\" rx=\"3\"/>\n",
            lb.x, lb.y, lb.width, lb.height
        ));
        out.push_str(&format!(
            "  <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"10\" fill=\"{stroke}\">#{}</text>\n",
            lb.x + 2.0,
            (lb.y - 3.0).max(10.0),
            l.reading_order + 1
        ));

        for wd in &l.words {
            let wb = match space {
                CoordinateSpace::Original => wd.original_bbox,
                CoordinateSpace::Dewarped => wd.dewarped_bbox,
            };
            let fill = if wd.corrected_text.is_some() {
                "rgba(16,185,129,0.22)"
            } else if wd.uncertain {
                "rgba(245,158,11,0.22)"
            } else {
                "rgba(37,99,235,0.08)"
            };
            out.push_str(&format!(
                "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{fill}\" stroke=\"rgba(15,23,42,0.25)\" stroke-width=\"0.8\"/>\n",
                wb.x, wb.y, wb.width, wb.height
            ));
        }

        let cx = lb.x + lb.width * 0.5;
        let cy = lb.y + lb.height * 0.5;
        if let Some((px, py)) = prev_center {
            out.push_str(&format!(
                "  <line x1=\"{px:.1}\" y1=\"{py:.1}\" x2=\"{cx:.1}\" y2=\"{cy:.1}\" stroke=\"rgba(15,23,42,0.35)\" stroke-width=\"1.2\" stroke-dasharray=\"3 3\"/>\n"
            ));
        }
        prev_center = Some((cx, cy));
    }

    out.push_str("</svg>\n");
    out
}
