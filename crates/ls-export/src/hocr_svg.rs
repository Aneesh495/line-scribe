use ls_types::PageDocument;

use crate::alto::CoordinateSpace;

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export W3C hOCR XHTML with page, column, line, and word bounding coordinates.
pub fn export_hocr_xhtml(doc: &PageDocument, space: CoordinateSpace) -> String {
    let (pw, ph) = match space {
        CoordinateSpace::Original => (doc.original_width, doc.original_height),
        CoordinateSpace::Dewarped => (doc.dewarped_width, doc.dewarped_height),
    };
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0 Transitional//EN\" \"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd\">\n");
    out.push_str("<html xmlns=\"http://www.w3.org/1999/xhtml\" xml:lang=\"en\" lang=\"en\">\n<head><title>");
    out.push_str(&html_escape(&doc.source_filename));
    out.push_str("</title><meta name=\"ocr-system\" content=\"line-scribe\"/></head>\n<body>\n");
    out.push_str(&format!(
        "  <div class=\"ocr_page\" id=\"{}\" title=\"bbox 0 0 {} {}\">\n",
        html_escape(&doc.page_id),
        pw,
        ph
    ));

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);
    for line in &lines_sorted {
        if doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == line.line_id)
            .is_some_and(|s| s.excluded)
        {
            continue;
        }
        let lb = match space {
            CoordinateSpace::Original => line.original_bbox,
            CoordinateSpace::Dewarped => line.dewarped_bbox,
        };
        out.push_str(&format!(
            "    <span class=\"ocr_line\" id=\"{}\" title=\"bbox {} {} {} {}\">\n",
            html_escape(&line.line_id),
            lb.x.round() as i32,
            lb.y.round() as i32,
            lb.x2().round() as i32,
            lb.y2().round() as i32
        ));
        for w in &line.words {
            let wb = match space {
                CoordinateSpace::Original => w.original_bbox,
                CoordinateSpace::Dewarped => w.dewarped_bbox,
            };
            let x_wconf = (w.confidence * 100.0).round() as i32;
            out.push_str(&format!(
                "      <span class=\"ocrx_word\" id=\"{}\" title=\"bbox {} {} {} {}; x_wconf {}\">{}</span>\n",
                html_escape(&w.id),
                wb.x.round() as i32,
                wb.y.round() as i32,
                wb.x2().round() as i32,
                wb.y2().round() as i32,
                x_wconf,
                html_escape(&w.effective_text)
            ));
        }
        out.push_str("    </span>\n");
    }

    out.push_str("  </div>\n</body>\n</html>\n");
    out
}

/// Export standalone SVG vector overlay visualizing seam polygons, columns, margin callouts,
/// and confidence color coding in either original or dewarped page coordinates.
pub fn export_geometry_overlay_svg(doc: &PageDocument, space: CoordinateSpace) -> String {
    let (pw, ph) = match space {
        CoordinateSpace::Original => (doc.original_width, doc.original_height),
        CoordinateSpace::Dewarped => (doc.dewarped_width, doc.dewarped_height),
    };
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" width=\"{}\" height=\"{}\">\n",
        pw, ph, pw, ph
    );
    svg.push_str("  <rect width=\"100%\" height=\"100%\" fill=\"#f8fafc\"/>\n");

    for col in &doc.layout.columns {
        let b = match space {
            CoordinateSpace::Original => col.original_bbox,
            CoordinateSpace::Dewarped => col.bbox,
        };
        svg.push_str(&format!(
            "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"none\" stroke=\"#2563eb\" stroke-dasharray=\"6 4\" stroke-width=\"1.5\"/>\n",
            b.x, b.y, b.width, b.height
        ));
    }

    for seg in &doc.layout.lines {
        let tr = doc.lines.iter().find(|l| l.line_id == seg.id);
        let conf = tr.map(|l| l.confidence).unwrap_or(0.5);
        let stroke = if seg.excluded {
            "#64748b"
        } else if seg.is_margin_annotation {
            "#d97706"
        } else if conf < 0.55 {
            "#dc2626"
        } else {
            "#059669"
        };
        match space {
            CoordinateSpace::Original if !seg.original_polygon.points.is_empty() => {
                let pts: Vec<String> = seg
                    .original_polygon
                    .points
                    .iter()
                    .map(|p| format!("{:.1},{:.1}", p.x, p.y))
                    .collect();
                svg.push_str(&format!(
                    "  <polygon points=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.4\"/>\n",
                    pts.join(" "),
                    stroke
                ));
            }
            _ => {
                let b = match space {
                    CoordinateSpace::Original => seg.original_bbox,
                    CoordinateSpace::Dewarped => seg.dewarped_bbox,
                };
                svg.push_str(&format!(
                    "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.4\"/>\n",
                    b.x, b.y, b.width, b.height, stroke
                ));
            }
        }
    }

    svg.push_str("</svg>\n");
    svg
}
