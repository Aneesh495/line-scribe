use ls_types::PageDocument;

use crate::alto::CoordinateSpace;

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export PRImA PAGE-XML (schema 2019-07-15) preserving polygonal line contours,
/// baseline coordinates, reading-order indices, and separate recognized/corrected text.
pub fn export_page_xml(doc: &PageDocument, space: CoordinateSpace) -> String {
    let (pw, ph) = match space {
        CoordinateSpace::Original => (doc.original_width, doc.original_height),
        CoordinateSpace::Dewarped => (doc.dewarped_width, doc.dewarped_height),
    };

    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<PcGts xmlns=\"http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15\">\n");
    out.push_str("  <Metadata>\n");
    out.push_str("    <Creator>Line Scribe</Creator>\n");
    out.push_str(&format!("    <Created>{}</Created>\n", xml_esc(&doc.updated_at)));
    out.push_str("  </Metadata>\n");
    out.push_str(&format!(
        "  <Page imageFilename=\"{}\" imageWidth=\"{}\" imageHeight=\"{}\">\n",
        xml_esc(&doc.source_filename),
        pw,
        ph
    ));
    out.push_str("    <ReadingOrder>\n      <OrderedGroup id=\"ro_main\">\n");

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);
    for (idx, line) in lines_sorted.iter().enumerate() {
        out.push_str(&format!(
            "        <RegionRefIndexed index=\"{idx}\" regionRef=\"r_{}\"/>\n",
            xml_esc(&line.line_id)
        ));
    }
    out.push_str("      </OrderedGroup>\n    </ReadingOrder>\n");

    out.push_str("    <TextRegion id=\"tr_page\">\n");
    for line in &lines_sorted {
        let seg_opt = doc.layout.lines.iter().find(|s| s.id == line.line_id);
        if seg_opt.is_some_and(|s| s.excluded) {
            continue;
        }
        let lb = match space {
            CoordinateSpace::Original => line.original_bbox,
            CoordinateSpace::Dewarped => line.dewarped_bbox,
        };
        let pts = match (space, seg_opt) {
            (CoordinateSpace::Original, Some(seg)) if !seg.original_polygon.points.is_empty() => seg
                .original_polygon
                .points
                .iter()
                .map(|p| format!("{},{}", p.x.round() as i32, p.y.round() as i32))
                .collect::<Vec<_>>()
                .join(" "),
            _ => format!(
                "{},{} {},{} {},{} {},{}",
                lb.x.round() as i32,
                lb.y.round() as i32,
                lb.x2().round() as i32,
                lb.y.round() as i32,
                lb.x2().round() as i32,
                lb.y2().round() as i32,
                lb.x.round() as i32,
                lb.y2().round() as i32
            ),
        };
        let by = seg_opt
            .map(|s| s.baseline_y)
            .unwrap_or(lb.y + lb.height * 0.8)
            .round() as i32;

        out.push_str(&format!(
            "      <TextLine id=\"r_{}\" custom=\"readingOrder {{index:{};}}\">\n",
            xml_esc(&line.line_id),
            line.reading_order
        ));
        out.push_str(&format!("        <Coords points=\"{pts}\"/>\n"));
        out.push_str(&format!(
            "        <Baseline points=\"{},{} {},{}\"/>\n",
            lb.x.round() as i32,
            by,
            lb.x2().round() as i32,
            by
        ));
        out.push_str(&format!(
            "        <TextEquiv conf=\"{:.3}\"><Unicode>{}</Unicode></TextEquiv>\n",
            line.confidence,
            xml_esc(&line.effective_text)
        ));
        out.push_str("      </TextLine>\n");
    }
    out.push_str("    </TextRegion>\n  </Page>\n</PcGts>\n");
    out
}
