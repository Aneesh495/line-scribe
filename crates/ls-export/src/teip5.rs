use ls_types::PageDocument;

fn tei_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export TEI P5 XML encoding both original facsimile coordinates (`<surface>/<zone>`)
/// and diplomatic vs corrected readings (`<choice><orig>...</orig><reg>...</reg></choice>`).
pub fn export_tei_p5_xml(doc: &PageDocument) -> String {
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<TEI xmlns=\"http://www.tei-c.org/ns/1.0\">\n");
    out.push_str("  <teiHeader>\n    <fileDesc>\n      <titleStmt><title>");
    out.push_str(&tei_esc(&doc.source_filename));
    out.push_str("</title></titleStmt>\n      <publicationStmt><p>Line Scribe Export</p></publicationStmt>\n");
    out.push_str("      <sourceDesc><p>Digitized handwritten page</p></sourceDesc>\n    </fileDesc>\n  </teiHeader>\n");

    out.push_str(&format!(
        "  <facsimile>\n    <surface xml:id=\"{}\" ulx=\"0\" uly=\"0\" lrx=\"{}\" lry=\"{}\">\n",
        tei_esc(&doc.page_id),
        doc.original_width,
        doc.original_height
    ));

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);
    for line in &lines_sorted {
        let b = line.original_bbox;
        out.push_str(&format!(
            "      <zone xml:id=\"z_{}\" ulx=\"{}\" uly=\"{}\" lrx=\"{}\" lry=\"{}\"/>\n",
            tei_esc(&line.line_id),
            b.x.round() as i32,
            b.y.round() as i32,
            b.x2().round() as i32,
            b.y2().round() as i32
        ));
    }
    out.push_str("    </surface>\n  </facsimile>\n  <text>\n    <body>\n      <ab>\n");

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
        out.push_str(&format!(
            "        <lb facs=\"#z_{}\" n=\"{}\"/>",
            tei_esc(&line.line_id),
            line.reading_order + 1
        ));
        for (wi, w) in line.words.iter().enumerate() {
            if let Some(corr) = &w.corrected_text {
                if corr != &w.recognized_text {
                    out.push_str(&format!(
                        "<choice><orig>{}</orig><reg>{}</reg></choice>",
                        tei_esc(&w.recognized_text),
                        tei_esc(corr)
                    ));
                } else {
                    out.push_str(&tei_esc(&w.effective_text));
                }
            } else {
                out.push_str(&tei_esc(&w.effective_text));
            }
            if wi + 1 < line.words.len() {
                out.push(' ');
            }
        }
        out.push('\n');
    }

    out.push_str("      </ab>\n    </body>\n  </text>\n</TEI>\n");
    out
}
