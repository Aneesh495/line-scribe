use ls_types::PageDocument;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinateSpace {
    Original,
    Dewarped,
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Export Library of Congress ALTO v4 XML with exact coordinates, word confidence, and char confidences.
pub fn export_alto_xml(doc: &PageDocument, space: CoordinateSpace) -> String {
    let (pw, ph) = match space {
        CoordinateSpace::Original => (doc.original_width, doc.original_height),
        CoordinateSpace::Dewarped => (doc.dewarped_width, doc.dewarped_height),
    };

    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<alto xmlns=\"http://www.loc.gov/standards/alto/ns-v4#\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n");
    xml.push_str("  <Description>\n");
    xml.push_str("    <MeasurementUnit>pixel</MeasurementUnit>\n");
    xml.push_str("    <sourceImageInformation>\n");
    xml.push_str(&format!(
        "      <fileName>{}</fileName>\n",
        xml_escape(&doc.source_filename)
    ));
    xml.push_str(&format!(
        "      <fileIdentifier>{}</fileIdentifier>\n",
        xml_escape(&doc.input_sha256)
    ));
    xml.push_str("    </sourceImageInformation>\n");
    xml.push_str("  </Description>\n");
    xml.push_str("  <Layout>\n");
    xml.push_str(&format!(
        "    <Page ID=\"{}\" PHYSICAL_IMG_NR=\"1\" WIDTH=\"{}\" HEIGHT=\"{}\">\n",
        xml_escape(&doc.page_id),
        pw,
        ph
    ));
    xml.push_str(&format!(
        "      <PrintSpace HPOS=\"0\" VPOS=\"0\" WIDTH=\"{}\" HEIGHT=\"{}\">\n",
        pw, ph
    ));

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);

    xml.push_str(&format!(
        "        <TextBlock ID=\"tb-{}\" HPOS=\"0\" VPOS=\"0\" WIDTH=\"{}\" HEIGHT=\"{}\">\n",
        xml_escape(&doc.page_id),
        pw,
        ph
    ));

    for line in &lines_sorted {
        let seg_opt = doc.layout.lines.iter().find(|s| s.id == line.line_id);
        if seg_opt.is_some_and(|s| s.excluded) {
            continue;
        }
        let lb = match space {
            CoordinateSpace::Original => line.original_bbox,
            CoordinateSpace::Dewarped => line.dewarped_bbox,
        };
        let baseline = seg_opt.map(|s| s.baseline_y).unwrap_or(lb.y + lb.height * 0.8);
        xml.push_str(&format!(
            "          <TextLine ID=\"{}\" HPOS=\"{:.1}\" VPOS=\"{:.1}\" WIDTH=\"{:.1}\" HEIGHT=\"{:.1}\" BASELINE=\"{:.1}\">\n",
            xml_escape(&line.line_id),
            lb.x.max(0.0),
            lb.y.max(0.0),
            lb.width.max(1.0),
            lb.height.max(1.0),
            baseline
        ));
        for (wi, w) in line.words.iter().enumerate() {
            let wb = match space {
                CoordinateSpace::Original => w.original_bbox,
                CoordinateSpace::Dewarped => w.dewarped_bbox,
            };
            let cc: String = w
                .char_spans
                .iter()
                .map(|c| {
                    let digit = ((1.0 - c.confidence).clamp(0.0, 0.9) * 10.0).floor() as u8;
                    char::from(b'0' + digit.min(9))
                })
                .collect();
            xml.push_str(&format!(
                "            <String ID=\"{}\" HPOS=\"{:.1}\" VPOS=\"{:.1}\" WIDTH=\"{:.1}\" HEIGHT=\"{:.1}\" WC=\"{:.3}\" CC=\"{}\" CONTENT=\"{}\"/>\n",
                xml_escape(&w.id),
                wb.x.max(0.0),
                wb.y.max(0.0),
                wb.width.max(1.0),
                wb.height.max(1.0),
                w.confidence.clamp(0.0, 1.0),
                cc,
                xml_escape(&w.effective_text)
            ));
            if wi + 1 < line.words.len() {
                xml.push_str("            <SP WIDTH=\"4.0\"/>\n");
            }
        }
        xml.push_str("          </TextLine>\n");
    }

    xml.push_str("        </TextBlock>\n");
    xml.push_str("      </PrintSpace>\n");
    xml.push_str("    </Page>\n");
    xml.push_str("  </Layout>\n");
    xml.push_str("</alto>\n");
    xml
}
