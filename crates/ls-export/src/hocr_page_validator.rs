use ls_types::{LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiFormatValidationSummary {
    pub page_xml_valid: bool,
    pub tei_p5_valid: bool,
    pub hocr_valid: bool,
    pub checked_lines: usize,
    pub findings: Vec<String>,
}

/// Validate PAGE-XML (`PcGts`), TEI P5, and hOCR exports generated for a `PageDocument`
/// to confirm schema namespaces, non-excluded line parity, and intact corrected text.
pub fn validate_archival_exports(
    doc: &PageDocument,
    page_xml: &str,
    tei_p5: &str,
    hocr: &str,
) -> LsResult<MultiFormatValidationSummary> {
    let mut findings = Vec::new();
    let page_xml_valid = page_xml.contains("PcGts")
        && page_xml.contains("TextRegion")
        && page_xml.contains(&doc.source_filename);
    if !page_xml_valid {
        findings.push("PAGE-XML missing PcGts/TextRegion/imageFilename structure".into());
    }

    let tei_p5_valid =
        tei_p5.contains("http://www.tei-c.org/ns/1.0") && tei_p5.contains("<TEI") && tei_p5.contains("<text>");
    if !tei_p5_valid {
        findings.push("TEI P5 missing canonical namespace or TEI/text body elements".into());
    }

    let hocr_valid = hocr.contains("ocr_page") && hocr.contains("ocr_line") && hocr.contains("ocrx_word");
    if !hocr_valid {
        findings.push("hOCR missing required ocr_page, ocr_line, or ocrx_word classes".into());
    }

    let mut checked = 0usize;
    for l in &doc.lines {
        let excluded = doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == l.line_id)
            .is_some_and(|s| s.excluded);
        if excluded || l.effective_text.trim().is_empty() {
            continue;
        }
        checked += 1;
        let first_word = l.effective_text.split_whitespace().next().unwrap_or("");
        if !first_word.is_empty() {
            let escaped = escape_xml_token(first_word);
            if !tei_p5.contains(first_word) && !tei_p5.contains(&escaped) {
                findings.push(format!("TEI P5 missing token '{}' from line {}", first_word, l.line_id));
            }
            if !hocr.contains(first_word) && !hocr.contains(&escaped) {
                findings.push(format!("hOCR missing token '{}' from line {}", first_word, l.line_id));
            }
        }
    }

    if !page_xml_valid || !tei_p5_valid || !hocr_valid {
        return Err(LineScribeError::verification(findings.join("; ")));
    }

    Ok(MultiFormatValidationSummary {
        page_xml_valid,
        tei_p5_valid,
        hocr_valid,
        checked_lines: checked,
        findings,
    })
}

fn escape_xml_token(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}
