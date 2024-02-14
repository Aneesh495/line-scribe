use std::collections::BTreeMap;

use ls_geom::GrayBuffer;
use ls_types::{LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

use crate::{
    build_archival_searchable_pdf, export_alto_xml, export_hocr_xhtml, export_mets_premis_xml,
    export_page_xml, export_plain_text, export_searchable_pdf, export_tei_p5_xml,
    validate_alto_against_document, validate_archival_exports, validate_mets_package,
    verify_pdf_xref_integrity, verify_searchable_pdf_alignment, CoordinateSpace,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossFormatParityReport {
    pub page_id: String,
    pub txt_bytes: usize,
    pub alto_valid: bool,
    pub archival_formats_valid: bool,
    pub mets_valid: bool,
    pub pdf_alignment_passed: bool,
    pub pdf_xref_valid: bool,
    pub all_passed: bool,
}

/// Generate and cross-verify ALL 7 exported document formats (`TXT`, `ALTO v4`, `PAGE-XML`,
/// `TEI P5`, `hOCR`, `METS/PREMIS`, and compressed `Searchable PDF` + byte-level xref check)
/// on a single `PageDocument`, enforcing zero silent truncation or coordinate drift.
pub fn run_cross_format_parity_audit(
    doc: &PageDocument,
    gray: &GrayBuffer,
    space: CoordinateSpace,
) -> LsResult<CrossFormatParityReport> {
    let txt = export_plain_text(doc, true);
    let alto = export_alto_xml(doc, space);
    let page_xml = export_page_xml(doc, space);
    let tei = export_tei_p5_xml(doc);
    let hocr = export_hocr_xhtml(doc, space);
    let pdf = export_searchable_pdf(doc, gray, space)?;
    let archival_pdf = build_archival_searchable_pdf(doc, gray, space)?;

    let alto_rep = validate_alto_against_document(&alto, doc)?;
    let arch_rep = validate_archival_exports(doc, &page_xml, &tei, &hocr)?;
    let pdf_align = verify_searchable_pdf_alignment(doc, &pdf, space, 2.5, 0.70)?;
    let pdf_xref = verify_pdf_xref_integrity(&archival_pdf)?;

    let mut payloads = BTreeMap::new();
    payloads.insert("transcript.txt".into(), ("TEXT", "text/plain", txt.as_bytes()));
    payloads.insert("transcript.alto.xml".into(), ("ALTO", "application/xml", alto.as_bytes()));
    payloads.insert("layout.page.xml".into(), ("PAGEXML", "application/xml", page_xml.as_bytes()));
    payloads.insert("transcript.tei.xml".into(), ("TEI", "application/xml", tei.as_bytes()));
    payloads.insert("searchable.pdf".into(), ("PDF", "application/pdf", pdf.as_slice()));

    let mets_xml = export_mets_premis_xml(doc, &payloads);
    let mets_audit = validate_mets_package(&mets_xml, &doc.page_id, &["TEXT", "ALTO", "PDF"])?;

    let all_passed = alto_rep.valid
        && arch_rep.findings.is_empty()
        && mets_audit.valid
        && pdf_align.passed
        && pdf_xref.valid;

    if !all_passed {
        return Err(LineScribeError::verification(format!(
            "cross-format parity audit failed for page '{}'",
            doc.page_id
        )));
    }

    Ok(CrossFormatParityReport {
        page_id: doc.page_id.clone(),
        txt_bytes: txt.len(),
        alto_valid: alto_rep.valid,
        archival_formats_valid: arch_rep.findings.is_empty(),
        mets_valid: mets_audit.valid,
        pdf_alignment_passed: pdf_align.passed,
        pdf_xref_valid: pdf_xref.valid,
        all_passed,
    })
}
