use std::collections::BTreeMap;
use std::path::Path;

use ls_geom::GrayBuffer;
use ls_types::{LsResult, PageDocument};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    export_alto_xml, export_geometry_overlay_svg, export_hocr_xhtml, export_markdown_inspection_report,
    export_page_xml, export_plain_text, export_searchable_pdf, export_tei_p5_xml,
    validate_alto_against_document, validate_archival_exports, verify_searchable_pdf_alignment,
    CoordinateSpace,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportBundleReceipt {
    pub page_id: String,
    pub coordinate_space: String,
    pub files_sha256: BTreeMap<String, String>,
    pub pdf_alignment_passed: bool,
    pub alto_validation_passed: bool,
    pub archival_validation_passed: bool,
}

/// Write a complete verified multi-format export bundle (TXT, ALTO v4, PAGE-XML, TEI P5, hOCR, SVG,
/// Markdown inspection report, and Searchable PDF) and return its cryptographic receipt.
pub fn write_verified_export_bundle(
    doc: &PageDocument,
    page_image: &GrayBuffer,
    space: CoordinateSpace,
    out_dir: &Path,
) -> LsResult<ExportBundleReceipt> {
    std::fs::create_dir_all(out_dir)?;

    let txt = export_plain_text(doc, true);
    let alto = export_alto_xml(doc, space);
    let page_xml = export_page_xml(doc, space);
    let tei_p5 = export_tei_p5_xml(doc);
    let hocr = export_hocr_xhtml(doc, space);
    let svg = export_geometry_overlay_svg(doc, space);
    let md = export_markdown_inspection_report(doc);
    let pdf = export_searchable_pdf(doc, page_image, space)?;

    let alto_rep = validate_alto_against_document(&alto, doc)?;
    let arch_rep = validate_archival_exports(doc, &page_xml, &tei_p5, &hocr)?;
    let pdf_audit = verify_searchable_pdf_alignment(doc, &pdf, space, 2.0, 0.75)?;

    let mut hashes = BTreeMap::new();
    let mut write_and_hash = |name: &str, bytes: &[u8]| -> LsResult<()> {
        let mut h = Sha256::new();
        h.update(bytes);
        hashes.insert(name.to_string(), format!("{:x}", h.finalize()));
        std::fs::write(out_dir.join(name), bytes)?;
        Ok(())
    };

    write_and_hash("transcript.txt", txt.as_bytes())?;
    write_and_hash("transcript.alto.xml", alto.as_bytes())?;
    write_and_hash("layout.page.xml", page_xml.as_bytes())?;
    write_and_hash("transcript.tei.xml", tei_p5.as_bytes())?;
    write_and_hash("transcript.hocr", hocr.as_bytes())?;
    write_and_hash("overlay.svg", svg.as_bytes())?;
    write_and_hash("inspection_report.md", md.as_bytes())?;
    write_and_hash("searchable.pdf", &pdf)?;

    let space_label = match space {
        CoordinateSpace::Original => "original",
        CoordinateSpace::Dewarped => "dewarped",
    }
    .to_string();
    let receipt = ExportBundleReceipt {
        page_id: doc.page_id.clone(),
        coordinate_space: space_label,
        files_sha256: hashes,
        pdf_alignment_passed: pdf_audit.passed,
        alto_validation_passed: alto_rep.valid,
        archival_validation_passed: arch_rep.findings.is_empty(),
    };
    std::fs::write(
        out_dir.join("export_receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    Ok(receipt)
}
