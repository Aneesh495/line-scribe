use ls_types::PageDocument;

/// Generate a concise Markdown provenance and correction inspection report for a PageDocument.
pub fn export_markdown_inspection_report(doc: &PageDocument) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Line Scribe Page Report: `{}`\n\n", doc.page_id));
    out.push_str(&format!("- Source file: `{}` (`{}`)\n", doc.source_filename, &doc.input_sha256[..12.min(doc.input_sha256.len())]));
    out.push_str(&format!("- Original size: {}x{} px | Dewarped size: {}x{} px\n", doc.original_width, doc.original_height, doc.dewarped_width, doc.dewarped_height));
    out.push_str(&format!("- Round-trip max error: {:.4} px (passed={})\n", doc.round_trip_audit.max_error_px, doc.round_trip_audit.passed));
    out.push_str(&format!("- Columns: {} | Margin annotations: {} | Lines: {}\n\n", doc.layout.columns.len(), doc.layout.margin_annotations.len(), doc.lines.len()));

    out.push_str("| Order | Line ID | Margin | Conf | Recognized | Effective | Lineage |\n");
    out.push_str("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n");
    let mut sorted = doc.lines.clone();
    sorted.sort_by_key(|l| l.reading_order);
    for l in &sorted {
        let lin = &l.confidence_lineage_hash[..10.min(l.confidence_lineage_hash.len())];
        out.push_str(&format!(
            "| {} | `{}` | {} | {:.3} | `{}` | `{}` | `{}` |\n",
            l.reading_order + 1,
            l.line_id,
            l.is_margin_annotation,
            l.confidence,
            l.recognized_text.replace('|', "\\|"),
            l.effective_text.replace('|', "\\|"),
            lin
        ));
    }
    out
}
