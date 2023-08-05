use ls_types::PageDocument;

/// Export reading-ordered plain text transcript, skipping excluded lines.
pub fn export_plain_text(doc: &PageDocument, include_margin_tags: bool) -> String {
    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);

    let mut out = Vec::new();
    for line in &lines_sorted {
        let excluded = doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == line.line_id)
            .is_some_and(|s| s.excluded);
        if excluded {
            continue;
        }
        let text = line.effective_text.trim();
        if text.is_empty() {
            continue;
        }
        if include_margin_tags && line.is_margin_annotation {
            out.push(format!("[margin] {text}"));
        } else {
            out.push(text.to_string());
        }
    }
    out.join("\n")
}
