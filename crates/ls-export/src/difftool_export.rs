use ls_types::PageDocument;

fn html_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export a standalone self-contained HTML redline report showing side-by-side
/// `recognized_text` vs operator `corrected_text`, unchanged confidence lineage hashes,
/// and reading order tags.
pub fn export_revision_diff_html(doc: &PageDocument) -> String {
    let mut out = String::new();
    out.push_str("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n");
    out.push_str(&format!("<title>Line Scribe Redline Diff: {}</title>\n", html_esc(&doc.page_id)));
    out.push_str("<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;color:#0f172a}table{width:100%;border-collapse:collapse;font-size:13px}th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:left}th{background:#f1f5f9}.del{background:#fee2e2;text-decoration:line-through}.ins{background:#ccfbf1;font-weight:600}.badge{font-size:11px;padding:1px 6px;border-radius:4px;background:#e2e8f0}</style></head><body>\n");
    out.push_str(&format!("<h1>Transcript Redline Diff: {}</h1>\n", html_esc(&doc.source_filename)));
    out.push_str(&format!(
        "<p>Page ID: <code>{}</code> | SHA-256: <code>{}</code> | Revisions: {}</p>\n",
        html_esc(&doc.page_id),
        html_esc(&doc.input_sha256[..12.min(doc.input_sha256.len())]),
        doc.revisions.len()
    ));
    out.push_str("<table><thead><tr><th>#</th><th>Line</th><th>Recognized</th><th>Effective / Corrected</th><th>Lineage Hash</th></tr></thead><tbody>\n");

    let mut lines = doc.lines.clone();
    lines.sort_by_key(|l| l.reading_order);
    for l in &lines {
        let mut rec_html = String::new();
        let mut eff_html = String::new();
        for (idx, w) in l.words.iter().enumerate() {
            if idx > 0 {
                rec_html.push(' ');
                eff_html.push(' ');
            }
            if let Some(corr) = &w.corrected_text {
                rec_html.push_str(&format!("<span class=\"del\">{}</span>", html_esc(&w.recognized_text)));
                eff_html.push_str(&format!("<span class=\"ins\">{}</span>", html_esc(corr)));
            } else {
                rec_html.push_str(&html_esc(&w.recognized_text));
                eff_html.push_str(&html_esc(&w.effective_text));
            }
        }
        let lin_short = &l.confidence_lineage_hash[..10.min(l.confidence_lineage_hash.len())];
        out.push_str(&format!(
            "<tr><td>{}</td><td><code>{}</code>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td></tr>\n",
            l.reading_order + 1,
            html_esc(&l.line_id),
            if l.is_margin_annotation { " <span class=\"badge\">margin</span>" } else { "" },
            rec_html,
            eff_html,
            html_esc(lin_short)
        ));
    }
    out.push_str("</tbody></table></body></html>\n");
    out
}
