use ls_types::PageDocument;

fn html_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export a standalone multi-page archival Flipbook HTML reader with reading-order badges,
/// margin callout highlights, hover recognized/corrected diff tooltips, and print-ready styling.
pub fn export_multipage_html_flipbook(title: &str, docs: &[PageDocument]) -> String {
    let mut out = String::new();
    out.push_str("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n");
    out.push_str(&format!("<title>{}</title>\n", html_esc(title)));
    out.push_str("<style>");
    out.push_str("body{font-family:system-ui,sans-serif;background:#f8fafc;color:#0f172a;margin:0;padding:24px}");
    out.push_str(".page-card{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin-bottom:24px;box-shadow:0 1px 3px rgba(0,0,0,.05)}");
    out.push_str(".page-head{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid #e2e8f0;padding-bottom:8px;margin-bottom:12px}");
    out.push_str(".line-row{display:flex;gap:12px;padding:4px 0;border-bottom:1px dashed #f1f5f9;font-size:14px}");
    out.push_str(".line-idx{font-family:monospace;color:#64748b;width:36px;flex-shrink:0}");
    out.push_str(".margin-tag{background:#fef3c7;color:#92400e;font-size:11px;padding:1px 6px;border-radius:4px;margin-right:6px}");
    out.push_str(".edited-tok{background:#ccfbf1;padding:0 3px;border-radius:3px;font-weight:600}");
    out.push_str("</style></head><body>\n");
    out.push_str(&format!("<h1>{}</h1>\n", html_esc(title)));
    out.push_str(&format!("<p>{} archival page(s) compiled by Line Scribe.</p>\n", docs.len()));

    for (p_idx, d) in docs.iter().enumerate() {
        out.push_str("<section class=\"page-card\">\n");
        out.push_str("<div class=\"page-head\">");
        out.push_str(&format!(
            "<h2>Page {}: {}</h2>",
            p_idx + 1,
            html_esc(&d.source_filename)
        ));
        out.push_str(&format!(
            "<span style=\"font-size:12px;color:#475569\">id=<code>{}</code> | sha=<code>{}</code> | max_rt={:.3} px</span>",
            html_esc(&d.page_id),
            html_esc(&d.input_sha256[..12.min(d.input_sha256.len())]),
            d.round_trip_audit.max_error_px
        ));
        out.push_str("</div>\n");

        let mut sorted = d.lines.clone();
        sorted.sort_by_key(|l| l.reading_order);
        for l in &sorted {
            out.push_str("<div class=\"line-row\">");
            out.push_str(&format!("<span class=\"line-idx\">#{:02}</span>", l.reading_order + 1));
            out.push_str("<div>");
            if l.is_margin_annotation {
                out.push_str("<span class=\"margin-tag\">margin</span>");
            }
            for (wi, w) in l.words.iter().enumerate() {
                if wi > 0 {
                    out.push(' ');
                }
                if let Some(corr) = &w.corrected_text {
                    out.push_str(&format!(
                        "<span class=\"edited-tok\" title=\"Recognized: {}\">{}</span>",
                        html_esc(&w.recognized_text),
                        html_esc(corr)
                    ));
                } else {
                    out.push_str(&html_esc(&w.effective_text));
                }
            }
            if l.words.is_empty() {
                out.push_str(&html_esc(&l.effective_text));
            }
            out.push_str("</div></div>\n");
        }
        out.push_str("</section>\n");
    }

    out.push_str("</body></html>\n");
    out
}
