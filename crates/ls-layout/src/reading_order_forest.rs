use std::collections::HashMap;

use ls_types::{LineTranscript, PageDocument};
use serde::{Deserialize, Serialize};

use crate::margin_callout_resolver::resolve_margin_callout_bindings;
use crate::paragraph_grouper::group_lines_into_paragraphs;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentOutlineNode {
    pub column_id: String,
    pub paragraph_id: String,
    pub line_ids: Vec<String>,
    pub attached_margin_ids: Vec<String>,
    pub summary_preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentStructureTree {
    pub page_id: String,
    pub column_count: usize,
    pub paragraph_count: usize,
    pub margin_attachment_count: usize,
    pub nodes: Vec<DocumentOutlineNode>,
}

/// Construct a hierarchical Page -> Column -> Paragraph -> BodyLine + AttachedMarginCallout tree
/// preserving reading order and transcript previews across an analyzed `PageDocument`.
pub fn build_document_structure_tree(doc: &PageDocument) -> DocumentStructureTree {
    let paragraphs = group_lines_into_paragraphs(&doc.layout.lines);
    let mut text_map: HashMap<String, String> = HashMap::new();
    let mut line_map: HashMap<&str, &LineTranscript> = HashMap::new();
    for l in &doc.lines {
        text_map.insert(l.line_id.clone(), l.effective_text.clone());
        line_map.insert(l.line_id.as_str(), l);
    }

    let callouts = resolve_margin_callout_bindings(
        &doc.layout.lines,
        &doc.layout.margin_annotations,
        Some(&text_map),
    );
    let mut margins_by_anchor: HashMap<String, Vec<String>> = HashMap::new();
    for cb in &callouts {
        margins_by_anchor
            .entry(cb.target_body_line_id.clone())
            .or_default()
            .push(cb.margin_line_id.clone());
    }

    let mut nodes = Vec::with_capacity(paragraphs.len());
    for pg in &paragraphs {
        let mut attached = Vec::new();
        let mut preview_parts = Vec::new();
        for lid in &pg.line_ids {
            if let Some(ms) = margins_by_anchor.get(lid) {
                attached.extend(ms.iter().cloned());
            }
            if let Some(tr) = line_map.get(lid.as_str()) {
                let snippet = tr.effective_text.trim();
                if !snippet.is_empty() && preview_parts.len() < 2 {
                    preview_parts.push(snippet.to_string());
                }
            }
        }
        nodes.push(DocumentOutlineNode {
            column_id: pg.column_id.clone(),
            paragraph_id: pg.paragraph_id.clone(),
            line_ids: pg.line_ids.clone(),
            attached_margin_ids: attached,
            summary_preview: preview_parts.join(" / "),
        });
    }

    DocumentStructureTree {
        page_id: doc.page_id.clone(),
        column_count: doc.layout.columns.len(),
        paragraph_count: paragraphs.len(),
        margin_attachment_count: callouts.len(),
        nodes,
    }
}

/// Format `DocumentStructureTree` as a concise nested Markdown structural outline.
pub fn format_structure_tree_markdown(tree: &DocumentStructureTree) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Page Layout Hierarchy: `{}` ({} columns, {} paragraphs)\n\n",
        tree.page_id, tree.column_count, tree.paragraph_count
    ));
    for n in &tree.nodes {
        out.push_str(&format!(
            "- **{}** (`{}` | {} lines): `{}`",
            n.paragraph_id,
            n.column_id,
            n.line_ids.len(),
            n.summary_preview
        ));
        if !n.attached_margin_ids.is_empty() {
            out.push_str(&format!(" [margins: {}]", n.attached_margin_ids.join(", ")));
        }
        out.push('\n');
    }
    out
}
