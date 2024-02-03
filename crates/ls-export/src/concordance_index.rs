use std::collections::BTreeMap;

use ls_types::{BBox, PageDocument};
use serde::{Deserialize, Serialize};

use crate::alto::CoordinateSpace;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcordanceOccurrence {
    pub page_id: String,
    pub source_filename: String,
    pub line_id: String,
    pub word_id: String,
    pub reading_order: usize,
    pub left_context: String,
    pub keyword: String,
    pub right_context: String,
    pub corrected_by_human: bool,
    pub protected_by_glossary: bool,
    pub confidence: f32,
    pub bbox: BBox,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusConcordance {
    pub unique_terms: usize,
    pub total_occurrences: usize,
    pub entries: BTreeMap<String, Vec<ConcordanceOccurrence>>,
}

/// Build an alphabetical Key-Word-In-Context (KWIC) concordance across transcribed pages,
/// retaining left/right word windows, operator edit flags, glossary flags, and exact page bounding boxes.
pub fn build_corpus_concordance(
    docs: &[PageDocument],
    space: CoordinateSpace,
    context_window_words: usize,
) -> CorpusConcordance {
    let mut entries: BTreeMap<String, Vec<ConcordanceOccurrence>> = BTreeMap::new();
    let mut total = 0usize;
    let win = context_window_words.clamp(1, 8);

    for doc in docs {
        let mut sorted = doc.lines.clone();
        sorted.sort_by_key(|l| l.reading_order);

        for line in &sorted {
            let excluded = doc
                .layout
                .lines
                .iter()
                .find(|s| s.id == line.line_id)
                .is_some_and(|s| s.excluded);
            if excluded || line.words.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = line.words.iter().map(|w| w.effective_text.as_str()).collect();
            for (idx, w) in line.words.iter().enumerate() {
                let norm = w
                    .effective_text
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                if norm.is_empty() {
                    continue;
                }

                let left_start = idx.saturating_sub(win);
                let right_end = (idx + 1 + win).min(tokens.len());
                let left_ctx = tokens[left_start..idx].join(" ");
                let right_ctx = if idx + 1 < right_end {
                    tokens[idx + 1..right_end].join(" ")
                } else {
                    String::new()
                };

                let bbox = match space {
                    CoordinateSpace::Original => w.original_bbox,
                    CoordinateSpace::Dewarped => w.dewarped_bbox,
                };

                entries.entry(norm).or_default().push(ConcordanceOccurrence {
                    page_id: doc.page_id.clone(),
                    source_filename: doc.source_filename.clone(),
                    line_id: line.line_id.clone(),
                    word_id: w.id.clone(),
                    reading_order: line.reading_order,
                    left_context: left_ctx,
                    keyword: w.effective_text.clone(),
                    right_context: right_ctx,
                    corrected_by_human: w.corrected_text.is_some(),
                    protected_by_glossary: w.protected_by_glossary,
                    confidence: w.confidence,
                    bbox,
                });
                total += 1;
            }
        }
    }

    CorpusConcordance {
        unique_terms: entries.len(),
        total_occurrences: total,
        entries,
    }
}

/// Export top terms from `CorpusConcordance` to RFC-4180 CSV rows for spreadsheet or citation audit.
pub fn export_concordance_csv(conc: &CorpusConcordance) -> String {
    let mut out = String::from(
        "term,page_id,line_id,reading_order,left_context,keyword,right_context,corrected,glossary_protected,confidence,x,y,w,h\n",
    );
    for (term, occs) in &conc.entries {
        for o in occs {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{:.4},{:.1},{:.1},{:.1},{:.1}\n",
                csv_esc(term),
                csv_esc(&o.page_id),
                csv_esc(&o.line_id),
                o.reading_order,
                csv_esc(&o.left_context),
                csv_esc(&o.keyword),
                csv_esc(&o.right_context),
                o.corrected_by_human,
                o.protected_by_glossary,
                o.confidence,
                o.bbox.x,
                o.bbox.y,
                o.bbox.width,
                o.bbox.height
            ));
        }
    }
    out
}

fn csv_esc(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}
