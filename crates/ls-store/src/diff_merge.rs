use ls_types::{PageDocument, TranscriptRevision};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordEditDiff {
    pub line_id: String,
    pub word_id: String,
    pub recognized_text: String,
    pub corrected_text: String,
    pub confidence: f32,
    pub lineage_hash: String,
}

/// Produce a clean diff of all human corrections against the immutable recognized baseline.
pub fn diff_document_corrections(doc: &PageDocument) -> Vec<WordEditDiff> {
    let mut diffs = Vec::new();
    for line in &doc.lines {
        for w in &line.words {
            if let Some(corr) = &w.corrected_text {
                if corr != &w.recognized_text {
                    diffs.push(WordEditDiff {
                        line_id: line.line_id.clone(),
                        word_id: w.id.clone(),
                        recognized_text: w.recognized_text.clone(),
                        corrected_text: corr.clone(),
                        confidence: w.confidence,
                        lineage_hash: line.confidence_lineage_hash.clone(),
                    });
                }
            }
        }
    }
    diffs
}

/// Verify revision chain parent-child integrity and cursor consistency.
pub fn audit_revision_chain(revisions: &[TranscriptRevision], undo_cursor: usize) -> Result<(), String> {
    if undo_cursor > revisions.len() {
        return Err(format!(
            "undo_cursor {} exceeds revisions length {}",
            undo_cursor,
            revisions.len()
        ));
    }
    for (idx, rev) in revisions.iter().enumerate() {
        if rev.revision_id.is_empty() {
            return Err(format!("revision at index {idx} has empty revision_id"));
        }
        if idx > 0 {
            if let Some(pid) = &rev.parent_revision_id {
                if pid != &revisions[idx - 1].revision_id {
                    return Err(format!(
                        "revision {idx} parent '{}' != previous '{}'",
                        pid,
                        revisions[idx - 1].revision_id
                    ));
                }
            }
        }
    }
    Ok(())
}
