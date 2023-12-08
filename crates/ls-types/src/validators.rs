use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::{LineScribeError, LsResult};
use crate::geometry::BBox;
use crate::recognition::LineTranscript;
use crate::revision::PageDocument;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentInvariantReport {
    pub page_id: String,
    pub lines_checked: usize,
    pub words_checked: usize,
    pub revisions_checked: usize,
    pub lineage_intact: bool,
    pub reading_order_contiguous: bool,
    pub bounds_valid: bool,
    pub violations: Vec<String>,
}

/// Deep structural and provenance invariant validator for `PageDocument`.
/// Checks finite bounded boxes in both coordinate spaces, non-negative contiguous reading order,
/// unique IDs across columns/lines/words, immutable recognized-vs-effective derivations, and
/// unbroken revision lineage hashes.
pub fn validate_page_document_invariants(doc: &PageDocument) -> LsResult<DocumentInvariantReport> {
    let mut violations = Vec::new();
    if doc.page_id.trim().is_empty() {
        violations.push("page_id must not be empty".into());
    }
    if doc.original_width == 0
        || doc.original_height == 0
        || doc.dewarped_width == 0
        || doc.dewarped_height == 0
    {
        violations.push("page dimensions must be positive in both spaces".into());
    }
    if doc.undo_cursor > doc.revisions.len() {
        violations.push(format!(
            "undo_cursor {} exceeds revisions len {}",
            doc.undo_cursor,
            doc.revisions.len()
        ));
    }

    let mut line_ids = HashSet::new();
    let mut word_ids = HashSet::new();
    let mut orders = Vec::with_capacity(doc.lines.len());
    let mut bounds_valid = true;
    let mut lineage_intact = true;
    let mut words_checked = 0usize;

    for line in &doc.lines {
        if !line_ids.insert(line.line_id.clone()) {
            violations.push(format!("duplicate line_id '{}'", line.line_id));
        }
        orders.push(line.reading_order);

        if !bbox_within_dims(&line.dewarped_bbox, doc.dewarped_width, doc.dewarped_height) {
            bounds_valid = false;
            violations.push(format!(
                "line '{}' dewarped_bbox out of page bounds ({}x{})",
                line.line_id, doc.dewarped_width, doc.dewarped_height
            ));
        }
        if !bbox_within_dims(&line.original_bbox, doc.original_width, doc.original_height) {
            bounds_valid = false;
            violations.push(format!(
                "line '{}' original_bbox out of page bounds ({}x{})",
                line.line_id, doc.original_width, doc.original_height
            ));
        }
        if let Err(err) = check_line_text_lineage(line) {
            lineage_intact = false;
            violations.push(err);
        }

        for (w_idx, w) in line.words.iter().enumerate() {
            words_checked += 1;
            if !word_ids.insert((line.line_id.clone(), w.id.clone())) {
                violations.push(format!("duplicate word_id '{}' in '{}'", w.id, line.line_id));
            }
            if w.word_index != w_idx {
                violations.push(format!(
                    "word '{}' in '{}' has index {} != {}",
                    w.id, line.line_id, w.word_index, w_idx
                ));
            }
            if !w.dewarped_bbox.is_valid() || !w.original_bbox.is_valid() {
                bounds_valid = false;
                violations.push(format!("invalid word bbox '{}' in '{}'", w.id, line.line_id));
            }
            let expected_eff = w.corrected_text.as_deref().unwrap_or(&w.recognized_text);
            if w.effective_text != expected_eff {
                lineage_intact = false;
                violations.push(format!(
                    "word '{}' effective_text '{}' != derived '{}'",
                    w.id, w.effective_text, expected_eff
                ));
            }
            if !(0.0..=1.0).contains(&w.confidence) {
                violations.push(format!("word '{}' confidence {} out of [0,1]", w.id, w.confidence));
            }
        }
    }

    orders.sort_unstable();
    let reading_order_contiguous = orders.iter().enumerate().all(|(i, &o)| i == o);
    if !reading_order_contiguous {
        violations.push("reading_order indices are not contiguous 0..N-1".into());
    }

    let line_map: std::collections::HashMap<&str, &LineTranscript> =
        doc.lines.iter().map(|l| (l.line_id.as_str(), l)).collect();
    for rev in &doc.revisions {
        if let Some(line) = line_map.get(rev.line_id.as_str()) {
            if let Err(e) = rev.validate_against_line(line, doc.original_width, doc.original_height) {
                lineage_intact = false;
                violations.push(e.to_string());
            }
        }
    }

    Ok(DocumentInvariantReport {
        page_id: doc.page_id.clone(),
        lines_checked: doc.lines.len(),
        words_checked,
        revisions_checked: doc.revisions.len(),
        lineage_intact,
        reading_order_contiguous,
        bounds_valid,
        violations,
    })
}

/// Strictly require that `PageDocument` passes all structural and provenance checks.
pub fn assert_page_document_valid(doc: &PageDocument) -> LsResult<DocumentInvariantReport> {
    let report = validate_page_document_invariants(doc)?;
    if !report.violations.is_empty() {
        return Err(LineScribeError::revision_violation(
            report.violations.join("; "),
        ));
    }
    Ok(report)
}

fn check_line_text_lineage(line: &LineTranscript) -> Result<(), String> {
    if line.confidence_lineage_hash != line.lattice.confidence_lineage_hash {
        return Err(format!(
            "line '{}' confidence_lineage_hash '{}' != lattice hash '{}'",
            line.line_id, line.confidence_lineage_hash, line.lattice.confidence_lineage_hash
        ));
    }
    if !(0.0..=1.0).contains(&line.confidence) {
        return Err(format!(
            "line '{}' confidence {} outside [0, 1]",
            line.line_id, line.confidence
        ));
    }
    if let Some(corr) = &line.corrected_text {
        if &line.effective_text != corr {
            return Err(format!(
                "line '{}' corrected_text '{}' != effective_text '{}'",
                line.line_id, corr, line.effective_text
            ));
        }
    } else if line.effective_text != line.recognized_text {
        return Err(format!(
            "line '{}' unrecognized effective_text '{}' != recognized_text '{}'",
            line.line_id, line.effective_text, line.recognized_text
        ));
    }
    Ok(())
}

fn bbox_within_dims(b: &BBox, w: u32, h: u32) -> bool {
    b.is_valid()
        && b.x >= -1.0
        && b.y >= -1.0
        && b.x2() <= (w as f64) + 1.0
        && b.y2() <= (h as f64) + 1.0
}
