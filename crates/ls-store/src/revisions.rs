use chrono::Utc;
use ls_types::{
    LineScribeError, LineTranscript, LsResult, PageDocument, ReviewMarker, RevisionAction,
    TranscriptRevision, WorklistStatus,
};
use uuid::Uuid;

fn recompute_line_effective(line: &mut LineTranscript) {
    let eff: Vec<&str> = line
        .words
        .iter()
        .map(|w| w.effective_text.as_str())
        .collect();
    let joined = eff.join(" ");
    line.effective_text = joined.clone();
    if line.words.iter().any(|w| w.corrected_text.is_some()) {
        line.corrected_text = Some(joined);
    } else {
        line.corrected_text = None;
    }
}

/// Apply a single word correction, enforcing G05 invariants (recognized_text & confidence_lineage immutable,
/// valid bounding boxes, separate recognized vs corrected storage) and recording undoable history.
pub fn apply_word_correction(
    doc: &mut PageDocument,
    line_id: &str,
    word_id: &str,
    new_text: &str,
    actor: &str,
    note: &str,
) -> LsResult<TranscriptRevision> {
    let line_idx = doc
        .lines
        .iter()
        .position(|l| l.line_id == line_id)
        .ok_or_else(|| LineScribeError::invalid_input(format!("unknown line_id '{line_id}'")))?;

    let word_idx = doc.lines[line_idx]
        .words
        .iter()
        .position(|w| w.id == word_id)
        .ok_or_else(|| LineScribeError::invalid_input(format!("unknown word_id '{word_id}'")))?;

    let prev_word_corr = doc.lines[line_idx].words[word_idx].corrected_text.clone();
    let word_orig_bbox = doc.lines[line_idx].words[word_idx].original_bbox;
    let word_dew_bbox = doc.lines[line_idx].words[word_idx].dewarped_bbox;

    let parent_id = if doc.undo_cursor > 0 {
        doc.revisions
            .get(doc.undo_cursor - 1)
            .map(|r| r.revision_id.clone())
    } else {
        None
    };

    let rev = TranscriptRevision {
        revision_id: Uuid::new_v4().to_string(),
        parent_revision_id: parent_id,
        page_id: doc.page_id.clone(),
        line_id: line_id.to_string(),
        word_id: Some(word_id.to_string()),
        action: RevisionAction::EditWord,
        recognized_text: doc.lines[line_idx].recognized_text.clone(),
        corrected_text: Some(new_text.to_string()),
        previous_corrected_text: prev_word_corr,
        confidence_lineage_hash: doc.lines[line_idx].confidence_lineage_hash.clone(),
        dewarped_bbox: word_dew_bbox,
        original_bbox: word_orig_bbox,
        actor: actor.to_string(),
        note: note.to_string(),
        created_at: Utc::now().to_rfc3339(),
    };

    rev.validate_against_line(&doc.lines[line_idx], doc.original_width, doc.original_height)?;

    // Truncate redo tail
    doc.revisions.truncate(doc.undo_cursor);

    let w = &mut doc.lines[line_idx].words[word_idx];
    w.corrected_text = Some(new_text.to_string());
    w.effective_text = new_text.to_string();
    recompute_line_effective(&mut doc.lines[line_idx]);

    doc.revisions.push(rev.clone());
    doc.undo_cursor = doc.revisions.len();
    doc.status = WorklistStatus::Reviewed;
    doc.updated_at = Utc::now().to_rfc3339();
    Ok(rev)
}

/// Apply a group selection correction across multiple `(line_id, word_id, new_text)` targets atomically.
pub fn apply_group_correction(
    doc: &mut PageDocument,
    edits: &[(String, String, String)],
    actor: &str,
    note: &str,
) -> LsResult<Vec<TranscriptRevision>> {
    if edits.is_empty() {
        return Err(LineScribeError::invalid_input("group correction requires at least one edit"));
    }
    let mut snapshot = doc.clone();
    let mut created = Vec::with_capacity(edits.len());
    for (line_id, word_id, new_text) in edits {
        let mut rev = apply_word_correction(&mut snapshot, line_id, word_id, new_text, actor, note)?;
        rev.action = RevisionAction::GroupCorrection;
        if let Some(last) = snapshot.revisions.last_mut() {
            last.action = RevisionAction::GroupCorrection;
        }
        created.push(rev);
    }
    *doc = snapshot;
    Ok(created)
}

/// Validate and append an externally constructed revision (used to reject invalid mutations in G05).
pub fn apply_checked_revision(doc: &mut PageDocument, rev: TranscriptRevision) -> LsResult<()> {
    let line_idx = doc
        .lines
        .iter()
        .position(|l| l.line_id == rev.line_id)
        .ok_or_else(|| LineScribeError::revision_violation(format!("unknown line_id '{}'", rev.line_id)))?;
    rev.validate_against_line(&doc.lines[line_idx], doc.original_width, doc.original_height)?;

    if let Some(word_id) = &rev.word_id {
        let new_txt = rev
            .corrected_text
            .clone()
            .unwrap_or_else(|| rev.recognized_text.clone());
        apply_word_correction(doc, &rev.line_id, word_id, &new_txt, &rev.actor, &rev.note)?;
        Ok(())
    } else {
        Err(LineScribeError::revision_violation(
            "revision must target a valid word_id",
        ))
    }
}

pub fn undo_revision(doc: &mut PageDocument) -> LsResult<Option<TranscriptRevision>> {
    if doc.undo_cursor == 0 {
        return Ok(None);
    }
    let rev = doc.revisions[doc.undo_cursor - 1].clone();
    if let (Some(word_id), Some(line)) = (
        &rev.word_id,
        doc.lines.iter_mut().find(|l| l.line_id == rev.line_id),
    ) {
        if let Some(w) = line.words.iter_mut().find(|w| w.id == *word_id) {
            w.corrected_text = rev.previous_corrected_text.clone();
            w.effective_text = w
                .corrected_text
                .clone()
                .unwrap_or_else(|| w.recognized_text.clone());
        }
        recompute_line_effective(line);
    }
    doc.undo_cursor -= 1;
    doc.updated_at = Utc::now().to_rfc3339();
    Ok(Some(rev))
}

pub fn redo_revision(doc: &mut PageDocument) -> LsResult<Option<TranscriptRevision>> {
    if doc.undo_cursor >= doc.revisions.len() {
        return Ok(None);
    }
    let rev = doc.revisions[doc.undo_cursor].clone();
    if let (Some(word_id), Some(line)) = (
        &rev.word_id,
        doc.lines.iter_mut().find(|l| l.line_id == rev.line_id),
    ) {
        if let Some(w) = line.words.iter_mut().find(|w| w.id == *word_id) {
            w.corrected_text = rev.corrected_text.clone();
            w.effective_text = w
                .corrected_text
                .clone()
                .unwrap_or_else(|| w.recognized_text.clone());
        }
        recompute_line_effective(line);
    }
    doc.undo_cursor += 1;
    doc.updated_at = Utc::now().to_rfc3339();
    Ok(Some(rev))
}

pub fn override_quality_rejection(
    doc: &mut PageDocument,
    line_id: &str,
    override_reason: &str,
    actor: &str,
) -> LsResult<()> {
    let line = doc
        .lines
        .iter_mut()
        .find(|l| l.line_id == line_id)
        .ok_or_else(|| LineScribeError::invalid_input(format!("unknown line_id '{line_id}'")))?;
    let prev = match &line.review_marker {
        ReviewMarker::QualityRejected { reason, .. } => reason.clone(),
        ReviewMarker::DifficultHand { note } => note.clone(),
        ReviewMarker::UserOverridden { previous_reason, .. } => previous_reason.clone(),
        ReviewMarker::None => "none".into(),
    };
    line.review_marker = ReviewMarker::UserOverridden {
        previous_reason: prev,
        override_reason: override_reason.to_string(),
        actor: actor.to_string(),
        timestamp: Utc::now().to_rfc3339(),
    };
    doc.status = WorklistStatus::Reviewed;
    doc.updated_at = Utc::now().to_rfc3339();
    Ok(())
}

pub fn set_line_excluded(doc: &mut PageDocument, line_id: &str, excluded: bool) -> LsResult<()> {
    let seg = doc
        .layout
        .lines
        .iter_mut()
        .find(|s| s.id == line_id)
        .ok_or_else(|| LineScribeError::invalid_input(format!("unknown line_id '{line_id}'")))?;
    seg.excluded = excluded;
    doc.updated_at = Utc::now().to_rfc3339();
    Ok(())
}

pub fn mark_line_difficult(doc: &mut PageDocument, line_id: &str, note: &str) -> LsResult<()> {
    let seg = doc
        .layout
        .lines
        .iter_mut()
        .find(|s| s.id == line_id)
        .ok_or_else(|| LineScribeError::invalid_input(format!("unknown line_id '{line_id}'")))?;
    seg.is_difficult_hand = true;
    if let Some(line) = doc.lines.iter_mut().find(|l| l.line_id == line_id) {
        line.review_marker = ReviewMarker::DifficultHand {
            note: note.to_string(),
        };
    }
    doc.updated_at = Utc::now().to_rfc3339();
    Ok(())
}
