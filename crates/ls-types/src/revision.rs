use serde::{Deserialize, Serialize};

use crate::error::{LineScribeError, LsResult};
use crate::geometry::BBox;
use crate::layout::PageLayout;
use crate::recognition::LineTranscript;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RevisionAction {
    InitialRecognition,
    EditWord,
    GroupCorrection,
    ExcludeRegion,
    MarkDifficultHand,
    OverrideQualityRejection,
    Undo,
    Redo,
}

/// Immutable audit record for every transcript edit, group edit, or override.
/// Preserves recognized_text and confidence_lineage_hash separately from corrected_text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptRevision {
    pub revision_id: String,
    pub parent_revision_id: Option<String>,
    pub page_id: String,
    pub line_id: String,
    pub word_id: Option<String>,
    pub action: RevisionAction,
    pub recognized_text: String,
    pub corrected_text: Option<String>,
    pub previous_corrected_text: Option<String>,
    pub confidence_lineage_hash: String,
    pub dewarped_bbox: BBox,
    pub original_bbox: BBox,
    pub actor: String,
    pub note: String,
    pub created_at: String,
}

impl TranscriptRevision {
    /// Enforce G05 invariants: never allow alternate text projection to mutate recognized_text,
    /// confidence lineage, or violate valid original/dewarped bounding boxes.
    pub fn validate_against_line(&self, line: &LineTranscript, page_w: u32, page_h: u32) -> LsResult<()> {
        if self.recognized_text != line.recognized_text {
            return Err(LineScribeError::revision_violation(format!(
                "alternate text projection attempted: revision recognized_text '{}' != immutable '{}'",
                self.recognized_text, line.recognized_text
            )));
        }
        if self.confidence_lineage_hash != line.confidence_lineage_hash {
            return Err(LineScribeError::revision_violation(format!(
                "confidence lineage altered: revision '{}' != immutable '{}'",
                self.confidence_lineage_hash, line.confidence_lineage_hash
            )));
        }
        if !self.original_bbox.is_valid() || !self.dewarped_bbox.is_valid() {
            return Err(LineScribeError::revision_violation(
                "revision bounding box has non-positive or non-finite dimensions",
            ));
        }
        if self.original_bbox.x < -4.0
            || self.original_bbox.y < -4.0
            || self.original_bbox.x2() > (page_w as f64) + 4.0
            || self.original_bbox.y2() > (page_h as f64) + 4.0
        {
            return Err(LineScribeError::revision_violation(format!(
                "original_bbox ({:.1},{:.1},{:.1},{:.1}) exceeds page bounds {}x{}",
                self.original_bbox.x,
                self.original_bbox.y,
                self.original_bbox.width,
                self.original_bbox.height,
                page_w,
                page_h
            )));
        }
        if self.original_bbox.iou(&line.original_bbox) < 0.05 {
            return Err(LineScribeError::revision_violation(format!(
                "wrong bounding box: revision box does not overlap line '{}' original_bbox",
                line.line_id
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorklistStatus {
    Pending,
    Preprocessed,
    Segmented,
    Recognized,
    Reviewed,
    Exported,
    Failed,
    Interrupted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveLearningRecord {
    pub sample_id: String,
    pub consented: bool,
    pub page_id: String,
    pub line_id: String,
    pub word_id: Option<String>,
    pub writer_id: String,
    pub document_id: String,
    pub template_id: String,
    pub preprocessing_spec: String,
    pub recognized_text: String,
    pub corrected_text: String,
    pub image_crop_sha256: String,
    pub split_tag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageDocument {
    pub page_id: String,
    pub source_filename: String,
    pub input_sha256: String,
    pub writer_id: String,
    pub document_id: String,
    pub template_id: String,
    pub consented_for_active_learning: bool,
    pub original_width: u32,
    pub original_height: u32,
    pub dewarped_width: u32,
    pub dewarped_height: u32,
    pub status: WorklistStatus,
    pub transform_chain: crate::geometry::TransformChain,
    pub round_trip_audit: crate::geometry::RoundTripAudit,
    pub layout: PageLayout,
    pub lines: Vec<LineTranscript>,
    pub revisions: Vec<TranscriptRevision>,
    pub undo_cursor: usize,
    pub glossary: Vec<String>,
    pub last_error: Option<String>,
    pub updated_at: String,
}
