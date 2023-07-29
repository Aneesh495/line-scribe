use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::ModelArchitecture;
use crate::geometry::BBox;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharPosterior {
    pub ch: char,
    pub prob: f32,
    pub log_prob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameEmission {
    pub frame_idx: usize,
    pub x_start_px: f32,
    pub x_end_px: f32,
    pub top_k: Vec<CharPosterior>,
    pub blank_prob: f32,
    pub entropy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharSpan {
    pub char_index: usize,
    pub ch: char,
    pub frame_start: usize,
    pub frame_end: usize,
    pub x_px: f32,
    pub width_px: f32,
    pub confidence: f32,
    pub entropy: f32,
    pub uncertain: bool,
    pub is_ambiguous: bool,
    pub ambiguity_pair: Option<String>,
    pub ligature_hint: Option<String>,
    pub attn_peak_frame: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorRewriteOutcome {
    AppliedLexiconFix,
    BlockedByNumeralGuard,
    BlockedByGlossaryProtection,
    FlaggedAmbiguous,
    RejectedLowMargin,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriorRewriteEvent {
    pub word_index: usize,
    pub char_index: usize,
    pub original_char: char,
    pub proposed_char: char,
    pub original_word: String,
    pub proposed_word: String,
    pub prior_score_delta: f32,
    pub outcome: PriorRewriteOutcome,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReviewMarker {
    None,
    QualityRejected {
        reason: String,
        score: f32,
        threshold: f32,
    },
    DifficultHand {
        note: String,
    },
    UserOverridden {
        previous_reason: String,
        override_reason: String,
        actor: String,
        timestamp: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordSpan {
    pub id: String,
    pub line_id: String,
    pub word_index: usize,
    /// Immutable output from recognizer/lattice decoder before human edit.
    pub recognized_text: String,
    /// Optional human correction; None until edited.
    pub corrected_text: Option<String>,
    /// Effective text = corrected_text.unwrap_or(recognized_text).
    pub effective_text: String,
    pub dewarped_bbox: BBox,
    pub original_bbox: BBox,
    pub confidence: f32,
    pub uncertain: bool,
    pub flagged_ambiguous: bool,
    pub protected_by_glossary: bool,
    pub prior_events: Vec<PriorRewriteEvent>,
    pub char_spans: Vec<CharSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineLattice {
    pub line_id: String,
    pub model_architecture: ModelArchitecture,
    pub model_seed: u64,
    pub model_version: String,
    pub temperature: f32,
    pub num_frames: usize,
    pub raw_ctc_text: String,
    pub beam_top_k: Vec<(String, f32)>,
    pub frames: Vec<FrameEmission>,
    pub mean_confidence: f32,
    pub min_char_confidence: f32,
    pub mean_entropy: f32,
    pub confidence_lineage_hash: String,
}

impl LineLattice {
    /// Compute immutable SHA-256 lineage hash over model predictions and per-frame emissions.
    pub fn compute_lineage_hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.line_id.as_bytes());
        hasher.update(format!("{:?}:{}", self.model_architecture, self.model_seed).as_bytes());
        hasher.update(self.raw_ctc_text.as_bytes());
        for f in &self.frames {
            hasher.update(f.frame_idx.to_le_bytes());
            hasher.update(f.blank_prob.to_bits().to_le_bytes());
            for c in &f.top_k {
                let mut buf = [0u8; 4];
                let s = c.ch.encode_utf8(&mut buf);
                hasher.update(s.as_bytes());
                hasher.update(c.prob.to_bits().to_le_bytes());
            }
        }
        format!("{:x}", hasher.finalize())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineTranscript {
    pub line_id: String,
    pub reading_order: usize,
    pub is_margin_annotation: bool,
    pub recognized_text: String,
    pub corrected_text: Option<String>,
    pub effective_text: String,
    pub dewarped_bbox: BBox,
    pub original_bbox: BBox,
    pub confidence: f32,
    pub confidence_lineage_hash: String,
    pub review_marker: ReviewMarker,
    pub words: Vec<WordSpan>,
    pub char_spans: Vec<CharSpan>,
    pub lattice: LineLattice,
}
