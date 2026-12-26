use ls_types::{
    LineScribeConfig, LineSegment, LineTranscript, ModelArchitecture, ReviewMarker, TransformChain,
};

use crate::lattice::decode_ctc_lattice;
use crate::lexicon::LexiconEngine;

/// Decode a segmented line's raw neural logits into a full calibrated LineTranscript
/// with lattice, char spans, word spans, prior-rewrite audit, and quality rejection marker.
#[allow(clippy::too_many_arguments)]
pub fn decode_line_transcript(
    line: &LineSegment,
    raw_logits: &[Vec<f32>],
    architecture: ModelArchitecture,
    model_seed: u64,
    model_version: &str,
    temperature_override: Option<f32>,
    lexicon: &LexiconEngine,
    chain: &TransformChain,
    config: &LineScribeConfig,
) -> LineTranscript {
    let (lattice, char_spans) = decode_ctc_lattice(
        &line.id,
        raw_logits,
        line.dewarped_bbox.width,
        architecture,
        model_seed,
        model_version,
        config,
        temperature_override,
    );

    let (decoded_text, words) =
        lexicon.apply_to_line(line, &lattice.raw_ctc_text, &char_spans, chain, config);

    let quality_score = lattice.mean_confidence * (0.5 + 0.5 * line.contrast_score.min(1.0));
    let review_marker = if quality_score < config.quality_rejection_threshold || decoded_text.trim().is_empty() {
        ReviewMarker::QualityRejected {
            reason: if decoded_text.trim().is_empty() {
                "empty recognition output".into()
            } else {
                format!(
                    "calibrated confidence/contrast score {:.3} below threshold {:.3}",
                    quality_score, config.quality_rejection_threshold
                )
            },
            score: quality_score,
            threshold: config.quality_rejection_threshold,
        }
    } else if line.is_difficult_hand {
        ReviewMarker::DifficultHand {
            note: format!(
                "high difficulty score ({:.2}, slant {:.1} deg)",
                line.difficulty_score, line.slant_deg
            ),
        }
    } else {
        ReviewMarker::None
    };

    LineTranscript {
        line_id: line.id.clone(),
        reading_order: line.reading_order,
        is_margin_annotation: line.is_margin_annotation,
        recognized_text: decoded_text.clone(),
        corrected_text: None,
        effective_text: decoded_text,
        dewarped_bbox: line.dewarped_bbox,
        original_bbox: line.original_bbox,
        confidence: lattice.mean_confidence,
        confidence_lineage_hash: lattice.confidence_lineage_hash.clone(),
        review_marker,
        words,
        char_spans,
        lattice,
    }
}
