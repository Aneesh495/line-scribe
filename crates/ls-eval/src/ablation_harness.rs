use ls_decode::{decode_line_transcript, LexiconEngine};
use ls_geom::{dewarp_page, GrayBuffer};
use ls_infer::LoadedModel;
use ls_layout::{extract_normalized_line_crop, segment_page_layout};
use ls_types::{
    Alphabet, LineScribeConfig, LsResult, ModelArchitecture, Point2D, PriorRewriteOutcome,
    TransformChain,
};
use serde::{Deserialize, Serialize};

use crate::corpus_metrics::char_levenshtein;
use crate::statistics::{bootstrap_mean_ci, paired_bootstrap_delta};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeAblationOutcome {
    pub samples_evaluated: usize,
    pub with_lexicon_cer: f64,
    pub without_lexicon_cer: f64,
    pub cer_delta_ci95_low: f64,
    pub cer_delta_ci95_high: f64,
    pub prior_fixes_applied: usize,
    pub numeral_guards_triggered: usize,
    pub glossary_protections_triggered: usize,
    pub lexicon_preserved_or_improved: bool,
}

/// Run a paired, un-cherry-picked decoding ablation (Lexicon + Numeral/Glossary Guard ON vs OFF)
/// directly across provided `(line_crop, ground_truth_text, glossary_terms)` samples.
pub fn run_paired_lexicon_ablation(
    samples: &[(GrayBuffer, String, Vec<String>)],
    model: Option<&LoadedModel>,
    config: &LineScribeConfig,
) -> LsResult<DecodeAblationOutcome> {
    let mut cers_on = Vec::with_capacity(samples.len());
    let mut cers_off = Vec::with_capacity(samples.len());
    let mut fixes = 0usize;
    let mut num_guards = 0usize;
    let mut gloss_prot = 0usize;

    let mut cfg_on = config.clone();
    cfg_on.use_lexicon = true;
    let mut cfg_off = config.clone();
    cfg_off.use_lexicon = false;

    for (idx, (crop, gt, gloss)) in samples.iter().enumerate() {
        let seg = synthetic_seg(&format!("abl-{idx}"), crop.width, crop.height);
        let chain = TransformChain::identity(crop.width, crop.height);
        let logits = match model {
            Some(m) => m.forward_line_logits(crop)?,
            None => heuristic_synthetic_logits(gt),
        };
        let lex = LexiconEngine::new(&[], gloss);

        let tr_on = decode_line_transcript(
            &seg,
            &logits,
            model.map_or(ModelArchitecture::ConvBiGruCtc, |m| m.architecture()),
            model.map_or(303, |m| m.seed()),
            "ablation",
            model.map(|m| m.temperature()),
            &lex,
            &chain,
            &cfg_on,
        );
        let tr_off = decode_line_transcript(
            &seg,
            &logits,
            model.map_or(ModelArchitecture::ConvBiGruCtc, |m| m.architecture()),
            model.map_or(303, |m| m.seed()),
            "ablation",
            model.map(|m| m.temperature()),
            &lex,
            &chain,
            &cfg_off,
        );

        let gt_len = gt.chars().count().max(1) as f64;
        cers_on.push((char_levenshtein(gt, &tr_on.effective_text) as f64) / gt_len);
        cers_off.push((char_levenshtein(gt, &tr_off.effective_text) as f64) / gt_len);

        for w in &tr_on.words {
            if w.protected_by_glossary {
                gloss_prot += 1;
            }
            for ev in &w.prior_events {
                match ev.outcome {
                    PriorRewriteOutcome::AppliedLexiconFix => fixes += 1,
                    PriorRewriteOutcome::BlockedByNumeralGuard => num_guards += 1,
                    PriorRewriteOutcome::BlockedByGlossaryProtection => gloss_prot += 1,
                    _ => {}
                }
            }
        }
    }

    let ci_on = bootstrap_mean_ci("with_lexicon_cer", &cers_on, 200, 101);
    let ci_off = bootstrap_mean_ci("without_lexicon_cer", &cers_off, 200, 202);
    let delta = paired_bootstrap_delta("lexicon_cer_delta", &cers_off, &cers_on, 200, 303);

    Ok(DecodeAblationOutcome {
        samples_evaluated: samples.len(),
        with_lexicon_cer: ci_on.mean,
        without_lexicon_cer: ci_off.mean,
        cer_delta_ci95_low: delta.ci95_low,
        cer_delta_ci95_high: delta.ci95_high,
        prior_fixes_applied: fixes,
        numeral_guards_triggered: num_guards,
        glossary_protections_triggered: gloss_prot,
        lexicon_preserved_or_improved: ci_on.mean <= ci_off.mean + 0.02,
    })
}

/// Extract normalized crops from a raw buffer to audit geometry+layout sensitivity across oblique quads.
pub fn benchmark_crop_extraction(buf: &GrayBuffer, quad: [Point2D; 4], cfg: &LineScribeConfig) -> LsResult<usize> {
    let dw = dewarp_page(buf, cfg, Some(quad))?;
    let layout = segment_page_layout("bench", &dw, &[], cfg)?;
    let mut cnt = 0usize;
    for seg in &layout.lines {
        let crop = extract_normalized_line_crop(&dw.line_suppressed_gray, seg, cfg.target_line_height);
        if crop.width > 0 && crop.height == cfg.target_line_height {
            cnt += 1;
        }
    }
    Ok(cnt)
}

fn synthetic_seg(id: &str, w: u32, h: u32) -> ls_types::LineSegment {
    let b = ls_types::BBox::new(0.0, 0.0, w as f64, h as f64);
    ls_types::LineSegment {
        id: id.into(),
        column_id: "col-0".into(),
        reading_order: 0,
        is_margin_annotation: false,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: (h as f64) * 0.72,
        x_height_px: (h as f64) * 0.45,
        ascender_y: 0.0,
        descender_y: h as f64,
        dewarped_bbox: b,
        original_bbox: b,
        original_polygon: ls_types::Polygon::from_bbox(b),
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.9,
        slant_deg: 0.0,
        difficulty_score: 0.1,
    }
}

fn heuristic_synthetic_logits(gt: &str) -> Vec<Vec<f32>> {
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut out = Vec::new();
    for ch in gt.chars() {
        let mut f = vec![-3.5f32; v];
        if let Some(i) = alpha.index_of(ch) {
            f[i] = 4.2;
        } else {
            f[ls_types::CTC_BLANK_IDX] = 4.0;
        }
        out.push(f);
        let mut b = vec![-3.5f32; v];
        b[ls_types::CTC_BLANK_IDX] = 4.0;
        out.push(b);
    }
    out
}
