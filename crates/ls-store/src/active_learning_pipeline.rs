use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use ls_types::{ActiveLearningRecord, LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::active_learning::SplitLeakageReference;
use crate::worklist::write_atomic_bytes;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurationPolicy {
    pub preprocessing_spec: String,
    pub max_records_per_writer: usize,
    pub include_uncorrected_difficult_lines: bool,
    pub require_double_check_for_overrides: bool,
}

impl Default for CurationPolicy {
    fn default() -> Self {
        Self {
            preprocessing_spec: "dewarp-v1-h48".into(),
            max_records_per_writer: 50,
            include_uncorrected_difficult_lines: true,
            require_double_check_for_overrides: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratedAlDatasetStats {
    pub exported_records: usize,
    pub unique_writers: usize,
    pub corrected_records: usize,
    pub difficult_hand_records: usize,
    pub excluded_non_consented: usize,
    pub skipped_writer_cap: usize,
    pub by_writer_counts: BTreeMap<String, usize>,
    pub jsonl_sha256: String,
}

/// Curate an isolated, consented active-learning dataset from `docs`, strictly enforcing:
/// 1) Explicit opt-in (`consented_for_active_learning == true`)
/// 2) Zero writer, document, or template overlap with held-out training/val/test splits
/// 3) Per-writer stratification cap preventing writer overfitting
/// 4) Deduplication by `(image_crop_sha256, corrected_text)`
pub fn curate_isolated_active_learning_dataset(
    docs: &[PageDocument],
    leakage_ref: &SplitLeakageReference,
    policy: &CurationPolicy,
    out_dir: &Path,
) -> LsResult<CuratedAlDatasetStats> {
    std::fs::create_dir_all(out_dir)?;

    let mut records: Vec<ActiveLearningRecord> = Vec::new();
    let mut seen_dedup: HashSet<(String, String)> = HashSet::new();
    let mut by_writer: BTreeMap<String, usize> = BTreeMap::new();
    let mut excluded_non_consented = 0usize;
    let mut skipped_writer_cap = 0usize;
    let mut corrected_cnt = 0usize;
    let mut difficult_cnt = 0usize;

    let mut sorted_docs = docs.to_vec();
    sorted_docs.sort_by(|a, b| a.page_id.cmp(&b.page_id));

    for doc in &sorted_docs {
        if !doc.consented_for_active_learning {
            excluded_non_consented += 1;
            continue;
        }
        if leakage_ref.writer_ids.contains(&doc.writer_id)
            || leakage_ref.document_ids.contains(&doc.document_id)
            || leakage_ref.template_ids.contains(&doc.template_id)
        {
            return Err(LineScribeError::leakage(format!(
                "active learning curation aborted: page '{}' shares writer/doc/template with held-out eval split",
                doc.page_id
            )));
        }

        let mut lines = doc.lines.clone();
        lines.sort_by_key(|l| l.reading_order);

        for line in &lines {
            let seg_opt = doc.layout.lines.iter().find(|s| s.id == line.line_id);
            if seg_opt.is_some_and(|s| s.excluded) {
                continue;
            }
            let is_difficult = seg_opt.is_some_and(|s| s.is_difficult_hand)
                || matches!(line.review_marker, ls_types::ReviewMarker::DifficultHand { .. });
            let has_correction = line.corrected_text.is_some()
                || line.words.iter().any(|w| w.corrected_text.is_some());

            if !has_correction && !(policy.include_uncorrected_difficult_lines && is_difficult) {
                continue;
            }

            let cur_w_cnt = by_writer.get(&doc.writer_id).copied().unwrap_or(0);
            if cur_w_cnt >= policy.max_records_per_writer.max(1) {
                skipped_writer_cap += 1;
                continue;
            }

            let crop_sha = {
                let mut h = Sha256::new();
                h.update(doc.input_sha256.as_bytes());
                h.update(b":");
                h.update(line.line_id.as_bytes());
                h.update(b":");
                h.update(policy.preprocessing_spec.as_bytes());
                format!("{:x}", h.finalize())
            };

            if !seen_dedup.insert((crop_sha.clone(), line.effective_text.clone())) {
                continue;
            }

            if has_correction {
                corrected_cnt += 1;
            }
            if is_difficult {
                difficult_cnt += 1;
            }
            *by_writer.entry(doc.writer_id.clone()).or_insert(0) += 1;

            records.push(ActiveLearningRecord {
                sample_id: format!("al_{}_{}", doc.page_id, line.line_id),
                consented: true,
                page_id: doc.page_id.clone(),
                line_id: line.line_id.clone(),
                word_id: None,
                writer_id: doc.writer_id.clone(),
                document_id: doc.document_id.clone(),
                template_id: doc.template_id.clone(),
                preprocessing_spec: policy.preprocessing_spec.clone(),
                recognized_text: line.recognized_text.clone(),
                corrected_text: line.effective_text.clone(),
                image_crop_sha256: crop_sha,
                split_tag: "active_learning_isolated".into(),
            });
        }
    }

    let mut jsonl = String::new();
    for rec in &records {
        jsonl.push_str(&serde_json::to_string(rec)?);
        jsonl.push('\n');
    }
    let jsonl_sha = format!("{:x}", Sha256::digest(jsonl.as_bytes()));
    write_atomic_bytes(&out_dir.join("curated_active_learning.jsonl"), jsonl.as_bytes())?;

    let stats = CuratedAlDatasetStats {
        exported_records: records.len(),
        unique_writers: by_writer.len(),
        corrected_records: corrected_cnt,
        difficult_hand_records: difficult_cnt,
        excluded_non_consented,
        skipped_writer_cap,
        by_writer_counts: by_writer,
        jsonl_sha256: jsonl_sha,
    };
    write_atomic_bytes(
        &out_dir.join("curation_stats.json"),
        &serde_json::to_vec_pretty(&stats)?,
    )?;

    Ok(stats)
}
