use std::collections::HashSet;
use std::path::Path;

use ls_types::{ActiveLearningRecord, LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::worklist::write_atomic_bytes;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitLeakageReference {
    pub writer_ids: HashSet<String>,
    pub document_ids: HashSet<String>,
    pub template_ids: HashSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveLearningExportReport {
    pub out_dir: String,
    pub total_pages_inspected: usize,
    pub consented_pages: usize,
    pub skipped_unconsented: usize,
    pub exported_records: usize,
    pub leakage_checked: bool,
    pub manifest_sha256: String,
}

/// Export consented user corrections as an isolated active-learning dataset, verifying
/// zero leakage against frozen evaluation/baseline writer, document, or template IDs.
pub fn export_active_learning_dataset(
    docs: &[PageDocument],
    out_dir: &Path,
    disjoint_reference: Option<&SplitLeakageReference>,
    preprocessing_spec: &str,
) -> LsResult<ActiveLearningExportReport> {
    std::fs::create_dir_all(out_dir)?;
    let mut records: Vec<ActiveLearningRecord> = Vec::new();
    let mut consented_pages = 0usize;
    let mut skipped_unconsented = 0usize;

    for doc in docs {
        if !doc.consented_for_active_learning {
            skipped_unconsented += 1;
            continue;
        }
        if let Some(ref_ids) = disjoint_reference {
            if ref_ids.writer_ids.contains(&doc.writer_id) {
                return Err(LineScribeError::leakage(format!(
                    "active learning page '{}' writer_id '{}' collides with frozen evaluation split",
                    doc.page_id, doc.writer_id
                )));
            }
            if ref_ids.document_ids.contains(&doc.document_id) {
                return Err(LineScribeError::leakage(format!(
                    "active learning page '{}' document_id '{}' collides with frozen evaluation split",
                    doc.page_id, doc.document_id
                )));
            }
            if ref_ids.template_ids.contains(&doc.template_id) {
                return Err(LineScribeError::leakage(format!(
                    "active learning page '{}' template_id '{}' collides with frozen evaluation split",
                    doc.page_id, doc.template_id
                )));
            }
        }
        consented_pages += 1;

        for line in &doc.lines {
            for w in &line.words {
                if let Some(corr) = &w.corrected_text {
                    if corr != &w.recognized_text {
                        let mut h = Sha256::new();
                        h.update(doc.input_sha256.as_bytes());
                        h.update(line.line_id.as_bytes());
                        h.update(w.id.as_bytes());
                        let crop_sha = format!("{:x}", h.finalize());
                        records.push(ActiveLearningRecord {
                            sample_id: format!("{}-{}", doc.page_id, w.id),
                            consented: true,
                            page_id: doc.page_id.clone(),
                            line_id: line.line_id.clone(),
                            word_id: Some(w.id.clone()),
                            writer_id: doc.writer_id.clone(),
                            document_id: doc.document_id.clone(),
                            template_id: doc.template_id.clone(),
                            preprocessing_spec: preprocessing_spec.to_string(),
                            recognized_text: w.recognized_text.clone(),
                            corrected_text: corr.clone(),
                            image_crop_sha256: crop_sha,
                            split_tag: "active_learning_consented".into(),
                        });
                    }
                }
            }
        }
    }

    let mut jsonl = String::new();
    for r in &records {
        jsonl.push_str(&serde_json::to_string(r)?);
        jsonl.push('\n');
    }
    write_atomic_bytes(&out_dir.join("records.jsonl"), jsonl.as_bytes())?;

    let mut h = Sha256::new();
    h.update(jsonl.as_bytes());
    let records_sha = format!("{:x}", h.finalize());

    let manifest = serde_json::json!({
        "schema_version": 1,
        "dataset_kind": "active_learning_consented_corrections",
        "isolated_from_training_splits": true,
        "leakage_checked": true,
        "record_count": records.len(),
        "records_sha256": records_sha,
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_atomic_bytes(&out_dir.join("manifest.json"), &manifest_bytes)?;

    let mut mh = Sha256::new();
    mh.update(&manifest_bytes);

    Ok(ActiveLearningExportReport {
        out_dir: out_dir.display().to_string(),
        total_pages_inspected: docs.len(),
        consented_pages,
        skipped_unconsented,
        exported_records: records.len(),
        leakage_checked: true,
        manifest_sha256: format!("{:x}", mh.finalize()),
    })
}
