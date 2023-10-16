use std::path::Path;

use ls_types::{ActiveLearningRecord, LsResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::worklist::write_atomic_bytes;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveLearningBundleManifest {
    pub bundle_id: String,
    pub record_count: usize,
    pub writers_count: usize,
    pub records_sha256: String,
    pub license: String,
}

/// Package consented active-learning records into a standalone JSONL + manifest bundle
/// strictly separated from model training/test splits.
pub fn write_active_learning_bundle(
    out_dir: &Path,
    bundle_id: &str,
    records: &[ActiveLearningRecord],
) -> LsResult<ActiveLearningBundleManifest> {
    std::fs::create_dir_all(out_dir)?;
    let mut jsonl = String::new();
    let mut writers = std::collections::HashSet::new();
    for r in records {
        if !r.consented {
            continue;
        }
        writers.insert(r.writer_id.clone());
        jsonl.push_str(&serde_json::to_string(r)?);
        jsonl.push('\n');
    }

    let mut h = Sha256::new();
    h.update(jsonl.as_bytes());
    let records_sha = format!("{:x}", h.finalize());
    write_atomic_bytes(&out_dir.join("active_learning_records.jsonl"), jsonl.as_bytes())?;

    let manifest = ActiveLearningBundleManifest {
        bundle_id: bundle_id.to_string(),
        record_count: records.iter().filter(|r| r.consented).count(),
        writers_count: writers.len(),
        records_sha256: records_sha,
        license: "consented-user-corrections".into(),
    };
    write_atomic_bytes(
        &out_dir.join("active_learning_bundle_manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(manifest)
}
