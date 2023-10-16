use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use chrono::Utc;
use ls_types::{LsResult, WorklistStatus};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorklistCheckpointRecord {
    pub batch_id: String,
    pub page_id: String,
    pub stage: WorklistStatus,
    pub timestamp: String,
}

/// Append-only crash-recovery checkpoint journal for interrupted batch jobs.
pub fn append_worklist_checkpoint(
    journal_path: &Path,
    batch_id: &str,
    page_id: &str,
    stage: WorklistStatus,
) -> LsResult<()> {
    if let Some(parent) = journal_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let rec = WorklistCheckpointRecord {
        batch_id: batch_id.to_string(),
        page_id: page_id.to_string(),
        stage,
        timestamp: Utc::now().to_rfc3339(),
    };
    let mut f = OpenOptions::new().create(true).append(true).open(journal_path)?;
    writeln!(f, "{}", serde_json::to_string(&rec)?)?;
    f.sync_all()?;
    Ok(())
}

/// Replay journal entries to recover the latest persisted stage per `page_id` for a batch.
pub fn replay_batch_checkpoints(
    journal_path: &Path,
    batch_id: &str,
) -> LsResult<std::collections::HashMap<String, WorklistStatus>> {
    let mut map = std::collections::HashMap::new();
    if !journal_path.exists() {
        return Ok(map);
    }
    let raw = fs::read_to_string(journal_path)?;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<WorklistCheckpointRecord>(trimmed) {
            if rec.batch_id == batch_id {
                map.insert(rec.page_id, rec.stage);
            }
        }
    }
    Ok(map)
}
