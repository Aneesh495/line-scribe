use std::path::Path;

use ls_types::{LsResult, PageDocument};
use serde::{Deserialize, Serialize};

use crate::worklist::{write_atomic_bytes, WorklistItem};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveManifestSnapshot {
    pub exported_at: String,
    pub total_pages: usize,
    pub total_lines: usize,
    pub total_revisions: usize,
    pub worklist: Vec<WorklistItem>,
}

/// Write a compact portable archive index JSON summarizing worklist completion, revision counts,
/// and per-page input SHA-256 fingerprints without mutating stored SQLite state.
pub fn write_worklist_snapshot_manifest(
    out_path: &Path,
    docs: &[PageDocument],
    items: &[WorklistItem],
) -> LsResult<ArchiveManifestSnapshot> {
    let snap = ArchiveManifestSnapshot {
        exported_at: chrono::Utc::now().to_rfc3339(),
        total_pages: docs.len(),
        total_lines: docs.iter().map(|d| d.lines.len()).sum(),
        total_revisions: docs.iter().map(|d| d.revisions.len()).sum(),
        worklist: items.to_vec(),
    };
    write_atomic_bytes(out_path, &serde_json::to_vec_pretty(&snap)?)?;
    Ok(snap)
}
