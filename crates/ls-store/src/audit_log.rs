use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use chrono::Utc;
use ls_types::{ErrorCode, LineScribeError, LsResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainedAuditEntry {
    pub seq: u64,
    pub timestamp: String,
    pub event_kind: String,
    pub page_id: String,
    pub detail: String,
    pub prev_entry_sha256: String,
    pub entry_sha256: String,
}

impl ChainedAuditEntry {
    pub fn compute_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.seq.to_le_bytes());
        h.update(self.timestamp.as_bytes());
        h.update(self.event_kind.as_bytes());
        h.update(self.page_id.as_bytes());
        h.update(self.detail.as_bytes());
        h.update(self.prev_entry_sha256.as_bytes());
        format!("{:x}", h.finalize())
    }
}

/// Append a hash-chained entry to an immutable JSONL audit log.
pub fn append_audit_event(
    log_path: &Path,
    event_kind: &str,
    page_id: &str,
    detail: &str,
) -> LsResult<ChainedAuditEntry> {
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let existing = if log_path.exists() {
        read_and_verify_audit_log(log_path)?
    } else {
        Vec::new()
    };

    let seq = existing.len() as u64 + 1;
    let prev = existing
        .last()
        .map(|e| e.entry_sha256.clone())
        .unwrap_or_else(|| "0".repeat(64));

    let mut entry = ChainedAuditEntry {
        seq,
        timestamp: Utc::now().to_rfc3339(),
        event_kind: event_kind.to_string(),
        page_id: page_id.to_string(),
        detail: detail.to_string(),
        prev_entry_sha256: prev,
        entry_sha256: String::new(),
    };
    entry.entry_sha256 = entry.compute_hash();

    let mut f = OpenOptions::new().create(true).append(true).open(log_path)?;
    writeln!(f, "{}", serde_json::to_string(&entry)?)?;
    f.sync_all()?;
    Ok(entry)
}

/// Read and cryptographically verify every hash link in the audit log.
pub fn read_and_verify_audit_log(log_path: &Path) -> LsResult<Vec<ChainedAuditEntry>> {
    let raw = fs::read_to_string(log_path)?;
    let mut entries = Vec::new();
    let mut expected_prev = "0".repeat(64);
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: ChainedAuditEntry = serde_json::from_str(trimmed)?;
        if entry.prev_entry_sha256 != expected_prev {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!("audit log chain break at line {}", idx + 1),
            });
        }
        let actual = entry.compute_hash();
        if actual != entry.entry_sha256 {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!("audit log hash mismatch at line {}", idx + 1),
            });
        }
        expected_prev = entry.entry_sha256.clone();
        entries.push(entry);
    }
    Ok(entries)
}
