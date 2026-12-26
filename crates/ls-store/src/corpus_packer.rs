use std::fs;
use std::path::Path;

use ls_types::{ErrorCode, LineScribeError, LsResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::worklist::write_atomic_bytes;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardManifestEntry {
    pub shard_name: String,
    pub record_count: usize,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardedPackReport {
    pub total_records: usize,
    pub total_bytes: u64,
    pub shards: Vec<ShardManifestEntry>,
}

/// Stream records into bounded byte-size JSONL shards while enforcing total storage cap.
pub fn pack_sharded_jsonl(
    out_dir: &Path,
    records: &[String],
    max_shard_bytes: u64,
    storage_cap_bytes: u64,
) -> LsResult<ShardedPackReport> {
    fs::create_dir_all(out_dir)?;
    let mut shards = Vec::new();
    let mut cur_buf = String::new();
    let mut cur_count = 0usize;
    let mut total_bytes = 0u64;

    let flush_shard = |shards: &mut Vec<ShardManifestEntry>, buf: &mut String, cnt: &mut usize, total: &mut u64| -> LsResult<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let next_total = *total + (buf.len() as u64);
        if next_total > storage_cap_bytes {
            return Err(LineScribeError::ResourceBoundExceeded {
                code: ErrorCode::ResourceBoundExceeded,
                resource: "sharded_pack_bytes".into(),
                observed: next_total,
                limit: storage_cap_bytes,
            });
        }
        let name = format!("shard_{:04}.jsonl", shards.len());
        let bytes = buf.as_bytes();
        write_atomic_bytes(&out_dir.join(&name), bytes)?;
        let mut h = Sha256::new();
        h.update(bytes);
        shards.push(ShardManifestEntry {
            shard_name: name,
            record_count: *cnt,
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", h.finalize()),
        });
        *total = next_total;
        buf.clear();
        *cnt = 0;
        Ok(())
    };

    for rec in records {
        let line_len = rec.len() as u64 + 1;
        if !cur_buf.is_empty() && (cur_buf.len() as u64 + line_len) > max_shard_bytes.max(128) {
            flush_shard(&mut shards, &mut cur_buf, &mut cur_count, &mut total_bytes)?;
        }
        cur_buf.push_str(rec);
        cur_buf.push('\n');
        cur_count += 1;
    }
    flush_shard(&mut shards, &mut cur_buf, &mut cur_count, &mut total_bytes)?;

    let rep = ShardedPackReport {
        total_records: records.len(),
        total_bytes,
        shards,
    };
    write_atomic_bytes(&out_dir.join("shards_manifest.json"), &serde_json::to_vec_pretty(&rep)?)?;
    Ok(rep)
}
