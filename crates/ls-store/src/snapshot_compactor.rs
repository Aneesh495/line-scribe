use std::collections::HashMap;
use std::path::Path;

use ls_types::{encode_wire_frame, decode_wire_frame, LineScribeError, LsResult, PageDocument, ErrorCode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::crypto_provenance::{build_revision_hash_chain, ProvenanceChainReceipt};
use crate::worklist::{write_atomic_bytes, WorkbenchStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactedShardEntry {
    pub page_id: String,
    pub input_sha256: String,
    pub writer_id: String,
    pub document_id: String,
    pub line_count: usize,
    pub provenance_tip: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactedArchiveBundle {
    pub shard_id: String,
    pub created_at: String,
    pub entry_count: usize,
    pub entries: Vec<CompactedShardEntry>,
    pub documents: Vec<PageDocument>,
    pub provenances: Vec<ProvenanceChainReceipt>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionReport {
    pub shard_id: String,
    pub pages_packed: usize,
    pub duplicate_inputs_skipped: usize,
    pub total_lines: usize,
    pub wire_bytes: usize,
    pub payload_sha256: String,
}

/// Deduplicate `PageDocument` records by `input_sha256`, compute per-page cryptographic
/// revision chains, and serialize into a self-verifying `LSWF` portable binary archive shard.
pub fn pack_compacted_archive_shard(
    out_file: &Path,
    shard_id: &str,
    docs: &[PageDocument],
) -> LsResult<CompactionReport> {
    let mut seen_hashes: HashMap<String, usize> = HashMap::new();
    let mut unique_docs = Vec::new();
    let mut entries = Vec::new();
    let mut provenances = Vec::new();
    let mut dup_skipped = 0usize;

    let mut ordered = docs.to_vec();
    ordered.sort_by(|a, b| a.page_id.cmp(&b.page_id));

    for doc in ordered {
        if seen_hashes.contains_key(&doc.input_sha256) {
            dup_skipped += 1;
            continue;
        }
        seen_hashes.insert(doc.input_sha256.clone(), unique_docs.len());
        let chain = build_revision_hash_chain(&doc.page_id, &doc.revisions);
        entries.push(CompactedShardEntry {
            page_id: doc.page_id.clone(),
            input_sha256: doc.input_sha256.clone(),
            writer_id: doc.writer_id.clone(),
            document_id: doc.document_id.clone(),
            line_count: doc.lines.len(),
            provenance_tip: chain.tip_sha256.clone(),
        });
        provenances.push(chain);
        unique_docs.push(doc);
    }

    let total_lines: usize = unique_docs.iter().map(|d| d.lines.len()).sum();
    let bundle = CompactedArchiveBundle {
        shard_id: shard_id.to_string(),
        created_at: chrono::Utc::now().to_rfc3339(),
        entry_count: entries.len(),
        entries,
        documents: unique_docs,
        provenances,
    };

    let wire = encode_wire_frame("line_scribe.compacted_archive.v1", &bundle)?;
    write_atomic_bytes(out_file, &wire)?;
    let wire_sha = format!("{:x}", Sha256::digest(&wire));

    Ok(CompactionReport {
        shard_id: shard_id.to_string(),
        pages_packed: bundle.entry_count,
        duplicate_inputs_skipped: dup_skipped,
        total_lines,
        wire_bytes: wire.len(),
        payload_sha256: wire_sha,
    })
}

/// Read a compacted `LSWF` archive shard and independently verify SHA-256 framing AND every page's provenance chain.
pub fn unpack_and_verify_archive_shard(shard_path: &Path) -> LsResult<CompactedArchiveBundle> {
    let raw = std::fs::read(shard_path)?;
    let (_summary, bundle): (_, CompactedArchiveBundle) =
        decode_wire_frame(&raw, Some("line_scribe.compacted_archive.v1"))?;
    if bundle.documents.len() != bundle.provenances.len() {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: "shard document count does not match provenance count".into(),
        });
    }
    for (doc, prov) in bundle.documents.iter().zip(bundle.provenances.iter()) {
        crate::crypto_provenance::verify_revision_hash_chain(&doc.page_id, &doc.revisions, prov)?;
    }
    Ok(bundle)
}

/// Reconcile a list of candidate page imports against an existing `WorkbenchStore` without mutating SQLite,
/// classifying each candidate into new vs exact-duplicate `input_sha256`.
pub fn reconcile_import_candidates(
    store: &WorkbenchStore,
    candidates: &[PageDocument],
) -> LsResult<(Vec<String>, Vec<String>)> {
    let existing = store.list_all_documents()?;
    let existing_hashes: std::collections::HashSet<String> =
        existing.into_iter().map(|d| d.input_sha256).collect();
    let mut new_ids = Vec::new();
    let mut duplicate_ids = Vec::new();
    for cand in candidates {
        if existing_hashes.contains(&cand.input_sha256) {
            duplicate_ids.push(cand.page_id.clone());
        } else {
            new_ids.push(cand.page_id.clone());
        }
    }
    Ok((new_ids, duplicate_ids))
}
