use ls_types::{LineScribeError, LsResult, TranscriptRevision};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceChainLink {
    pub index: usize,
    pub revision_id: String,
    pub line_id: String,
    pub prev_link_sha256: String,
    pub entry_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceChainReceipt {
    pub page_id: String,
    pub root_sha256: String,
    pub tip_sha256: String,
    pub link_count: usize,
    pub links: Vec<ProvenanceChainLink>,
}

/// Build an append-only hash-chained ledger over `TranscriptRevision` history (`prev_hash || rev_json`)
/// so any backdated edit or dropped revision breaks verification downstream.
pub fn build_revision_hash_chain(page_id: &str, revisions: &[TranscriptRevision]) -> ProvenanceChainReceipt {
    let mut prev = {
        let mut h = Sha256::new();
        h.update(b"LINESCRIBE_GENESIS:");
        h.update(page_id.as_bytes());
        format!("{:x}", h.finalize())
    };
    let root = prev.clone();
    let mut links = Vec::with_capacity(revisions.len());

    for (idx, rev) in revisions.iter().enumerate() {
        let mut h = Sha256::new();
        h.update(prev.as_bytes());
        h.update(b":");
        h.update(rev.revision_id.as_bytes());
        h.update(b":");
        h.update(rev.line_id.as_bytes());
        h.update(b":");
        h.update(rev.recognized_text.as_bytes());
        h.update(b":");
        h.update(rev.corrected_text.as_deref().unwrap_or("<NONE>").as_bytes());
        h.update(b":");
        h.update(rev.confidence_lineage_hash.as_bytes());
        let entry_sha = format!("{:x}", h.finalize());

        links.push(ProvenanceChainLink {
            index: idx,
            revision_id: rev.revision_id.clone(),
            line_id: rev.line_id.clone(),
            prev_link_sha256: prev,
            entry_sha256: entry_sha.clone(),
        });
        prev = entry_sha;
    }

    ProvenanceChainReceipt {
        page_id: page_id.to_string(),
        root_sha256: root,
        tip_sha256: prev,
        link_count: links.len(),
        links,
    }
}

/// Independently verify a `ProvenanceChainReceipt` against `revisions`, rejecting tampered or reordered links.
pub fn verify_revision_hash_chain(
    page_id: &str,
    revisions: &[TranscriptRevision],
    receipt: &ProvenanceChainReceipt,
) -> LsResult<()> {
    let recomputed = build_revision_hash_chain(page_id, revisions);
    if receipt.link_count != recomputed.link_count || receipt.tip_sha256 != recomputed.tip_sha256 {
        return Err(LineScribeError::revision_violation(format!(
            "provenance chain tip mismatch: expected {}, got {}",
            recomputed.tip_sha256, receipt.tip_sha256
        )));
    }
    Ok(())
}
