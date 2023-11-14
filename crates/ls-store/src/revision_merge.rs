use std::collections::HashMap;

use ls_types::{LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

use crate::revisions::apply_word_correction;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordMergeOutcome {
    pub merged_pages: usize,
    pub applied_edits: usize,
    pub conflicts: Vec<String>,
}

/// Three-way merge of word-level human edits (`ours` vs `theirs` against common `base`),
/// enforcing immutable `recognized_text` and `confidence_lineage_hash` while flagging simultaneous
/// edits to the same `(line_id, word_id)` pair.
pub fn three_way_merge_word_corrections(
    base: &PageDocument,
    ours: &PageDocument,
    theirs: &PageDocument,
    actor: &str,
) -> LsResult<(PageDocument, WordMergeOutcome)> {
    if base.input_sha256 != ours.input_sha256 || base.input_sha256 != theirs.input_sha256 {
        return Err(LineScribeError::revision_violation(
            "cannot merge documents with different input_sha256 fingerprints",
        ));
    }

    let collect_edits = |doc: &PageDocument| -> HashMap<(String, String), String> {
        let mut map = HashMap::new();
        for l in &doc.lines {
            for w in &l.words {
                if let Some(corr) = &w.corrected_text {
                    map.insert((l.line_id.clone(), w.id.clone()), corr.clone());
                }
            }
        }
        map
    };

    let base_map = collect_edits(base);
    let our_map = collect_edits(ours);
    let their_map = collect_edits(theirs);

    let mut merged = ours.clone();
    let mut applied = 0usize;
    let mut conflicts = Vec::new();

    // Sort keys deterministically
    let mut their_keys: Vec<(String, String)> = their_map.keys().cloned().collect();
    their_keys.sort();

    for key in their_keys {
        let their_val = &their_map[&key];
        let base_val = base_map.get(&key);
        let our_val = our_map.get(&key);

        if base_val == Some(their_val) {
            continue;
        }
        match our_val {
            Some(ov) if Some(ov) != base_val && ov != their_val => {
                conflicts.push(format!(
                    "{}:{}: ours='{}' vs theirs='{}'",
                    key.0, key.1, ov, their_val
                ));
            }
            Some(ov) if ov == their_val => {}
            _ => {
                apply_word_correction(
                    &mut merged,
                    &key.0,
                    &key.1,
                    their_val,
                    actor,
                    "three-way revision merge",
                )?;
                applied += 1;
            }
        }
    }

    Ok((
        merged,
        WordMergeOutcome {
            merged_pages: 1,
            applied_edits: applied,
            conflicts,
        },
    ))
}
