use std::collections::BTreeMap;

use ls_types::{PageDocument, RevisionAction};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorActivitySummary {
    pub actor: String,
    pub word_edits: usize,
    pub group_edits: usize,
    pub quality_overrides: usize,
    pub undo_redo_actions: usize,
    pub distinct_pages: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorForensicsReport {
    pub total_pages_audited: usize,
    pub total_revisions: usize,
    pub revert_ratio: f64,
    pub actors: Vec<ActorActivitySummary>,
}

/// Reconstruct operator correction & override velocity statistics across stored `PageDocument`s
/// while strictly maintaining read-only separation between `recognized_text` and human edits.
pub fn compile_operator_forensics(docs: &[PageDocument]) -> OperatorForensicsReport {
    let mut by_actor: BTreeMap<String, (usize, usize, usize, usize, std::collections::HashSet<String>)> =
        BTreeMap::new();
    let mut total_revs = 0usize;
    let mut undos = 0usize;

    for d in docs {
        for r in &d.revisions {
            total_revs += 1;
            let entry = by_actor
                .entry(r.actor.clone())
                .or_insert_with(|| (0, 0, 0, 0, std::collections::HashSet::new()));
            entry.4.insert(d.page_id.clone());
            match r.action {
                RevisionAction::EditWord => entry.0 += 1,
                RevisionAction::GroupCorrection => entry.1 += 1,
                RevisionAction::OverrideQualityRejection => entry.2 += 1,
                RevisionAction::Undo | RevisionAction::Redo => {
                    entry.3 += 1;
                    undos += 1;
                }
                _ => {}
            }
        }
    }

    let actors = by_actor
        .into_iter()
        .map(|(actor, (we, ge, qo, ur, pages))| ActorActivitySummary {
            actor,
            word_edits: we,
            group_edits: ge,
            quality_overrides: qo,
            undo_redo_actions: ur,
            distinct_pages: pages.len(),
        })
        .collect();

    OperatorForensicsReport {
        total_pages_audited: docs.len(),
        total_revisions: total_revs,
        revert_ratio: (undos as f64) / (total_revs.max(1) as f64),
        actors,
    }
}

/// Export flat RFC-4180 CSV revision audit ledger preserving immutable `recognized_text` and lineage hashes.
pub fn export_revisions_audit_csv(docs: &[PageDocument]) -> String {
    let mut out = String::from("page_id,revision_id,action,line_id,word_id,recognized_text,corrected_text,confidence_lineage_hash,actor,created_at\n");
    for d in docs {
        for r in &d.revisions {
            out.push_str(&format!(
                "{},{},{:?},{},{},{},{},{},{},{}\n",
                csv_field(&d.page_id),
                csv_field(&r.revision_id),
                r.action,
                csv_field(&r.line_id),
                csv_field(r.word_id.as_deref().unwrap_or("")),
                csv_field(&r.recognized_text),
                csv_field(r.corrected_text.as_deref().unwrap_or("")),
                csv_field(&r.confidence_lineage_hash),
                csv_field(&r.actor),
                csv_field(&r.created_at)
            ));
        }
    }
    out
}

fn csv_field(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}
