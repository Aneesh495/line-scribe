use std::collections::{HashMap, HashSet};

use ls_types::{LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

use crate::SplitLeakageReference;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitAuditReport {
    pub total_pages_audited: usize,
    pub writer_overlaps: Vec<String>,
    pub document_overlaps: Vec<String>,
    pub template_overlaps: Vec<String>,
    pub non_consented_excluded: usize,
    pub ngram_leak_warnings: Vec<String>,
    pub passed: bool,
}

/// Audit strict writer/document/template disjointness AND surface exact multi-word n-gram overlap
/// warnings between candidate active-learning documents and held-out split references.
pub fn audit_active_learning_governance(
    candidates: &[PageDocument],
    held_out: &SplitLeakageReference,
    held_out_ngrams: &HashSet<String>,
) -> LsResult<SplitAuditReport> {
    let mut writer_overlaps = Vec::new();
    let mut doc_overlaps = Vec::new();
    let mut template_overlaps = Vec::new();
    let mut ngram_leak_warnings = Vec::new();
    let mut non_consented = 0usize;

    for doc in candidates {
        if !doc.consented_for_active_learning {
            non_consented += 1;
            continue;
        }
        if held_out.writer_ids.contains(&doc.writer_id) && !writer_overlaps.contains(&doc.writer_id) {
            writer_overlaps.push(doc.writer_id.clone());
        }
        if held_out.document_ids.contains(&doc.document_id) && !doc_overlaps.contains(&doc.document_id) {
            doc_overlaps.push(doc.document_id.clone());
        }
        if held_out.template_ids.contains(&doc.template_id) && !template_overlaps.contains(&doc.template_id) {
            template_overlaps.push(doc.template_id.clone());
        }

        for l in &doc.lines {
            let words: Vec<String> = l
                .effective_text
                .split_whitespace()
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
                .filter(|w| !w.is_empty())
                .collect();
            for win in words.windows(3) {
                let trigram = win.join(" ");
                if held_out_ngrams.contains(&trigram) {
                    ngram_leak_warnings.push(format!("{}:{}:{}", doc.page_id, l.line_id, trigram));
                }
            }
        }
    }

    let passed = writer_overlaps.is_empty() && doc_overlaps.is_empty() && template_overlaps.is_empty();
    let report = SplitAuditReport {
        total_pages_audited: candidates.len(),
        writer_overlaps,
        document_overlaps: doc_overlaps,
        template_overlaps,
        non_consented_excluded: non_consented,
        ngram_leak_warnings,
        passed,
    };

    if !passed {
        return Err(LineScribeError::leakage(format!(
            "split governance leakage: writers={:?} docs={:?} templates={:?}",
            report.writer_overlaps, report.document_overlaps, report.template_overlaps
        )));
    }
    Ok(report)
}

/// Plan quota-balanced stratified sampling weights across writer IDs so no single prolific writer
/// dominates an exported active-learning fine-tuning set.
pub fn compute_writer_sampling_quotas(docs: &[PageDocument], max_per_writer: usize) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for d in docs {
        if d.consented_for_active_learning {
            *counts.entry(d.writer_id.clone()).or_insert(0) += d.lines.len().max(1);
        }
    }
    for v in counts.values_mut() {
        *v = (*v).min(max_per_writer.max(1));
    }
    counts
}
