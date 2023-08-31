use std::collections::HashMap;

use ls_types::{ActiveLearningRecord, LsResult};
use serde::{Deserialize, Serialize};

use crate::active_learning::SplitLeakageReference;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratumQuotaSummary {
    pub total_candidates: usize,
    pub selected_count: usize,
    pub writers_covered: usize,
    pub per_writer_counts: HashMap<String, usize>,
}

/// Select a writer-balanced subset of consented active-learning corrections (capping per-writer
/// contribution at `max_per_writer`) while asserting zero leakage against frozen splits.
pub fn balance_active_learning_strata(
    records: &[ActiveLearningRecord],
    max_per_writer: usize,
    disjoint_ref: Option<&SplitLeakageReference>,
) -> LsResult<(Vec<ActiveLearningRecord>, StratumQuotaSummary)> {
    let mut per_writer: HashMap<String, usize> = HashMap::new();
    let mut selected = Vec::new();

    for rec in records {
        if !rec.consented {
            continue;
        }
        if let Some(r) = disjoint_ref {
            if r.writer_ids.contains(&rec.writer_id)
                || r.document_ids.contains(&rec.document_id)
                || r.template_ids.contains(&rec.template_id)
            {
                return Err(ls_types::LineScribeError::leakage(format!(
                    "stratum balancer rejected leaked record {}",
                    rec.sample_id
                )));
            }
        }
        let cnt = per_writer.entry(rec.writer_id.clone()).or_insert(0);
        if *cnt < max_per_writer.max(1) {
            *cnt += 1;
            selected.push(rec.clone());
        }
    }

    let summary = StratumQuotaSummary {
        total_candidates: records.len(),
        selected_count: selected.len(),
        writers_covered: per_writer.len(),
        per_writer_counts: per_writer,
    };
    Ok((selected, summary))
}
