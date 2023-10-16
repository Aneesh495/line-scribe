use std::collections::HashSet;

use ls_types::ActiveLearningRecord;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoubleAnnotationAgreement {
    pub lines_compared: usize,
    pub exact_line_matches: usize,
    pub exact_line_agreement: f64,
    pub word_agreement: f64,
    pub cohen_kappa_proxy: f64,
}

/// Measure double-annotation agreement between two independent human annotators across lines.
pub fn compute_double_annotation_agreement(
    annotator_a: &[&str],
    annotator_b: &[&str],
) -> DoubleAnnotationAgreement {
    let n = annotator_a.len().min(annotator_b.len());
    if n == 0 {
        return DoubleAnnotationAgreement {
            lines_compared: 0,
            exact_line_matches: 0,
            exact_line_agreement: 1.0,
            word_agreement: 1.0,
            cohen_kappa_proxy: 1.0,
        };
    }

    let mut exact = 0usize;
    let mut word_matches = 0usize;
    let mut total_words = 0usize;

    for i in 0..n {
        if annotator_a[i].trim() == annotator_b[i].trim() {
            exact += 1;
        }
        let wa: Vec<&str> = annotator_a[i].split_whitespace().collect();
        let wb: Vec<&str> = annotator_b[i].split_whitespace().collect();
        let wmax = wa.len().max(wb.len()).max(1);
        total_words += wmax;
        for (x, y) in wa.iter().zip(wb.iter()) {
            if x == y {
                word_matches += 1;
            }
        }
    }

    let line_agree = (exact as f64) / (n as f64);
    let word_agree = (word_matches as f64) / (total_words.max(1) as f64);
    // Conservative chance baseline p_e ~ 0.05 for open-vocabulary handwriting
    let pe = 0.05;
    let kappa = ((word_agree - pe) / (1.0 - pe)).clamp(-1.0, 1.0);

    DoubleAnnotationAgreement {
        lines_compared: n,
        exact_line_matches: exact,
        exact_line_agreement: line_agree,
        word_agreement: word_agree,
        cohen_kappa_proxy: kappa,
    }
}

/// Deduplicate active learning records by `(image_crop_sha256, corrected_text)`.
pub fn deduplicate_active_learning_records(
    records: Vec<ActiveLearningRecord>,
) -> Vec<ActiveLearningRecord> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(records.len());
    for r in records {
        if seen.insert((r.image_crop_sha256.clone(), r.corrected_text.clone())) {
            out.push(r);
        }
    }
    out
}
