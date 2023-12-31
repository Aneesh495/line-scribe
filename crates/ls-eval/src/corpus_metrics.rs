use ls_types::{LineTranscript, PageDocument};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusSliceSummary {
    pub slice_name: String,
    pub page_count: usize,
    pub line_count: usize,
    pub margin_line_count: usize,
    pub corrected_word_count: usize,
    pub glossary_protected_words: usize,
    pub blocked_numeral_rewrites: usize,
    pub mean_confidence: f32,
    pub mean_faded_score: f32,
    pub max_round_trip_err_px: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusHealthMatrix {
    pub overall: CorpusSliceSummary,
    pub ruled_pages: CorpusSliceSummary,
    pub unruled_pages: CorpusSliceSummary,
    pub multi_column_pages: CorpusSliceSummary,
}

fn summarize_slice(name: &str, docs: &[&PageDocument]) -> CorpusSliceSummary {
    let mut lines_total = 0usize;
    let mut margins = 0usize;
    let mut corrected_words = 0usize;
    let mut glossary_prot = 0usize;
    let mut blocked_num = 0usize;
    let mut conf_sum = 0.0f64;
    let mut faded_sum = 0.0f64;
    let mut max_rt = 0.0f64;

    for &d in docs {
        faded_sum += d.layout.faded_paper_score as f64;
        max_rt = max_rt.max(d.round_trip_audit.max_error_px);
        for l in &d.lines {
            lines_total += 1;
            if l.is_margin_annotation {
                margins += 1;
            }
            conf_sum += l.confidence as f64;
            for w in &l.words {
                if w.corrected_text.is_some() {
                    corrected_words += 1;
                }
                if w.protected_by_glossary {
                    glossary_prot += 1;
                }
                for ev in &w.prior_events {
                    if ev.outcome == ls_types::PriorRewriteOutcome::BlockedByNumeralGuard {
                        blocked_num += 1;
                    }
                }
            }
        }
    }

    let doc_denom = docs.len().max(1) as f64;
    let line_denom = lines_total.max(1) as f64;

    CorpusSliceSummary {
        slice_name: name.to_string(),
        page_count: docs.len(),
        line_count: lines_total,
        margin_line_count: margins,
        corrected_word_count: corrected_words,
        glossary_protected_words: glossary_prot,
        blocked_numeral_rewrites: blocked_num,
        mean_confidence: (conf_sum / line_denom) as f32,
        mean_faded_score: (faded_sum / doc_denom) as f32,
        max_round_trip_err_px: max_rt,
    }
}

/// Partition evaluated `PageDocument`s into structural strata (ruled vs unruled vs multi-column)
/// to catch hidden subgroup regressions before shipping.
pub fn compute_corpus_health_matrix(docs: &[PageDocument]) -> CorpusHealthMatrix {
    let all: Vec<&PageDocument> = docs.iter().collect();
    let ruled: Vec<&PageDocument> = docs.iter().filter(|d| d.layout.ruled_lines_detected).collect();
    let unruled: Vec<&PageDocument> = docs.iter().filter(|d| !d.layout.ruled_lines_detected).collect();
    let multi: Vec<&PageDocument> = docs.iter().filter(|d| d.layout.columns.len() >= 2).collect();

    CorpusHealthMatrix {
        overall: summarize_slice("all_pages", &all),
        ruled_pages: summarize_slice("ruled_paper", &ruled),
        unruled_pages: summarize_slice("unruled_paper", &unruled),
        multi_column_pages: summarize_slice("multi_column", &multi),
    }
}

/// Compute Levenshtein edit distance at character level across `(gt, pred)` transcripts.
pub fn char_levenshtein(gt: &str, pred: &str) -> usize {
    let a: Vec<char> = gt.chars().collect();
    let b: Vec<char> = pred.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Measure average character similarity score across a pair of hypotheses on the same `LineTranscript`.
pub fn transcript_similarity(a: &LineTranscript, b: &LineTranscript) -> f64 {
    let d = char_levenshtein(&a.effective_text, &b.effective_text);
    let max_len = a.effective_text.chars().count().max(b.effective_text.chars().count()).max(1);
    (1.0 - (d as f64) / (max_len as f64)).clamp(0.0, 1.0)
}
