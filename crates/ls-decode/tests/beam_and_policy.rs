use std::collections::HashSet;

use ls_decode::*;
use ls_types::{Alphabet, CTC_BLANK_IDX};

#[test]
fn ctc_beam_search_domain_rules_and_risk_coverage_work() {
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let target = "note";
    let mut logits = Vec::new();
    for ch in target.chars() {
        let mut frame = vec![-4.0f32; v];
        frame[alpha.index_of(ch).unwrap()] = 5.0;
        logits.push(frame);
        let mut blank_f = vec![-4.0f32; v];
        blank_f[CTC_BLANK_IDX] = 4.5;
        logits.push(blank_f);
    }

    let mut dict = HashSet::new();
    dict.insert("note".into());
    let beam = ctc_prefix_beam_search(&logits, 1.0, 6, 0.25, Some(&dict));
    assert_eq!(beam.best_text, "note");
    assert!(!beam.hypotheses.is_empty());

    assert!(classify_archival_token("$1,250.50", &[]).rewrite_prohibited);
    assert!(classify_archival_token("2026-12-26", &[]).rewrite_prohibited);
    assert!(classify_archival_token("XIV", &[]).rewrite_prohibited);
    assert!(classify_archival_token("12.5mm", &[]).rewrite_prohibited);
    assert!(!classify_archival_token("ledger", &[]).rewrite_prohibited);

    let confs = vec![0.98, 0.95, 0.91, 0.85, 0.72, 0.61, 0.45, 0.30];
    let errs = vec![false, false, false, false, false, true, true, true];
    let report = evaluate_risk_coverage_curve(&confs, &errs, 0.05, 8);
    assert!(report.aurc < report.full_coverage_error);
    assert!(report.optimal_threshold >= 0.70);

    let tau = fit_split_conformal_threshold(&confs, &errs, 0.10);
    assert!((0.50..=0.99).contains(&tau));
}
