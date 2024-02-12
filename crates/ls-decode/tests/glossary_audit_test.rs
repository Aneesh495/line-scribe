use ls_decode::*;
use ls_types::{BBox, PriorRewriteEvent, PriorRewriteOutcome, WordSpan};

fn mk_word_span(id: &str, rec: &str, eff: &str, gloss: bool, outcome: Option<PriorRewriteOutcome>) -> WordSpan {
    WordSpan {
        id: id.into(),
        line_id: "l1".into(),
        word_index: 0,
        recognized_text: rec.into(),
        corrected_text: None,
        effective_text: eff.into(),
        dewarped_bbox: BBox::new(10.0, 10.0, 60.0, 24.0),
        original_bbox: BBox::new(10.0, 10.0, 60.0, 24.0),
        confidence: 0.9,
        uncertain: false,
        flagged_ambiguous: false,
        protected_by_glossary: gloss,
        prior_events: outcome
            .map(|o| {
                vec![PriorRewriteEvent {
                    word_index: 0,
                    char_index: 0,
                    original_char: '0',
                    proposed_char: 'o',
                    original_word: rec.into(),
                    proposed_word: eff.into(),
                    prior_score_delta: 0.1,
                    outcome: o,
                    reason: "test".into(),
                }]
            })
            .unwrap_or_default(),
        char_spans: vec![],
    }
}

#[test]
fn glossary_guard_audit_flags_numeral_violations_and_passes_valid_guards() {
    let glossary = vec!["Calabi".to_string()];
    let ok_words = vec![
        mk_word_span("w1", "#104-B", "#104-B", false, Some(PriorRewriteOutcome::BlockedByNumeralGuard)),
        mk_word_span("w2", "Calabi", "Calabi", true, Some(PriorRewriteOutcome::BlockedByGlossaryProtection)),
    ];
    let ok_rep = audit_word_prior_guards(&ok_words, &glossary);
    assert_eq!(ok_rep.violations, 0);
    assert_eq!(ok_rep.protected_numerals, 1);
    assert_eq!(ok_rep.protected_glossary_terms, 1);

    let bad_words = vec![mk_word_span("w3", "$120.50", "$l20.50", false, Some(PriorRewriteOutcome::AppliedLexiconFix))];
    let bad_rep = audit_word_prior_guards(&bad_words, &glossary);
    assert_eq!(bad_rep.violations, 1);
}
