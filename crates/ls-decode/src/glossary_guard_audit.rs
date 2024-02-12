use ls_types::{PriorRewriteOutcome, WordSpan};
use serde::{Deserialize, Serialize};

use crate::domain_rules::{classify_archival_token, ArchivalTokenClass};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriorGuardAuditRow {
    pub word_id: String,
    pub recognized_text: String,
    pub effective_text: String,
    pub token_class: ArchivalTokenClass,
    pub invariant_held: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineGuardAuditReport {
    pub total_words: usize,
    pub protected_numerals: usize,
    pub protected_glossary_terms: usize,
    pub applied_lexicon_rewrites: usize,
    pub violations: usize,
    pub rows: Vec<PriorGuardAuditRow>,
}

/// Independently audit every decoded `WordSpan` to prove that zero numeral codes,
/// catalog IDs, dates, currencies, or glossary canonical words were silently overwritten
/// by the statistical lexicon prior.
pub fn audit_word_prior_guards(
    words: &[WordSpan],
    glossary: &[String],
) -> LineGuardAuditReport {
    let mut protected_num = 0usize;
    let mut protected_gloss = 0usize;
    let mut applied_fixes = 0usize;
    let mut violations = 0usize;
    let mut rows = Vec::with_capacity(words.len());

    for w in words {
        let cls = classify_archival_token(&w.recognized_text, glossary);
        if w.protected_by_glossary || cls.class == ArchivalTokenClass::GlossaryProtected {
            protected_gloss += 1;
        }
        if matches!(
            cls.class,
            ArchivalTokenClass::NumeralCode
                | ArchivalTokenClass::CurrencyAmount
                | ArchivalTokenClass::ArchivalDate
                | ArchivalTokenClass::RomanNumeral
                | ArchivalTokenClass::UnitMeasurement
        ) {
            protected_num += 1;
        }

        let had_lex_rewrite = w
            .prior_events
            .iter()
            .any(|ev| ev.outcome == PriorRewriteOutcome::AppliedLexiconFix);
        if had_lex_rewrite {
            applied_fixes += 1;
        }

        // Violation occurs if a protected token was auto-rewritten by lexicon prior without explicit user edit
        let bad_auto_rewrite = cls.rewrite_prohibited
            && w.corrected_text.is_none()
            && had_lex_rewrite
            && w.effective_text != w.recognized_text;
        if bad_auto_rewrite {
            violations += 1;
        }

        let note = if bad_auto_rewrite {
            "VIOLATION: lexicon modified protected archival/numeral token".to_string()
        } else if cls.rewrite_prohibited {
            cls.rationale
        } else if had_lex_rewrite {
            "bounded lexicon substitution applied safely".to_string()
        } else {
            "acoustic hypothesis retained".to_string()
        };

        rows.push(PriorGuardAuditRow {
            word_id: w.id.clone(),
            recognized_text: w.recognized_text.clone(),
            effective_text: w.effective_text.clone(),
            token_class: cls.class,
            invariant_held: !bad_auto_rewrite,
            note,
        });
    }

    LineGuardAuditReport {
        total_words: words.len(),
        protected_numerals: protected_num,
        protected_glossary_terms: protected_gloss,
        applied_lexicon_rewrites: applied_fixes,
        violations,
        rows,
    }
}
