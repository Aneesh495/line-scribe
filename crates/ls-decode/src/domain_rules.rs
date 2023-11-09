use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchivalTokenClass {
    PlainLexicalWord,
    NumeralCode,
    CurrencyAmount,
    ArchivalDate,
    RomanNumeral,
    UnitMeasurement,
    GlossaryProtected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenGuardDecision {
    pub token: String,
    pub class: ArchivalTokenClass,
    pub rewrite_prohibited: bool,
    pub rationale: String,
}

/// Classify a decoded token and determine whether lexicon normalization must leave it untouched.
pub fn classify_archival_token(token: &str, glossary: &[String]) -> TokenGuardDecision {
    let clean = token.trim();
    if glossary.iter().any(|g| g.eq_ignore_ascii_case(clean)) {
        return TokenGuardDecision {
            token: token.to_string(),
            class: ArchivalTokenClass::GlossaryProtected,
            rewrite_prohibited: true,
            rationale: "matches user-supplied glossary canonical term".into(),
        };
    }

    if is_currency_token(clean) {
        return TokenGuardDecision {
            token: token.to_string(),
            class: ArchivalTokenClass::CurrencyAmount,
            rewrite_prohibited: true,
            rationale: "currency/ledger amount guarded from dictionary substitution".into(),
        };
    }

    if is_iso_or_slash_date(clean) {
        return TokenGuardDecision {
            token: token.to_string(),
            class: ArchivalTokenClass::ArchivalDate,
            rewrite_prohibited: true,
            rationale: "structured date token guarded from dictionary substitution".into(),
        };
    }

    if is_roman_numeral(clean) {
        return TokenGuardDecision {
            token: token.to_string(),
            class: ArchivalTokenClass::RomanNumeral,
            rewrite_prohibited: true,
            rationale: "Roman numeral heading/index guarded from lowercase lexicon edits".into(),
        };
    }

    if is_unit_measurement(clean) {
        return TokenGuardDecision {
            token: token.to_string(),
            class: ArchivalTokenClass::UnitMeasurement,
            rewrite_prohibited: true,
            rationale: "numeric quantity with SI/imperial unit guarded".into(),
        };
    }

    if clean.chars().any(|c| c.is_ascii_digit() || matches!(c, '#' | '$' | '%' | '/')) {
        return TokenGuardDecision {
            token: token.to_string(),
            class: ArchivalTokenClass::NumeralCode,
            rewrite_prohibited: true,
            rationale: "alphanumeric catalog/serial identifier guarded".into(),
        };
    }

    TokenGuardDecision {
        token: token.to_string(),
        class: ArchivalTokenClass::PlainLexicalWord,
        rewrite_prohibited: false,
        rationale: "eligible for bounded edit-distance lexicon scoring".into(),
    }
}

pub fn is_currency_token(s: &str) -> bool {
    let trimmed = s.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':'));
    trimmed.starts_with('$') || trimmed.starts_with("USD") || trimmed.starts_with("EUR")
}

pub fn is_iso_or_slash_date(s: &str) -> bool {
    let parts: Vec<&str> = if s.contains('-') {
        s.split('-').collect()
    } else if s.contains('/') {
        s.split('/').collect()
    } else {
        return false;
    };
    parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

pub fn is_roman_numeral(s: &str) -> bool {
    let trimmed = s.trim_matches(|c: char| matches!(c, '.' | ',' | ':' | ';'));
    if trimmed.is_empty() || trimmed.len() > 8 {
        return false;
    }
    // Single 'I' could be pronoun; require >= 2 chars or uppercase multi-char numeral
    trimmed.len() >= 2
        && trimmed
            .chars()
            .all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M'))
}

pub fn is_unit_measurement(s: &str) -> bool {
    let has_digit = s.chars().any(|c| c.is_ascii_digit());
    let has_unit = ["mm", "cm", "km", "mg", "kg", "ml", "px", "pt", "hz"]
        .iter()
        .any(|u| s.to_lowercase().ends_with(u));
    has_digit && has_unit
}
