use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSemanticClass {
    NumericMeasurement,
    DateOrTime,
    CatalogIdentifier,
    ProperNameOrTitle,
    ScientificUnit,
    OrdinaryProse,
}

const UNITS: &[&str] = &[
    "mg", "ug", "ng", "kg", "ml", "ul", "l", "mm", "cm", "km", "hz", "khz", "mhz", "kpa", "mpa",
    "pa", "mv", "kv", "ma", "ph", "mol", "mmol", "nm", "um",
];

const TITLES: &[&str] = &["dr.", "prof.", "mr.", "ms.", "mrs.", "st.", "mt."];

/// Classify a token deterministically to support NumeralGuard and structured lab/archival notes.
pub fn classify_token_semantics(token: &str, word_index: usize) -> TokenSemanticClass {
    let trimmed = token.trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '(' | ')' | '"'));
    if trimmed.is_empty() {
        return TokenSemanticClass::OrdinaryProse;
    }
    let lower = trimmed.to_lowercase();
    if UNITS.contains(&lower.as_str()) {
        return TokenSemanticClass::ScientificUnit;
    }
    if TITLES.contains(&lower.as_str()) {
        return TokenSemanticClass::ProperNameOrTitle;
    }
    // Date patterns MM/DD or MM/DD/YYYY or YYYY-MM-DD
    if (trimmed.contains('/') || trimmed.contains('-'))
        && trimmed.chars().filter(|c| c.is_ascii_digit()).count() >= 2
    {
        if trimmed.matches('/').count() >= 1 && !trimmed.starts_with('#') {
            return TokenSemanticClass::DateOrTime;
        }
        return TokenSemanticClass::CatalogIdentifier;
    }
    if trimmed.starts_with('#')
        || (trimmed.chars().any(|c| c.is_ascii_digit())
            && trimmed.chars().any(|c| c.is_ascii_alphabetic()))
    {
        return TokenSemanticClass::CatalogIdentifier;
    }
    if trimmed.chars().any(|c| c.is_ascii_digit()) {
        return TokenSemanticClass::NumericMeasurement;
    }
    if word_index > 0 && trimmed.chars().next().is_some_and(|c| c.is_uppercase()) {
        return TokenSemanticClass::ProperNameOrTitle;
    }
    TokenSemanticClass::OrdinaryProse
}
