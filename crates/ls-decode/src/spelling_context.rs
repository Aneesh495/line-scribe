use crate::domain_rules::{classify_archival_token, ArchivalTokenClass};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextDisambiguationResult {
    pub original_word: String,
    pub resolved_word: String,
    pub changed: bool,
    pub blocked_reason: Option<String>,
    pub confidence_boost: f32,
}

/// Disambiguate notorious visual handwriting confusions (`0/O`, `1/l/I`, `5/S`, `2/Z`, `8/B`)
/// strictly respecting numeric/archival/glossary guards so mixed digits inside alpha words can
/// be repaired only when neighboring alphabetic evidence clearly warrants it and the token is NOT a guarded code/date/currency.
pub fn disambiguate_cursive_pair(
    token: &str,
    prev_word: Option<&str>,
    next_word: Option<&str>,
    glossary: &[String],
) -> ContextDisambiguationResult {
    if token.is_empty() {
        return ContextDisambiguationResult {
            original_word: String::new(),
            resolved_word: String::new(),
            changed: false,
            blocked_reason: None,
            confidence_boost: 0.0,
        };
    }

    // Hard NumeralGuard / GlossaryGuard check first
    if token.starts_with('#') || token.starts_with('$') || token.contains('/') || token.contains('-') {
        let dec = classify_archival_token(token, glossary);
        if dec.rewrite_prohibited {
            return ContextDisambiguationResult {
                original_word: token.to_string(),
                resolved_word: token.to_string(),
                changed: false,
                blocked_reason: Some(dec.rationale),
                confidence_boost: 0.0,
            };
        }
    }
    if glossary.iter().any(|g| g.eq_ignore_ascii_case(token)) {
        return ContextDisambiguationResult {
            original_word: token.to_string(),
            resolved_word: token.to_string(),
            changed: false,
            blocked_reason: Some("glossary canonical match protected".into()),
            confidence_boost: 0.0,
        };
    }

    // If purely digits or purely numeric ledger count (preceded by '#' or 'p.'), protect strictly
    let all_digits_or_punct = token
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '%' | ':'));
    if all_digits_or_punct {
        return ContextDisambiguationResult {
            original_word: token.to_string(),
            resolved_word: token.to_string(),
            changed: false,
            blocked_reason: Some("pure numeral protected by NumeralGuard".into()),
            confidence_boost: 0.0,
        };
    }
    if prev_word.is_some_and(|pw| {
        let pl = pw.to_lowercase();
        pl == "no." || pl == "entry" || pl == "item" || pl == "folio" || pl == "fig."
    }) {
        let dec = classify_archival_token(token, glossary);
        if dec.class == ArchivalTokenClass::NumeralCode || dec.class == ArchivalTokenClass::RomanNumeral {
            return ContextDisambiguationResult {
                original_word: token.to_string(),
                resolved_word: token.to_string(),
                changed: false,
                blocked_reason: Some("preceding designator protects identifier code".into()),
                confidence_boost: 0.0,
            };
        }
    }

    // Check internal single stray digit flanked on both sides by lowercase ASCII letters (e.g. "w0rld" -> "world", "ba5eline" -> "baseline")
    let chars: Vec<char> = token.chars().collect();
    let alpha_count = chars.iter().filter(|c| c.is_ascii_alphabetic()).count();
    let digit_count = chars.iter().filter(|c| c.is_ascii_digit()).count();
    if digit_count == 1 && alpha_count >= 3 && next_word != Some("cm") && next_word != Some("mm") {
        let mut repaired = chars.clone();
        let mut swapped = false;
        for i in 0..chars.len() {
            let left_alpha = i > 0 && chars[i - 1].is_ascii_lowercase();
            let right_alpha = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
            if left_alpha && right_alpha {
                let replacement = match chars[i] {
                    '0' => Some('o'),
                    '1' => Some('l'),
                    '5' => Some('s'),
                    '8' => Some('b'),
                    _ => None,
                };
                if let Some(r) = replacement {
                    repaired[i] = r;
                    swapped = true;
                }
            }
        }
        if swapped {
            let resolved: String = repaired.into_iter().collect();
            return ContextDisambiguationResult {
                original_word: token.to_string(),
                resolved_word: resolved,
                changed: true,
                blocked_reason: None,
                confidence_boost: 0.06,
            };
        }
    }

    ContextDisambiguationResult {
        original_word: token.to_string(),
        resolved_word: token.to_string(),
        changed: false,
        blocked_reason: None,
        confidence_boost: 0.0,
    }
}
