use crate::lexicon::LexiconEngine;

/// Rejoin end-of-line hyphenated words across consecutive lines (`"docu-" + "ment"` -> `"document"`)
/// only when the resulting compound is pure alphabetic, found in the lexicon, and neither side
/// is protected as a numeral/catalog code (e.g., `"#104-" + "B"` stays separate).
pub fn dehyphenate_line_wrap(
    line_a_tail: &str,
    line_b_head: &str,
    lexicon: &LexiconEngine,
) -> Option<String> {
    let tail_clean = line_a_tail.trim();
    if !tail_clean.ends_with('-') || tail_clean.len() < 3 {
        return None;
    }
    let left = &tail_clean[..tail_clean.len() - 1];
    let right = line_b_head.trim().trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':'));

    if LexiconEngine::is_numeral_or_code_token(left) || LexiconEngine::is_numeral_or_code_token(right) {
        return None;
    }
    if !left.chars().all(|c| c.is_ascii_alphabetic()) || !right.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }

    let merged = format!("{left}{right}");
    if lexicon.word_set.contains(&merged.to_lowercase()) {
        Some(merged)
    } else {
        None
    }
}

/// Match an observed token against user glossary terms preserving exact canonical casing
/// when edit distance <= 1 and token is not a guarded numeral code.
pub fn match_glossary_canonical(token: &str, glossary: &[String]) -> Option<String> {
    if LexiconEngine::is_numeral_or_code_token(token) {
        return None;
    }
    let lower = token.to_lowercase();
    for g in glossary {
        if g.eq_ignore_ascii_case(&lower) {
            return Some(g.clone());
        }
        if LexiconEngine::weighted_edit_distance(&lower, &g.to_lowercase()) <= 1.05 {
            return Some(g.clone());
        }
    }
    None
}
