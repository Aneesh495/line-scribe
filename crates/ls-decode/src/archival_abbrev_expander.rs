use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::domain_rules::{classify_archival_token, ArchivalTokenClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbbreviationCategory {
    ArchivalCitation,
    EditorialNote,
    TemporalDate,
    HonorificTitle,
    MeasureUnit,
    LatinScholarly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbbreviationEntry {
    pub normalized_key: String,
    pub canonical_abbr: String,
    pub expanded_form: String,
    pub category: AbbreviationCategory,
    pub requires_following_number: bool,
    pub safe_to_expand_in_export: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenAbbreviationResult {
    pub original_token: String,
    pub normalized_token: String,
    pub expansion: Option<String>,
    pub category: Option<AbbreviationCategory>,
    pub applied_expansion: bool,
    pub blocked_reason: Option<String>,
    pub roman_value: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbbreviationResolutionReport {
    pub tokens_analyzed: usize,
    pub abbreviations_detected: usize,
    pub expansions_applied: usize,
    pub guarded_tokens: usize,
    pub category_histogram: BTreeMap<String, usize>,
    pub resolved_tokens: Vec<TokenAbbreviationResult>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolioKey {
    pub raw: String,
    pub numeric_index: u32,
    pub side_order: u8, // 0 = recto/front, 1 = verso/back, 2 = unspecified
    pub prefix_kind: String,
}

/// Curated registry of standard archival, manuscript, editorial, temporal, and measurement abbreviations.
pub struct ArchivalAbbreviationRegistry {
    entries: HashMap<String, AbbreviationEntry>,
}

impl Default for ArchivalAbbreviationRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ArchivalAbbreviationRegistry {
    pub fn new() -> Self {
        let seeds: &[(&str, &str, AbbreviationCategory, bool, bool)] = &[
            ("MS.", "manuscript", AbbreviationCategory::ArchivalCitation, false, true),
            ("MSS.", "manuscripts", AbbreviationCategory::ArchivalCitation, false, true),
            ("fol.", "folio", AbbreviationCategory::ArchivalCitation, true, true),
            ("fols.", "folios", AbbreviationCategory::ArchivalCitation, true, true),
            ("ff.", "and following pages", AbbreviationCategory::ArchivalCitation, false, true),
            ("p.", "page", AbbreviationCategory::ArchivalCitation, true, false),
            ("pp.", "pages", AbbreviationCategory::ArchivalCitation, true, true),
            ("col.", "column", AbbreviationCategory::ArchivalCitation, true, true),
            ("cols.", "columns", AbbreviationCategory::ArchivalCitation, true, true),
            ("ch.", "chapter", AbbreviationCategory::ArchivalCitation, true, true),
            ("sec.", "section", AbbreviationCategory::ArchivalCitation, true, true),
            ("vol.", "volume", AbbreviationCategory::ArchivalCitation, true, true),
            ("no.", "number", AbbreviationCategory::ArchivalCitation, true, false),
            ("app.", "appendix", AbbreviationCategory::ArchivalCitation, false, true),
            ("cf.", "compare", AbbreviationCategory::LatinScholarly, false, true),
            ("ibid.", "in the same source", AbbreviationCategory::LatinScholarly, false, true),
            ("op. cit.", "in the work cited", AbbreviationCategory::LatinScholarly, false, true),
            ("loc. cit.", "in the place cited", AbbreviationCategory::LatinScholarly, false, true),
            ("viz.", "namely", AbbreviationCategory::LatinScholarly, false, true),
            ("et al.", "and others", AbbreviationCategory::LatinScholarly, false, true),
            ("i.e.", "that is", AbbreviationCategory::LatinScholarly, false, false),
            ("e.g.", "for example", AbbreviationCategory::LatinScholarly, false, false),
            ("ca.", "circa", AbbreviationCategory::TemporalDate, true, true),
            ("c.", "circa", AbbreviationCategory::TemporalDate, true, false),
            ("del.", "deleted", AbbreviationCategory::EditorialNote, false, true),
            ("add.", "added", AbbreviationCategory::EditorialNote, false, true),
            ("marg.", "in the margin", AbbreviationCategory::EditorialNote, false, true),
            ("corr.", "corrected", AbbreviationCategory::EditorialNote, false, true),
            ("trans.", "translated", AbbreviationCategory::EditorialNote, false, true),
            ("Jan.", "January", AbbreviationCategory::TemporalDate, false, true),
            ("Feb.", "February", AbbreviationCategory::TemporalDate, false, true),
            ("Mar.", "March", AbbreviationCategory::TemporalDate, false, true),
            ("Apr.", "April", AbbreviationCategory::TemporalDate, false, true),
            ("Aug.", "August", AbbreviationCategory::TemporalDate, false, true),
            ("Sept.", "September", AbbreviationCategory::TemporalDate, false, true),
            ("Oct.", "October", AbbreviationCategory::TemporalDate, false, true),
            ("Nov.", "November", AbbreviationCategory::TemporalDate, false, true),
            ("Dec.", "December", AbbreviationCategory::TemporalDate, false, true),
            ("Dr.", "Doctor", AbbreviationCategory::HonorificTitle, false, false),
            ("Prof.", "Professor", AbbreviationCategory::HonorificTitle, false, true),
            ("Rev.", "Reverend", AbbreviationCategory::HonorificTitle, false, true),
            ("Hon.", "Honorable", AbbreviationCategory::HonorificTitle, false, true),
            ("Maj.", "Major", AbbreviationCategory::HonorificTitle, false, true),
            ("Col.", "Colonel", AbbreviationCategory::HonorificTitle, false, false),
            ("Capt.", "Captain", AbbreviationCategory::HonorificTitle, false, true),
            ("Lt.", "Lieutenant", AbbreviationCategory::HonorificTitle, false, true),
            ("lb.", "pound", AbbreviationCategory::MeasureUnit, false, true),
            ("lbs.", "pounds", AbbreviationCategory::MeasureUnit, false, true),
            ("oz.", "ounce", AbbreviationCategory::MeasureUnit, false, true),
            ("ft.", "feet", AbbreviationCategory::MeasureUnit, false, true),
            ("yd.", "yard", AbbreviationCategory::MeasureUnit, false, true),
            ("deg.", "degrees", AbbreviationCategory::MeasureUnit, false, true),
        ];

        let mut map = HashMap::new();
        for &(abbr, exp, cat, req_num, safe_exp) in seeds {
            let key = normalize_abbr_lookup(abbr);
            map.insert(
                key.clone(),
                AbbreviationEntry {
                    normalized_key: key,
                    canonical_abbr: abbr.to_string(),
                    expanded_form: exp.to_string(),
                    category: cat,
                    requires_following_number: req_num,
                    safe_to_expand_in_export: safe_exp,
                },
            );
        }
        Self { entries: map }
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn lookup(&self, token: &str) -> Option<&AbbreviationEntry> {
        let key = normalize_abbr_lookup(token);
        self.entries.get(&key)
    }
}

fn normalize_abbr_lookup(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"'))
        .to_ascii_lowercase()
}

fn strip_punct_edges(raw: &str) -> (&str, &str, &str) {
    let mut start = 0usize;
    let mut end = raw.len();
    for (idx, ch) in raw.char_indices() {
        if matches!(ch, '(' | '[' | '"' | '\'') {
            start = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    let slice = &raw[start..end];
    for (idx, ch) in slice.char_indices().rev() {
        if matches!(ch, ',' | ';' | ':' | ')' | ']' | '"' | '\'') {
            end = start + idx;
        } else {
            break;
        }
    }
    (&raw[..start], &raw[start..end], &raw[end..])
}

/// Strictly parse standard subtractive Roman numerals (`I` .. `MMMCMXCIX`) and reject invalid forms.
pub fn parse_roman_numeral(raw: &str) -> Option<u32> {
    let cleaned = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '(' | ')'));
    if cleaned.is_empty() || cleaned.len() > 15 {
        return None;
    }

    let upper = cleaned.to_ascii_uppercase();
    // Single uppercase "I" in English prose is ambiguous (pronoun), so require len >= 2 or lowercase "i" in folio contexts
    let bytes = upper.as_bytes();
    let val_of = |b: u8| -> Option<u32> {
        match b {
            b'I' => Some(1),
            b'V' => Some(5),
            b'X' => Some(10),
            b'L' => Some(50),
            b'C' => Some(100),
            b'D' => Some(500),
            b'M' => Some(1000),
            _ => None,
        }
    };

    let mut total = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        let cur = val_of(bytes[i])?;
        if i + 1 < bytes.len() {
            let nxt = val_of(bytes[i + 1])?;
            if nxt > cur {
                total += nxt - cur;
                i += 2;
                continue;
            }
        }
        total += cur;
        i += 1;
    }

    if total == 0 || total > 3999 {
        return None;
    }
    // Canonical round-trip check excludes strings like "IIV", "XXXX", "IC"
    if format_roman_numeral(total).as_deref() == Some(upper.as_str()) {
        Some(total)
    } else {
        None
    }
}

/// Format an integer `1..=3999` into its canonical uppercase Roman numeral representation.
pub fn format_roman_numeral(mut n: u32) -> Option<String> {
    if n == 0 || n > 3999 {
        return None;
    }
    let table = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for &(v, sym) in &table {
        while n >= v {
            out.push_str(sym);
            n -= v;
        }
    }
    Some(out)
}

fn next_token_has_digit_or_roman(next_tok: Option<&str>) -> bool {
    let Some(nxt) = next_tok else {
        return false;
    };
    let clean = nxt.trim();
    clean.chars().any(|c| c.is_ascii_digit()) || parse_roman_numeral(clean).is_some()
}

/// Parse an archival folio or page citation (e.g. `12r`, `12v`, `fol. 14v`, `p. ix`, `42`) into a sortable key.
pub fn parse_folio_reference(raw: &str) -> Option<FolioKey> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let (prefix_kind, body) = if let Some(rest) = lower.strip_prefix("fols.") {
        ("folio", rest.trim())
    } else if let Some(rest) = lower.strip_prefix("fol.") {
        ("folio", rest.trim())
    } else if let Some(rest) = lower.strip_prefix("pp.") {
        ("page", rest.trim())
    } else if let Some(rest) = lower.strip_prefix("p.") {
        ("page", rest.trim())
    } else {
        ("folio", lower.as_str())
    };

    let (num_part, side_order) = if let Some(stem) = body.strip_suffix('r') {
        (stem, 0u8)
    } else if let Some(stem) = body.strip_suffix('v') {
        (stem, 1u8)
    } else {
        (body, 2u8)
    };

    let numeric_index = if let Ok(v) = num_part.parse::<u32>() {
        v
    } else if let Some(r) = parse_roman_numeral(num_part) {
        r
    } else {
        return None;
    };

    Some(FolioKey {
        raw: trimmed.to_string(),
        numeric_index,
        side_order,
        prefix_kind: prefix_kind.to_string(),
    })
}

/// Sort mixed archival folio citations cleanly by numeric value then recto-before-verso ordering.
pub fn sort_folio_citations(refs: &[String]) -> Vec<String> {
    let mut keyed: Vec<(bool, u32, u8, String)> = refs
        .iter()
        .map(|r| match parse_folio_reference(r) {
            Some(k) => (false, k.numeric_index, k.side_order, k.raw),
            None => (true, u32::MAX, 255, r.clone()),
        })
        .collect();
    keyed.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    keyed.into_iter().map(|t| t.3).collect()
}

/// Contextually resolve archival abbreviations across tokenized transcript lines.
/// Respects NumeralGuard & glossary protections: numeric codes, dates, currencies, and glossary entries
/// are never altered; context-gated abbreviations (`fol.`, `ca.`, `c.`, `vol.`) only trigger when
/// followed by an Arabic or Roman number.
pub fn analyze_archival_abbreviations(
    tokens: &[String],
    glossary: &[String],
    apply_expansions: bool,
) -> AbbreviationResolutionReport {
    let reg = ArchivalAbbreviationRegistry::new();
    let mut resolved_tokens = Vec::with_capacity(tokens.len());
    let mut abbr_cnt = 0usize;
    let mut exp_cnt = 0usize;
    let mut guarded_cnt = 0usize;
    let mut cat_hist: BTreeMap<String, usize> = BTreeMap::new();

    for i in 0..tokens.len() {
        let orig = &tokens[i];
        let (lead, core, trail) = strip_punct_edges(orig);
        let next = tokens.get(i + 1).map(|s| s.as_str());
        let guard = classify_archival_token(core, glossary);

        if guard.rewrite_prohibited {
            guarded_cnt += 1;
            let roman_val = if guard.class == ArchivalTokenClass::RomanNumeral && core.len() >= 2 {
                parse_roman_numeral(core)
            } else {
                None
            };
            resolved_tokens.push(TokenAbbreviationResult {
                original_token: orig.clone(),
                normalized_token: orig.clone(),
                expansion: None,
                category: None,
                applied_expansion: false,
                blocked_reason: Some(guard.rationale),
                roman_value: roman_val,
            });
            continue;
        }

        if let Some(entry) = reg.lookup(core) {
            if entry.requires_following_number && !next_token_has_digit_or_roman(next) {
                resolved_tokens.push(TokenAbbreviationResult {
                    original_token: orig.clone(),
                    normalized_token: orig.clone(),
                    expansion: Some(entry.expanded_form.clone()),
                    category: Some(entry.category),
                    applied_expansion: false,
                    blocked_reason: Some("abbreviations requiring numeral context left unexpanded".into()),
                    roman_value: None,
                });
                continue;
            }

            abbr_cnt += 1;
            *cat_hist
                .entry(format!("{:?}", entry.category))
                .or_insert(0) += 1;

            let do_apply = apply_expansions && entry.safe_to_expand_in_export;
            let normalized = if do_apply {
                exp_cnt += 1;
                format!("{lead}{}{trail}", entry.expanded_form)
            } else {
                orig.clone()
            };

            resolved_tokens.push(TokenAbbreviationResult {
                original_token: orig.clone(),
                normalized_token: normalized,
                expansion: Some(entry.expanded_form.clone()),
                category: Some(entry.category),
                applied_expansion: do_apply,
                blocked_reason: if apply_expansions && !entry.safe_to_expand_in_export {
                    Some("marked advisory-only in archival registry".into())
                } else {
                    None
                },
                roman_value: None,
            });
            continue;
        }

        let roman_val = if core.len() >= 2 && core.chars().all(|c| c.is_ascii_uppercase()) {
            parse_roman_numeral(core)
        } else {
            None
        };
        resolved_tokens.push(TokenAbbreviationResult {
            original_token: orig.clone(),
            normalized_token: orig.clone(),
            expansion: None,
            category: None,
            applied_expansion: false,
            blocked_reason: None,
            roman_value: roman_val,
        });
    }

    AbbreviationResolutionReport {
        tokens_analyzed: tokens.len(),
        abbreviations_detected: abbr_cnt,
        expansions_applied: exp_cnt,
        guarded_tokens: guarded_cnt,
        category_histogram: cat_hist,
        resolved_tokens,
    }
}
