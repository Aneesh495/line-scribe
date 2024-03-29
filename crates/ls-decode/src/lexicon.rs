use std::collections::{HashMap, HashSet};

use ls_types::{
    BBox, CharSpan, LineScribeConfig, LineSegment, PriorRewriteEvent, PriorRewriteOutcome,
    TransformChain, WordSpan,
};

const DEFAULT_LEXICON: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "were", "have", "been", "note", "notes",
    "archive", "baseline", "between", "caliper", "chamber", "channel", "clamber", "clarify",
    "column", "command", "confirm", "connect", "contour", "correct", "cursive", "decimal",
    "deliver", "density", "dewarp", "diagram", "digital", "display", "document", "eastern",
    "element", "encoder", "evidence", "extract", "factor", "faded", "figure", "flint",
    "foundry", "fraction", "further", "gallery", "gateway", "general", "glossary", "gradient",
    "grammar", "graphic", "habitat", "harvest", "heading", "history", "horizon", "identity",
    "illuminate", "include", "initial", "inscribed", "inspect", "journal", "junction", "keeping",
    "kernel", "lantern", "lattice", "ledger", "legible", "library", "ligature", "limiting",
    "linework", "listing", "logical", "machine", "magenta", "manuscript", "margin", "measure",
    "mineral", "minimum", "missing", "mixture", "monitor", "morning", "natural", "network",
    "nominal", "notebook", "numeral", "observe", "optical", "ordered", "original", "outline",
    "overlap", "package", "pageant", "partial", "passage", "pattern", "pending", "perfect",
    "persist", "phantom", "physics", "picture", "pioneer", "planned", "plastic", "pointer",
    "polygon", "portion", "precise", "predict", "primary", "printed", "process", "profile",
    "project", "promise", "protect", "provide", "purpose", "quality", "quarter", "reading",
    "receipt", "receive", "records", "recover", "reduced", "reflect", "regions", "regular",
    "release", "remains", "remarks", "removed", "repaired", "replace", "reports", "request",
    "require", "reserve", "resolve", "respect", "respond", "restore", "results", "retained",
    "returns", "reverse", "revised", "ribbons", "rolling", "rotated", "routing", "rubrics",
    "sampled", "scanned", "science", "scribed", "section", "segment", "selected", "senator",
    "service", "session", "shadows", "shifted", "signals", "silence", "similar", "slanted",
    "smaller", "solvent", "sources", "spacing", "spatial", "special", "species", "station",
    "storage", "streams", "strokes", "studied", "subject", "summary", "support", "surface",
    "symbols", "systems", "tabular", "tactile", "tangent", "teacher", "texture", "thermal",
    "thought", "through", "tickets", "timbers", "tonight", "tracing", "traffic", "transit",
    "treated", "trimmed", "trusted", "turning", "typical", "unclean", "uniform", "unknown",
    "updated", "upgrade", "utility", "validly", "variant", "vectors", "venture", "verdict",
    "version", "visible", "voltage", "volumes", "waiting", "warning", "weather", "western",
    "whereas", "whether", "willow", "windows", "without", "witness", "writing", "written",
    "clasp", "ribbon", "sample", "samples", "verify", "margin", "oblique", "check", "batch",
];

#[derive(Debug, Clone)]
pub struct LexiconEngine {
    pub words: Vec<String>,
    pub word_set: HashSet<String>,
    pub glossary: HashSet<String>,
    pub glossary_lower: HashMap<String, String>,
}

impl LexiconEngine {
    pub fn new(user_dict: &[String], glossary_terms: &[String]) -> Self {
        let mut word_set = HashSet::new();
        for &w in DEFAULT_LEXICON {
            word_set.insert(w.to_string());
        }
        for w in user_dict {
            let trimmed = w.trim();
            if !trimmed.is_empty() {
                word_set.insert(trimmed.to_lowercase());
            }
        }
        let mut words: Vec<String> = word_set.iter().cloned().collect();
        words.sort();

        let mut glossary = HashSet::new();
        let mut glossary_lower = HashMap::new();
        for g in glossary_terms {
            let t = g.trim();
            if !t.is_empty() {
                glossary.insert(t.to_string());
                glossary_lower.insert(t.to_lowercase(), t.to_string());
            }
        }
        Self {
            words,
            word_set,
            glossary,
            glossary_lower,
        }
    }

    /// Weighted substitution cost factoring visual cursive/numeral similarity.
    fn sub_cost(a: char, b: char) -> f32 {
        if a == b {
            return 0.0;
        }
        let pair = (a.min(b), a.max(b));
        if matches!(
            pair,
            ('0', 'O')
                | ('0', 'o')
                | ('1', 'l')
                | ('1', 'I')
                | ('I', 'l')
                | ('5', 'S')
                | ('2', 'Z')
                | ('8', 'B')
                | ('c', 'e')
                | ('a', 'o')
                | ('n', 'u')
        ) {
            0.55
        } else {
            1.0
        }
    }

    pub fn weighted_edit_distance(a: &str, b: &str) -> f32 {
        let ac: Vec<char> = a.chars().collect();
        let bc: Vec<char> = b.chars().collect();
        let m = ac.len();
        let n = bc.len();
        let mut prev: Vec<f32> = (0..=n).map(|j| j as f32).collect();
        for i in 1..=m {
            let mut curr = vec![0.0f32; n + 1];
            curr[0] = i as f32;
            for j in 1..=n {
                let del = prev[j] + 1.0;
                let ins = curr[j - 1] + 1.0;
                let sub = prev[j - 1] + Self::sub_cost(ac[i - 1], bc[j - 1]);
                curr[j] = del.min(ins).min(sub);
            }
            prev = curr;
        }
        prev[n]
    }

    pub fn is_numeral_or_code_token(tok: &str) -> bool {
        let clean = tok.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | '(' | ')'));
        if clean.is_empty() {
            return false;
        }
        clean.chars().any(|c| c.is_ascii_digit())
            || clean.contains('#')
            || clean.contains('/')
            || clean.contains('%')
            || clean.contains('$')
            || (clean.len() >= 2 && clean.chars().all(|c| c.is_ascii_uppercase() || c == '-'))
    }

    pub fn is_proper_name_token(tok: &str, word_index: usize) -> bool {
        let clean = tok.trim_matches(|c: char| !c.is_alphanumeric());
        if clean.len() < 2 {
            return false;
        }
        let first = clean.chars().next().unwrap_or('a');
        if !first.is_uppercase() {
            return false;
        }
        // Capitalized mid-line token or title abbreviation
        word_index > 0 || matches!(clean, "Dr" | "Prof" | "Mr" | "Ms" | "St" | "Mt")
    }

    fn nearest_lexicon_candidate(&self, lower: &str) -> Option<(String, f32)> {
        if self.word_set.contains(lower) {
            return None;
        }
        let len = lower.chars().count();
        if len < 3 {
            return None;
        }
        let mut best: Option<(String, f32)> = None;
        for cand in &self.words {
            let clen = cand.chars().count();
            if clen.abs_diff(len) > 2 {
                continue;
            }
            let d = Self::weighted_edit_distance(lower, cand);
            if d <= 1.65 {
                if best.as_ref().is_none_or(|(_, bd)| d < *bd) {
                    best = Some((cand.clone(), d));
                }
            }
        }
        best
    }

    /// Apply lexicon correction with strict glossary protection and numeral/proper-name guard.
    pub fn apply_to_line(
        &self,
        line: &LineSegment,
        raw_text: &str,
        char_spans: &[CharSpan],
        chain: &TransformChain,
        config: &LineScribeConfig,
    ) -> (String, Vec<WordSpan>) {
        let mut words_out = Vec::new();
        let mut recognized_tokens = Vec::new();

        // Split raw_text into whitespace-delimited tokens tracking character offset indices.
        let mut cur_start = None;
        for (ci, ch) in raw_text.chars().enumerate() {
            if ch.is_whitespace() {
                if let Some(s) = cur_start.take() {
                    recognized_tokens.push((s, ci, raw_text.chars().skip(s).take(ci - s).collect::<String>()));
                }
            } else if cur_start.is_none() {
                cur_start = Some(ci);
            }
        }
        if let Some(s) = cur_start {
            let total_chars = raw_text.chars().count();
            recognized_tokens.push((s, total_chars, raw_text.chars().skip(s).collect::<String>()));
        }

        let mut final_words_str = Vec::with_capacity(recognized_tokens.len());

        for (w_idx, (c_start, c_end, tok)) in recognized_tokens.iter().enumerate() {
            let tok_spans: Vec<CharSpan> = char_spans
                .iter()
                .filter(|cs| cs.char_index >= *c_start && cs.char_index < *c_end)
                .cloned()
                .collect();

            let x0 = tok_spans
                .first()
                .map(|c| line.dewarped_bbox.x + c.x_px as f64)
                .unwrap_or(line.dewarped_bbox.x);
            let x1 = tok_spans
                .last()
                .map(|c| line.dewarped_bbox.x + (c.x_px + c.width_px) as f64)
                .unwrap_or(x0 + 18.0);
            let word_dewarped_bbox = BBox::new(
                x0,
                line.dewarped_bbox.y,
                (x1 - x0).max(6.0),
                line.dewarped_bbox.height,
            );
            let word_orig_bbox = chain
                .inverse_bbox_to_polygon_and_bbox(word_dewarped_bbox)
                .map(|(_, b)| b)
                .unwrap_or(word_dewarped_bbox);

            let word_conf = if tok_spans.is_empty() {
                0.5
            } else {
                tok_spans.iter().map(|c| c.confidence).sum::<f32>() / (tok_spans.len() as f32)
            };
            let mut uncertain = tok_spans.iter().any(|c| c.uncertain);
            let mut flagged_ambig = tok_spans.iter().any(|c| c.is_ambiguous);
            let mut prior_events = Vec::new();
            let mut protected_glossary = false;

            let lower = tok.to_lowercase();
            let clean_lower = lower.trim_matches(|c: char| !c.is_alphanumeric());

            // Check glossary protection first
            if let Some(exact_gloss) = self.glossary_lower.get(clean_lower) {
                protected_glossary = true;
                if tok != exact_gloss && !clean_lower.is_empty() {
                    prior_events.push(PriorRewriteEvent {
                        word_index: w_idx,
                        char_index: *c_start,
                        original_char: tok.chars().next().unwrap_or(' '),
                        proposed_char: exact_gloss.chars().next().unwrap_or(' '),
                        original_word: tok.clone(),
                        proposed_word: exact_gloss.clone(),
                        prior_score_delta: 0.0,
                        outcome: PriorRewriteOutcome::BlockedByGlossaryProtection,
                        reason: "protected term matched user glossary".into(),
                    });
                }
            }

            let mut out_tok = tok.clone();

            if config.use_lexicon && !protected_glossary {
                // Separate trailing punctuation
                let trimmed = tok.trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'));
                let suffix = &tok[trimmed.len()..];
                let t_lower = trimmed.to_lowercase();

                if let Some((cand, dist)) = self.nearest_lexicon_candidate(&t_lower) {
                    // Check if glossary term matches closely instead
                    let gloss_near = self
                        .glossary_lower
                        .iter()
                        .find(|(gl, _)| Self::weighted_edit_distance(&t_lower, gl) <= 1.2);

                    if let Some((_, g_exact)) = gloss_near {
                        protected_glossary = true;
                        prior_events.push(PriorRewriteEvent {
                            word_index: w_idx,
                            char_index: *c_start,
                            original_char: trimmed.chars().next().unwrap_or(' '),
                            proposed_char: cand.chars().next().unwrap_or(' '),
                            original_word: tok.clone(),
                            proposed_word: format!("{g_exact}{suffix}"),
                            prior_score_delta: 0.0,
                            outcome: PriorRewriteOutcome::BlockedByGlossaryProtection,
                            reason: format!("glossary protection blocked lexicon rewrite to '{cand}'"),
                        });
                    } else if config.protect_numerals_and_names
                        && (Self::is_numeral_or_code_token(trimmed)
                            || Self::is_proper_name_token(trimmed, w_idx))
                    {
                        flagged_ambig = true;
                        uncertain = true;
                        let (oc, pc) = first_diff_chars(&t_lower, &cand);
                        prior_events.push(PriorRewriteEvent {
                            word_index: w_idx,
                            char_index: *c_start,
                            original_char: oc,
                            proposed_char: pc,
                            original_word: tok.clone(),
                            proposed_word: format!("{cand}{suffix}"),
                            prior_score_delta: (2.0 - dist),
                            outcome: PriorRewriteOutcome::BlockedByNumeralGuard,
                            reason: "numeral/proper-name guard prevented silent rewrite; flagged for review".into(),
                        });
                    } else if word_conf < 0.94 {
                        let cased = if trimmed.chars().next().is_some_and(|c| c.is_uppercase()) {
                            let mut cs = cand.chars();
                            match cs.next() {
                                Some(first) => first.to_uppercase().collect::<String>() + cs.as_str(),
                                None => cand.clone(),
                            }
                        } else {
                            cand.clone()
                        };
                        let proposed = format!("{cased}{suffix}");
                        let (oc, pc) = first_diff_chars(trimmed, &cased);
                        prior_events.push(PriorRewriteEvent {
                            word_index: w_idx,
                            char_index: *c_start,
                            original_char: oc,
                            proposed_char: pc,
                            original_word: tok.clone(),
                            proposed_word: proposed.clone(),
                            prior_score_delta: (2.0 - dist),
                            outcome: PriorRewriteOutcome::AppliedLexiconFix,
                            reason: format!("lexicon edit-distance {dist:.2} <= 1.65"),
                        });
                        out_tok = proposed;
                    } else {
                        let (oc, pc) = first_diff_chars(trimmed, &cand);
                        prior_events.push(PriorRewriteEvent {
                            word_index: w_idx,
                            char_index: *c_start,
                            original_char: oc,
                            proposed_char: pc,
                            original_word: tok.clone(),
                            proposed_word: format!("{cand}{suffix}"),
                            prior_score_delta: (2.0 - dist),
                            outcome: PriorRewriteOutcome::RejectedLowMargin,
                            reason: "high acoustic confidence preserved raw token".into(),
                        });
                    }
                }
            }

            if flagged_ambig && prior_events.is_empty() && Self::is_numeral_or_code_token(tok) {
                prior_events.push(PriorRewriteEvent {
                    word_index: w_idx,
                    char_index: *c_start,
                    original_char: tok.chars().next().unwrap_or(' '),
                    proposed_char: tok.chars().next().unwrap_or(' '),
                    original_word: tok.clone(),
                    proposed_word: tok.clone(),
                    prior_score_delta: 0.0,
                    outcome: PriorRewriteOutcome::FlaggedAmbiguous,
                    reason: "ambiguous visual character inside numeral/code token".into(),
                });
            }

            final_words_str.push(out_tok.clone());
            words_out.push(WordSpan {
                id: format!("{}-w-{}", line.id, w_idx + 1),
                line_id: line.id.clone(),
                word_index: w_idx,
                recognized_text: out_tok.clone(),
                corrected_text: None,
                effective_text: out_tok,
                dewarped_bbox: word_dewarped_bbox,
                original_bbox: word_orig_bbox,
                confidence: word_conf,
                uncertain,
                flagged_ambiguous: flagged_ambig,
                protected_by_glossary: protected_glossary,
                prior_events,
                char_spans: tok_spans,
            });
        }

        (final_words_str.join(" "), words_out)
    }
}

fn first_diff_chars(a: &str, b: &str) -> (char, char) {
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            return (ca, cb);
        }
    }
    (
        a.chars().next().unwrap_or(' '),
        b.chars().next().unwrap_or(' '),
    )
}
