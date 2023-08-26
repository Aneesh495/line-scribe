use std::collections::HashMap;

use crate::lexicon::LexiconEngine;

/// Smoothed word bigram language model with beam rescoring and numeral-guarded compound
/// split/merge repair (e.g., "base line" <-> "baseline").
#[derive(Debug, Clone)]
pub struct BigramLanguageModel {
    unigram_counts: HashMap<String, f64>,
    bigram_counts: HashMap<(String, String), f64>,
    total_tokens: f64,
    vocab_size: f64,
}

impl Default for BigramLanguageModel {
    fn default() -> Self {
        Self::from_corpus(&[
            "archive ledger baseline contour margin sample",
            "confirm contour margin written records match",
            "clamber willow baseline minimum figure",
            "ribbon clasp sample caliper density",
            "document reading order column alignment",
            "baseline contour verify records match",
            "handwriting encoder decoder lattice calibration",
        ])
    }
}

impl BigramLanguageModel {
    pub fn from_corpus(lines: &[&str]) -> Self {
        let mut unigram_counts: HashMap<String, f64> = HashMap::new();
        let mut bigram_counts: HashMap<(String, String), f64> = HashMap::new();
        let mut total = 0.0f64;

        for line in lines {
            let mut prev = "<s>".to_string();
            for raw in line.split_whitespace() {
                let w = raw.to_lowercase();
                *unigram_counts.entry(w.clone()).or_insert(0.0) += 1.0;
                *bigram_counts.entry((prev.clone(), w.clone())).or_insert(0.0) += 1.0;
                prev = w;
                total += 1.0;
            }
        }
        let vocab_size = (unigram_counts.len().max(1) + 1) as f64;
        Self {
            unigram_counts,
            bigram_counts,
            total_tokens: total.max(1.0),
            vocab_size,
        }
    }

    /// Add-k smoothed conditional log probability `log P(word | prev)`.
    pub fn log_prob(&self, prev: &str, word: &str) -> f64 {
        let p_low = prev.to_lowercase();
        let w_low = word.to_lowercase();
        let bg = self
            .bigram_counts
            .get(&(p_low.clone(), w_low.clone()))
            .copied()
            .unwrap_or(0.0);
        let prev_cnt = self.unigram_counts.get(&p_low).copied().unwrap_or(0.0);
        let uni = self.unigram_counts.get(&w_low).copied().unwrap_or(0.0);
        let p_uni = (uni + 0.5) / (self.total_tokens + 0.5 * self.vocab_size);
        let lambda = 0.65f64;
        let p_bi = (bg + 0.1) / (prev_cnt + 0.1 * self.vocab_size);
        (lambda * p_bi + (1.0 - lambda) * p_uni).max(1e-9).ln()
    }

    pub fn score_sentence(&self, text: &str) -> f64 {
        let mut prev = "<s>";
        let mut total = 0.0f64;
        for w in text.split_whitespace() {
            total += self.log_prob(prev, w);
            prev = w;
        }
        total
    }

    /// Rescore CTC beam hypotheses using `log_ctc + alpha * log_lm` while penalizing
    /// hypotheses that alter digits or glossary terms relative to the top acoustic beam.
    pub fn rescore_beam(
        &self,
        beam_top_k: &[(String, f32)],
        lm_weight: f32,
        glossary: &[String],
    ) -> Vec<(String, f32)> {
        if beam_top_k.is_empty() {
            return Vec::new();
        }
        let top_digits: String = beam_top_k[0]
            .0
            .chars()
            .filter(|c| c.is_ascii_digit())
            .collect();

        let mut rescored: Vec<(String, f32)> = beam_top_k
            .iter()
            .map(|(txt, ctc_lp)| {
                let d: String = txt.chars().filter(|c| c.is_ascii_digit()).collect();
                let digit_penalty = if d != top_digits { -4.0 } else { 0.0 };
                let gloss_bonus = glossary
                    .iter()
                    .filter(|g| txt.contains(g.as_str()))
                    .count() as f32
                    * 0.8;
                let lm_score = self.score_sentence(txt) as f32;
                (txt.clone(), ctc_lp + lm_weight * lm_score + digit_penalty + gloss_bonus)
            })
            .collect();
        rescored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        rescored
    }

    /// Repair accidental split words (e.g., "base line" -> "baseline") only when both parts are
    /// pure alphabetic, not guarded numerals/names, and the merged token is in the lexicon.
    pub fn repair_split_compounds(&self, tokens: &[String], lexicon: &LexiconEngine) -> Vec<String> {
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        while i < tokens.len() {
            if i + 1 < tokens.len() {
                let a = &tokens[i];
                let b = &tokens[i + 1];
                if !LexiconEngine::is_numeral_or_code_token(a)
                    && !LexiconEngine::is_numeral_or_code_token(b)
                    && a.chars().all(|c| c.is_ascii_alphabetic())
                    && b.chars().all(|c| c.is_ascii_alphabetic())
                {
                    let merged = format!("{a}{b}").to_lowercase();
                    if lexicon.word_set.contains(&merged)
                        && (!lexicon.word_set.contains(&a.to_lowercase())
                            || !lexicon.word_set.contains(&b.to_lowercase()))
                    {
                        out.push(merged);
                        i += 2;
                        continue;
                    }
                }
            }
            out.push(tokens[i].clone());
            i += 1;
        }
        out
    }
}
