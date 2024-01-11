use std::collections::HashMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharNgramLm {
    pub order: usize,
    counts: HashMap<String, usize>,
    context_totals: HashMap<String, usize>,
    vocab_size: usize,
    smoothing_k: f64,
}

impl CharNgramLm {
    /// Train an interpolated/smoothed character N-gram language model (`order` 2..=5)
    /// over archival English text snippets with Lidstone smoothing + backoff.
    pub fn train(order: usize, corpus: &[&str], smoothing_k: f64) -> Self {
        let ord = order.clamp(2, 5);
        let mut lm = Self {
            order: ord,
            counts: HashMap::new(),
            context_totals: HashMap::new(),
            vocab_size: 84,
            smoothing_k: smoothing_k.max(1e-4),
        };
        for &line in corpus {
            let padded = format!("{}{}", "^".repeat(ord - 1), line);
            let chars: Vec<char> = padded.chars().collect();
            for win_len in 2..=ord {
                for i in 0..=chars.len().saturating_sub(win_len) {
                    let gram: String = chars[i..i + win_len].iter().collect();
                    let ctx: String = chars[i..i + win_len - 1].iter().collect();
                    *lm.counts.entry(gram).or_insert(0) += 1;
                    *lm.context_totals.entry(ctx).or_insert(0) += 1;
                }
            }
        }
        lm
    }

    /// Return curated archival English default character 4-gram model covering common ligature transitions.
    pub fn archival_default() -> Self {
        let seeds = [
            "the archive ledger notes baseline contour and caliper measurements",
            "manuscript transcription confirms column reading order with margin callout",
            "eastern willow clasp sample confirms elevation gradient and reading passage",
            "confirm entries before export to archival text xml and searchable pdf",
            "Eleanor Vance reviewed cursive pages with minimum distortion tolerance",
            "calibrate confidence intervals without altering numeral or catalog tokens",
            "ribbon tension and shadow uniformity remain stable across oblique views",
        ];
        Self::train(4, &seeds, 0.05)
    }

    /// Compute log probability `ln P(next_ch | prefix)` backing off smoothly down to bigram prior.
    pub fn log_prob(&self, prefix: &str, next_ch: char) -> f32 {
        let tail: Vec<char> = prefix.chars().rev().take(self.order - 1).collect::<Vec<_>>().into_iter().rev().collect();
        for ctx_len in (1..=tail.len()).rev() {
            let ctx: String = tail[tail.len() - ctx_len..].iter().collect();
            if let Some(&tot) = self.context_totals.get(&ctx) {
                let mut gram = ctx;
                gram.push(next_ch);
                let cnt = self.counts.get(&gram).copied().unwrap_or(0) as f64;
                let p = (cnt + self.smoothing_k)
                    / ((tot as f64) + self.smoothing_k * (self.vocab_size as f64));
                return p.ln() as f32;
            }
        }
        -(self.vocab_size as f32).ln()
    }

    /// Score full string perplexity `exp(-mean log P)` for hypothesis re-ranking.
    pub fn string_perplexity(&self, text: &str) -> f64 {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            return f64::INFINITY;
        }
        let mut sum_lp = 0.0f64;
        for (i, &ch) in chars.iter().enumerate() {
            let pref: String = chars[..i].iter().collect();
            sum_lp += self.log_prob(&pref, ch) as f64;
        }
        (-sum_lp / (chars.len() as f64)).exp()
    }
}
