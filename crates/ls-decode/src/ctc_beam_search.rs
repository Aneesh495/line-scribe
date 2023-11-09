use std::collections::{HashMap, HashSet};

use ls_types::{Alphabet, CTC_BLANK_IDX};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeamHypothesis {
    pub text: String,
    pub log_prob: f32,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefixBeamResult {
    pub best_text: String,
    pub best_log_prob: f32,
    pub hypotheses: Vec<BeamHypothesis>,
    pub total_frames: usize,
}

#[derive(Clone, Default)]
struct BeamScores {
    p_blank: f32,
    p_non_blank: f32,
}

impl BeamScores {
    fn total(&self) -> f32 {
        log_sum_exp(self.p_blank, self.p_non_blank)
    }
}

/// Prefix beam search CTC decoder with optional shallow-fusion unigram/word bonus and
/// log-sum-exp numerical stability across blank and non-blank emission paths.
pub fn ctc_prefix_beam_search(
    logits: &[Vec<f32>],
    temperature: f32,
    beam_width: usize,
    word_bonus: f32,
    vocab_words: Option<&HashSet<String>>,
) -> PrefixBeamResult {
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let blank_id = CTC_BLANK_IDX;
    let temp = temperature.max(0.05);
    let bw = beam_width.clamp(1, 32);

    let mut beams: HashMap<String, BeamScores> = HashMap::new();
    beams.insert(
        String::new(),
        BeamScores {
            p_blank: 0.0,
            p_non_blank: f32::NEG_INFINITY,
        },
    );

    for frame in logits {
        let log_probs = log_softmax(frame, temp);
        let mut next_beams: HashMap<String, BeamScores> = HashMap::new();

        // Keep top-K non-blank symbols per frame for speed and noise immunity
        let mut sym_order: Vec<(usize, f32)> = (0..v.min(log_probs.len()))
            .filter(|&i| i != blank_id)
            .map(|i| (i, log_probs[i]))
            .collect();
        sym_order.sort_by(|a, b| b.1.total_cmp(&a.1));
        sym_order.truncate(10);

        let lp_blank = log_probs.get(blank_id).copied().unwrap_or(f32::NEG_INFINITY);

        for (prefix, scores) in &beams {
            let total_p = scores.total();
            // 1) Extend with blank
            let b_entry = next_beams.entry(prefix.clone()).or_insert_with(|| BeamScores {
                p_blank: f32::NEG_INFINITY,
                p_non_blank: f32::NEG_INFINITY,
            });
            b_entry.p_blank = log_sum_exp(b_entry.p_blank, total_p + lp_blank);

            // 2) Extend with top characters
            let last_ch = prefix.chars().last();
            for &(c_idx, lp_c) in &sym_order {
                let Some(ch) = alpha.char_at(c_idx) else {
                    continue;
                };
                if last_ch == Some(ch) {
                    // Staying on same prefix only transitions from blank state; advancing duplicates requires non-blank repeat
                    let same_entry = next_beams.entry(prefix.clone()).or_insert_with(|| BeamScores {
                        p_blank: f32::NEG_INFINITY,
                        p_non_blank: f32::NEG_INFINITY,
                    });
                    same_entry.p_non_blank =
                        log_sum_exp(same_entry.p_non_blank, scores.p_non_blank + lp_c);

                    let mut ext = prefix.clone();
                    ext.push(ch);
                    let bonus = boundary_word_bonus(&ext, ch, word_bonus, vocab_words);
                    let ext_entry = next_beams.entry(ext).or_insert_with(|| BeamScores {
                        p_blank: f32::NEG_INFINITY,
                        p_non_blank: f32::NEG_INFINITY,
                    });
                    ext_entry.p_non_blank =
                        log_sum_exp(ext_entry.p_non_blank, scores.p_blank + lp_c + bonus);
                } else {
                    let mut ext = prefix.clone();
                    ext.push(ch);
                    let bonus = boundary_word_bonus(&ext, ch, word_bonus, vocab_words);
                    let ext_entry = next_beams.entry(ext).or_insert_with(|| BeamScores {
                        p_blank: f32::NEG_INFINITY,
                        p_non_blank: f32::NEG_INFINITY,
                    });
                    ext_entry.p_non_blank =
                        log_sum_exp(ext_entry.p_non_blank, total_p + lp_c + bonus);
                }
            }
        }

        let mut ranked: Vec<(String, BeamScores)> = next_beams.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total().total_cmp(&a.1.total()));
        ranked.truncate(bw);
        beams = ranked.into_iter().collect();
    }

    let mut finished: Vec<(String, f32)> = beams
        .into_iter()
        .map(|(text, s)| {
            let trimmed = text.trim().to_string();
            (trimmed, s.total())
        })
        .collect();
    finished.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_lp = finished.first().map(|(_, s)| *s).unwrap_or(0.0);
    let mut denom = 0.0f32;
    for (_, lp) in &finished {
        denom += (*lp - max_lp).exp();
    }
    let denom = denom.max(1e-12);

    let hypotheses: Vec<BeamHypothesis> = finished
        .iter()
        .map(|(txt, lp)| BeamHypothesis {
            text: txt.clone(),
            log_prob: *lp,
            confidence: ((*lp - max_lp).exp() / denom).clamp(0.0, 1.0),
        })
        .collect();

    let best_text = hypotheses.first().map(|h| h.text.clone()).unwrap_or_default();
    let best_log_prob = hypotheses.first().map(|h| h.log_prob).unwrap_or(f32::NEG_INFINITY);

    PrefixBeamResult {
        best_text,
        best_log_prob,
        hypotheses,
        total_frames: logits.len(),
    }
}

fn boundary_word_bonus(
    extended: &str,
    last_ch: char,
    bonus: f32,
    vocab: Option<&HashSet<String>>,
) -> f32 {
    if bonus <= 0.0 || last_ch != ' ' {
        return 0.0;
    }
    let Some(dict) = vocab else {
        return 0.0;
    };
    let trimmed = extended.trim_end();
    if let Some(last_word) = trimmed.split_whitespace().last() {
        let clean = last_word
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        if !clean.is_empty() && dict.contains(&clean) {
            return bonus;
        }
    }
    0.0
}

fn log_softmax(logits: &[f32], temp: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) / temp;
    let mut sum_exp = 0.0f32;
    let scaled: Vec<f32> = logits.iter().map(|&v| v / temp).collect();
    for &s in &scaled {
        sum_exp += (s - max_v).exp();
    }
    let lse = max_v + sum_exp.max(1e-12).ln();
    scaled.into_iter().map(|s| s - lse).collect()
}

fn log_sum_exp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}
