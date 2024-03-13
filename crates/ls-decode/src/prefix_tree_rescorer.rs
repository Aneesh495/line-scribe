use serde::{Deserialize, Serialize};

use crate::bktree::BkTree;
use crate::character_ngram_lm::CharNgramLm;
use crate::fst_lexicon::LexiconTrie;
use crate::viterbi_lexicon_align::evaluate_constrained_word_repair;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RescoredHypothesis {
    pub text: String,
    pub acoustic_log_prob: f32,
    pub char_lm_perplexity: f64,
    pub joint_score: f64,
    pub guarded_tokens: usize,
}

/// Jointly rescore ranked CTC beam hypotheses using:
/// 1) Acoustic log-probability
/// 2) Smooth character 4-gram language model perplexity
/// 3) Strictly guarded lexical completion suggestions (`LexiconTrie` + `BkTree` + Numeral/Glossary guard)
pub fn rescore_beam_hypotheses_joint(
    hypotheses: &[(String, f32)],
    lm: &CharNgramLm,
    trie: &LexiconTrie,
    glossary: &[String],
    lm_weight: f64,
) -> Vec<RescoredHypothesis> {
    let vocab_words = trie.completions("", 256);
    let vocab_refs: Vec<&str> = vocab_words.iter().map(|s| s.as_str()).collect();
    let _bk = BkTree::from_words(vocab_words.clone());

    let mut scored: Vec<RescoredHypothesis> = hypotheses
        .iter()
        .map(|(raw_txt, ac_lp)| {
            let tokens: Vec<&str> = raw_txt.split_whitespace().collect();
            let mut repaired_tokens = Vec::with_capacity(tokens.len());
            let mut guarded = 0usize;

            for (i, &tok) in tokens.iter().enumerate() {
                let prev = if i > 0 { Some(tokens[i - 1]) } else { None };
                let next = tokens.get(i + 1).copied();
                let rep = evaluate_constrained_word_repair(tok, prev, next, &vocab_refs, glossary);
                if rep.blocked_by_guard {
                    guarded += 1;
                }
                repaired_tokens.push(rep.candidate_token);
            }

            let refined = repaired_tokens.join(" ");
            let ppl = lm.string_perplexity(&refined);
            let ppl_penalty = ppl.max(1.0).ln();
            let joint = (*ac_lp as f64) - lm_weight * ppl_penalty;

            RescoredHypothesis {
                text: refined,
                acoustic_log_prob: *ac_lp,
                char_lm_perplexity: ppl,
                joint_score: joint,
                guarded_tokens: guarded,
            }
        })
        .collect();

    scored.sort_by(|a, b| b.joint_score.total_cmp(&a.joint_score));
    scored
}
