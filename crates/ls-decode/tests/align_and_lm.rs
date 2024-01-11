use ls_decode::*;
use ls_types::{Alphabet, CTC_BLANK_IDX};

#[test]
fn char_ngram_lm_and_viterbi_forced_aligner_work() {
    let lm = CharNgramLm::archival_default();
    let ppl_good = lm.string_perplexity("the archive ledger notes baseline contour");
    let ppl_bad = lm.string_perplexity("qxzkjv wqzp mmmxz");
    assert!(ppl_good < ppl_bad);

    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut logits = Vec::new();
    for ch in "ledger".chars() {
        let mut f = vec![-4.0f32; v];
        f[alpha.index_of(ch).unwrap()] = 4.8;
        logits.push(f);
        let mut b = vec![-4.0f32; v];
        b[CTC_BLANK_IDX] = 4.2;
        logits.push(b);
    }
    let align = force_align_text_to_logits(&logits, "ledger", 120.0, 1.0).unwrap();
    assert_eq!(align.char_spans.len(), 6);
    assert!(align.char_spans[0].x_px < align.char_spans[5].x_px);
    assert!(align.char_spans.iter().all(|c| c.confidence > 0.80));
}
