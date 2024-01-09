use ls_infer::*;
use ls_types::{Alphabet, CTC_BLANK_IDX};

#[test]
fn ctc_forward_backward_computes_exact_loss_and_occupation_mass() {
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut logits = Vec::new();
    for ch in "hi".chars() {
        let mut f = vec![-4.0f32; v];
        f[alpha.index_of(ch).unwrap()] = 5.0;
        logits.push(f);
        let mut b = vec![-4.0f32; v];
        b[CTC_BLANK_IDX] = 4.5;
        logits.push(b);
    }
    let res = compute_ctc_forward_backward(&logits, "hi", 1.0).unwrap();
    assert!(res.negative_log_likelihood < 0.5, "nll={}", res.negative_log_likelihood);
    assert_eq!(res.frame_character_mass.len(), 4);
    assert!(res.frame_character_mass[0] > 0.85);
    assert!(res.frame_character_mass[1] < 0.15);
}
