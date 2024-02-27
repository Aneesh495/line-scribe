use ls_decode::*;

#[test]
fn constrained_word_repair_cascade_handles_confusion_and_protects_codes() {
    let vocab = ["modern", "willow", "ledger"];
    let glossary = vec!["Calabi".to_string()];

    let r1 = evaluate_constrained_word_repair("w0rld", Some("hello"), None, &vocab, &glossary);
    assert_eq!(r1.candidate_token, "world");
    assert!(!r1.blocked_by_guard);

    let r2 = evaluate_constrained_word_repair("rnodern", None, None, &vocab, &glossary);
    assert_eq!(r2.candidate_token, "modern");

    let r3 = evaluate_constrained_word_repair("#104-B", None, None, &vocab, &glossary);
    assert!(r3.blocked_by_guard);
    assert_eq!(r3.candidate_token, "#104-B");

    let r4 = evaluate_constrained_word_repair("Calabi", None, None, &vocab, &glossary);
    assert!(r4.blocked_by_guard);
}
