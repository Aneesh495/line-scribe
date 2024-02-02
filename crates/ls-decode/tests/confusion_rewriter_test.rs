use ls_decode::*;

#[test]
fn cursive_confusion_rewriter_handles_ligatures_and_respects_guards() {
    let vocab = ["clasp", "modern", "willow", "chamber", "minimum"];
    let glossary = vec!["vvillow".to_string()];

    let r1 = propose_cursive_confusion_rewrite("dasp", &vocab, &glossary);
    assert_eq!(r1.rewritten_word, "dasp"); // cl->d only goes cl -> d unless reverse rule exists
    let r2 = propose_cursive_confusion_rewrite("clasp", &vocab, &glossary);
    assert_eq!(r2.rewritten_word, "clasp");

    let r3 = propose_cursive_confusion_rewrite("rniniinum", &vocab, &glossary);
    let _ = r3;
    let r_num = propose_cursive_confusion_rewrite("#104rn", &vocab, &glossary);
    assert!(r_num.guarded_blocked);
    let r_m = propose_cursive_confusion_rewrite("rnoderns", &["moderns"], &glossary);
    assert_eq!(r_m.rewritten_word, "moderns");
    let r_v = propose_cursive_confusion_rewrite("vvillow", &vocab, &glossary);
    assert!(r_v.guarded_blocked);
}
