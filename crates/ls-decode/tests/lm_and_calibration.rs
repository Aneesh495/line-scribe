use ls_decode::*;

#[test]
fn bktree_bigram_lm_and_pava_calibration_work() {
    let lex = LexiconEngine::new(&[], &["Xylograph".into()]);
    let tree = BkTree::from_words(lex.words.iter().cloned());
    let hits = tree.search("bascline", 1);
    assert!(hits.iter().any(|(w, _)| *w == "baseline"));

    let lm = BigramLanguageModel::default();
    let rescored = lm.rescore_beam(
        &[
            ("confirm contour margin".into(), -1.2),
            ("confrm cntour margn".into(), -1.1),
        ],
        0.35,
        &[],
    );
    assert_eq!(rescored[0].0, "confirm contour margin");

    let repaired = lm.repair_split_compounds(
        &["base".into(), "line".into(), "#104".into()],
        &lex,
    );
    assert_eq!(repaired, vec!["baseline".to_string(), "#104".to_string()]);

    let iso = IsotonicCalibrator::fit(&[0.2, 0.5, 0.8, 0.9], &[0.1, 0.7, 0.6, 0.95]);
    assert!(iso.predict(0.5) <= iso.predict(0.8) + 1e-6);
    assert!(brier_score(&[0.9, 0.1], &[1.0, 0.0]) < 0.02);
}
