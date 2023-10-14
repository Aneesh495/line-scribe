use ls_decode::*;
use ls_types::*;

#[test]
fn fst_trie_dehyphenation_glossary_and_epistemic_uncertainty_work() {
    let trie = LexiconTrie::from_words(["archive", "archival", "baseline", "batch"]);
    assert!(trie.contains_exact("archive"));
    assert_eq!(trie.completions("arch", 5), vec!["archival", "archive"]);

    let lex = LexiconEngine::new(&[], &["Calabi".into()]);
    assert_eq!(
        dehyphenate_line_wrap("docu-", "ment.", &lex).as_deref(),
        Some("document")
    );
    // Numeral guard prevents joining catalog codes
    assert_eq!(dehyphenate_line_wrap("#104-", "B", &lex), None);
    assert_eq!(
        match_glossary_canonical("calabii", &["Calabi".into()]).as_deref(),
        Some("Calabi")
    );
    assert_eq!(match_glossary_canonical("ca1abi", &["Calabi".into()]), None);

    let cfg = LineScribeConfig::default();
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut logits_a = vec![vec![-3.0f32; v]; 2];
    logits_a[0][alpha.index_of('a').unwrap()] = 4.0;
    logits_a[1][alpha.index_of('b').unwrap()] = 4.0;
    let mut logits_b = vec![vec![-3.0f32; v]; 2];
    logits_b[0][alpha.index_of('a').unwrap()] = 4.0;
    logits_b[1][alpha.index_of('d').unwrap()] = 4.0;

    let (la, _) = decode_ctc_lattice("l1", &logits_a, 40.0, ModelArchitecture::ConvBiGruCtc, 101, "a", &cfg, None);
    let (lb, _) = decode_ctc_lattice("l1", &logits_b, 40.0, ModelArchitecture::VitSeqCtc, 202, "b", &cfg, None);
    let dec = decompose_ensemble_uncertainty(&[&la, &lb]).unwrap();
    assert!(dec.epistemic_mutual_info > 0.0);
}
