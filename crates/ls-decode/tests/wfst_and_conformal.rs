use ls_decode::*;
use ls_types::{Alphabet, LineScribeConfig, ModelArchitecture};

#[test]
fn wfst_shortest_path_context_guard_and_venn_abers_work() {
    let cfg = LineScribeConfig::default();
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut logits = Vec::new();
    for ch in "cat".chars() {
        let mut f = vec![-4.0f32; v];
        f[alpha.index_of(ch).unwrap()] = 4.5;
        logits.push(f);
        let mut b = vec![-4.0f32; v];
        b[ls_types::CTC_BLANK_IDX] = 4.0;
        logits.push(b);
    }
    let (lat, _) = decode_ctc_lattice("l1", &logits, 60.0, ModelArchitecture::ConvBiGruCtc, 303, "v1", &cfg, None);
    let wfst = WfstLattice::from_line_lattice(&lat, None);
    let sp = wfst.shortest_path();
    assert_eq!(sp.text, "cat");
    assert!(wfst.to_graphviz_dot("cat_wfst").contains("digraph"));

    // Spelling context guard: repair medial typo w0rld -> world, block numeral #104B
    let r1 = disambiguate_cursive_pair("w0rld", Some("hello"), None, &[]);
    assert!(r1.changed && r1.resolved_word == "world");
    let r2 = disambiguate_cursive_pair("#104B", Some("item"), None, &[]);
    assert!(!r2.changed && r2.blocked_reason.is_some());

    // Venn-ABERS interval monotonicity & width
    let scores = vec![0.2, 0.4, 0.6, 0.8, 0.9, 0.95];
    let labels = vec![false, false, true, true, true, true];
    let va = VennAbersCalibrator::fit(&scores, &labels);
    let iv = va.predict_interval(0.85);
    assert!(iv.lower_prob <= iv.midpoint_prob && iv.midpoint_prob <= iv.upper_prob);
    assert!(iv.upper_prob > 0.7);
}
