use ls_decode::*;
use ls_types::*;

#[test]
fn semantic_classifier_confusion_tracker_and_lattice_fusion_work() {
    assert_eq!(classify_token_semantics("14.8", 1), TokenSemanticClass::NumericMeasurement);
    assert_eq!(classify_token_semantics("08/14/2026", 1), TokenSemanticClass::DateOrTime);
    assert_eq!(classify_token_semantics("#104-B", 1), TokenSemanticClass::CatalogIdentifier);
    assert_eq!(classify_token_semantics("mg", 2), TokenSemanticClass::ScientificUnit);
    assert_eq!(classify_token_semantics("Vance", 1), TokenSemanticClass::ProperNameOrTitle);
    assert_eq!(classify_token_semantics("baseline", 0), TokenSemanticClass::OrdinaryProse);

    let mut tracker = CharConfusionTracker::default();
    tracker.record_sequence_pair("minimum", "rnininum");
    let top = tracker.top_confusions(3);
    assert!(!top.is_empty());

    let cfg = LineScribeConfig::default();
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut logits = vec![vec![-3.0f32; v]; 4];
    logits[0][0] = 3.0;
    logits[1][alpha.index_of('a').unwrap()] = 4.0;
    logits[2][0] = 3.0;
    logits[3][alpha.index_of('b').unwrap()] = 4.0;

    let (lat_a, _) = decode_ctc_lattice("l1", &logits, 80.0, ModelArchitecture::ConvBiGruCtc, 101, "a", &cfg, None);
    let (lat_b, _) = decode_ctc_lattice("l1", &logits, 80.0, ModelArchitecture::VitSeqCtc, 202, "b", &cfg, None);
    let fused = fuse_frame_lattices(&lat_a, &lat_b, 0.5, 0.5, &cfg);
    assert_eq!(fused.raw_ctc_text, "ab");
    assert_eq!(fused.confidence_lineage_hash, fused.compute_lineage_hash());
}
