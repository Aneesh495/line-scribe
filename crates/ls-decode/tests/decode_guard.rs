use ls_decode::*;
use ls_types::*;

fn synthetic_logits_for(text: &str, high_conf: bool) -> Vec<Vec<f32>> {
    let alpha = Alphabet::english_latin();
    let v = alpha.vocab_size();
    let mut frames = Vec::new();
    for ch in text.chars() {
        let mut blank = vec![-2.0f32; v];
        blank[0] = 4.5;
        frames.push(blank);

        let mut f = vec![-3.0f32; v];
        if let Some(idx) = alpha.index_of(ch) {
            f[idx] = if high_conf { 4.2 } else { 1.1 };
            f[0] = if high_conf { -2.0 } else { 0.4 };
        }
        frames.push(f);
    }
    frames
}

#[test]
fn lattice_decoder_protects_numerals_and_glossary() {
    let cfg = LineScribeConfig::default();
    let line = LineSegment {
        id: "l1".into(),
        column_id: "col-1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        is_difficult_hand: false,
        excluded: false,
        baseline_y: 40.0,
        x_height_px: 14.0,
        ascender_y: 16.0,
        descender_y: 48.0,
        dewarped_bbox: BBox::new(10.0, 12.0, 320.0, 36.0),
        original_bbox: BBox::new(10.0, 12.0, 320.0, 36.0),
        original_polygon: Polygon::from_bbox(BBox::new(10.0, 12.0, 320.0, 36.0)),
        seam_top: vec![],
        seam_bottom: vec![],
        contrast_score: 0.85,
        slant_deg: 4.0,
        difficulty_score: 0.15,
    };

    // "bascline" -> lexicon fix to "baseline", "#104" -> blocked by numeral guard, "Xylograph" -> glossary protected
    let logits = synthetic_logits_for("bascline #104 Xylograph", false);
    let lex = LexiconEngine::new(&[], &["Xylograph".into()]);
    let chain = TransformChain::identity(400, 200);
    let tr = decode_line_transcript(
        &line,
        &logits,
        ModelArchitecture::ConvBiGruCtc,
        101,
        "v1",
        None,
        &lex,
        &chain,
        &cfg,
    );

    assert!(tr.words[0].effective_text == "baseline", "got {:?}", tr.words[0]);
    assert_eq!(tr.words[1].effective_text, "#104");
    assert_eq!(tr.words[2].effective_text, "Xylograph");
    assert!(tr.words[2].protected_by_glossary);
    assert!(!tr.confidence_lineage_hash.is_empty());
}
