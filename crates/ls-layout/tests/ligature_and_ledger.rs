use ls_geom::GrayBuffer;
use ls_layout::*;
use ls_types::*;

fn make_word(id: &str, line_id: &str, idx: usize, text: &str, x: f64, y: f64) -> WordSpan {
    WordSpan {
        id: id.into(),
        line_id: line_id.into(),
        word_index: idx,
        recognized_text: text.into(),
        corrected_text: None,
        effective_text: text.into(),
        dewarped_bbox: BBox::new(x, y, 70.0, 28.0),
        original_bbox: BBox::new(x, y, 70.0, 28.0),
        confidence: 0.92,
        uncertain: false,
        flagged_ambiguous: false,
        protected_by_glossary: false,
        prior_events: vec![],
        char_spans: vec![],
    }
}

fn make_transcript(id: &str, order: usize, y: f64, words: Vec<WordSpan>) -> LineTranscript {
    let text = words
        .iter()
        .map(|w| w.effective_text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    LineTranscript {
        line_id: id.into(),
        reading_order: order,
        is_margin_annotation: false,
        recognized_text: text.clone(),
        corrected_text: None,
        effective_text: text.clone(),
        dewarped_bbox: BBox::new(20.0, y, 420.0, 30.0),
        original_bbox: BBox::new(20.0, y, 420.0, 30.0),
        confidence: 0.92,
        confidence_lineage_hash: "h".into(),
        review_marker: ReviewMarker::None,
        words,
        char_spans: vec![],
        lattice: LineLattice {
            line_id: id.into(),
            model_architecture: ModelArchitecture::ConvBiGruCtc,
            model_seed: 303,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 12,
            raw_ctc_text: text,
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.92,
            min_char_confidence: 0.85,
            mean_entropy: 0.2,
            confidence_lineage_hash: "h".into(),
        },
    }
}

#[test]
fn ligature_cuts_protect_ovals_and_ledger_parser_aligns_columns() {
    let mut word_img = GrayBuffer::new(64, 32, 0.96);
    // Oval on left (x=8..18, top bar at y=8 and bot bar at y=22)
    for x in 8..18 {
        word_img.set(x, 8, 0.1);
        word_img.set(x, 22, 0.1);
    }
    // Thin cursive ligature valley around x=30..36 at y=19
    for x in 26..40 {
        word_img.set(x, 19, 0.12);
    }
    let plan = propose_cursive_ligature_cuts(&word_img, 0.5, 8);
    assert!(!plan.cut_positions_x.is_empty());
    assert!(plan.cut_positions_x.iter().all(|&x| !(9..=16).contains(&x)));

    let lines = vec![
        make_transcript(
            "r1",
            0,
            50.0,
            vec![
                make_word("w1", "r1", 0, "08/26", 30.0, 50.0),
                make_word("w2", "r1", 1, "Willows", 160.0, 50.0),
                make_word("w3", "r1", 2, "$120.00", 310.0, 50.0),
            ],
        ),
        make_transcript(
            "r2",
            1,
            100.0,
            vec![
                make_word("w4", "r2", 0, "08/27", 32.0, 100.0),
                make_word("w5", "r2", 1, "Ribbons", 162.0, 100.0),
                make_word("w6", "r2", 2, "$45.50", 312.0, 100.0),
            ],
        ),
    ];

    let chain = TransformChain::identity(500, 300);
    let tbl = extract_ledger_table_from_transcripts("p-tbl", &lines, &chain, 30.0);
    assert_eq!(tbl.num_rows, 2);
    assert_eq!(tbl.num_columns, 3);
    assert_eq!(tbl.cells.len(), 6);
    assert!(tbl.cells[2].is_numeric_entry);
    assert!(!tbl.cells[1].is_numeric_entry);
}
