use ls_geom::GrayBuffer;
use ls_types::*;

#[test]
fn alto_and_searchable_pdf_round_trip_alignment() {
    let page_gray = GrayBuffer::new(640, 480, 0.95);
    let line = LineTranscript {
        line_id: "col-1-line-1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "hello w0rld".into(),
        corrected_text: Some("hello world".into()),
        effective_text: "hello world".into(),
        dewarped_bbox: BBox::new(40.0, 50.0, 220.0, 32.0),
        original_bbox: BBox::new(48.0, 62.0, 224.0, 34.0),
        confidence: 0.91,
        confidence_lineage_hash: "hash-1".into(),
        review_marker: ReviewMarker::None,
        words: vec![
            WordSpan {
                id: "w1".into(),
                line_id: "col-1-line-1".into(),
                word_index: 0,
                recognized_text: "hello".into(),
                corrected_text: None,
                effective_text: "hello".into(),
                dewarped_bbox: BBox::new(40.0, 50.0, 90.0, 32.0),
                original_bbox: BBox::new(48.0, 62.0, 92.0, 34.0),
                confidence: 0.95,
                uncertain: false,
                flagged_ambiguous: false,
                protected_by_glossary: false,
                prior_events: vec![],
                char_spans: vec![],
            },
            WordSpan {
                id: "w2".into(),
                line_id: "col-1-line-1".into(),
                word_index: 1,
                recognized_text: "w0rld".into(),
                corrected_text: Some("world".into()),
                effective_text: "world".into(),
                dewarped_bbox: BBox::new(145.0, 50.0, 105.0, 32.0),
                original_bbox: BBox::new(155.0, 62.0, 108.0, 34.0),
                confidence: 0.84,
                uncertain: true,
                flagged_ambiguous: true,
                protected_by_glossary: false,
                prior_events: vec![],
                char_spans: vec![],
            },
        ],
        char_spans: vec![],
        lattice: LineLattice {
            line_id: "col-1-line-1".into(),
            model_architecture: ModelArchitecture::ConvBiGruCtc,
            model_seed: 101,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 20,
            raw_ctc_text: "hello w0rld".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.9,
            min_char_confidence: 0.84,
            mean_entropy: 0.3,
            confidence_lineage_hash: "hash-1".into(),
        },
    };

    let doc = PageDocument {
        page_id: "p-export".into(),
        source_filename: "note.png".into(),
        input_sha256: "deadbeef".into(),
        writer_id: "w01".into(),
        document_id: "d01".into(),
        template_id: "t01".into(),
        consented_for_active_learning: true,
        original_width: 640,
        original_height: 480,
        dewarped_width: 640,
        dewarped_height: 480,
        status: WorklistStatus::Reviewed,
        transform_chain: TransformChain::identity(640, 480),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: "p-export".into(),
            columns: vec![],
            margin_annotations: vec![],
            exclusion_masks: vec![],
            lines: vec![],
            reading_order_edges: vec![],
            ruled_lines_detected: false,
            faded_paper_score: 0.1,
            detected_rotation_deg: 0.0,
        },
        lines: vec![line],
        revisions: vec![],
        undo_cursor: 0,
        glossary: vec![],
        last_error: None,
        updated_at: "2026-12-26T00:00:00Z".into(),
    };

    let txt = ls_export::export_plain_text(&doc, true);
    assert_eq!(txt, "hello world");

    let alto = ls_export::export_alto_xml(&doc, ls_export::CoordinateSpace::Original);
    assert!(alto.contains("CONTENT=\"hello\""));
    assert!(alto.contains("CONTENT=\"world\""));
    assert!(alto.contains("HPOS=\"48.0\""));

    let pdf_bytes = ls_export::export_searchable_pdf(&doc, &page_gray, ls_export::CoordinateSpace::Original).unwrap();
    assert!(pdf_bytes.starts_with(b"%PDF-1.4"));

    let audit = ls_export::verify_searchable_pdf_alignment(
        &doc,
        &pdf_bytes,
        ls_export::CoordinateSpace::Original,
        2.0,
        0.75,
    )
    .unwrap();
    assert!(audit.passed, "mismatches: {:?}", audit.mismatches);
    assert_eq!(audit.matched_words, 2);
}
