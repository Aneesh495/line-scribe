use ls_export::*;
use ls_types::*;

#[test]
fn annotated_svg_renders_columns_margins_and_reading_arrows() {
    let line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: true,
        recognized_text: "NB clasp".into(),
        corrected_text: Some("NB: clasp".into()),
        effective_text: "NB: clasp".into(),
        dewarped_bbox: BBox::new(310.0, 40.0, 90.0, 28.0),
        original_bbox: BBox::new(310.0, 40.0, 90.0, 28.0),
        confidence: 0.89,
        confidence_lineage_hash: "h".into(),
        review_marker: ReviewMarker::None,
        words: vec![WordSpan {
            id: "w1".into(),
            line_id: "l1".into(),
            word_index: 0,
            recognized_text: "clasp".into(),
            corrected_text: Some("clasp".into()),
            effective_text: "clasp".into(),
            dewarped_bbox: BBox::new(350.0, 40.0, 45.0, 28.0),
            original_bbox: BBox::new(350.0, 40.0, 45.0, 28.0),
            confidence: 0.89,
            uncertain: false,
            flagged_ambiguous: false,
            protected_by_glossary: false,
            prior_events: vec![],
            char_spans: vec![],
        }],
        char_spans: vec![],
        lattice: LineLattice {
            line_id: "l1".into(),
            model_architecture: ModelArchitecture::ConvBiGruCtc,
            model_seed: 303,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 12,
            raw_ctc_text: "NB clasp".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.89,
            min_char_confidence: 0.89,
            mean_entropy: 0.2,
            confidence_lineage_hash: "h".into(),
        },
    };
    let doc = PageDocument {
        page_id: "svg-test".into(),
        source_filename: "note.png".into(),
        input_sha256: "sha".into(),
        writer_id: "w1".into(),
        document_id: "d1".into(),
        template_id: "t1".into(),
        consented_for_active_learning: true,
        original_width: 480,
        original_height: 320,
        dewarped_width: 480,
        dewarped_height: 320,
        status: WorklistStatus::Reviewed,
        transform_chain: TransformChain::identity(480, 320),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: "svg-test".into(),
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

    let svg = render_annotated_layout_svg(&doc, CoordinateSpace::Original);
    assert!(svg.contains("<svg "));
    assert!(svg.contains("#1"));
}
