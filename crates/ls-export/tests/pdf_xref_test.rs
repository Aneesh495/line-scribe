use ls_export::*;
use ls_geom::GrayBuffer;
use ls_types::*;

#[test]
fn archival_pdf_xref_and_tounicode_verify() {
    let gray = GrayBuffer::new(400, 260, 0.96);
    let line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "hello ledger".into(),
        corrected_text: None,
        effective_text: "hello ledger".into(),
        dewarped_bbox: BBox::new(20.0, 40.0, 180.0, 28.0),
        original_bbox: BBox::new(20.0, 40.0, 180.0, 28.0),
        confidence: 0.93,
        confidence_lineage_hash: "lin-1".into(),
        review_marker: ReviewMarker::None,
        words: vec![
            WordSpan {
                id: "w1".into(),
                line_id: "l1".into(),
                word_index: 0,
                recognized_text: "hello".into(),
                corrected_text: None,
                effective_text: "hello".into(),
                dewarped_bbox: BBox::new(20.0, 40.0, 70.0, 28.0),
                original_bbox: BBox::new(20.0, 40.0, 70.0, 28.0),
                confidence: 0.95,
                uncertain: false,
                flagged_ambiguous: false,
                protected_by_glossary: false,
                prior_events: vec![],
                char_spans: vec![],
            },
            WordSpan {
                id: "w2".into(),
                line_id: "l1".into(),
                word_index: 1,
                recognized_text: "ledger".into(),
                corrected_text: None,
                effective_text: "ledger".into(),
                dewarped_bbox: BBox::new(100.0, 40.0, 90.0, 28.0),
                original_bbox: BBox::new(100.0, 40.0, 90.0, 28.0),
                confidence: 0.91,
                uncertain: false,
                flagged_ambiguous: false,
                protected_by_glossary: false,
                prior_events: vec![],
                char_spans: vec![],
            },
        ],
        char_spans: vec![],
        lattice: LineLattice {
            line_id: "l1".into(),
            model_architecture: ModelArchitecture::ConvBiGruCtc,
            model_seed: 303,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 16,
            raw_ctc_text: "hello ledger".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.93,
            min_char_confidence: 0.91,
            mean_entropy: 0.15,
            confidence_lineage_hash: "lin-1".into(),
        },
    };
    let doc = PageDocument {
        page_id: "pdf-xref-test".into(),
        source_filename: "sample.png".into(),
        input_sha256: "abc123def".into(),
        writer_id: "w1".into(),
        document_id: "d1".into(),
        template_id: "t1".into(),
        consented_for_active_learning: true,
        original_width: 400,
        original_height: 260,
        dewarped_width: 400,
        dewarped_height: 260,
        status: WorklistStatus::Reviewed,
        transform_chain: TransformChain::identity(400, 260),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: "pdf-xref-test".into(),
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

    let pdf_bytes = build_archival_searchable_pdf(&doc, &gray, CoordinateSpace::Original).unwrap();
    let xref_audit = verify_pdf_xref_integrity(&pdf_bytes).unwrap();
    assert!(xref_audit.valid, "xref issues: {:?}", xref_audit.issues);
    assert!(xref_audit.has_tounicode_cmap);
    assert!(xref_audit.object_count >= 7);
}
