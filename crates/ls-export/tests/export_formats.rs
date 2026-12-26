use ls_export::*;
use ls_geom::GrayBuffer;
use ls_types::*;

fn minimal_doc(page_id: &str) -> PageDocument {
    let line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "hello".into(),
        corrected_text: None,
        effective_text: "hello".into(),
        dewarped_bbox: BBox::new(20.0, 30.0, 80.0, 24.0),
        original_bbox: BBox::new(22.0, 32.0, 80.0, 24.0),
        confidence: 0.9,
        confidence_lineage_hash: "h".into(),
        review_marker: ReviewMarker::None,
        words: vec![WordSpan {
            id: "w1".into(),
            line_id: "l1".into(),
            word_index: 0,
            recognized_text: "hello".into(),
            corrected_text: None,
            effective_text: "hello".into(),
            dewarped_bbox: BBox::new(20.0, 30.0, 80.0, 24.0),
            original_bbox: BBox::new(22.0, 32.0, 80.0, 24.0),
            confidence: 0.9,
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
            model_seed: 101,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 10,
            raw_ctc_text: "hello".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.9,
            min_char_confidence: 0.9,
            mean_entropy: 0.2,
            confidence_lineage_hash: "h".into(),
        },
    };
    PageDocument {
        page_id: page_id.into(),
        source_filename: "p.png".into(),
        input_sha256: "abc".into(),
        writer_id: "w".into(),
        document_id: "d".into(),
        template_id: "t".into(),
        consented_for_active_learning: false,
        original_width: 300,
        original_height: 200,
        dewarped_width: 300,
        dewarped_height: 200,
        status: WorklistStatus::Recognized,
        transform_chain: TransformChain::identity(300, 200),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: page_id.into(),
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
    }
}

#[test]
fn multipage_pdf_reader_hocr_and_svg_work() {
    let g1 = GrayBuffer::new(300, 200, 0.95);
    let g2 = GrayBuffer::new(300, 200, 0.95);
    let d1 = minimal_doc("p1");
    let d2 = minimal_doc("p2");

    let pdf = export_multipage_searchable_pdf(
        &[(&d1, &g1), (&d2, &g2)],
        CoordinateSpace::Original,
        "Line Scribe Book",
    )
    .unwrap();
    let parsed = parse_pdf_structure(&pdf).unwrap();
    assert_eq!(parsed.page_count, 2);
    assert_eq!(parsed.decoded_text_blocks.len(), 2);

    let hocr = export_hocr_xhtml(&d1, CoordinateSpace::Original);
    assert!(hocr.contains("class=\"ocrx_word\""));
    assert!(hocr.contains(">hello<"));

    let svg = export_geometry_overlay_svg(&d1, CoordinateSpace::Original);
    assert!(svg.contains("<svg "));
}
