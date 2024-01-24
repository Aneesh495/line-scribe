use ls_types::*;

#[test]
fn wire_frame_round_trip_corruption_detection_and_jsonl_work() {
    let cfg = LineScribeConfig::default();
    let mut wire = encode_wire_frame("line_scribe.config", &cfg).unwrap();
    let (summary, decoded): (WireFrameSummary, LineScribeConfig) =
        decode_wire_frame(&wire, Some("line_scribe.config")).unwrap();
    assert_eq!(summary.version, CURRENT_WIRE_VERSION);
    assert_eq!(decoded.script, cfg.script);

    // Flip 1 bit in payload -> must fail SHA-256 verification
    let last = wire.len() - 1;
    wire[last] ^= 0x01;
    assert_eq!(
        decode_wire_frame::<LineScribeConfig>(&wire, Some("line_scribe.config"))
            .unwrap_err()
            .code(),
        ErrorCode::StorageCorruption
    );

    let pts = vec![Point2D::new(1.0, 2.0), Point2D::new(3.5, 4.5)];
    let jsonl = encode_jsonl_records(&pts).unwrap();
    let pts_back: Vec<Point2D> = decode_jsonl_records(std::str::from_utf8(&jsonl).unwrap()).unwrap();
    assert_eq!(pts_back.len(), 2);
}

#[test]
fn page_document_invariant_validator_catches_bad_effective_text() {
    let line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "hello".into(),
        corrected_text: None,
        effective_text: "hello".into(),
        dewarped_bbox: BBox::new(10.0, 10.0, 80.0, 20.0),
        original_bbox: BBox::new(10.0, 10.0, 80.0, 20.0),
        confidence: 0.9,
        confidence_lineage_hash: "h1".into(),
        review_marker: ReviewMarker::None,
        words: vec![],
        char_spans: vec![],
        lattice: LineLattice {
            line_id: "l1".into(),
            model_architecture: ModelArchitecture::ConvBiGruCtc,
            model_seed: 303,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 10,
            raw_ctc_text: "hello".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.9,
            min_char_confidence: 0.8,
            mean_entropy: 0.2,
            confidence_lineage_hash: "h1".into(),
        },
    };
    let mut doc = PageDocument {
        page_id: "p1".into(),
        source_filename: "a.png".into(),
        input_sha256: "deadbeef".into(),
        writer_id: "w1".into(),
        document_id: "d1".into(),
        template_id: "t1".into(),
        consented_for_active_learning: true,
        original_width: 400,
        original_height: 300,
        dewarped_width: 400,
        dewarped_height: 300,
        status: WorklistStatus::Recognized,
        transform_chain: TransformChain::identity(400, 300),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: "p1".into(),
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

    let rep = assert_page_document_valid(&doc).unwrap();
    assert!(rep.lineage_intact && rep.bounds_valid && rep.reading_order_contiguous);

    doc.lines[0].effective_text = "tampered".into();
    assert_eq!(
        assert_page_document_valid(&doc).unwrap_err().code(),
        ErrorCode::RevisionInvariantViolation
    );

    let matrix = build_script_capability_matrix();
    assert_eq!(matrix.active_scripts, vec![ScriptCode::LatinEnglish]);
    assert!(matrix.gated_scripts.len() >= 4);
    assert!(assert_script_authorized(ScriptCode::LatinEnglish).is_ok());
    assert_eq!(
        assert_script_authorized(ScriptCode::Arabic).unwrap_err().code(),
        ErrorCode::UnsupportedScript
    );
}
