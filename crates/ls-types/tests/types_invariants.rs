use ls_types::*;

#[test]
fn config_validation_rejects_bad_version_and_non_latin() {
    let mut cfg = LineScribeConfig::default();
    assert!(cfg.validate().is_ok());

    cfg.config_version = 99;
    assert_eq!(cfg.validate().unwrap_err().code(), ErrorCode::InvalidConfig);

    cfg.config_version = CURRENT_CONFIG_VERSION;
    cfg.script = ScriptCode::Arabic;
    assert_eq!(cfg.validate().unwrap_err().code(), ErrorCode::UnsupportedScript);
}

#[test]
fn transform_chain_round_trips_homography_rotation_and_curl() {
    let h = HomographyMatrix {
        m: [
            [1.04, 0.08, -12.0],
            [-0.03, 0.98, 18.0],
            [0.00012, -0.00008, 1.0],
        ],
    };
    let h_inv = h.inverse().unwrap();
    let chain = TransformChain {
        original_width: 1200,
        original_height: 1600,
        dewarped_width: 1200,
        dewarped_height: 1600,
        steps: vec![
            TransformStep::PerspectiveHomography {
                forward: h,
                inverse: h_inv,
            },
            TransformStep::AffineRotation {
                angle_rad: 0.085,
                cx: 600.0,
                cy: 800.0,
                scale: 1.02,
            },
            TransformStep::VerticalCurl {
                coeffs: vec![2.5, -14.0, 9.0],
                x_offset: 600.0,
                x_scale: 600.0,
            },
        ],
    };
    let audit = chain.verify_round_trip(1e-4).unwrap();
    assert!(audit.passed);
    assert!(audit.max_error_px < 1e-4);
}

#[test]
fn revision_rejects_alternate_text_and_wrong_bbox_and_altered_lineage() {
    let lattice = LineLattice {
        line_id: "line-1".into(),
        model_architecture: ModelArchitecture::ConvBiGruCtc,
        model_seed: 101,
        model_version: "v1".into(),
        temperature: 1.0,
        num_frames: 4,
        raw_ctc_text: "hello".into(),
        beam_top_k: vec![("hello".into(), -0.1)],
        frames: vec![],
        mean_confidence: 0.9,
        min_char_confidence: 0.85,
        mean_entropy: 0.2,
        confidence_lineage_hash: "abc123".into(),
    };
    let line = LineTranscript {
        line_id: "line-1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "hello".into(),
        corrected_text: None,
        effective_text: "hello".into(),
        dewarped_bbox: BBox::new(10.0, 20.0, 100.0, 30.0),
        original_bbox: BBox::new(12.0, 22.0, 100.0, 30.0),
        confidence: 0.9,
        confidence_lineage_hash: "abc123".into(),
        review_marker: ReviewMarker::None,
        words: vec![],
        char_spans: vec![],
        lattice,
    };

    let mut rev = TranscriptRevision {
        revision_id: "rev-1".into(),
        parent_revision_id: None,
        page_id: "p1".into(),
        line_id: "line-1".into(),
        word_id: None,
        action: RevisionAction::EditWord,
        recognized_text: "hello".into(),
        corrected_text: Some("world".into()),
        previous_corrected_text: None,
        confidence_lineage_hash: "abc123".into(),
        dewarped_bbox: BBox::new(10.0, 20.0, 100.0, 30.0),
        original_bbox: BBox::new(12.0, 22.0, 100.0, 30.0),
        actor: "reviewer".into(),
        note: "fix".into(),
        created_at: "2026-12-26T00:00:00Z".into(),
    };
    assert!(rev.validate_against_line(&line, 1000, 1000).is_ok());

    rev.recognized_text = "tampered".into();
    assert_eq!(
        rev.validate_against_line(&line, 1000, 1000).unwrap_err().code(),
        ErrorCode::RevisionInvariantViolation
    );

    rev.recognized_text = "hello".into();
    rev.confidence_lineage_hash = "tampered_hash".into();
    assert_eq!(
        rev.validate_against_line(&line, 1000, 1000).unwrap_err().code(),
        ErrorCode::RevisionInvariantViolation
    );

    rev.confidence_lineage_hash = "abc123".into();
    rev.original_bbox = BBox::new(500.0, 500.0, 50.0, 20.0);
    assert_eq!(
        rev.validate_against_line(&line, 1000, 1000).unwrap_err().code(),
        ErrorCode::RevisionInvariantViolation
    );
}
