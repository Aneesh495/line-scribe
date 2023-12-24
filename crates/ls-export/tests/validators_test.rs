use ls_export::*;
use ls_types::*;

fn build_doc_for_export() -> PageDocument {
    let line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "hello w0rld".into(),
        corrected_text: Some("hello world".into()),
        effective_text: "hello world".into(),
        dewarped_bbox: BBox::new(40.0, 50.0, 220.0, 32.0),
        original_bbox: BBox::new(48.0, 62.0, 224.0, 34.0),
        confidence: 0.91,
        confidence_lineage_hash: "abcdef1234567890".into(),
        review_marker: ReviewMarker::None,
        words: vec![
            WordSpan {
                id: "w1".into(),
                line_id: "l1".into(),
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
                line_id: "l1".into(),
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
            line_id: "l1".into(),
            model_architecture: ModelArchitecture::ConvBiGruCtc,
            model_seed: 303,
            model_version: "v1".into(),
            temperature: 1.0,
            num_frames: 20,
            raw_ctc_text: "hello w0rld".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.9,
            min_char_confidence: 0.84,
            mean_entropy: 0.3,
            confidence_lineage_hash: "abcdef1234567890".into(),
        },
    };

    PageDocument {
        page_id: "p-val".into(),
        source_filename: "note.png".into(),
        input_sha256: "deadbeef123456".into(),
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
            page_id: "p-val".into(),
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
fn alto_validator_markdown_report_and_pdf_interpreter_work() {
    let doc = build_doc_for_export();
    let alto = export_alto_xml(&doc, CoordinateSpace::Original);
    let report = validate_alto_against_document(&alto, &doc).unwrap();
    assert!(report.valid, "findings: {:?}", report.findings);
    assert_eq!(report.lines_checked, 1);
    assert_eq!(report.strings_checked, 2);

    let md = export_markdown_inspection_report(&doc);
    assert!(md.contains("Line Scribe Page Report"));
    assert!(md.contains("hello world"));

    let stream = "q\n1 0 0 1 0 0 cm\nBT\n/F1 18.0 Tf\n3 Tr\n1 0 0 1 48.0 390.0 Tm\n(hello) Tj\nET\nQ\n";
    let spans = interpret_pdf_content_stream(stream, 480.0);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].text, "hello");
    assert_eq!(spans[0].render_mode, 3);
    assert!((spans[0].bbox_top_left.x - 48.0).abs() < 1e-3);

    let cmap = build_latin_tounicode_cmap();
    assert!(cmap.contains("begincmap"));
    let gray = ls_geom::GrayBuffer::new(640, 480, 0.96);
    let tmp_dir = std::env::temp_dir().join(format!("ls-export-bundle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let receipt = write_verified_export_bundle(&doc, &gray, CoordinateSpace::Original, &tmp_dir).unwrap();
    assert!(receipt.pdf_alignment_passed);
    assert!(receipt.alto_validation_passed);
    assert!(receipt.archival_validation_passed);
    assert_eq!(receipt.files_sha256.len(), 8);

    let pdf_bytes = std::fs::read(tmp_dir.join("searchable.pdf")).unwrap();
    let objs = parse_pdf_object_directory(&pdf_bytes).unwrap();
    assert!(objs.len() >= 4);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let iiif = export_iiif_v3_manifest(&doc, "https://archive.local/iiif", CoordinateSpace::Original).unwrap();
    assert!(iiif.contains("http://iiif.io/api/presentation/3/context.json"));
    assert!(iiif.contains("supplementing"));

    let diff_html = export_revision_diff_html(&doc);
    assert!(diff_html.contains("<span class=\"del\">w0rld</span>"));
    assert!(diff_html.contains("<span class=\"ins\">world</span>"));

    let tz = compute_pdf_horizontal_scale_tz("world", 12.0, 48.0);
    assert!(tz > 80.0 && tz < 300.0);
}
