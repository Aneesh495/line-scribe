use std::collections::BTreeMap;

use ls_export::*;
use ls_types::*;

#[test]
fn mets_premis_packager_and_kwic_concordance_work() {
    let line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "Calabi ledger 104".into(),
        corrected_text: None,
        effective_text: "Calabi ledger 104".into(),
        dewarped_bbox: BBox::new(10.0, 20.0, 200.0, 30.0),
        original_bbox: BBox::new(10.0, 20.0, 200.0, 30.0),
        confidence: 0.94,
        confidence_lineage_hash: "lin".into(),
        review_marker: ReviewMarker::None,
        words: vec![
            WordSpan {
                id: "w1".into(),
                line_id: "l1".into(),
                word_index: 0,
                recognized_text: "Calabi".into(),
                corrected_text: None,
                effective_text: "Calabi".into(),
                dewarped_bbox: BBox::new(10.0, 20.0, 60.0, 30.0),
                original_bbox: BBox::new(10.0, 20.0, 60.0, 30.0),
                confidence: 0.95,
                uncertain: false,
                flagged_ambiguous: false,
                protected_by_glossary: true,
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
                dewarped_bbox: BBox::new(80.0, 20.0, 60.0, 30.0),
                original_bbox: BBox::new(80.0, 20.0, 60.0, 30.0),
                confidence: 0.94,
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
            raw_ctc_text: "Calabi ledger 104".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.94,
            min_char_confidence: 0.94,
            mean_entropy: 0.1,
            confidence_lineage_hash: "lin".into(),
        },
    };
    let doc = PageDocument {
        page_id: "p-mets".into(),
        source_filename: "folio.png".into(),
        input_sha256: "sha-m".into(),
        writer_id: "w1".into(),
        document_id: "d1".into(),
        template_id: "t1".into(),
        consented_for_active_learning: true,
        original_width: 400,
        original_height: 300,
        dewarped_width: 400,
        dewarped_height: 300,
        status: WorklistStatus::Reviewed,
        transform_chain: TransformChain::identity(400, 300),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: "p-mets".into(),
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
        glossary: vec!["Calabi".into()],
        last_error: None,
        updated_at: "2026-12-26T00:00:00Z".into(),
    };

    let mut payloads = BTreeMap::new();
    payloads.insert("transcript.txt".to_string(), ("TEXT", "text/plain", b"Calabi ledger 104" as &[u8]));
    payloads.insert("searchable.pdf".to_string(), ("PDF", "application/pdf", b"%PDF-1.4" as &[u8]));
    let xml = export_mets_premis_xml(&doc, &payloads);
    let audit = validate_mets_package(&xml, "p-mets", &["TEXT", "PDF"]).unwrap();
    assert!(audit.valid);
    assert_eq!(audit.file_count, 2);

    let conc = build_corpus_concordance(&[doc], CoordinateSpace::Original, 2);
    assert_eq!(conc.unique_terms, 2);
    let csv = export_concordance_csv(&conc);
    assert!(csv.contains("calabi"));
}
