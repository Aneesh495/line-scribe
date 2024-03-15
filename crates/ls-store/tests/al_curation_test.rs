use std::collections::HashSet;

use ls_store::*;
use ls_types::*;

fn build_test_page(page_id: &str, writer_id: &str, sha: &str, consented: bool, corrected: bool) -> PageDocument {
    let mut line = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "raw w0rd".into(),
        corrected_text: None,
        effective_text: "raw w0rd".into(),
        dewarped_bbox: BBox::new(10.0, 10.0, 180.0, 28.0),
        original_bbox: BBox::new(10.0, 10.0, 180.0, 28.0),
        confidence: 0.78,
        confidence_lineage_hash: "lin-1".into(),
        review_marker: ReviewMarker::DifficultHand {
            note: "faded ink".into(),
        },
        words: vec![WordSpan {
            id: "w1".into(),
            line_id: "l1".into(),
            word_index: 0,
            recognized_text: "w0rd".into(),
            corrected_text: if corrected { Some("word".into()) } else { None },
            effective_text: if corrected { "word".into() } else { "w0rd".into() },
            dewarped_bbox: BBox::new(10.0, 10.0, 60.0, 28.0),
            original_bbox: BBox::new(10.0, 10.0, 60.0, 28.0),
            confidence: 0.92,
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
            raw_ctc_text: "raw w0rd".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.78,
            min_char_confidence: 0.64,
            mean_entropy: 0.4,
            confidence_lineage_hash: "lin-1".into(),
        },
    };
    if corrected {
        line.corrected_text = Some("raw word".into());
        line.effective_text = "raw word".into();
    }
    PageDocument {
        page_id: page_id.into(),
        source_filename: "page.png".into(),
        input_sha256: sha.into(),
        writer_id: writer_id.into(),
        document_id: format!("doc_{page_id}"),
        template_id: format!("tmpl_{page_id}"),
        consented_for_active_learning: consented,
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
fn isolated_active_learning_curation_filters_unconsented_and_blocks_leakage() {
    let tmp = SafeTempDir::new("ls-al-curation").unwrap();
    let leakage_ref = SplitLeakageReference {
        writer_ids: HashSet::from(["heldout_writer".into()]),
        document_ids: HashSet::new(),
        template_ids: HashSet::new(),
    };
    let policy = CurationPolicy::default();

    let docs = vec![
        build_test_page("p1", "w_open_1", "sha-1", true, true),
        build_test_page("p2", "w_open_2", "sha-2", false, true),
        build_test_page("p3", "w_open_1", "sha-1", true, true), // duplicate crop_sha+text
    ];
    let stats = curate_isolated_active_learning_dataset(&docs, &leakage_ref, &policy, &tmp.path).unwrap();
    assert_eq!(stats.excluded_non_consented, 1);
    assert_eq!(stats.exported_records, 1);
    assert_eq!(stats.corrected_records, 1);

    let leaked_docs = vec![build_test_page("p4", "heldout_writer", "sha-4", true, true)];
    let err = curate_isolated_active_learning_dataset(&leaked_docs, &leakage_ref, &policy, &tmp.path).unwrap_err();
    assert_eq!(err.code(), ErrorCode::LeakageDetected);
}
