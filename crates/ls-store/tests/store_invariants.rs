use std::collections::HashSet;

use ls_store::*;
use ls_types::*;

fn sample_doc(page_id: &str, sha: &str, consented: bool) -> PageDocument {
    let line = LineTranscript {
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
        review_marker: ReviewMarker::None,
        words: vec![
            WordSpan {
                id: "w1".into(),
                line_id: "l1".into(),
                word_index: 0,
                recognized_text: "raw".into(),
                corrected_text: None,
                effective_text: "raw".into(),
                dewarped_bbox: BBox::new(10.0, 10.0, 60.0, 28.0),
                original_bbox: BBox::new(10.0, 10.0, 60.0, 28.0),
                confidence: 0.92,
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
                recognized_text: "w0rd".into(),
                corrected_text: None,
                effective_text: "w0rd".into(),
                dewarped_bbox: BBox::new(80.0, 10.0, 90.0, 28.0),
                original_bbox: BBox::new(80.0, 10.0, 90.0, 28.0),
                confidence: 0.64,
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
    PageDocument {
        page_id: page_id.into(),
        source_filename: "page.png".into(),
        input_sha256: sha.into(),
        writer_id: "w_al_1".into(),
        document_id: "doc_al_1".into(),
        template_id: "tmpl_al_1".into(),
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
fn undo_redo_duplicate_and_active_learning_leakage_guards() {
    let tmp = SafeTempDir::new("ls-store-test").unwrap();
    let store = WorkbenchStore::open(&tmp.path.join("db")).unwrap();

    let mut doc = sample_doc("p1", "sha-1", true);
    apply_word_correction(&mut doc, "l1", "w2", "word", "user", "fix 0->o").unwrap();
    assert_eq!(doc.lines[0].recognized_text, "raw w0rd");
    assert_eq!(doc.lines[0].corrected_text.as_deref(), Some("raw word"));
    assert_eq!(doc.lines[0].effective_text, "raw word");

    undo_revision(&mut doc).unwrap();
    assert_eq!(doc.lines[0].effective_text, "raw w0rd");
    assert_eq!(doc.lines[0].corrected_text, None);

    redo_revision(&mut doc).unwrap();
    assert_eq!(doc.lines[0].effective_text, "raw word");

    store.save_page(&doc, Some(b"pngbytes"), false).unwrap();
    let dup = sample_doc("p2", "sha-1", true);
    assert_eq!(
        store.save_page(&dup, Some(b"pngbytes"), false).unwrap_err().code(),
        ErrorCode::DuplicateInput
    );

    // Active learning export succeeds when disjoint, rejects on leakage
    let al_out = tmp.path.join("al");
    let ok_rep = export_active_learning_dataset(&[doc.clone()], &al_out, None, "v1").unwrap();
    assert_eq!(ok_rep.exported_records, 1);

    let mut leak_ref = SplitLeakageReference {
        writer_ids: HashSet::new(),
        document_ids: HashSet::new(),
        template_ids: HashSet::new(),
    };
    leak_ref.writer_ids.insert("w_al_1".into());
    assert_eq!(
        export_active_learning_dataset(&[doc], &al_out, Some(&leak_ref), "v1")
            .unwrap_err()
            .code(),
        ErrorCode::LeakageDetected
    );
}
