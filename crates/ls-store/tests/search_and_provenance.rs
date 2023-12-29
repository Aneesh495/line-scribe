use ls_store::*;
use ls_types::*;

#[test]
fn bm25_archive_search_and_provenance_hash_chain_work() {
    let l1 = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: "Calabi curvature n0tes".into(),
        corrected_text: None,
        effective_text: "Calabi curvature n0tes".into(),
        dewarped_bbox: BBox::new(10.0, 10.0, 200.0, 30.0),
        original_bbox: BBox::new(10.0, 10.0, 200.0, 30.0),
        confidence: 0.88,
        confidence_lineage_hash: "lin-1".into(),
        review_marker: ReviewMarker::None,
        words: vec![WordSpan {
            id: "w3".into(),
            line_id: "l1".into(),
            word_index: 2,
            recognized_text: "n0tes".into(),
            corrected_text: None,
            effective_text: "n0tes".into(),
            dewarped_bbox: BBox::new(140.0, 10.0, 60.0, 30.0),
            original_bbox: BBox::new(140.0, 10.0, 60.0, 30.0),
            confidence: 0.72,
            uncertain: true,
            flagged_ambiguous: true,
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
            num_frames: 16,
            raw_ctc_text: "Calabi curvature n0tes".into(),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.88,
            min_char_confidence: 0.72,
            mean_entropy: 0.25,
            confidence_lineage_hash: "lin-1".into(),
        },
    };
    let mut doc = PageDocument {
        page_id: "p-idx".into(),
        source_filename: "folio_104.png".into(),
        input_sha256: "sha-idx".into(),
        writer_id: "w1".into(),
        document_id: "d1".into(),
        template_id: "t1".into(),
        consented_for_active_learning: true,
        original_width: 500,
        original_height: 400,
        dewarped_width: 500,
        dewarped_height: 400,
        status: WorklistStatus::Recognized,
        transform_chain: TransformChain::identity(500, 400),
        round_trip_audit: RoundTripAudit {
            samples: 81,
            max_error_px: 0.0,
            mean_error_px: 0.0,
            tolerance_px: 1.5,
            passed: true,
        },
        layout: PageLayout {
            page_id: "p-idx".into(),
            columns: vec![],
            margin_annotations: vec![],
            exclusion_masks: vec![],
            lines: vec![],
            reading_order_edges: vec![],
            ruled_lines_detected: false,
            faded_paper_score: 0.1,
            detected_rotation_deg: 0.0,
        },
        lines: vec![l1],
        revisions: vec![],
        undo_cursor: 0,
        glossary: vec![],
        last_error: None,
        updated_at: "2026-12-26T00:00:00Z".into(),
    };

    apply_word_correction(&mut doc, "l1", "w3", "notes", "tester", "fix 0->o").unwrap();
    let idx = ArchiveSearchIndex::build(&[doc.clone()]);
    let hits = idx.search("curvature notes", 5);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].page_id, "p-idx");
    assert!(hits[0].bm25_score > 0.0);

    let chain = build_revision_hash_chain(&doc.page_id, &doc.revisions);
    verify_revision_hash_chain(&doc.page_id, &doc.revisions, &chain).unwrap();

    // Tampering with revision history must be caught
    doc.revisions[0].corrected_text = Some("forged".into());
    assert_eq!(
        verify_revision_hash_chain(&doc.page_id, &doc.revisions, &chain)
            .unwrap_err()
            .code(),
        ErrorCode::RevisionInvariantViolation
    );
}
