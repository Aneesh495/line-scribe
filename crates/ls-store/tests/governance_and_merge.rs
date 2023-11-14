use std::collections::HashSet;

use ls_store::*;
use ls_types::*;

fn fixture_page(writer: &str, text1: &str, text2: &str) -> PageDocument {
    let l1 = LineTranscript {
        line_id: "l1".into(),
        reading_order: 0,
        is_margin_annotation: false,
        recognized_text: format!("{text1} {text2}"),
        corrected_text: None,
        effective_text: format!("{text1} {text2}"),
        dewarped_bbox: BBox::new(10.0, 10.0, 200.0, 30.0),
        original_bbox: BBox::new(10.0, 10.0, 200.0, 30.0),
        confidence: 0.85,
        confidence_lineage_hash: "lin-hash-1".into(),
        review_marker: ReviewMarker::None,
        words: vec![
            WordSpan {
                id: "w1".into(),
                line_id: "l1".into(),
                word_index: 0,
                recognized_text: text1.into(),
                corrected_text: None,
                effective_text: text1.into(),
                dewarped_bbox: BBox::new(10.0, 10.0, 80.0, 30.0),
                original_bbox: BBox::new(10.0, 10.0, 80.0, 30.0),
                confidence: 0.90,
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
                recognized_text: text2.into(),
                corrected_text: None,
                effective_text: text2.into(),
                dewarped_bbox: BBox::new(100.0, 10.0, 90.0, 30.0),
                original_bbox: BBox::new(100.0, 10.0, 90.0, 30.0),
                confidence: 0.80,
                uncertain: true,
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
            raw_ctc_text: format!("{text1} {text2}"),
            beam_top_k: vec![],
            frames: vec![],
            mean_confidence: 0.85,
            min_char_confidence: 0.80,
            mean_entropy: 0.25,
            confidence_lineage_hash: "lin-hash-1".into(),
        },
    };

    PageDocument {
        page_id: "p-gov".into(),
        source_filename: "gov.png".into(),
        input_sha256: "sha-gov-1".into(),
        writer_id: writer.into(),
        document_id: "doc-gov-1".into(),
        template_id: "tmpl-gov-1".into(),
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
            page_id: "p-gov".into(),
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
    }
}

#[test]
fn sqlite_migrations_three_way_merge_and_governance_audit_work() {
    let tmp = SafeTempDir::new("ls-gov-merge").unwrap();
    let db = tmp.path.join("state.sqlite3");
    let st1 = apply_sqlite_migrations(&db).unwrap();
    assert_eq!(st1.schema_version, 3);
    assert_eq!(st1.migrations_applied.len(), 3);
    assert_eq!(st1.integrity_check, "ok");

    // Re-running migrations is idempotent
    let st2 = apply_sqlite_migrations(&db).unwrap();
    assert!(st2.migrations_applied.is_empty());

    let base = fixture_page("w-al", "ledger", "w0rld");
    let mut ours = base.clone();
    apply_word_correction(&mut ours, "l1", "w1", "Ledger", "alice", "caps").unwrap();
    let mut theirs = base.clone();
    apply_word_correction(&mut theirs, "l1", "w2", "world", "bob", "fix 0").unwrap();

    let (merged, outcome) = three_way_merge_word_corrections(&base, &ours, &theirs, "merger").unwrap();
    assert!(outcome.conflicts.is_empty());
    assert_eq!(outcome.applied_edits, 1);
    assert_eq!(merged.lines[0].effective_text, "Ledger world");
    assert_eq!(merged.lines[0].recognized_text, "ledger w0rld");

    let mut held = SplitLeakageReference {
        writer_ids: HashSet::new(),
        document_ids: HashSet::new(),
        template_ids: HashSet::new(),
    };
    held.writer_ids.insert("w-heldout".into());
    let rep = audit_active_learning_governance(&[merged.clone()], &held, &HashSet::new()).unwrap();
    assert!(rep.passed);

    let quotas = compute_writer_sampling_quotas(&[merged], 10);
    assert_eq!(quotas.get("w-al"), Some(&1));
}
