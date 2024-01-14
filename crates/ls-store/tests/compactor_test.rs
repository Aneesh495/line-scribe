use ls_store::*;
use ls_types::*;

fn mk_doc(id: &str, sha: &str) -> PageDocument {
    PageDocument {
        page_id: id.into(),
        source_filename: format!("{id}.png"),
        input_sha256: sha.into(),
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
            page_id: id.into(),
            columns: vec![],
            margin_annotations: vec![],
            exclusion_masks: vec![],
            lines: vec![],
            reading_order_edges: vec![],
            ruled_lines_detected: false,
            faded_paper_score: 0.1,
            detected_rotation_deg: 0.0,
        },
        lines: vec![],
        revisions: vec![],
        undo_cursor: 0,
        glossary: vec![],
        last_error: None,
        updated_at: "2026-12-26T00:00:00Z".into(),
    }
}

#[test]
fn archive_compactor_packs_unpacks_and_reconciles_duplicates() {
    let tmp = SafeTempDir::new("ls-compactor").unwrap();
    let store = WorkbenchStore::open(&tmp.path).unwrap();
    let d1 = mk_doc("p1", "sha-1");
    let d1_dup = mk_doc("p1-dup", "sha-1");
    let d2 = mk_doc("p2", "sha-2");
    store.save_page(&d1, Some(b"img1"), false).unwrap();

    let (new_ids, dup_ids) = reconcile_import_candidates(&store, &[d1_dup.clone(), d2.clone()]).unwrap();
    assert_eq!(new_ids, vec!["p2"]);
    assert_eq!(dup_ids, vec!["p1-dup"]);

    let shard_file = tmp.path.join("archive.lswf");
    let report = pack_compacted_archive_shard(&shard_file, "shard-1", &[d1, d1_dup, d2]).unwrap();
    assert_eq!(report.pages_packed, 2);
    assert_eq!(report.duplicate_inputs_skipped, 1);

    let unpacked = unpack_and_verify_archive_shard(&shard_file).unwrap();
    assert_eq!(unpacked.entry_count, 2);
}
