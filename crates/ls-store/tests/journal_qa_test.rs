use ls_store::*;
use ls_types::*;

fn make_al_record(id: &str, crop_sha: &str, corrected: &str, consented: bool) -> ActiveLearningRecord {
    ActiveLearningRecord {
        sample_id: id.into(),
        consented,
        page_id: "p1".into(),
        line_id: "l1".into(),
        word_id: Some("w1".into()),
        writer_id: "writer-01".into(),
        document_id: "doc-01".into(),
        template_id: "tmpl-01".into(),
        preprocessing_spec: "dewarped-v1".into(),
        recognized_text: "orig".into(),
        corrected_text: corrected.into(),
        image_crop_sha256: crop_sha.into(),
        split_tag: "active_learning_only".into(),
    }
}

#[test]
fn worklist_journal_double_annotation_qa_and_bundle_export_work() {
    let tmp = SafeTempDir::new("ls-journal-qa").unwrap();
    let jpath = tmp.path.join("journal.jsonl");
    append_worklist_checkpoint(&jpath, "batch-1", "p1", WorklistStatus::Preprocessed).unwrap();
    append_worklist_checkpoint(&jpath, "batch-1", "p2", WorklistStatus::Segmented).unwrap();
    append_worklist_checkpoint(&jpath, "batch-1", "p1", WorklistStatus::Recognized).unwrap();
    append_worklist_checkpoint(&jpath, "other-batch", "p1", WorklistStatus::Failed).unwrap();

    let recovered = replay_batch_checkpoints(&jpath, "batch-1").unwrap();
    assert_eq!(recovered.len(), 2);
    assert_eq!(recovered["p1"], WorklistStatus::Recognized);
    assert_eq!(recovered["p2"], WorklistStatus::Segmented);

    let agree = compute_double_annotation_agreement(
        &["Calabi Yau manifold", "Ledger entry #104"],
        &["Calabi Yau manifold", "Ledger entry #104"],
    );
    assert!((agree.exact_line_agreement - 1.0).abs() < 1e-9);
    assert!((agree.word_agreement - 1.0).abs() < 1e-9);
    assert!(agree.cohen_kappa_proxy > 0.99);

    let records = vec![
        make_al_record("s1", "sha-a", "Calabi", true),
        make_al_record("s2", "sha-a", "Calabi", true), // duplicate
        make_al_record("s3", "sha-b", "NoConsent", false),
    ];
    let deduped = deduplicate_active_learning_records(records);
    assert_eq!(deduped.len(), 2);

    let bundle_dir = tmp.path.join("bundle");
    let manifest = write_active_learning_bundle(&bundle_dir, "b-al-1", &deduped).unwrap();
    assert_eq!(manifest.record_count, 1);
    assert_eq!(manifest.writers_count, 1);
    assert!(bundle_dir.join("active_learning_records.jsonl").exists());
    assert!(bundle_dir.join("active_learning_bundle_manifest.json").exists());
}
