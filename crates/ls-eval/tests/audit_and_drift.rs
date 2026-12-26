use ls_eval::*;
use ls_store::*;

#[test]
fn drift_taxonomy_audit_log_and_sharded_packer_work() {
    let base = vec![0.85, 0.88, 0.90, 0.82, 0.87, 0.91];
    let shifted = vec![0.35, 0.42, 0.30, 0.45, 0.38, 0.40];
    let drift = compute_psi_drift("confidence", &base, &shifted, 0.25);
    assert!(drift.drifted);

    let tax = classify_error_taxonomy(&[
        ("minimum #104", "rnininum #l04"),
        ("baseline", "baseline"),
    ]);
    assert_eq!(tax.exact_lines, 1);
    assert!(tax.digit_confusions >= 1);
    assert!(tax.ligature_confusions >= 1);

    let tmp = SafeTempDir::new("ls-audit-pack").unwrap();
    let log_path = tmp.path.join("audit.jsonl");
    append_audit_event(&log_path, "edit", "p1", "word w1 -> archive").unwrap();
    append_audit_event(&log_path, "export", "p1", "pdf exported").unwrap();
    let entries = read_and_verify_audit_log(&log_path).unwrap();
    assert_eq!(entries.len(), 2);

    let recs: Vec<String> = (0..12)
        .map(|i| format!("{{\"id\":{i},\"payload\":\"shard_test_record_entry\"}}"))
        .collect();
    let pack = pack_sharded_jsonl(&tmp.path.join("shards"), &recs, 140, 4096).unwrap();
    assert!(pack.shards.len() >= 3);
}
