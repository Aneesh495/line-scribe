use ls_eval::*;
use ls_store::SafeTempDir;

#[test]
fn demo_verify_and_negative_controls_end_to_end() {
    let tmp = SafeTempDir::new("ls-eval-test").unwrap();
    let demo_dir = tmp.path.join("demo");
    run_demo_bundle("unit-test", &demo_dir, None, "test-sha").unwrap();
    let rep = verify_evidence_bundle(&demo_dir).unwrap();
    assert!(rep.verified, "demo verify failed: {:?}", rep.findings);

    let acc_dir = tmp.path.join("acceptance");
    run_acceptance_campaign(&acc_dir, None, None, "test-sha").unwrap();
    let ncs = run_negative_controls(&acc_dir).unwrap();
    assert_eq!(ncs.len(), 5);
    for nc in &ncs {
        assert!(nc.verifier_rejected, "negative control {} failed to reject!", nc.control_id);
    }
}
