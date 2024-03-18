use std::collections::BTreeMap;

use ls_eval::{
    assemble_release_readiness_report, render_readiness_markdown, GateCheckRow,
    NegativeControlSummaryRow,
};

#[test]
fn acceptance_report_builder_requires_all_gates_and_all_negative_controls() {
    let mut hw = BTreeMap::new();
    hw.insert("arch".into(), "aarch64".into());

    let gates = vec![
        GateCheckRow {
            gate_id: "G01".into(),
            gate_name: "Geometry Round-Trip".into(),
            passed: true,
            metric_summary: "max err 0.42 px <= 1.5 px".into(),
            evidence_artifact: "g01_geometry_benchmarks.json".into(),
        },
        GateCheckRow {
            gate_id: "G02".into(),
            gate_name: "Multi-Seed Disjoint Eval".into(),
            passed: true,
            metric_summary: "3 seeds x 2 archs verified".into(),
            evidence_artifact: "g02_eval_report.json".into(),
        },
    ];
    let ncs = vec![NegativeControlSummaryRow {
        control_id: "nc1_altered_projection".into(),
        attack_vector: "Swap recognized text projection".into(),
        verifier_rejected: true,
        rejection_reason: "Recognized text altered without lineage match".into(),
    }];

    let rep = assemble_release_readiness_report("deadbeef", gates.clone(), ncs.clone(), hw.clone());
    assert!(rep.all_green);
    assert_eq!(rep.passed_gates, 2);
    assert_eq!(rep.rejected_negative_controls, 1);

    let md = render_readiness_markdown(&rep);
    assert!(md.contains("Release Ready: `true`"));
    assert!(!md.contains('\u{2014}'));
    assert!(!md.contains('\u{2013}'));

    let mut failing_ncs = ncs;
    failing_ncs[0].verifier_rejected = false;
    let bad = assemble_release_readiness_report("deadbeef", gates, failing_ncs, hw);
    assert!(!bad.all_green);
}
