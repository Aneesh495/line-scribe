use std::collections::BTreeMap;

use ls_eval::*;

#[test]
fn subgroup_taxonomy_and_production_drift_reports_work() {
    let mut slices = BTreeMap::new();
    slices.insert(
        "numeral_serials".into(),
        vec![("Catalog #104".into(), "Catalog #1O4".into())],
    );
    slices.insert(
        "clean_cursive".into(),
        vec![("willow clasp".into(), "willow clasp".into())],
    );

    let rep = analyze_subgroup_error_taxonomies(&slices);
    assert_eq!(rep.subgroups.len(), 2);
    let md = format_taxonomy_markdown(&rep);
    assert!(md.contains("Handwriting Error Taxonomy Report"));

    let base_c = vec![0.91, 0.89, 0.93, 0.88, 0.92, 0.90, 0.94, 0.87, 0.91, 0.92];
    let obs_c_stable = vec![0.90, 0.88, 0.92, 0.89, 0.91, 0.90, 0.93, 0.88, 0.92, 0.91];
    let rep_ok = evaluate_production_drift(
        &base_c, &obs_c_stable,
        &[4.0; 10], &[4.1; 10],
        &[0.1; 10], &[0.11; 10],
    );
    assert_eq!(rep_ok.drift_status, "STABLE");

    let obs_c_bad = vec![0.45, 0.50, 0.42, 0.48, 0.51, 0.44, 0.49, 0.46, 0.43, 0.47];
    let rep_bad = evaluate_production_drift(
        &base_c, &obs_c_bad,
        &[4.0; 10], &[7.5; 10],
        &[0.1; 10], &[0.65; 10],
    );
    assert_eq!(rep_bad.drift_status, "ALERT_DRIFT");
}
