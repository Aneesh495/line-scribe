use ls_eval::*;
use ls_types::LineScribeConfig;

#[test]
fn golden_archetype_suite_and_detailed_calibration_pass() {
    let cfg = LineScribeConfig::default();
    let suite = run_golden_archetype_suite(&cfg).unwrap();
    assert_eq!(suite.total_archetypes, 6);
    assert!(suite.all_passed, "suite failures: {:?}", suite.results);
    assert!(suite.max_round_trip_px <= cfg.round_trip_tolerance_px);

    let confs = vec![0.96, 0.92, 0.89, 0.84, 0.78, 0.71, 0.65, 0.58, 0.42, 0.30];
    let correct = vec![true, true, true, true, true, false, true, false, false, false];
    let cal = compute_detailed_calibration_summary(&confs, &correct, 10, 0.15);
    assert_eq!(cal.num_samples, 10);
    assert!(cal.ece < 0.35);
    assert!(cal.brier_score < 0.25);
    assert!(cal.aurc >= 0.0);
}
