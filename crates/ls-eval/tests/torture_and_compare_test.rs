use std::path::Path;

use ls_eval::*;
use ls_geom::GrayBuffer;
use ls_types::LineScribeConfig;

#[test]
fn torture_12_scenarios_and_checkpoint_comparator_pass() {
    let cfg = LineScribeConfig::default();
    let torture = run_12_scenario_torture_suite(&cfg).unwrap();
    assert_eq!(torture.total_scenarios, 12);
    assert_eq!(
        torture.passed_scenarios, 12,
        "torture failures: {:?}",
        torture.scenarios
    );
    assert!(torture.worst_round_trip_px <= cfg.round_trip_tolerance_px);

    let models_dir = Path::new("../../models/trained");
    let paths = list_lsweights_in_dir(models_dir);
    if !paths.is_empty() {
        let subset: Vec<_> = paths.into_iter().take(2).collect();
        let samples = vec![(GrayBuffer::new(160, 48, 0.94), "ledger sample".to_string())];
        let mat = compare_checkpoints_on_crops(&subset, &samples, &cfg).unwrap();
        assert_eq!(mat.num_lines_tested, 1);
        let md = format_benchmark_markdown(&mat);
        assert!(md.contains("Checkpoint Benchmark"));
    }
}
