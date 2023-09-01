use ls_eval::*;

#[test]
fn bootstrap_ci_and_profiler_compute_bounds() {
    let base = vec![0.12, 0.14, 0.11, 0.15, 0.13, 0.16];
    let treat = vec![0.08, 0.09, 0.07, 0.10, 0.08, 0.11];
    let delta = paired_bootstrap_delta("cer_delta", &base, &treat, 200, 42);
    assert!(delta.mean < 0.0);
    assert!(delta.ci95_high < 0.0);

    let mut prof = PipelineProfile::new("p1");
    let v = prof.measure("stage_a", || 2 + 2);
    assert_eq!(v, 4);
    assert_eq!(prof.stages.len(), 1);
}
