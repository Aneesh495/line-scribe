use ls_infer::*;

#[test]
fn int8_equivalence_and_activation_observer_work() {
    let mut obs = ActivationRangeObserver::new();
    obs.observe(&[-1.5, 0.25, 2.5, 0.0]);
    let scale = obs.calibrated_sym_scale();
    assert!((scale - (2.5 / 127.0)).abs() < 1e-6);

    let w = vec![0.8, -0.4, 0.2, 0.6, -0.9, 0.3, 0.1, 0.7, -0.5, 0.4, 0.2, -0.6];
    let x = vec![1.0, -0.5, 0.8, 0.3];
    let audit = verify_int8_linear_equivalence("head.weight", &w, 3, 4, &x).unwrap();
    assert!(audit.passed, "audit={audit:?}");
}
