use ls_infer::*;

#[test]
fn quantized_linear_and_blocked_gemm_match_reference() {
    let cols = 64usize;
    let rows = 16usize;
    let a: Vec<f32> = (0..(2 * cols)).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let w: Vec<f32> = (0..(rows * cols)).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let b: Vec<f32> = (0..rows).map(|i| (i as f32) * 0.02 - 0.1).collect();

    let exact = blocked_linear(&a, &w, &b, 2, cols, rows);
    let ql = QuantizedLinear::quantize(&w, &b, rows, cols);
    let approx = ql.forward(&a, 2);
    assert!(ql.compression_ratio() > 3.5, "ratio={}", ql.compression_ratio());
    for (x, y) in exact.iter().zip(approx.iter()) {
        assert!((x - y).abs() < 0.08, "exact={x} approx={y}");
    }
}
