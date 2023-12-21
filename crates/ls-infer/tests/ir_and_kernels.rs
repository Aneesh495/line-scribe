use ls_infer::*;
use ls_types::ModelArchitecture;

#[test]
fn compute_profiler_tensor_ir_arena_and_blocked_gemm_work() {
    let p_conv = profile_architecture_compute(ModelArchitecture::ConvBiGruCtc, 320);
    let p_vit = profile_architecture_compute(ModelArchitecture::VitSeqCtc, 320);
    assert!(p_conv.total_macs > 1_000_000);
    assert!(p_vit.total_macs > 1_000_000);
    assert!(p_conv.peak_activation_bytes > 0);

    let mut g = TensorIrGraph::default();
    g.add_node(IrNode {
        id: "n1".into(),
        op: "conv".into(),
        inputs: vec!["input".into()],
        out_shape: vec![1, 32, 24, 80],
        dtype_bytes: 4,
    });
    g.add_node(IrNode {
        id: "n2".into(),
        op: "conv".into(),
        inputs: vec!["n1".into()],
        out_shape: vec![1, 64, 12, 40],
        dtype_bytes: 4,
    });
    g.add_node(IrNode {
        id: "n3_conv".into(),
        op: "conv3".into(),
        inputs: vec!["n2".into()],
        out_shape: vec![1, 128, 12, 40],
        dtype_bytes: 4,
    });
    g.add_node(IrNode {
        id: "n3".into(),
        op: "gru".into(),
        inputs: vec!["n3_conv".into()],
        out_shape: vec![40, 256],
        dtype_bytes: 4,
    });
    g.add_node(IrNode {
        id: "n4".into(),
        op: "head".into(),
        inputs: vec!["n3".into()],
        out_shape: vec![40, 84],
        dtype_bytes: 4,
    });
    let plan = g.plan_scratch_arena().unwrap();
    assert!(plan.reused_arena_bytes < plan.total_logical_bytes);
    assert!(plan.savings_ratio > 0.15);

    // 7x5 * 5x6 blocked matmul vs naive
    let m = 7;
    let k = 5;
    let n = 6;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32) * 0.3 - 0.4).collect();
    let mut c_blk = vec![0.0f32; m * n];
    blocked_matmul_4x4(&a, &b, &mut c_blk, m, k, n);

    for r in 0..m {
        for col in 0..n {
            let mut exact = 0.0f32;
            for kk in 0..k {
                exact += a[r * k + kk] * b[kk * n + col];
            }
            assert!((c_blk[r * n + col] - exact).abs() < 1e-5);
        }
    }

    let mut feat = vec![1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0];
    group_norm_chw(&mut feat, 2, 4, 1, &[1.0, 1.0], &[0.0, 0.0], 1e-5);
    let mean: f32 = feat.iter().sum::<f32>() / (feat.len() as f32);
    assert!(mean.abs() < 1e-5);
}
