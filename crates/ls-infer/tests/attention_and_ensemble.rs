use std::path::Path;

use ls_geom::GrayBuffer;
use ls_infer::*;

#[test]
fn attention_kernels_quantization_calibrator_and_ensemble_work() {
    let mut q = vec![1.0f32, 0.0, 0.5, -0.5, 0.2, 0.8, -0.4, 0.3];
    let k = q.clone();
    let v = q.clone();
    apply_rotary_pos_emb(&mut q, 2, 1, 4, 10_000.0);
    assert!((q[0] - 1.0).abs() < 1e-5); // pos 0 is identity

    let pos2d = build_sinusoidal_pos_encoding_2d(4, 16, 16);
    assert_eq!(pos2d.len(), 4 * 16 * 16);

    let (attn_out, stats) = scaled_dot_product_windowed(&q, &k, &v, 2, 1, 4, Some(1));
    assert_eq!(attn_out.len(), 8);
    assert_eq!(stats.len(), 1);
    assert!(stats[0].mean_attention_entropy >= 0.0);

    // Int8 per-channel matvec sanity
    let w = vec![1.2, -0.6, 0.3, -0.9, 0.4, 0.8];
    let qw = quantize_per_channel_int8(&w, 2, 3).unwrap();
    let y = matvec_per_channel_int8(&qw, &[1.0, 2.0, -1.0]);
    assert!((y[0] - (-0.3)).abs() < 0.05);
    assert!((y[1] - (-0.9)).abs() < 0.05);

    let conv_p = Path::new("../../models/trained/conv_bi_gru_ctc_seed303.lsweights");
    let vit_p = Path::new("../../models/trained/vit_seq_ctc_seed101.lsweights");
    if conv_p.exists() && vit_p.exists() {
        let m1 = LoadedModel::load(conv_p).unwrap();
        let m2 = LoadedModel::load(vit_p).unwrap();
        let r1 = audit_weight_archive(&m1.archive);
        let r2 = audit_weight_archive(&m2.archive);
        assert!(r1.passed, "conv audit failed: {r1:?}");
        assert!(r2.passed, "vit audit failed: {r2:?}");
        assert!(r1.mean_int8_snr_db > 25.0);

        let crop = GrayBuffer::new(160, 48, 0.92);
        let ens = run_ensemble_line_inference("line-1", &crop, &[&m1, &m2], Some(&[0.6, 0.4])).unwrap();
        assert_eq!(ens.contributions.len(), 2);
        assert_eq!(ens.num_frames, 40);
        assert!(ens.inter_model_jsd >= 0.0);
    }
}
