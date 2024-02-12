use ls_infer::*;

#[test]
fn cross_attention_and_trace_summary_work() {
    let enc_len = 5usize;
    let num_heads = 2usize;
    let head_dim = 4usize;
    let d_model = num_heads * head_dim;
    let mut mem_k = vec![0.0f32; enc_len * d_model];
    let mut mem_v = vec![0.0f32; enc_len * d_model];
    // Strongly match frame t=3
    for d in 0..d_model {
        mem_k[3 * d_model + d] = 2.0;
        mem_v[3 * d_model + d] = 1.5;
    }
    let q = vec![2.0f32; d_model];
    let (ctx, attn) = multihead_cross_attend(&q, &mem_k, &mem_v, enc_len, num_heads, head_dim).unwrap();
    assert_eq!(ctx.len(), d_model);
    let trace = summarize_cross_attention_step(0, 'a', &attn);
    assert_eq!(trace.peak_encoder_frame, 3);
    assert!(trace.peak_attention_weight > 0.9);
}
