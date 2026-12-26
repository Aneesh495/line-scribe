use ls_types::{LsResult, ALPHABET_CHARS, CTC_BLANK_IDX};

use crate::ops::{gelu_inplace, layer_norm_seq, linear_seq, mhsa_seq};
use crate::weights::WeightArchive;

/// Attention weight telemetry for a single decoded autoregressive step.
#[derive(Debug, Clone)]
pub struct CrossAttnStepAlignment {
    pub step_idx: usize,
    pub token_id: usize,
    pub token_char: Option<char>,
    pub peak_encoder_frame: usize,
    pub attention_entropy: f32,
    pub encoder_weights: Vec<f32>,
}

/// Cross-Attention Transformer Decoder layer operating over encoder memory `[T_enc, d_model]`.
pub fn cross_attention_step(
    query: &[f32],    // [1, d_model]
    memory: &[f32],   // [T_enc, d_model]
    t_enc: usize,
    d_model: usize,
    n_heads: usize,
    q_w: &[f32],
    q_b: &[f32],
    kv_w: &[f32],     // [2 * d_model, d_model]
    kv_b: &[f32],     // [2 * d_model]
    out_w: &[f32],
    out_b: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let head_dim = d_model / n_heads;
    let q = linear_seq(query, 1, d_model, q_w, q_b, d_model);
    let kv = linear_seq(memory, t_enc, d_model, kv_w, kv_b, 2 * d_model);
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut ctx = vec![0.0f32; d_model];
    let mut avg_weights = vec![0.0f32; t_enc];
    let mut scores = vec![0.0f32; t_enc];

    for h in 0..n_heads {
        let h_off = h * head_dim;
        let mut max_s = f32::NEG_INFINITY;
        for tk in 0..t_enc {
            let k_base = tk * 2 * d_model + h_off;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[h_off + d] * kv[k_base + d];
            }
            let s = dot * scale;
            scores[tk] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            let e = (*s - max_s).exp();
            *s = e;
            sum_exp += e;
        }
        let inv = 1.0 / sum_exp.max(1e-12);
        for tk in 0..t_enc {
            let w = scores[tk] * inv;
            avg_weights[tk] += w / (n_heads as f32);
            let v_base = tk * 2 * d_model + d_model + h_off;
            for d in 0..head_dim {
                ctx[h_off + d] += w * kv[v_base + d];
            }
        }
    }

    let proj = linear_seq(&ctx, 1, d_model, out_w, out_b, d_model);
    (proj, avg_weights)
}

/// Run autoregressive Cross-Attention decoder over ViT encoder states `[T_enc, d_model]`,
/// emitting both decoded character logits and step-by-step glyph alignment weights.
pub fn decode_vit_cross_attn_memory(
    archive: &WeightArchive,
    memory: &[f32],
    t_enc: usize,
    d_model: usize,
    max_steps: usize,
) -> LsResult<(Vec<Vec<f32>>, Vec<CrossAttnStepAlignment>)> {
    let emb = &archive.tensor("dec.tok_emb.weight")?.data; // [vocab+2, d_model]
    let n1_w = &archive.tensor("dec.norm1.weight")?.data;
    let n1_b = &archive.tensor("dec.norm1.bias")?.data;
    let qkv_w = &archive.tensor("dec.self_qkv.weight")?.data;
    let qkv_b = &archive.tensor("dec.self_qkv.bias")?.data;
    let sa_out_w = &archive.tensor("dec.self_out.weight")?.data;
    let sa_out_b = &archive.tensor("dec.self_out.bias")?.data;

    let n2_w = &archive.tensor("dec.norm2.weight")?.data;
    let n2_b = &archive.tensor("dec.norm2.bias")?.data;
    let xq_w = &archive.tensor("dec.cross_q.weight")?.data;
    let xq_b = &archive.tensor("dec.cross_q.bias")?.data;
    let xkv_w = &archive.tensor("dec.cross_kv.weight")?.data;
    let xkv_b = &archive.tensor("dec.cross_kv.bias")?.data;
    let xo_w = &archive.tensor("dec.cross_out.weight")?.data;
    let xo_b = &archive.tensor("dec.cross_out.bias")?.data;

    let n3_w = &archive.tensor("dec.norm3.weight")?.data;
    let n3_b = &archive.tensor("dec.norm3.bias")?.data;
    let fc1_w = &archive.tensor("dec.fc1.weight")?.data;
    let fc1_b = &archive.tensor("dec.fc1.bias")?.data;
    let fc2_w = &archive.tensor("dec.fc2.weight")?.data;
    let fc2_b = &archive.tensor("dec.fc2.bias")?.data;
    let head_w = &archive.tensor("dec.head.weight")?.data;
    let head_b = &archive.tensor("dec.head.bias")?.data;

    let bos_id = archive.vocab_size;
    let eos_id = archive.vocab_size + 1;
    let d_ff = fc1_b.len();
    let chars: Vec<char> = ALPHABET_CHARS.chars().collect();

    let mut token_seq = vec![bos_id];
    let mut logits_out = Vec::new();
    let mut alignments = Vec::new();
    let log_10k = (10000.0f32).ln();

    for step in 0..max_steps {
        let s_len = token_seq.len();
        let mut x = vec![0.0f32; s_len * d_model];
        for (pos, &tok) in token_seq.iter().enumerate() {
            let e_slice = &emb[tok * d_model..(tok + 1) * d_model];
            x[pos * d_model..(pos + 1) * d_model].copy_from_slice(e_slice);
            for pair in 0..(d_model / 2) {
                let idx = pair * 2;
                let div = (-(idx as f32) * log_10k / (d_model as f32)).exp();
                let ang = (pos as f32) * div;
                x[pos * d_model + idx] += ang.sin();
                x[pos * d_model + idx + 1] += ang.cos();
            }
        }

        // Self-attention block
        let n1 = layer_norm_seq(&x, s_len, d_model, n1_w, n1_b);
        let sa = mhsa_seq(&n1, s_len, d_model, 4, qkv_w, qkv_b, sa_out_w, sa_out_b);
        for i in 0..x.len() {
            x[i] += sa[i];
        }

        // Take last query position for next-token decoding
        let last_off = (s_len - 1) * d_model;
        let last_norm = layer_norm_seq(&x[last_off..], 1, d_model, n2_w, n2_b);
        let (cross_out, attn_w) = cross_attention_step(
            &last_norm, memory, t_enc, d_model, 4, xq_w, xq_b, xkv_w, xkv_b, xo_w, xo_b,
        );
        let mut q_cur = vec![0.0f32; d_model];
        for i in 0..d_model {
            q_cur[i] = x[last_off + i] + cross_out[i];
        }

        let n3 = layer_norm_seq(&q_cur, 1, d_model, n3_w, n3_b);
        let mut ffn = linear_seq(&n3, 1, d_model, fc1_w, fc1_b, d_ff);
        gelu_inplace(&mut ffn);
        let ffn_out = linear_seq(&ffn, 1, d_ff, fc2_w, fc2_b, d_model);
        for i in 0..d_model {
            q_cur[i] += ffn_out[i];
        }

        let step_logits = linear_seq(&q_cur, 1, d_model, head_w, head_b, archive.vocab_size + 2);
        let (best_tok, _) = step_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((eos_id, &0.0));

        let peak_frame = attn_w
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut ent = 0.0f32;
        for &w in &attn_w {
            if w > 1e-8 {
                ent -= w * w.ln();
            }
        }
        let ch = if best_tok != CTC_BLANK_IDX && best_tok <= chars.len() {
            Some(chars[best_tok - 1])
        } else {
            None
        };

        logits_out.push(step_logits[..archive.vocab_size].to_vec());
        alignments.push(CrossAttnStepAlignment {
            step_idx: step,
            token_id: best_tok,
            token_char: ch,
            peak_encoder_frame: peak_frame,
            attention_entropy: ent,
            encoder_weights: attn_w,
        });

        if best_tok == eos_id {
            break;
        }
        token_seq.push(best_tok);
    }

    Ok((logits_out, alignments))
}
