use std::path::Path;

use ls_geom::GrayBuffer;
use ls_types::{LsResult, ModelArchitecture};

use crate::ops::{
    concat_bidirectional, conv2d, gelu_inplace, gru_direction, layer_norm_seq, linear_seq,
    mhsa_seq, relu_inplace,
};
use crate::weights::WeightArchive;

#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub archive: WeightArchive,
}

impl LoadedModel {
    pub fn load(path: &Path) -> LsResult<Self> {
        let archive = WeightArchive::load_from_path(path)?;
        Ok(Self { archive })
    }

    pub fn architecture(&self) -> ModelArchitecture {
        self.archive.architecture
    }

    pub fn seed(&self) -> u64 {
        self.archive.seed
    }

    pub fn temperature(&self) -> f32 {
        self.archive.temperature
    }

    /// Run neural forward pass on a height-48 normalized grayscale line crop (`0=ink, 1=paper`).
    /// Returns `[T][vocab_size]` raw logits.
    pub fn forward_line_logits(&self, crop: &GrayBuffer) -> LsResult<Vec<Vec<f32>>> {
        let target_h = 48u32;
        let resized = if crop.height != target_h {
            let new_w = ((crop.width as f64) * (target_h as f64) / (crop.height.max(1) as f64))
                .round()
                .max(16.0) as u32;
            crop.resize_bilinear(new_w, target_h)
        } else {
            crop.clone()
        };

        // Pad width to multiple of 4 with white paper (1.0), matching DataLoader collate.
        let pad_w = (4 - (resized.width % 4)) % 4;
        let w = (resized.width + pad_w) as usize;
        let h = target_h as usize;
        let mut input = vec![0.0f32; h * w];
        for y in 0..h {
            for x in 0..(resized.width as usize) {
                // Convert 0=ink, 1=paper -> 1=ink, 0=paper
                input[y * w + x] = 1.0 - resized.get(x as u32, y as u32);
            }
        }

        let flat_logits = match self.archive.architecture {
            ModelArchitecture::ConvBiGruCtc => self.forward_conv_bigru(&input, h, w)?,
            ModelArchitecture::VitSeqCtc | ModelArchitecture::VitCrossAttn => {
                self.forward_vit_seq(&input, h, w)?
            }
        };

        let vocab = self.archive.vocab_size;
        let t_len = flat_logits.len() / vocab;
        let mut frames = Vec::with_capacity(t_len);
        for t in 0..t_len {
            frames.push(flat_logits[t * vocab..(t + 1) * vocab].to_vec());
        }
        Ok(frames)
    }

    fn forward_conv_bigru(&self, input: &[f32], h: usize, w: usize) -> LsResult<Vec<f32>> {
        let mut cur = input.to_vec();
        let (mut ch, mut cur_h, mut cur_w) = (1usize, h, w);
        let specs = [
            ("conv1", 32usize, 2usize, 2usize),
            ("conv2", 64usize, 2usize, 1usize),
            ("conv3", 96usize, 2usize, 2usize),
            ("conv4", 128usize, 2usize, 1usize),
        ];
        for (name, out_c, sh, sw) in specs {
            let wt = &self.archive.tensor(&format!("{name}.weight"))?.data;
            let bs = &self.archive.tensor(&format!("{name}.bias"))?.data;
            let (mut nxt, nh, nw) = conv2d(&cur, ch, cur_h, cur_w, wt, bs, out_c, 3, 3, sh, sw, 1, 1);
            relu_inplace(&mut nxt);
            cur = nxt;
            ch = out_c;
            cur_h = nh;
            cur_w = nw;
        }

        // Permute [C=128, H=3, T] -> [T, C*H=384]
        let t_len = cur_w;
        let feat_dim = ch * cur_h;
        let mut seq = vec![0.0f32; t_len * feat_dim];
        for t in 0..t_len {
            for c in 0..ch {
                for y in 0..cur_h {
                    seq[t * feat_dim + c * cur_h + y] = cur[c * cur_h * cur_w + y * cur_w + t];
                }
            }
        }

        let proj_w = &self.archive.tensor("proj.weight")?.data;
        let proj_b = &self.archive.tensor("proj.bias")?.data;
        let mut h_seq = linear_seq(&seq, t_len, feat_dim, proj_w, proj_b, 160);
        relu_inplace(&mut h_seq);

        // 2-layer bidirectional GRU (hidden=128)
        let hidden = 128usize;
        let mut gru_in = h_seq;
        let mut gru_in_d = 160usize;
        for layer in 0..2 {
            let w_ih_f = &self.archive.tensor(&format!("gru.weight_ih_l{layer}"))?.data;
            let w_hh_f = &self.archive.tensor(&format!("gru.weight_hh_l{layer}"))?.data;
            let b_ih_f = &self.archive.tensor(&format!("gru.bias_ih_l{layer}"))?.data;
            let b_hh_f = &self.archive.tensor(&format!("gru.bias_hh_l{layer}"))?.data;
            let fwd = gru_direction(&gru_in, t_len, gru_in_d, hidden, w_ih_f, w_hh_f, b_ih_f, b_hh_f, false);

            let w_ih_r = &self.archive.tensor(&format!("gru.weight_ih_l{layer}_reverse"))?.data;
            let w_hh_r = &self.archive.tensor(&format!("gru.weight_hh_l{layer}_reverse"))?.data;
            let b_ih_r = &self.archive.tensor(&format!("gru.bias_ih_l{layer}_reverse"))?.data;
            let b_hh_r = &self.archive.tensor(&format!("gru.bias_hh_l{layer}_reverse"))?.data;
            let bwd = gru_direction(&gru_in, t_len, gru_in_d, hidden, w_ih_r, w_hh_r, b_ih_r, b_hh_r, true);

            gru_in = concat_bidirectional(&fwd, &bwd, t_len, hidden);
            gru_in_d = hidden * 2;
        }

        let head_w = &self.archive.tensor("head.weight")?.data;
        let head_b = &self.archive.tensor("head.bias")?.data;
        Ok(linear_seq(&gru_in, t_len, gru_in_d, head_w, head_b, self.archive.vocab_size))
    }

    fn forward_vit_seq(&self, input: &[f32], h: usize, w: usize) -> LsResult<Vec<f32>> {
        let s1_w = &self.archive.tensor("stem1.weight")?.data;
        let s1_b = &self.archive.tensor("stem1.bias")?.data;
        let (mut h1, h1_h, h1_w) = conv2d(input, 1, h, w, s1_w, s1_b, 48, 3, 3, 2, 2, 1, 1);
        gelu_inplace(&mut h1);

        let s2_w = &self.archive.tensor("stem2.weight")?.data;
        let s2_b = &self.archive.tensor("stem2.bias")?.data;
        let (mut h2, h2_h, h2_w) = conv2d(&h1, 48, h1_h, h1_w, s2_w, s2_b, 96, 3, 3, 2, 2, 1, 1);
        gelu_inplace(&mut h2);

        let p_w = &self.archive.tensor("patch_proj.weight")?.data;
        let p_b = &self.archive.tensor("patch_proj.bias")?.data;
        let d_model = p_b.len();
        let (hp, _ph, t_len) = conv2d(&h2, 96, h2_h, h2_w, p_w, p_b, d_model, 12, 1, 1, 1, 0, 0);

        // [d_model, 1, T] -> [T, d_model] + sinusoidal positional encoding
        let mut seq = vec![0.0f32; t_len * d_model];
        for t in 0..t_len {
            for d in 0..d_model {
                seq[t * d_model + d] = hp[d * t_len + t];
            }
        }
        let log_10k = (10000.0f32).ln();
        for t in 0..t_len {
            for pair in 0..(d_model / 2) {
                let idx = pair * 2;
                let div = (-(idx as f32) * log_10k / (d_model as f32)).exp();
                let angle = (t as f32) * div;
                seq[t * d_model + idx] += angle.sin();
                seq[t * d_model + idx + 1] += angle.cos();
            }
        }

        // 3 Transformer blocks
        let n_heads = 4usize;
        let mut layer = 0usize;
        while self.archive.tensors.contains_key(&format!("blocks.{layer}.norm1.weight")) {
            let n1_w = &self.archive.tensor(&format!("blocks.{layer}.norm1.weight"))?.data;
            let n1_b = &self.archive.tensor(&format!("blocks.{layer}.norm1.bias"))?.data;
            let qkv_w = &self.archive.tensor(&format!("blocks.{layer}.qkv.weight"))?.data;
            let qkv_b = &self.archive.tensor(&format!("blocks.{layer}.qkv.bias"))?.data;
            let out_w = &self.archive.tensor(&format!("blocks.{layer}.out_proj.weight"))?.data;
            let out_b = &self.archive.tensor(&format!("blocks.{layer}.out_proj.bias"))?.data;

            let normed1 = layer_norm_seq(&seq, t_len, d_model, n1_w, n1_b);
            let attn_out = mhsa_seq(&normed1, t_len, d_model, n_heads, qkv_w, qkv_b, out_w, out_b);
            for i in 0..seq.len() {
                seq[i] += attn_out[i];
            }

            let n2_w = &self.archive.tensor(&format!("blocks.{layer}.norm2.weight"))?.data;
            let n2_b = &self.archive.tensor(&format!("blocks.{layer}.norm2.bias"))?.data;
            let fc1_w = &self.archive.tensor(&format!("blocks.{layer}.fc1.weight"))?.data;
            let fc1_b = &self.archive.tensor(&format!("blocks.{layer}.fc1.bias"))?.data;
            let fc2_w = &self.archive.tensor(&format!("blocks.{layer}.fc2.weight"))?.data;
            let fc2_b = &self.archive.tensor(&format!("blocks.{layer}.fc2.bias"))?.data;
            let d_ff = fc1_b.len();

            let normed2 = layer_norm_seq(&seq, t_len, d_model, n2_w, n2_b);
            let mut ffn = linear_seq(&normed2, t_len, d_model, fc1_w, fc1_b, d_ff);
            gelu_inplace(&mut ffn);
            let ffn_out = linear_seq(&ffn, t_len, d_ff, fc2_w, fc2_b, d_model);
            for i in 0..seq.len() {
                seq[i] += ffn_out[i];
            }
            layer += 1;
        }

        let fn_w = &self.archive.tensor("final_norm.weight")?.data;
        let fn_b = &self.archive.tensor("final_norm.bias")?.data;
        let normed = layer_norm_seq(&seq, t_len, d_model, fn_w, fn_b);

        let head_w = &self.archive.tensor("head.weight")?.data;
        let head_b = &self.archive.tensor("head.bias")?.data;
        Ok(linear_seq(&normed, t_len, d_model, head_w, head_b, self.archive.vocab_size))
    }
}
