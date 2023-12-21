use ls_types::ModelArchitecture;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerCostProfile {
    pub layer_name: String,
    pub op_kind: String,
    pub output_shape: Vec<usize>,
    pub macs: u64,
    pub activation_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResourceEstimate {
    pub architecture: ModelArchitecture,
    pub input_width_px: u32,
    pub total_macs: u64,
    pub peak_activation_bytes: usize,
    pub parameter_bytes: usize,
    pub layers: Vec<LayerCostProfile>,
}

/// Estimate analytical MACs, parameter memory, and peak activation working-set bytes
/// for running one normalized height-48 line crop of width `width_px`.
pub fn profile_architecture_compute(arch: ModelArchitecture, width_px: u32) -> InferenceResourceEstimate {
    let w = (width_px.max(16) + 3) / 4 * 4;
    let h = 48usize;
    let mut layers = Vec::new();
    let mut total_macs = 0u64;
    let mut peak_act = (h * (w as usize)) * 4;

    match arch {
        ModelArchitecture::ConvBiGruCtc => {
            let stages = [
                ("conv1", 1usize, 32usize, h / 2, (w as usize) / 2, 9usize),
                ("conv2", 32, 64, h / 4, (w as usize) / 4, 9),
                ("conv3", 64, 128, h / 4, (w as usize) / 4, 9),
            ];
            for &(name, ic, oc, oh, ow, k) in &stages {
                let macs = (ic as u64) * (oc as u64) * (k as u64) * (oh as u64) * (ow as u64);
                let act = oc * oh * ow * 4;
                total_macs += macs;
                peak_act = peak_act.max(act);
                layers.push(LayerCostProfile {
                    layer_name: name.into(),
                    op_kind: "conv2d".into(),
                    output_shape: vec![1, oc, oh, ow],
                    macs,
                    activation_bytes: act,
                });
            }
            let t_steps = (w as usize) / 4;
            let hidden = 128usize;
            for l in 0..2 {
                let in_d = if l == 0 { 128 } else { hidden * 2 };
                // BiGRU has 2 directions * 3 gates * (in_d + hidden) * hidden MACs per frame
                let macs = 2u64 * 3 * ((in_d + hidden) as u64) * (hidden as u64) * (t_steps as u64);
                let act = t_steps * hidden * 2 * 4;
                total_macs += macs;
                peak_act = peak_act.max(act);
                layers.push(LayerCostProfile {
                    layer_name: format!("bigru_l{l}"),
                    op_kind: "bidirectional_gru".into(),
                    output_shape: vec![t_steps, hidden * 2],
                    macs,
                    activation_bytes: act,
                });
            }
            let head_macs = (t_steps as u64) * 256 * 84;
            total_macs += head_macs;
            layers.push(LayerCostProfile {
                layer_name: "ctc_head".into(),
                op_kind: "linear".into(),
                output_shape: vec![t_steps, 84],
                macs: head_macs,
                activation_bytes: t_steps * 84 * 4,
            });
            InferenceResourceEstimate {
                architecture: arch,
                input_width_px: w,
                total_macs,
                peak_activation_bytes: peak_act,
                parameter_bytes: 3_050_000,
                layers,
            }
        }
        ModelArchitecture::VitSeqCtc | ModelArchitecture::VitCrossAttn => {
            let t_steps = (w as usize) / 4;
            let d_model = 128usize;
            let stem_macs = (1 * 48 * 9 * 24 * (w as usize / 2)) as u64
                + (48 * 96 * 9 * 12 * t_steps) as u64
                + (96 * d_model * 12 * t_steps) as u64;
            total_macs += stem_macs;
            layers.push(LayerCostProfile {
                layer_name: "patch_stem".into(),
                op_kind: "conv2d_patch_embed".into(),
                output_shape: vec![t_steps, d_model],
                macs: stem_macs,
                activation_bytes: t_steps * d_model * 4,
            });

            let attn_macs_per_layer = (4 * t_steps * d_model * d_model) as u64
                + (2 * t_steps * t_steps * d_model) as u64
                + (2 * t_steps * d_model * d_model * 2) as u64;
            for l in 0..3 {
                total_macs += attn_macs_per_layer;
                let act = (t_steps * t_steps * 4 + t_steps * d_model * 2) * 4;
                peak_act = peak_act.max(act);
                layers.push(LayerCostProfile {
                    layer_name: format!("transformer_l{l}"),
                    op_kind: "mhsa_ffn".into(),
                    output_shape: vec![t_steps, d_model],
                    macs: attn_macs_per_layer,
                    activation_bytes: act,
                });
            }
            let head_macs = (t_steps as u64) * (d_model as u64) * 84;
            total_macs += head_macs;
            layers.push(LayerCostProfile {
                layer_name: "ctc_head".into(),
                op_kind: "linear".into(),
                output_shape: vec![t_steps, 84],
                macs: head_macs,
                activation_bytes: t_steps * 84 * 4,
            });
            InferenceResourceEstimate {
                architecture: arch,
                input_width_px: w,
                total_macs,
                peak_activation_bytes: peak_act,
                parameter_bytes: 3_350_000,
                layers,
            }
        }
    }
}
