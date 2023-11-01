use ls_geom::GrayBuffer;
use ls_types::{LineScribeError, LsResult, ModelArchitecture};
use serde::{Deserialize, Serialize};

use crate::runner::LoadedModel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelContributionStats {
    pub architecture: ModelArchitecture,
    pub seed: u64,
    pub weight: f32,
    pub mean_max_prob: f32,
    pub mean_entropy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsembleInferenceOutput {
    pub line_id: String,
    pub num_frames: usize,
    pub vocab_size: usize,
    pub fused_log_probs: Vec<Vec<f32>>,
    pub inter_model_jsd: f32,
    pub contributions: Vec<ModelContributionStats>,
}

/// Resample a `[T_src][V]` probability sequence along time to match `target_frames` via linear interpolation.
pub fn resample_prob_sequence(probs: &[Vec<f32>], target_frames: usize) -> Vec<Vec<f32>> {
    if probs.is_empty() || target_frames == 0 {
        return Vec::new();
    }
    if probs.len() == target_frames {
        return probs.to_vec();
    }
    let v = probs[0].len();
    let t_src = probs.len();
    let mut out = vec![vec![0.0f32; v]; target_frames];
    for t in 0..target_frames {
        let pos = if target_frames > 1 {
            (t as f32) * ((t_src - 1) as f32) / ((target_frames - 1) as f32)
        } else {
            0.0
        };
        let i0 = (pos.floor() as usize).min(t_src - 1);
        let i1 = (i0 + 1).min(t_src - 1);
        let alpha = pos - (i0 as f32);
        for c in 0..v {
            out[t][c] = (1.0 - alpha) * probs[i0][c] + alpha * probs[i1][c];
        }
    }
    out
}

/// Run an ensemble of heterogeneous loaded models (`ConvBiGruCtc` + `VitSeqCtc`) over one crop,
/// applying each model's temperature, resampling time steps if needed, fusing probability distributions,
/// and reporting inter-model Jensen-Shannon divergence.
pub fn run_ensemble_line_inference(
    line_id: &str,
    crop: &GrayBuffer,
    models: &[&LoadedModel],
    weights: Option<&[f32]>,
) -> LsResult<EnsembleInferenceOutput> {
    if models.is_empty() {
        return Err(LineScribeError::invalid_input(
            "ensemble inference requires at least one loaded model",
        ));
    }

    let raw_weights: Vec<f32> = match weights {
        Some(w) if w.len() == models.len() => w.iter().map(|v| v.max(0.0)).collect(),
        _ => vec![1.0; models.len()],
    };
    let w_sum: f32 = raw_weights.iter().sum::<f32>().max(1e-8);
    let norm_w: Vec<f32> = raw_weights.iter().map(|w| w / w_sum).collect();

    let mut model_probs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(models.len());
    let mut contribs = Vec::with_capacity(models.len());

    for (idx, m) in models.iter().enumerate() {
        let logits = m.forward_line_logits(crop)?;
        let temp = m.temperature().max(0.05);
        let probs = logits_to_softmax(&logits, temp);
        let (max_p, ent) = summarize_probs(&probs);
        contribs.push(ModelContributionStats {
            architecture: m.architecture(),
            seed: m.seed(),
            weight: norm_w[idx],
            mean_max_prob: max_p,
            mean_entropy: ent,
        });
        model_probs.push(probs);
    }

    let target_t = model_probs[0].len();
    let vocab = model_probs[0].first().map(|r| r.len()).unwrap_or(0);
    for mp in &mut model_probs {
        if mp.len() != target_t {
            *mp = resample_prob_sequence(mp, target_t);
        }
    }

    let mut fused_probs = vec![vec![0.0f32; vocab]; target_t];
    for (idx, mp) in model_probs.iter().enumerate() {
        let w = norm_w[idx];
        for t in 0..target_t {
            for c in 0..vocab.min(mp[t].len()) {
                fused_probs[t][c] += w * mp[t][c];
            }
        }
    }

    let mut jsd_sum = 0.0f32;
    for t in 0..target_t {
        let h_mix = frame_entropy(&fused_probs[t]);
        let mut h_avg = 0.0f32;
        for (idx, mp) in model_probs.iter().enumerate() {
            h_avg += norm_w[idx] * frame_entropy(&mp[t]);
        }
        jsd_sum += (h_mix - h_avg).max(0.0);
    }

    let fused_log_probs: Vec<Vec<f32>> = fused_probs
        .iter()
        .map(|row| row.iter().map(|&p| p.max(1e-12).ln()).collect())
        .collect();

    Ok(EnsembleInferenceOutput {
        line_id: line_id.to_string(),
        num_frames: target_t,
        vocab_size: vocab,
        fused_log_probs,
        inter_model_jsd: jsd_sum / (target_t.max(1) as f32),
        contributions: contribs,
    })
}

fn logits_to_softmax(logits: &[Vec<f32>], temperature: f32) -> Vec<Vec<f32>> {
    logits
        .iter()
        .map(|row| {
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = row.iter().map(|&v| ((v - max_v) / temperature).exp()).collect();
            let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
            for e in &mut exps {
                *e /= sum;
            }
            exps
        })
        .collect()
}

fn frame_entropy(probs: &[f32]) -> f32 {
    let mut h = 0.0f32;
    for &p in probs {
        if p > 1e-8 {
            h -= p * p.ln();
        }
    }
    h
}

fn summarize_probs(probs: &[Vec<f32>]) -> (f32, f32) {
    let mut max_sum = 0.0f32;
    let mut ent_sum = 0.0f32;
    for row in probs {
        max_sum += row.iter().copied().fold(0.0f32, f32::max);
        ent_sum += frame_entropy(row);
    }
    let n = (probs.len().max(1)) as f32;
    (max_sum / n, ent_sum / n)
}
