use ls_types::LineLattice;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UncertaintyDecomposition {
    pub line_id: String,
    pub total_predictive_entropy: f32,
    pub aleatoric_entropy: f32,
    pub epistemic_mutual_info: f32,
    pub frames_compared: usize,
}

/// Decompose total predictive entropy into aleatoric (expected per-model entropy)
/// and epistemic uncertainty (Jensen-Shannon mutual information across an ensemble of lattices).
pub fn decompose_ensemble_uncertainty(lattices: &[&LineLattice]) -> Option<UncertaintyDecomposition> {
    if lattices.is_empty() {
        return None;
    }
    let t_len = lattices.iter().map(|l| l.frames.len()).min().unwrap_or(0);
    if t_len == 0 {
        return None;
    }
    let m = lattices.len() as f32;
    let mut sum_aleatoric = 0.0f32;
    let mut sum_epistemic = 0.0f32;

    for t in 0..t_len {
        let mut mean_probs: std::collections::HashMap<char, f32> = std::collections::HashMap::new();
        let mut mean_blank = 0.0f32;
        let mut aleatoric_full_t = 0.0f32;
        let mut aleatoric_topk_t = 0.0f32;

        for lat in lattices {
            let f = &lat.frames[t];
            aleatoric_full_t += f.entropy / m;
            let topk_sum: f32 = f.blank_prob + f.top_k.iter().map(|c| c.prob).sum::<f32>();
            let norm = if topk_sum > 1e-8 { 1.0 / topk_sum } else { 1.0 };
            let nb = (f.blank_prob * norm).clamp(0.0, 1.0);
            mean_blank += nb / m;
            let mut h_m = if nb > 1e-8 { -nb * nb.ln() } else { 0.0 };
            for c in &f.top_k {
                let np = (c.prob * norm).clamp(0.0, 1.0);
                *mean_probs.entry(c.ch).or_insert(0.0) += np / m;
                if np > 1e-8 {
                    h_m -= np * np.ln();
                }
            }
            aleatoric_topk_t += h_m / m;
        }

        let mut mix_topk_t = 0.0f32;
        if mean_blank > 1e-8 {
            mix_topk_t -= mean_blank * mean_blank.ln();
        }
        for &p in mean_probs.values() {
            if p > 1e-8 {
                mix_topk_t -= p * p.ln();
            }
        }
        sum_aleatoric += aleatoric_full_t;
        sum_epistemic += (mix_topk_t - aleatoric_topk_t).max(0.0);
    }

    let aleatoric = sum_aleatoric / (t_len as f32);
    let epistemic = sum_epistemic / (t_len as f32);
    let total = aleatoric + epistemic;

    Some(UncertaintyDecomposition {
        line_id: lattices[0].line_id.clone(),
        total_predictive_entropy: total,
        aleatoric_entropy: aleatoric,
        epistemic_mutual_info: epistemic,
        frames_compared: t_len,
    })
}
