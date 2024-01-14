use std::path::Path;

use ls_decode::decode_ctc_lattice;
use ls_geom::GrayBuffer;
use ls_infer::LoadedModel;
use ls_types::{LineScribeConfig, LsResult, ModelArchitecture};
use serde::{Deserialize, Serialize};

use crate::corpus_metrics::char_levenshtein;
use crate::statistics::paired_bootstrap_delta;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointEvalRow {
    pub checkpoint_name: String,
    pub architecture: ModelArchitecture,
    pub seed: u64,
    pub temperature: f32,
    pub mean_cer: f64,
    pub mean_confidence: f32,
    pub wins_vs_best: usize,
    pub losses_vs_best: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseWinLoss {
    pub model_a: String,
    pub model_b: String,
    pub a_wins: usize,
    pub b_wins: usize,
    pub ties: usize,
    pub delta_cer_mean: f64,
    pub delta_ci95_low: f64,
    pub delta_ci95_high: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsembleBenchmarkMatrix {
    pub num_lines_tested: usize,
    pub checkpoints: Vec<CheckpointEvalRow>,
    pub best_checkpoint: String,
    pub pairwise: Vec<PairwiseWinLoss>,
}

/// Evaluate all discovered checkpoints head-to-head on identical synthetic line crops,
/// recording per-model CER, calibrated confidence, and paired bootstrap delta intervals against the top checkpoint.
pub fn compare_checkpoints_on_crops(
    model_paths: &[std::path::PathBuf],
    samples: &[(GrayBuffer, String)],
    cfg: &LineScribeConfig,
) -> LsResult<EnsembleBenchmarkMatrix> {
    if samples.is_empty() || model_paths.is_empty() {
        return Ok(EnsembleBenchmarkMatrix {
            num_lines_tested: samples.len(),
            checkpoints: Vec::new(),
            best_checkpoint: String::new(),
            pairwise: Vec::new(),
        });
    }

    let mut per_model_cers: Vec<(String, ModelArchitecture, u64, f32, Vec<f64>, Vec<f32>)> = Vec::new();
    for path in model_paths {
        let Ok(model) = LoadedModel::load(path) else {
            continue;
        };
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("checkpoint.lsweights")
            .to_string();
        let mut cers = Vec::with_capacity(samples.len());
        let mut confs = Vec::with_capacity(samples.len());

        for (idx, (crop, gt)) in samples.iter().enumerate() {
            let logits = model.forward_line_logits(crop)?;
            let (lat, _spans) = decode_ctc_lattice(
                &format!("cmp-{idx}"),
                &logits,
                crop.width as f64,
                model.architecture(),
                model.seed(),
                &name,
                cfg,
                Some(model.temperature()),
            );
            let gt_len = gt.chars().count().max(1) as f64;
            let cer = (char_levenshtein(gt, &lat.raw_ctc_text) as f64) / gt_len;
            cers.push(cer);
            confs.push(lat.mean_confidence);
        }
        per_model_cers.push((
            name,
            model.architecture(),
            model.seed(),
            model.temperature(),
            cers,
            confs,
        ));
    }

    if per_model_cers.is_empty() {
        return Ok(EnsembleBenchmarkMatrix {
            num_lines_tested: samples.len(),
            checkpoints: Vec::new(),
            best_checkpoint: String::new(),
            pairwise: Vec::new(),
        });
    }

    // Identify best mean CER index
    let mut best_idx = 0usize;
    let mut best_mean = f64::INFINITY;
    for (i, (_, _, _, _, cers, _)) in per_model_cers.iter().enumerate() {
        let mean = cers.iter().sum::<f64>() / (cers.len() as f64);
        if mean < best_mean {
            best_mean = mean;
            best_idx = i;
        }
    }

    let best_name = per_model_cers[best_idx].0.clone();
    let best_cers = &per_model_cers[best_idx].4;
    let mut rows = Vec::with_capacity(per_model_cers.len());
    let mut pairwise = Vec::new();

    for (i, (name, arch, seed, temp, cers, confs)) in per_model_cers.iter().enumerate() {
        let mean_cer = cers.iter().sum::<f64>() / (cers.len() as f64);
        let mean_conf = confs.iter().sum::<f32>() / (confs.len().max(1) as f32);

        let mut wins = 0usize;
        let mut losses = 0usize;
        let mut ties = 0usize;
        for (&a, &b) in cers.iter().zip(best_cers.iter()) {
            if a + 1e-6 < b {
                wins += 1;
            } else if b + 1e-6 < a {
                losses += 1;
            } else {
                ties += 1;
            }
        }
        rows.push(CheckpointEvalRow {
            checkpoint_name: name.clone(),
            architecture: *arch,
            seed: *seed,
            temperature: *temp,
            mean_cer,
            mean_confidence: mean_conf,
            wins_vs_best: wins,
            losses_vs_best: losses,
        });

        if i != best_idx {
            let delta = paired_bootstrap_delta(name, best_cers, cers, 200, 101 + (i as u64));
            pairwise.push(PairwiseWinLoss {
                model_a: best_name.clone(),
                model_b: name.clone(),
                a_wins: losses,
                b_wins: wins,
                ties,
                delta_cer_mean: delta.mean,
                delta_ci95_low: delta.ci95_low,
                delta_ci95_high: delta.ci95_high,
            });
        }
    }

    Ok(EnsembleBenchmarkMatrix {
        num_lines_tested: samples.len(),
        checkpoints: rows,
        best_checkpoint: best_name,
        pairwise,
    })
}

/// Format an `EnsembleBenchmarkMatrix` as a plain-language Markdown table without em-dashes.
pub fn format_benchmark_markdown(mat: &EnsembleBenchmarkMatrix) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Checkpoint Benchmark ({} test lines)\n\n", mat.num_lines_tested));
    out.push_str(&format!("Best checkpoint: `{}`\n\n", mat.best_checkpoint));
    out.push_str("| Checkpoint | Architecture | Seed | Temp | Mean CER | Mean Conf |\n");
    out.push_str("| :--- | :--- | :--- | :--- | :--- | :--- |\n");
    for c in &mat.checkpoints {
        out.push_str(&format!(
            "| `{}` | `{:?}` | {} | {:.2} | {:.4} | {:.3} |\n",
            c.checkpoint_name, c.architecture, c.seed, c.temperature, c.mean_cer, c.mean_confidence
        ));
    }
    out
}

/// Convenience helper loading up to `limit` models from `models_dir` cleanly.
pub fn list_lsweights_in_dir(models_dir: &Path) -> Vec<std::path::PathBuf> {
    crate::acceptance::discover_models(Some(models_dir))
}
