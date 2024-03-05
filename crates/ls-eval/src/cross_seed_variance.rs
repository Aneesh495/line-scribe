use std::collections::BTreeMap;

use ls_types::ModelArchitecture;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedRunSample {
    pub architecture: ModelArchitecture,
    pub seed: u64,
    pub test_cer: f64,
    pub test_wer: f64,
    pub digit_cer: f64,
    pub ece: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchitectureVarianceStats {
    pub architecture: ModelArchitecture,
    pub seed_count: usize,
    pub mean_cer: f64,
    pub std_cer: f64,
    pub min_cer: f64,
    pub max_cer: f64,
    pub mean_ece: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarianceDecompositionReport {
    pub architectures: Vec<ArchitectureVarianceStats>,
    pub within_architecture_variance: f64,
    pub between_architecture_variance: f64,
    pub best_single_run_arch: ModelArchitecture,
    pub best_single_run_seed: u64,
}

/// Decompose multi-seed training evaluation variance into within-architecture seed variance
/// vs between-architecture variance (`ConvBiGruCtc` vs `VitSeqCtc`) without cherry-picking seeds.
pub fn analyze_cross_seed_variance(runs: &[SeedRunSample]) -> VarianceDecompositionReport {
    let mut grouped: BTreeMap<String, (ModelArchitecture, Vec<&SeedRunSample>)> = BTreeMap::new();
    for r in runs {
        let key = format!("{:?}", r.architecture);
        grouped
            .entry(key)
            .or_insert_with(|| (r.architecture, Vec::new()))
            .1
            .push(r);
    }

    let grand_mean_cer = if runs.is_empty() {
        0.0
    } else {
        runs.iter().map(|r| r.test_cer).sum::<f64>() / (runs.len() as f64)
    };

    let mut arch_stats = Vec::new();
    let mut within_ss = 0.0f64;
    let mut between_ss = 0.0f64;
    let mut within_df = 0usize;

    for (_k, (arch, list)) in grouped {
        let m = list.len().max(1) as f64;
        let mean_cer = list.iter().map(|r| r.test_cer).sum::<f64>() / m;
        let var = list
            .iter()
            .map(|r| (r.test_cer - mean_cer).powi(2))
            .sum::<f64>()
            / m;
        let min_cer = list
            .iter()
            .map(|r| r.test_cer)
            .fold(f64::INFINITY, f64::min);
        let max_cer = list
            .iter()
            .map(|r| r.test_cer)
            .fold(f64::NEG_INFINITY, f64::max);
        let mean_ece = list.iter().map(|r| r.ece).sum::<f64>() / m;

        within_ss += list
            .iter()
            .map(|r| (r.test_cer - mean_cer).powi(2))
            .sum::<f64>();
        within_df += list.len().saturating_sub(1);
        between_ss += (list.len() as f64) * (mean_cer - grand_mean_cer).powi(2);

        arch_stats.push(ArchitectureVarianceStats {
            architecture: arch,
            seed_count: list.len(),
            mean_cer,
            std_cer: var.sqrt(),
            min_cer,
            max_cer,
            mean_ece,
        });
    }

    let best = runs
        .iter()
        .min_by(|a, b| a.test_cer.total_cmp(&b.test_cer));

    VarianceDecompositionReport {
        between_architecture_variance: between_ss / (arch_stats.len().saturating_sub(1).max(1) as f64),
        within_architecture_variance: within_ss / (within_df.max(1) as f64),
        architectures: arch_stats,
        best_single_run_arch: best.map_or(ModelArchitecture::ConvBiGruCtc, |b| b.architecture),
        best_single_run_seed: best.map_or(303, |b| b.seed),
    }
}
