use serde::{Deserialize, Serialize};

use crate::alphabet::ScriptGatePolicy;
use crate::config::ModelArchitecture;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationBin {
    pub bin_index: usize,
    pub lower: f32,
    pub upper: f32,
    pub count: usize,
    pub avg_confidence: f32,
    pub empirical_accuracy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub model_name: String,
    pub architecture: ModelArchitecture,
    pub seed: u64,
    pub split_name: String,
    pub num_lines: usize,
    pub num_chars: usize,
    pub num_words: usize,
    pub cer: f64,
    pub wer: f64,
    pub digit_cer: f64,
    pub proper_name_wer: f64,
    pub rejection_rate: f64,
    pub rejected_error_capture_rate: f64,
    pub ece: f64,
    pub mean_confidence: f64,
    pub lines_per_second: f64,
    pub bins: Vec<CalibrationBin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconComparisonReport {
    pub split_name: String,
    pub no_lexicon_cer: f64,
    pub no_lexicon_wer: f64,
    pub with_lexicon_cer: f64,
    pub with_lexicon_wer: f64,
    pub no_lexicon_digit_cer: f64,
    pub with_lexicon_digit_cer: f64,
    pub no_lexicon_ms_per_line: f64,
    pub with_lexicon_ms_per_line: f64,
    pub prior_considered_count: usize,
    pub prior_applied_count: usize,
    pub prior_blocked_numeral_guard: usize,
    pub prior_blocked_glossary: usize,
    pub prior_flagged_ambiguous: usize,
    pub edge_cases: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateOutcome {
    pub gate_id: String,
    pub title: String,
    pub passed: bool,
    pub summary: String,
    pub metrics: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileChecksum {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceBundleManifest {
    pub schema_version: u32,
    pub project: String,
    pub source_revision: String,
    pub generated_at: String,
    pub hardware_summary: String,
    pub script_gates: Vec<ScriptGatePolicy>,
    pub gates: Vec<GateOutcome>,
    pub files: Vec<FileChecksum>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegativeControlResult {
    pub control_id: String,
    pub description: String,
    pub tampered_artifact: String,
    pub recomputed_sha256: String,
    pub verifier_rejected: bool,
    pub rejection_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub bundle_dir: String,
    pub source_revision: String,
    pub verified: bool,
    pub checks_passed: usize,
    pub checks_total: usize,
    pub findings: Vec<String>,
    pub verified_at: String,
}
