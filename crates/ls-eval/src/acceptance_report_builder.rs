use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateCheckRow {
    pub gate_id: String,
    pub gate_name: String,
    pub passed: bool,
    pub metric_summary: String,
    pub evidence_artifact: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegativeControlSummaryRow {
    pub control_id: String,
    pub attack_vector: String,
    pub verifier_rejected: bool,
    pub rejection_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseReadinessReport {
    pub source_revision: String,
    pub total_gates: usize,
    pub passed_gates: usize,
    pub total_negative_controls: usize,
    pub rejected_negative_controls: usize,
    pub all_green: bool,
    pub gates: Vec<GateCheckRow>,
    pub negative_controls: Vec<NegativeControlSummaryRow>,
    pub hardware_metrics: BTreeMap<String, String>,
}

/// Compile a verified `ReleaseReadinessReport` and check all mandatory invariants:
/// all 6 acceptance gates pass AND all 5 semantic negative controls reject.
pub fn assemble_release_readiness_report(
    source_revision: &str,
    gates: Vec<GateCheckRow>,
    negative_controls: Vec<NegativeControlSummaryRow>,
    hardware_metrics: BTreeMap<String, String>,
) -> ReleaseReadinessReport {
    let passed_g = gates.iter().filter(|g| g.passed).count();
    let rejected_nc = negative_controls.iter().filter(|n| n.verifier_rejected).count();
    let all_green = !gates.is_empty()
        && passed_g == gates.len()
        && !negative_controls.is_empty()
        && rejected_nc == negative_controls.len();

    ReleaseReadinessReport {
        source_revision: source_revision.to_string(),
        total_gates: gates.len(),
        passed_gates: passed_g,
        total_negative_controls: negative_controls.len(),
        rejected_negative_controls: rejected_nc,
        all_green,
        gates,
        negative_controls,
        hardware_metrics,
    }
}

/// Render a clean, plain-language Markdown acceptance summary without em-dashes or en-dashes.
pub fn render_readiness_markdown(rep: &ReleaseReadinessReport) -> String {
    let mut out = String::new();
    out.push_str("# Line Scribe Acceptance & Release Audit\n\n");
    out.push_str(&format!("- Source Revision: `{}`\n", rep.source_revision));
    out.push_str(&format!(
        "- Acceptance Gates Passed: {}/{}\n",
        rep.passed_gates, rep.total_gates
    ));
    out.push_str(&format!(
        "- Semantic Negative Controls Rejected: {}/{}\n",
        rep.rejected_negative_controls, rep.total_negative_controls
    ));
    out.push_str(&format!("- Release Ready: `{}`\n\n", rep.all_green));

    out.push_str("## Mandatory Gates (G01-G06)\n\n");
    out.push_str("| Gate | Requirement | Status | Summary | Evidence File |\n");
    out.push_str("| :--- | :--- | :--- | :--- | :--- |\n");
    for g in &rep.gates {
        out.push_str(&format!(
            "| {} | {} | {} | {} | `{}` |\n",
            g.gate_id,
            g.gate_name,
            if g.passed { "PASS" } else { "FAIL" },
            g.metric_summary.replace('|', "/"),
            g.evidence_artifact
        ));
    }

    out.push_str("\n## Semantic Negative Controls\n\n");
    out.push_str("| Control | Attack Vector | Rejected | Verifier Note |\n");
    out.push_str("| :--- | :--- | :--- | :--- |\n");
    for nc in &rep.negative_controls {
        out.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            nc.control_id,
            nc.attack_vector.replace('|', "/"),
            nc.verifier_rejected,
            nc.rejection_reason.replace('|', "/")
        ));
    }

    if !rep.hardware_metrics.is_empty() {
        out.push_str("\n## Hardware Telemetry\n\n");
        for (k, v) in &rep.hardware_metrics {
            out.push_str(&format!("- **{}**: `{}`\n", k, v));
        }
    }
    out
}
