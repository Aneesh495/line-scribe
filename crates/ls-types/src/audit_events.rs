use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::alphabet::{default_script_gates, ScriptCode, ScriptGatePolicy, ScriptGateStatus};
use crate::error::{ErrorCode, LineScribeError, LsResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditSeverity {
    Info,
    Advisory,
    Warning,
    BlockingViolation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowAuditEvent {
    pub event_id: String,
    pub timestamp: String,
    pub component: String,
    pub page_id: Option<String>,
    pub severity: AuditSeverity,
    pub summary: String,
    pub details: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptCapabilityMatrix {
    pub active_scripts: Vec<ScriptCode>,
    pub gated_scripts: Vec<ScriptCode>,
    pub entries: Vec<ScriptGatePolicy>,
    pub validation_summary: String,
}

/// Inspect active vs gated script entries and construct an explicit compliance summary
/// enforcing that non-Latin scripts fail cleanly unless independently validated.
pub fn build_script_capability_matrix() -> ScriptCapabilityMatrix {
    let entries = default_script_gates();
    let mut active = Vec::new();
    let mut gated = Vec::new();
    for e in &entries {
        match e.status {
            ScriptGateStatus::Active => active.push(e.script.clone()),
            ScriptGateStatus::GatedPendingCorpus => gated.push(e.script.clone()),
        }
    }
    let summary = format!(
        "{} script(s) active; {} script(s) gated pending independent validation",
        active.len(),
        gated.len()
    );
    ScriptCapabilityMatrix {
        active_scripts: active,
        gated_scripts: gated,
        entries,
        validation_summary: summary,
    }
}

/// Enforce explicit script gating for any incoming batch or page processing request.
pub fn assert_script_authorized(script: ScriptCode) -> LsResult<ScriptGatePolicy> {
    let entries = default_script_gates();
    let entry = entries
        .into_iter()
        .find(|e| e.script == script)
        .ok_or_else(|| LineScribeError::UnsupportedScript {
            code: ErrorCode::UnsupportedScript,
            script: format!("{script:?}"),
            message: "script code not registered in Line Scribe gate policy".into(),
        })?;

    if entry.status != ScriptGateStatus::Active {
        return Err(LineScribeError::UnsupportedScript {
            code: ErrorCode::UnsupportedScript,
            script: format!("{:?}", entry.script),
            message: entry.rationale,
        });
    }
    Ok(entry)
}

/// Structured summary aggregating severity counts and component coverage across workflow events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditRollupReport {
    pub total_events: usize,
    pub info_count: usize,
    pub advisory_count: usize,
    pub warning_count: usize,
    pub blocking_count: usize,
    pub components_touched: Vec<String>,
    pub clean_for_release: bool,
}

pub fn summarize_audit_events(events: &[WorkflowAuditEvent]) -> AuditRollupReport {
    let mut info = 0usize;
    let mut adv = 0usize;
    let mut warn = 0usize;
    let mut block = 0usize;
    let mut comps = std::collections::BTreeSet::new();

    for ev in events {
        comps.insert(ev.component.clone());
        match ev.severity {
            AuditSeverity::Info => info += 1,
            AuditSeverity::Advisory => adv += 1,
            AuditSeverity::Warning => warn += 1,
            AuditSeverity::BlockingViolation => block += 1,
        }
    }

    AuditRollupReport {
        total_events: events.len(),
        info_count: info,
        advisory_count: adv,
        warning_count: warn,
        blocking_count: block,
        components_touched: comps.into_iter().collect(),
        clean_for_release: block == 0,
    }
}

/// Convenience builder for structured domain audit events with deterministic key sorting.
pub fn make_audit_event(
    event_id: &str,
    timestamp: &str,
    component: &str,
    page_id: Option<&str>,
    severity: AuditSeverity,
    summary: &str,
    kv_pairs: &[(&str, &str)],
) -> WorkflowAuditEvent {
    let mut details = BTreeMap::new();
    for &(k, v) in kv_pairs {
        details.insert(k.to_string(), v.to_string());
    }
    WorkflowAuditEvent {
        event_id: event_id.to_string(),
        timestamp: timestamp.to_string(),
        component: component.to_string(),
        page_id: page_id.map(|s| s.to_string()),
        severity,
        summary: summary.to_string(),
        details,
    }
}
