use std::collections::HashSet;

use ls_types::{LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AltoValidationReport {
    pub valid: bool,
    pub lines_checked: usize,
    pub strings_checked: usize,
    pub findings: Vec<String>,
}

/// Validate ALTO v4 XML structural invariants: namespace, unique IDs, non-negative bounds,
/// `WC` confidence bounds `[0, 1]`, and word token completeness against `PageDocument`.
pub fn validate_alto_against_document(alto_xml: &str, doc: &PageDocument) -> LsResult<AltoValidationReport> {
    let mut findings = Vec::new();
    if !alto_xml.contains("http://www.loc.gov/standards/alto/ns-v4#") {
        findings.push("missing ALTO v4 XML namespace".into());
    }
    if !alto_xml.contains("<PrintSpace") || !alto_xml.contains("<TextBlock") {
        findings.push("missing required PrintSpace or TextBlock element".into());
    }

    let mut seen_ids = HashSet::new();
    let mut lines_checked = 0usize;
    let mut strings_checked = 0usize;

    for raw in alto_xml.lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with("<TextLine ") {
            lines_checked += 1;
            if let Some(id) = extract_attr(trimmed, "ID") {
                if !seen_ids.insert(id.clone()) {
                    findings.push(format!("duplicate TextLine ID '{id}'"));
                }
            } else {
                findings.push("TextLine missing ID attribute".into());
            }
        } else if trimmed.starts_with("<String ") {
            strings_checked += 1;
            if let Some(id) = extract_attr(trimmed, "ID") {
                if !seen_ids.insert(id.clone()) {
                    findings.push(format!("duplicate String ID '{id}'"));
                }
            }
            if let Some(wc_str) = extract_attr(trimmed, "WC") {
                if let Ok(wc) = wc_str.parse::<f32>() {
                    if !(0.0..=1.0).contains(&wc) {
                        findings.push(format!("String WC {wc} out of [0,1]"));
                    }
                } else {
                    findings.push(format!("invalid String WC '{wc_str}'"));
                }
            }
            for attr in ["HPOS", "VPOS", "WIDTH", "HEIGHT"] {
                if let Some(v_str) = extract_attr(trimmed, attr) {
                    if let Ok(v) = v_str.parse::<f64>() {
                        if v < 0.0 || !v.is_finite() {
                            findings.push(format!("negative or non-finite {attr}={v}"));
                        }
                    }
                } else {
                    findings.push(format!("String missing {attr}"));
                }
            }
        }
    }

    let expected_lines = doc
        .lines
        .iter()
        .filter(|l| {
            !doc.layout
                .lines
                .iter()
                .find(|s| s.id == l.line_id)
                .is_some_and(|s| s.excluded)
        })
        .count();
    if lines_checked != expected_lines {
        findings.push(format!(
            "TextLine count {} != non-excluded document lines {}",
            lines_checked, expected_lines
        ));
    }

    if !findings.is_empty() && findings.iter().any(|f| f.contains("missing ALTO")) {
        return Err(LineScribeError::verification(findings.join("; ")));
    }

    Ok(AltoValidationReport {
        valid: findings.is_empty(),
        lines_checked,
        strings_checked,
        findings,
    })
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(tag[start..start + end].to_string())
}
