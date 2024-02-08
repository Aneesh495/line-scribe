use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error_taxonomy::classify_error_taxonomy;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubgroupTaxonomySummary {
    pub subgroup_name: String,
    pub total_lines: usize,
    pub exact_lines: usize,
    pub total_substitutions: usize,
    pub total_insertions: usize,
    pub total_deletions: usize,
    pub digit_confusion_rate: f64,
    pub punctuation_error_rate: f64,
    pub ligature_confusion_rate: f64,
    pub case_error_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossSubgroupTaxonomyReport {
    pub subgroups: Vec<SubgroupTaxonomySummary>,
    pub overall_exact_line_rate: f64,
    pub dominant_failure_mode: String,
}

/// Evaluate fine-grained handwriting error taxonomy across multiple named corpus slices
/// (e.g. `cursive_dense`, `ruled_faded`, `numeral_serials`) and identify the leading failure mode.
pub fn analyze_subgroup_error_taxonomies(
    slices: &BTreeMap<String, Vec<(String, String)>>,
) -> CrossSubgroupTaxonomyReport {
    let mut subgroups = Vec::with_capacity(slices.len());
    let mut tot_lines = 0usize;
    let mut tot_exact = 0usize;
    let mut sum_digits = 0usize;
    let mut sum_punct = 0usize;
    let mut sum_lig = 0usize;
    let mut sum_case = 0usize;

    for (name, pairs) in slices {
        let borrowed: Vec<(&str, &str)> = pairs
            .iter()
            .map(|(g, p)| (g.as_str(), p.as_str()))
            .collect();
        let counts = classify_error_taxonomy(&borrowed);
        let denom = counts.total_lines.max(1) as f64;
        tot_lines += counts.total_lines;
        tot_exact += counts.exact_lines;
        sum_digits += counts.digit_confusions;
        sum_punct += counts.punctuation_errors;
        sum_lig += counts.ligature_confusions;
        sum_case += counts.case_only_errors;

        subgroups.push(SubgroupTaxonomySummary {
            subgroup_name: name.clone(),
            total_lines: counts.total_lines,
            exact_lines: counts.exact_lines,
            total_substitutions: counts.substitutions,
            total_insertions: counts.insertions,
            total_deletions: counts.deletions,
            digit_confusion_rate: (counts.digit_confusions as f64) / denom,
            punctuation_error_rate: (counts.punctuation_errors as f64) / denom,
            ligature_confusion_rate: (counts.ligature_confusions as f64) / denom,
            case_error_rate: (counts.case_only_errors as f64) / denom,
        });
    }

    let modes = [
        ("digit_confusion", sum_digits),
        ("punctuation_error", sum_punct),
        ("ligature_confusion", sum_lig),
        ("case_only_error", sum_case),
    ];
    let dominant = modes
        .iter()
        .max_by_key(|(_, c)| *c)
        .filter(|(_, c)| *c > 0)
        .map(|(k, _)| (*k).to_string())
        .unwrap_or_else(|| "none_observed".into());

    CrossSubgroupTaxonomyReport {
        subgroups,
        overall_exact_line_rate: (tot_exact as f64) / (tot_lines.max(1) as f64),
        dominant_failure_mode: dominant,
    }
}

/// Format cross-subgroup taxonomy summary as plain Markdown without em/en dashes.
pub fn format_taxonomy_markdown(rep: &CrossSubgroupTaxonomyReport) -> String {
    let mut out = String::new();
    out.push_str("# Handwriting Error Taxonomy Report\n\n");
    out.push_str(&format!(
        "Overall exact line match rate: {:.2}% | Dominant error mode: `{}`\n\n",
        rep.overall_exact_line_rate * 100.0,
        rep.dominant_failure_mode
    ));
    out.push_str("| Subgroup | Lines | Exact | Sub | Ins | Del | Digit Conf | Ligature Conf |\n");
    out.push_str("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n");
    for s in &rep.subgroups {
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {:.3} | {:.3} |\n",
            s.subgroup_name,
            s.total_lines,
            s.exact_lines,
            s.total_substitutions,
            s.total_insertions,
            s.total_deletions,
            s.digit_confusion_rate,
            s.ligature_confusion_rate
        ));
    }
    out
}
