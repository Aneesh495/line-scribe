use serde::{Deserialize, Serialize};

use crate::domain_rules::classify_archival_token;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfusionEditOp {
    pub pattern: String,
    pub replacement: String,
    pub penalty_cost: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CursiveRewriteProposal {
    pub original_word: String,
    pub rewritten_word: String,
    pub edit_cost: f32,
    pub guarded_blocked: bool,
    pub applied_rule: Option<String>,
}

/// Canonical multi-character and visually similar ligature substitution table
/// (lower penalty than arbitrary edits, used only on eligible lexical words).
pub fn default_cursive_confusion_rules() -> Vec<ConfusionEditOp> {
    vec![
        ConfusionEditOp {
            pattern: "rn".into(),
            replacement: "m".into(),
            penalty_cost: 0.35,
        },
        ConfusionEditOp {
            pattern: "m".into(),
            replacement: "rn".into(),
            penalty_cost: 0.45,
        },
        ConfusionEditOp {
            pattern: "cl".into(),
            replacement: "d".into(),
            penalty_cost: 0.38,
        },
        ConfusionEditOp {
            pattern: "vv".into(),
            replacement: "w".into(),
            penalty_cost: 0.30,
        },
        ConfusionEditOp {
            pattern: "ii".into(),
            replacement: "u".into(),
            penalty_cost: 0.38,
        },
        ConfusionEditOp {
            pattern: "fl".into(),
            replacement: "fi".into(),
            penalty_cost: 0.42,
        },
    ]
}

/// Attempt constrained cursive multi-character substitution (`rn<->m`, `cl<->d`, `vv<->w`)
/// against a reference vocabulary while strictly preserving numeral/catalog tokens and glossary terms.
pub fn propose_cursive_confusion_rewrite(
    token: &str,
    vocabulary: &[&str],
    glossary: &[String],
) -> CursiveRewriteProposal {
    let guard = classify_archival_token(token, glossary);
    if guard.rewrite_prohibited {
        return CursiveRewriteProposal {
            original_word: token.to_string(),
            rewritten_word: token.to_string(),
            edit_cost: 0.0,
            guarded_blocked: true,
            applied_rule: None,
        };
    }

    let low = token.to_lowercase();
    if vocabulary.iter().any(|&v| v.eq_ignore_ascii_case(&low)) {
        return CursiveRewriteProposal {
            original_word: token.to_string(),
            rewritten_word: token.to_string(),
            edit_cost: 0.0,
            guarded_blocked: false,
            applied_rule: None,
        };
    }

    let rules = default_cursive_confusion_rules();
    let mut best: Option<(String, f32, String)> = None;

    for rule in &rules {
        if low.contains(&rule.pattern) {
            let cand = low.replacen(&rule.pattern, &rule.replacement, 1);
            if let Some(&canon) = vocabulary.iter().find(|&&v| v.eq_ignore_ascii_case(&cand)) {
                let final_word = match_case_style(token, canon);
                if best.as_ref().is_none_or(|(_, c, _)| rule.penalty_cost < *c) {
                    best = Some((
                        final_word,
                        rule.penalty_cost,
                        format!("{}->{}", rule.pattern, rule.replacement),
                    ));
                }
            }
        }
    }

    if let Some((rewritten, cost, rule_name)) = best {
        CursiveRewriteProposal {
            original_word: token.to_string(),
            rewritten_word: rewritten,
            edit_cost: cost,
            guarded_blocked: false,
            applied_rule: Some(rule_name),
        }
    } else {
        CursiveRewriteProposal {
            original_word: token.to_string(),
            rewritten_word: token.to_string(),
            edit_cost: 0.0,
            guarded_blocked: false,
            applied_rule: None,
        }
    }
}

fn match_case_style(template: &str, canonical: &str) -> String {
    let first_upper = template.chars().next().is_some_and(|c| c.is_ascii_uppercase());
    if first_upper {
        let mut chars = canonical.chars();
        if let Some(first) = chars.next() {
            return format!("{}{}", first.to_ascii_uppercase(), chars.as_str());
        }
    }
    canonical.to_string()
}
