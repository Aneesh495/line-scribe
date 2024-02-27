use serde::{Deserialize, Serialize};

use crate::confusion_rewriter::propose_cursive_confusion_rewrite;
use crate::domain_rules::classify_archival_token;
use crate::spelling_context::disambiguate_cursive_pair;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstrainedWordRepair {
    pub original_token: String,
    pub candidate_token: String,
    pub confidence_delta: f32,
    pub pipeline_stage: String,
    pub blocked_by_guard: bool,
    pub block_reason: Option<String>,
}

/// Multi-stage lexicon/context/ligature repair cascade with hard NumeralGuard and GlossaryGuard enforcement:
/// 1) Rejects any non-lexical token (digits, catalog IDs, dates, currencies, Roman numerals, glossary terms).
/// 2) Runs medial digit/alpha confusion disambiguation (`w0rld -> world`).
/// 3) Runs cursive multi-character ligature rewrite (`rnodern -> modern`) against known vocabulary.
pub fn evaluate_constrained_word_repair(
    token: &str,
    prev_token: Option<&str>,
    next_token: Option<&str>,
    vocabulary: &[&str],
    glossary: &[String],
) -> ConstrainedWordRepair {
    let guard = classify_archival_token(token, glossary);
    // Allow medial alpha/digit swap ONLY on mixed-alpha typo words like "w0rld", NOT pure codes like "#104" or "$120"
    let ctx = disambiguate_cursive_pair(token, prev_token, next_token, glossary);
    if ctx.changed {
        return ConstrainedWordRepair {
            original_token: token.to_string(),
            candidate_token: ctx.resolved_word,
            confidence_delta: ctx.confidence_boost,
            pipeline_stage: "medial_confusion_disambiguator".into(),
            blocked_by_guard: false,
            block_reason: None,
        };
    }
    if let Some(reason) = ctx.blocked_reason {
        return ConstrainedWordRepair {
            original_token: token.to_string(),
            candidate_token: token.to_string(),
            confidence_delta: 0.0,
            pipeline_stage: "guard_firewall".into(),
            blocked_by_guard: true,
            block_reason: Some(reason),
        };
    }

    if guard.rewrite_prohibited {
        return ConstrainedWordRepair {
            original_token: token.to_string(),
            candidate_token: token.to_string(),
            confidence_delta: 0.0,
            pipeline_stage: "archival_guard".into(),
            blocked_by_guard: true,
            block_reason: Some(guard.rationale),
        };
    }

    let lig = propose_cursive_confusion_rewrite(token, vocabulary, glossary);
    if lig.applied_rule.is_some() {
        return ConstrainedWordRepair {
            original_token: token.to_string(),
            candidate_token: lig.rewritten_word,
            confidence_delta: 0.05,
            pipeline_stage: format!(
                "cursive_ligature({})",
                lig.applied_rule.as_deref().unwrap_or("")
            ),
            blocked_by_guard: false,
            block_reason: None,
        };
    }

    ConstrainedWordRepair {
        original_token: token.to_string(),
        candidate_token: token.to_string(),
        confidence_delta: 0.0,
        pipeline_stage: "retain_acoustic".into(),
        blocked_by_guard: lig.guarded_blocked,
        block_reason: None,
    }
}
