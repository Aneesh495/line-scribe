use ls_types::{CharSpan, LineLattice};

#[derive(Debug, Clone)]
pub struct LigatureAmbiguityReport {
    pub line_id: String,
    pub total_chars: usize,
    pub ambiguous_chars: usize,
    pub ligature_candidates: Vec<String>,
    pub mean_margin_top1_top2: f32,
    pub structural_ambiguity_index: f32,
}

/// Analyze frame-level emission margins and cursive connector patterns (`rn/m`, `cl/d`,
/// `vv/w`, `ii/u`, `fi/fl`) to quantify mathematical alignment ambiguity per line.
pub fn analyze_ligature_ambiguity(
    lattice: &LineLattice,
    spans: &[CharSpan],
) -> LigatureAmbiguityReport {
    let mut margins = Vec::new();
    let mut ligatures = Vec::new();
    let mut ambig_count = 0usize;

    for sp in spans {
        if sp.is_ambiguous {
            ambig_count += 1;
        }
        if let Some(hint) = &sp.ligature_hint {
            ligatures.push(format!("@{}: '{}': {}", sp.char_index, sp.ch, hint));
        }
        let peak_f = sp
            .attn_peak_frame
            .map(|f| f.round() as usize)
            .unwrap_or(sp.frame_start);
        if let Some(fe) = lattice.frames.get(peak_f) {
            if fe.top_k.len() >= 2 {
                margins.push((fe.top_k[0].prob - fe.top_k[1].prob).max(0.0));
            } else if let Some(first) = fe.top_k.first() {
                margins.push(first.prob);
            }
        }
    }

    let mean_margin = if margins.is_empty() {
        1.0
    } else {
        margins.iter().sum::<f32>() / (margins.len() as f32)
    };
    let ambig_frac = (ambig_count as f32) / (spans.len().max(1) as f32);
    let idx = (ambig_frac * 0.6 + (1.0 - mean_margin) * 0.4).clamp(0.0, 1.0);

    LigatureAmbiguityReport {
        line_id: lattice.line_id.clone(),
        total_chars: spans.len(),
        ambiguous_chars: ambig_count,
        ligature_candidates: ligatures,
        mean_margin_top1_top2: mean_margin,
        structural_ambiguity_index: idx,
    }
}
