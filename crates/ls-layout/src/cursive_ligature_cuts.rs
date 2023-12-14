use ls_geom::GrayBuffer;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CursiveCutCandidate {
    pub x_px: u32,
    pub column_density: f64,
    pub contour_gap_px: u32,
    pub oval_cavity_risk: bool,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LigatureCutPlan {
    pub word_width: u32,
    pub cut_positions_x: Vec<u32>,
    pub candidates: Vec<CursiveCutCandidate>,
}

/// Analyze upper/lower stroke envelopes inside a cursive word image (`0=ink, 1=paper`)
/// to locate inter-glyph ligature bridges while penalizing cuts through closed oval loops (`a, o, d, g`).
pub fn propose_cursive_ligature_cuts(
    crop: &GrayBuffer,
    ink_thresh: f32,
    min_step_px: u32,
) -> LigatureCutPlan {
    let w = crop.width as usize;
    let h = crop.height as usize;
    if w < 12 || h < 8 {
        return LigatureCutPlan {
            word_width: crop.width,
            cut_positions_x: Vec::new(),
            candidates: Vec::new(),
        };
    }

    let step = min_step_px.max(4) as usize;
    let mut candidates = Vec::new();

    for x in 2..w - 2 {
        let mut ink_ys = Vec::new();
        for y in 0..h {
            if crop.get(x as u32, y as u32) < ink_thresh {
                ink_ys.push(y);
            }
        }
        let col_density = (ink_ys.len() as f64) / (h as f64);
        let (contour_gap, oval_risk) = if ink_ys.len() >= 2 {
            let mut transitions = 0usize;
            for pair in ink_ys.windows(2) {
                if pair[1] > pair[0] + 1 {
                    transitions += 1;
                }
            }
            let span = ink_ys.last().unwrap() - ink_ys.first().unwrap();
            // Two widely separated horizontal crossings usually indicates upper + lower arcs of an oval loop
            (span as u32, transitions >= 1 && span >= h / 3)
        } else {
            (0, false)
        };

        let hole_penalty = if oval_risk { 0.85 } else { 0.0 };
        // Prefer low vertical density, single-stroke ligature crossbars (1..=3 px tall) or whitespace valleys
        let thin_bonus = if ink_ys.len() <= 3 { 0.25 } else { 0.0 };
        let score = (1.0 - col_density) + thin_bonus - hole_penalty;

        candidates.push(CursiveCutCandidate {
            x_px: x as u32,
            column_density: col_density,
            contour_gap_px: contour_gap,
            oval_cavity_risk: oval_risk,
            score,
        });
    }

    // Greedy non-maximum suppression spaced by `min_step_px`
    let mut ranked = candidates.clone();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));

    let mut chosen = Vec::new();
    for cand in ranked {
        if cand.oval_cavity_risk || cand.score < 0.45 {
            continue;
        }
        if chosen
            .iter()
            .all(|&px: &u32| px.abs_diff(cand.x_px) >= (step as u32))
        {
            chosen.push(cand.x_px);
        }
    }
    chosen.sort_unstable();

    LigatureCutPlan {
        word_width: crop.width,
        cut_positions_x: chosen,
        candidates,
    }
}
