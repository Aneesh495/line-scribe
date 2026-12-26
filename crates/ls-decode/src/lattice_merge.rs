use ls_types::{Alphabet, LineLattice, LineScribeConfig, ModelArchitecture, CTC_BLANK_IDX};

/// Fuse two frame-aligned CTC emission lattices (for example `ConvBiGruCtc` + `VitSeqCtc`)
/// via weighted log-posterior averaging (`ROVER-style` frame fusion) to produce a combined lattice.
pub fn fuse_frame_lattices(
    lattice_a: &LineLattice,
    lattice_b: &LineLattice,
    weight_a: f32,
    weight_b: f32,
    config: &LineScribeConfig,
) -> LineLattice {
    let alpha = Alphabet::english_latin();
    let t_len = lattice_a.frames.len().min(lattice_b.frames.len());
    let w_sum = (weight_a + weight_b).max(1e-6);
    let wa = weight_a / w_sum;
    let wb = weight_b / w_sum;

    let mut fused_frames = Vec::with_capacity(t_len);
    let mut greedy_indices = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let fa = &lattice_a.frames[t];
        let fb = &lattice_b.frames[t];
        let blank_prob = (wa * fa.blank_prob + wb * fb.blank_prob).clamp(0.0, 1.0);

        let mut char_probs: std::collections::HashMap<char, f32> = std::collections::HashMap::new();
        for c in &fa.top_k {
            *char_probs.entry(c.ch).or_insert(0.0) += wa * c.prob;
        }
        for c in &fb.top_k {
            *char_probs.entry(c.ch).or_insert(0.0) += wb * c.prob;
        }

        let mut sorted: Vec<(char, f32)> = char_probs.into_iter().collect();
        sorted.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
        sorted.truncate(5);

        let top_k: Vec<ls_types::CharPosterior> = sorted
            .iter()
            .map(|&(ch, p)| ls_types::CharPosterior {
                ch,
                prob: p,
                log_prob: p.max(1e-9).ln(),
            })
            .collect();

        let best_idx = if let Some(top) = top_k.first() {
            if top.prob >= blank_prob {
                alpha.index_of(top.ch).unwrap_or(CTC_BLANK_IDX)
            } else {
                CTC_BLANK_IDX
            }
        } else {
            CTC_BLANK_IDX
        };
        greedy_indices.push(best_idx);

        let mut entropy = 0.0f32;
        if blank_prob > 1e-8 {
            entropy -= blank_prob * blank_prob.ln();
        }
        for c in &top_k {
            if c.prob > 1e-8 {
                entropy -= c.prob * c.prob.ln();
            }
        }

        fused_frames.push(ls_types::FrameEmission {
            frame_idx: t,
            x_start_px: fa.x_start_px,
            x_end_px: fa.x_end_px,
            top_k,
            blank_prob,
            entropy,
        });
    }

    let raw_ctc_text = alpha.decode_ctc_indices(&greedy_indices);
    let mean_conf = if fused_frames.is_empty() {
        0.0
    } else {
        fused_frames
            .iter()
            .filter_map(|f| f.top_k.first().map(|c| c.prob))
            .sum::<f32>()
            / (fused_frames.len().max(1) as f32)
    };
    let min_conf = fused_frames
        .iter()
        .filter_map(|f| f.top_k.first().map(|c| c.prob))
        .fold(1.0f32, f32::min);
    let mean_ent = if fused_frames.is_empty() {
        0.0
    } else {
        fused_frames.iter().map(|f| f.entropy).sum::<f32>() / (fused_frames.len() as f32)
    };

    let mut fused = LineLattice {
        line_id: lattice_a.line_id.clone(),
        model_architecture: ModelArchitecture::ConvBiGruCtc,
        model_seed: lattice_a.model_seed,
        model_version: format!("fused({}+{})", lattice_a.model_version, lattice_b.model_version),
        temperature: config.temperature,
        num_frames: fused_frames.len(),
        raw_ctc_text,
        beam_top_k: lattice_a.beam_top_k.clone(),
        frames: fused_frames,
        mean_confidence: mean_conf,
        min_char_confidence: min_conf,
        mean_entropy: mean_ent,
        confidence_lineage_hash: String::new(),
    };
    fused.confidence_lineage_hash = fused.compute_lineage_hash();
    fused
}
