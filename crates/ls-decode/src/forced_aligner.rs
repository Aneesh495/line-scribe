use ls_types::{Alphabet, CharSpan, LineScribeError, LsResult, CTC_BLANK_IDX};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForcedAlignmentReport {
    pub text: String,
    pub viterbi_log_prob: f64,
    pub char_spans: Vec<CharSpan>,
}

/// Viterbi CTC forced aligner snapping a ground-truth or human-corrected line string back onto
/// `[0..T-1]` acoustic frame emissions so aligned character & word bounding boxes remain exact.
pub fn force_align_text_to_logits(
    logits: &[Vec<f32>],
    text: &str,
    crop_width_px: f32,
    temperature: f32,
) -> LsResult<ForcedAlignmentReport> {
    let t_len = logits.len();
    if t_len == 0 {
        return Err(LineScribeError::invalid_input("empty logits in forced aligner"));
    }
    let alpha = Alphabet::english_latin();
    let mut seq_chars = Vec::new();
    let mut seq_syms = Vec::new();
    for ch in text.chars() {
        if let Some(id) = alpha.index_of(ch) {
            seq_chars.push(ch);
            seq_syms.push(id);
        }
    }
    if seq_syms.is_empty() || seq_syms.len() > t_len {
        return Err(LineScribeError::invalid_input(format!(
            "cannot force align {} symbols across {} frames",
            seq_syms.len(),
            t_len
        )));
    }

    let temp = temperature.max(0.05) as f64;
    let mut log_probs = Vec::with_capacity(t_len);
    for frame in logits {
        let max_v = frame.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 / temp;
        let scaled: Vec<f64> = frame.iter().map(|&v| (v as f64) / temp).collect();
        let sum_e: f64 = scaled.iter().map(|&s| (s - max_v).exp()).sum();
        let lse = max_v + sum_e.max(1e-12).ln();
        log_probs.push(scaled.into_iter().map(|s| s - lse).collect::<Vec<f64>>());
    }

    let s_len = 2 * seq_syms.len() + 1;
    let mut ext = vec![CTC_BLANK_IDX; s_len];
    for (i, &sym) in seq_syms.iter().enumerate() {
        ext[2 * i + 1] = sym;
    }

    let mut dp = vec![vec![f64::NEG_INFINITY; s_len]; t_len];
    let mut back = vec![vec![0usize; s_len]; t_len];
    dp[0][0] = log_probs[0][ext[0]];
    if s_len > 1 {
        dp[0][1] = log_probs[0][ext[1]];
    }

    for t in 1..t_len {
        for s in 0..s_len {
            let mut best_prev = dp[t - 1][s];
            let mut best_idx = s;
            if s > 0 && dp[t - 1][s - 1] > best_prev {
                best_prev = dp[t - 1][s - 1];
                best_idx = s - 1;
            }
            if s >= 2 && ext[s] != CTC_BLANK_IDX && ext[s] != ext[s - 2] && dp[t - 1][s - 2] > best_prev {
                best_prev = dp[t - 1][s - 2];
                best_idx = s - 2;
            }
            dp[t][s] = best_prev + log_probs[t][ext[s]];
            back[t][s] = best_idx;
        }
    }

    let mut cur_s = if s_len >= 2 && dp[t_len - 1][s_len - 2] > dp[t_len - 1][s_len - 1] {
        s_len - 2
    } else {
        s_len - 1
    };
    let best_lp = dp[t_len - 1][cur_s];
    let mut state_path = vec![0usize; t_len];
    state_path[t_len - 1] = cur_s;
    for t in (1..t_len).rev() {
        cur_s = back[t][cur_s];
        state_path[t - 1] = cur_s;
    }

    let px_per_frame = crop_width_px.max(1.0) / (t_len as f32);
    let mut spans = Vec::with_capacity(seq_chars.len());
    for (ci, &ch) in seq_chars.iter().enumerate() {
        let target_state = 2 * ci + 1;
        let frames: Vec<usize> = state_path
            .iter()
            .enumerate()
            .filter_map(|(t, &st)| if st == target_state { Some(t) } else { None })
            .collect();
        let f_start = frames.first().copied().unwrap_or((ci * t_len) / seq_chars.len());
        let f_end = frames.last().copied().unwrap_or(f_start);
        let sym = seq_syms[ci];
        let conf = (frames
            .iter()
            .map(|&t| log_probs[t][sym].exp())
            .sum::<f64>()
            / (frames.len().max(1) as f64))
            .clamp(0.0, 1.0) as f32;

        spans.push(CharSpan {
            char_index: ci,
            ch,
            frame_start: f_start,
            frame_end: f_end + 1,
            x_px: (f_start as f32) * px_per_frame,
            width_px: ((f_end - f_start + 1) as f32) * px_per_frame,
            confidence: conf,
            entropy: -(conf.max(1e-6) * conf.max(1e-6).ln()),
            uncertain: conf < 0.72,
            is_ambiguous: matches!(ch, '0' | 'O' | '1' | 'l' | 'I' | '5' | 'S'),
            ambiguity_pair: None,
            ligature_hint: None,
            attn_peak_frame: Some(0.5 * ((f_start + f_end) as f32)),
        });
    }

    Ok(ForcedAlignmentReport {
        text: text.to_string(),
        viterbi_log_prob: best_lp,
        char_spans: spans,
    })
}
