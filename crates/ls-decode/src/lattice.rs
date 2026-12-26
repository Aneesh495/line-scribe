use std::collections::HashMap;

use ls_types::{
    Alphabet, CharPosterior, CharSpan, FrameEmission, LineLattice, LineScribeConfig,
    ModelArchitecture, AMBIGUOUS_CHAR_PAIRS, CTC_BLANK_IDX,
};

#[inline]
fn log_sum_exp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn softmax_temperature(logits: &[f32], temperature: f32) -> (Vec<f32>, Vec<f32>) {
    let t = temperature.max(0.05);
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        let s = v / t;
        if s > max_v {
            max_v = s;
        }
    }
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum_exp = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = ((v / t) - max_v).exp();
        probs[i] = e;
        sum_exp += e;
    }
    let log_z = max_v + sum_exp.max(1e-12).ln();
    let inv_sum = 1.0 / sum_exp.max(1e-12);
    let mut log_probs = vec![0.0f32; logits.len()];
    for i in 0..logits.len() {
        probs[i] *= inv_sum;
        log_probs[i] = (logits[i] / t) - log_z;
    }
    (probs, log_probs)
}

fn check_single_char_ambiguity(top_k: &[CharPosterior]) -> (bool, Option<String>) {
    if top_k.len() < 2 {
        return (false, None);
    }
    let c0 = top_k[0].ch;
    let c1 = top_k[1].ch;
    if top_k[0].prob < 0.85 && top_k[1].prob > 0.06 {
        let mut s0_buf = [0u8; 4];
        let mut s1_buf = [0u8; 4];
        let s0 = c0.encode_utf8(&mut s0_buf);
        let s1 = c1.encode_utf8(&mut s1_buf);
        for &(a, b) in AMBIGUOUS_CHAR_PAIRS {
            if (a == s0 && b == s1) || (a == s1 && b == s0) {
                return (true, Some(format!("{a}/{b}")));
            }
        }
    }
    if top_k[0].prob < 0.55 {
        return (true, Some(format!("{c0}/{c1}")));
    }
    (false, None)
}

/// Run CTC prefix beam search and build a full frame-level LineLattice + CharSpans.
#[allow(clippy::too_many_arguments)]
pub fn decode_ctc_lattice(
    line_id: &str,
    raw_logits: &[Vec<f32>],
    line_width_px: f64,
    architecture: ModelArchitecture,
    model_seed: u64,
    model_version: &str,
    config: &LineScribeConfig,
    temperature_override: Option<f32>,
) -> (LineLattice, Vec<CharSpan>) {
    let alphabet = Alphabet::english_latin();
    let temp = temperature_override.unwrap_or(config.temperature);
    let num_frames = raw_logits.len().max(1);
    let px_per_frame = (line_width_px as f32) / (num_frames as f32);

    let mut frame_emissions = Vec::with_capacity(raw_logits.len());
    let mut all_log_probs = Vec::with_capacity(raw_logits.len());
    let mut all_probs = Vec::with_capacity(raw_logits.len());
    let mut greedy_indices = Vec::with_capacity(raw_logits.len());

    for (t, logits) in raw_logits.iter().enumerate() {
        let (probs, log_probs) = softmax_temperature(logits, temp);
        let blank_prob = probs.get(CTC_BLANK_IDX).copied().unwrap_or(1.0);
        let mut entropy = 0.0f32;
        for &p in &probs {
            if p > 1e-8 {
                entropy -= p * p.ln();
            }
        }

        let mut indexed: Vec<(usize, f32, f32)> = probs
            .iter()
            .enumerate()
            .filter(|(idx, _)| *idx != CTC_BLANK_IDX)
            .map(|(idx, &p)| (idx, p, log_probs[idx]))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let top_k: Vec<CharPosterior> = indexed
            .iter()
            .take(5)
            .filter_map(|&(idx, p, lp)| {
                alphabet.char_at(idx).map(|ch| CharPosterior {
                    ch,
                    prob: p,
                    log_prob: lp,
                })
            })
            .collect();

        // Greedy best index (including blank)
        let (best_idx, _) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((0, &1.0));
        greedy_indices.push(best_idx);

        frame_emissions.push(FrameEmission {
            frame_idx: t,
            x_start_px: t as f32 * px_per_frame,
            x_end_px: (t + 1) as f32 * px_per_frame,
            top_k,
            blank_prob,
            entropy,
        });
        all_probs.push(probs);
        all_log_probs.push(log_probs);
    }

    let raw_ctc_text = alphabet.decode_ctc_indices(&greedy_indices);

    // Prefix Beam Search over CTC log-probs (bounded by config.beam_width)
    let beam_w = config.beam_width.max(2);
    // Map prefix -> (log_p_blank, log_p_non_blank)
    let mut beams: HashMap<Vec<usize>, (f32, f32)> = HashMap::new();
    beams.insert(Vec::new(), (0.0, f32::NEG_INFINITY));

    for log_probs in &all_log_probs {
        let mut next_beams: HashMap<Vec<usize>, (f32, f32)> = HashMap::new();
        let blank_lp = log_probs[CTC_BLANK_IDX];

        // Consider top candidate non-blank tokens per frame for bounded speed
        let mut top_tokens: Vec<(usize, f32)> = log_probs
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != CTC_BLANK_IDX)
            .map(|(i, &lp)| (i, lp))
            .collect();
        top_tokens.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        top_tokens.truncate(6);

        for (prefix, &(p_b, p_nb)) in &beams {
            let p_total = log_sum_exp(p_b, p_nb);

            // Extend with blank
            let entry = next_beams
                .entry(prefix.clone())
                .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
            entry.0 = log_sum_exp(entry.0, p_total + blank_lp);

            for &(tok, lp) in &top_tokens {
                if lp < -10.0 {
                    continue;
                }
                let last_tok = prefix.last().copied();
                if Some(tok) == last_tok {
                    // Repeated token without blank stays in same prefix
                    let e_same = next_beams
                        .entry(prefix.clone())
                        .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                    e_same.1 = log_sum_exp(e_same.1, p_nb + lp);

                    // Or transition from blank -> new repeated character
                    let mut extended = prefix.clone();
                    extended.push(tok);
                    let e_ext = next_beams
                        .entry(extended)
                        .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                    e_ext.1 = log_sum_exp(e_ext.1, p_b + lp);
                } else {
                    let mut extended = prefix.clone();
                    extended.push(tok);
                    let e_ext = next_beams
                        .entry(extended)
                        .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                    e_ext.1 = log_sum_exp(e_ext.1, p_total + lp);
                }
            }
        }

        let mut ranked: Vec<(Vec<usize>, (f32, f32), f32)> = next_beams
            .into_iter()
            .map(|(k, v)| {
                let s = log_sum_exp(v.0, v.1);
                (k, v, s)
            })
            .collect();
        ranked.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(beam_w);
        beams = ranked.into_iter().map(|(k, v, _)| (k, v)).collect();
    }

    let mut beam_top_k: Vec<(String, f32)> = beams
        .into_iter()
        .map(|(seq, (pb, pnb))| {
            let txt: String = seq.iter().filter_map(|&idx| alphabet.char_at(idx)).collect();
            (txt, log_sum_exp(pb, pnb))
        })
        .collect();
    beam_top_k.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Align greedy emissions into CharSpans for per-character confidence & coordinates.
    let mut char_spans = Vec::new();
    let mut prev = CTC_BLANK_IDX;
    let mut t = 0usize;
    while t < greedy_indices.len() {
        let idx = greedy_indices[t];
        if idx != CTC_BLANK_IDX && idx != prev {
            let f_start = t;
            let mut f_end = t + 1;
            while f_end < greedy_indices.len() && greedy_indices[f_end] == idx {
                f_end += 1;
            }
            if let Some(ch) = alphabet.char_at(idx) {
                let peak_prob = (f_start..f_end)
                    .map(|ft| all_probs[ft][idx])
                    .fold(0.0f32, f32::max);
                let mean_ent = (f_start..f_end)
                    .map(|ft| frame_emissions[ft].entropy)
                    .sum::<f32>()
                    / ((f_end - f_start) as f32);
                let peak_frame = (f_start..f_end)
                    .max_by(|&a, &b| {
                        all_probs[a][idx]
                            .partial_cmp(&all_probs[b][idx])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(f_start);

                let (is_ambig, ambig_pair) = check_single_char_ambiguity(&frame_emissions[peak_frame].top_k);
                let x_px = (f_start as f32) * px_per_frame;
                let width_px = ((f_end - f_start) as f32) * px_per_frame;
                let char_idx = char_spans.len();
                char_spans.push(CharSpan {
                    char_index: char_idx,
                    ch,
                    frame_start: f_start,
                    frame_end: f_end,
                    x_px,
                    width_px: width_px.max(2.0),
                    confidence: peak_prob,
                    entropy: mean_ent,
                    uncertain: peak_prob < config.uncertain_char_threshold,
                    is_ambiguous: is_ambig,
                    ambiguity_pair: ambig_pair,
                    ligature_hint: None,
                    attn_peak_frame: Some(peak_frame as f32),
                });
            }
            t = f_end;
            prev = idx;
            continue;
        }
        prev = idx;
        t += 1;
    }

    // Annotate cursive ligature connector ambiguities across adjacent pairs (rn/m, cl/d, vv/w, ii/u, fi/fl)
    for i in 0..char_spans.len() {
        let ch_cur = char_spans[i].ch;
        if ch_cur == 'm' && char_spans[i].confidence < 0.85 {
            char_spans[i].ligature_hint = Some("m <-> rn connector ambiguity".into());
            char_spans[i].is_ambiguous = true;
        } else if ch_cur == 'd' && char_spans[i].confidence < 0.85 {
            char_spans[i].ligature_hint = Some("d <-> cl ligature ambiguity".into());
            char_spans[i].is_ambiguous = true;
        } else if ch_cur == 'w' && char_spans[i].confidence < 0.85 {
            char_spans[i].ligature_hint = Some("w <-> vv ligature ambiguity".into());
            char_spans[i].is_ambiguous = true;
        }
        if i + 1 < char_spans.len() {
            let pair: String = [ch_cur, char_spans[i + 1].ch].into_iter().collect();
            if matches!(pair.as_str(), "rn" | "cl" | "vv" | "ii" | "fi" | "fl")
                && (char_spans[i].confidence < 0.85 || char_spans[i + 1].confidence < 0.85)
            {
                let hint = format!("cursive connector pair '{pair}'");
                char_spans[i].ligature_hint = Some(hint.clone());
                char_spans[i + 1].ligature_hint = Some(hint);
                char_spans[i].is_ambiguous = true;
            }
        }
    }

    let mean_conf = if char_spans.is_empty() {
        0.0
    } else {
        char_spans.iter().map(|c| c.confidence).sum::<f32>() / (char_spans.len() as f32)
    };
    let min_conf = char_spans
        .iter()
        .map(|c| c.confidence)
        .fold(1.0f32, f32::min);
    let mean_entropy = if frame_emissions.is_empty() {
        0.0
    } else {
        frame_emissions.iter().map(|f| f.entropy).sum::<f32>() / (frame_emissions.len() as f32)
    };

    let mut lattice = LineLattice {
        line_id: line_id.to_string(),
        model_architecture: architecture,
        model_seed,
        model_version: model_version.to_string(),
        temperature: temp,
        num_frames: frame_emissions.len(),
        raw_ctc_text,
        beam_top_k,
        frames: frame_emissions,
        mean_confidence: mean_conf,
        min_char_confidence: min_conf,
        mean_entropy,
        confidence_lineage_hash: String::new(),
    };
    lattice.confidence_lineage_hash = lattice.compute_lineage_hash();
    (lattice, char_spans)
}
