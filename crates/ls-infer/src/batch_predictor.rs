use ls_geom::GrayBuffer;
use ls_types::{LsResult, ModelArchitecture};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::beam_decoder_state::{bucket_line_widths, LruLineLogitCache};
use crate::runner::LoadedModel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchLineRequest {
    pub line_id: String,
    pub crop_width: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchInferenceMetrics {
    pub total_lines: usize,
    pub cache_hits: u64,
    pub computed_lines: usize,
    pub width_buckets_used: usize,
    pub total_frames_emitted: usize,
}

/// Parallel batch recognizer with width-bucket grouping and LRU crop caching.
/// Computes CTC logits across heterogeneous line crops on Rayon worker threads.
pub fn infer_page_lines_batched(
    model: &LoadedModel,
    crops: &[(&str, &GrayBuffer)],
    cache: Option<&mut LruLineLogitCache>,
) -> LsResult<(Vec<(String, Vec<Vec<f32>>)>, BatchInferenceMetrics)> {
    let arch = model.architecture();
    let seed = model.seed();
    let widths: Vec<u32> = crops.iter().map(|(_, b)| b.width).collect();
    let buckets = bucket_line_widths(&widths, 1024);
    let distinct_buckets: std::collections::HashSet<u32> = buckets.iter().map(|&(_, bw)| bw).collect();

    if let Some(c) = cache {
        let mut results: Vec<Option<(String, Vec<Vec<f32>>)>> = vec![None; crops.len()];
        let mut misses: Vec<(usize, &str, &GrayBuffer, crate::beam_decoder_state::LineCacheKey)> =
            Vec::new();
        let mut hit_count = 0u64;

        for (i, &(lid, buf)) in crops.iter().enumerate() {
            let key = LruLineLogitCache::key_for_crop(buf, arch, seed);
            if let Some(cached) = c.get(&key) {
                results[i] = Some((lid.to_string(), cached.clone()));
                hit_count += 1;
            } else {
                misses.push((i, lid, buf, key));
            }
        }

        let computed: LsResult<Vec<(usize, String, Vec<Vec<f32>>, crate::beam_decoder_state::LineCacheKey)>> =
            misses
                .into_par_iter()
                .map(|(idx, lid, buf, key)| {
                    let logits = model.forward_line_logits(buf)?;
                    Ok((idx, lid.to_string(), logits, key))
                })
                .collect();

        let computed_vec = computed?;
        let computed_n = computed_vec.len();
        for (idx, lid, logits, key) in computed_vec {
            c.insert(key, logits.clone());
            results[idx] = Some((lid, logits));
        }

        let final_out: Vec<(String, Vec<Vec<f32>>)> = results.into_iter().flatten().collect();
        let total_frames = final_out.iter().map(|(_, l)| l.len()).sum();
        return Ok((
            final_out,
            BatchInferenceMetrics {
                total_lines: crops.len(),
                cache_hits: hit_count,
                computed_lines: computed_n,
                width_buckets_used: distinct_buckets.len(),
                total_frames_emitted: total_frames,
            },
        ));
    }

    let computed: LsResult<Vec<(String, Vec<Vec<f32>>)>> = crops
        .par_iter()
        .map(|&(lid, buf)| {
            let logits = model.forward_line_logits(buf)?;
            Ok((lid.to_string(), logits))
        })
        .collect();
    let final_out = computed?;
    let total_frames = final_out.iter().map(|(_, l)| l.len()).sum();
    Ok((
        final_out,
        BatchInferenceMetrics {
            total_lines: crops.len(),
            cache_hits: 0,
            computed_lines: crops.len(),
            width_buckets_used: distinct_buckets.len(),
            total_frames_emitted: total_frames,
        },
    ))
}

/// Summarize parameter signature for diagnostics APIs without allocating tensors.
pub fn describe_loaded_model(model: &LoadedModel) -> (ModelArchitecture, u64, f32, usize) {
    let total_params: usize = model.archive.tensors.values().map(|t| t.data.len()).sum();
    (
        model.architecture(),
        model.seed(),
        model.temperature(),
        total_params,
    )
}
