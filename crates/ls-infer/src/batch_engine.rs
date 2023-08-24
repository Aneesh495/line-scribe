use std::time::Instant;

use ls_geom::GrayBuffer;
use ls_types::{ErrorCode, LineScribeError, LsResult, ResourceBounds};
use rayon::prelude::*;

use crate::runner::LoadedModel;

#[derive(Debug, Clone)]
pub struct BatchInferSummary {
    pub lines_processed: usize,
    pub total_frames: usize,
    pub elapsed_ms: f64,
    pub lines_per_second: f64,
}

/// Run parallel bounded-memory inference over a batch of normalized line crops.
/// Enforces ResourceBounds before allocating frame buffers.
pub fn infer_lines_parallel(
    model: &LoadedModel,
    crops: &[GrayBuffer],
    bounds: &ResourceBounds,
) -> LsResult<(Vec<Vec<Vec<f32>>>, BatchInferSummary)> {
    if crops.len() > bounds.max_lines_per_page * bounds.max_batch_pages {
        return Err(LineScribeError::ResourceBoundExceeded {
            code: ErrorCode::ResourceBoundExceeded,
            resource: "batch_lines".into(),
            observed: crops.len() as u64,
            limit: (bounds.max_lines_per_page * bounds.max_batch_pages) as u64,
        });
    }

    let t0 = Instant::now();
    let results: LsResult<Vec<Vec<Vec<f32>>>> = crops
        .par_iter()
        .map(|crop| model.forward_line_logits(crop))
        .collect();
    let logits = results?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_frames: usize = logits.iter().map(|l| l.len()).sum();
    let lps = if elapsed_ms > 1e-6 {
        (crops.len() as f64) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };

    Ok((
        logits,
        BatchInferSummary {
            lines_processed: crops.len(),
            total_frames,
            elapsed_ms,
            lines_per_second: lps,
        },
    ))
}
