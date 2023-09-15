use ls_types::{ErrorCode, LineScribeError, LsResult, ModelArchitecture};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationSummary {
    pub layer_name: String,
    pub num_elements: usize,
    pub min_val: f32,
    pub max_val: f32,
    pub mean_abs: f32,
    pub has_non_finite: bool,
}

/// Inspect tensor slice for NaN/Inf numeric instability before decoding.
pub fn check_finite_activations(layer_name: &str, data: &[f32]) -> LsResult<ActivationSummary> {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum_abs = 0.0f64;
    let mut bad = false;

    for &v in data {
        if !v.is_finite() {
            bad = true;
            continue;
        }
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        sum_abs += v.abs() as f64;
    }

    if bad {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: format!("non-finite activation encountered in layer '{layer_name}'"),
        });
    }

    Ok(ActivationSummary {
        layer_name: layer_name.to_string(),
        num_elements: data.len(),
        min_val: if data.is_empty() { 0.0 } else { min_v },
        max_val: if data.is_empty() { 0.0 } else { max_v },
        mean_abs: if data.is_empty() {
            0.0
        } else {
            (sum_abs / (data.len() as f64)) as f32
        },
        has_non_finite: false,
    })
}

/// Estimate peak activation memory footprint in bytes for a given line width and architecture.
pub fn estimate_line_memory_bytes(arch: ModelArchitecture, width_px: u32, height_px: u32) -> u64 {
    let pixels = (width_px as u64) * (height_px as u64);
    let frames = (width_px as u64).div_ceil(4);
    match arch {
        ModelArchitecture::ConvBiGruCtc => pixels * 128 * 4 + frames * 256 * 4 * 4,
        ModelArchitecture::VitSeqCtc | ModelArchitecture::VitCrossAttn => {
            pixels * 96 * 4 + frames * frames * 4 * 4 + frames * 320 * 4
        }
    }
}
