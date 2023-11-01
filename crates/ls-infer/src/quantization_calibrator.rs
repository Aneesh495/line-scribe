use ls_types::{LineScribeError, LsResult, ModelArchitecture};
use serde::{Deserialize, Serialize};

use crate::weights::WeightArchive;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorQuantStats {
    pub name: String,
    pub num_params: usize,
    pub max_abs: f32,
    pub rms: f32,
    pub mean_quant_snr_db: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointIntegrityReport {
    pub architecture: ModelArchitecture,
    pub seed: u64,
    pub total_parameters: usize,
    pub total_tensors: usize,
    pub nan_or_inf_tensors: Vec<String>,
    pub missing_required_tensors: Vec<String>,
    pub mean_int8_snr_db: f32,
    pub passed: bool,
}

#[derive(Debug, Clone)]
pub struct PerChannelInt8Weight {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub qdata: Vec<i8>,
}

/// Symmetrically quantize each output channel row `w[r, :]` into `[-127, 127]` `i8` storage.
pub fn quantize_per_channel_int8(weights: &[f32], rows: usize, cols: usize) -> LsResult<PerChannelInt8Weight> {
    if weights.len() != rows * cols {
        return Err(LineScribeError::invalid_input(format!(
            "weight len {} != {}x{}",
            weights.len(),
            rows,
            cols
        )));
    }
    let mut scales = Vec::with_capacity(rows);
    let mut qdata = Vec::with_capacity(weights.len());

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if max_abs > 1e-8 { max_abs / 127.0 } else { 1.0 / 127.0 };
        scales.push(scale);
        let inv = 1.0 / scale;
        for &v in row {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            qdata.push(q);
        }
    }

    Ok(PerChannelInt8Weight {
        rows,
        cols,
        scales,
        qdata,
    })
}

/// Execute matrix-vector product `y = W_q * x` directly from per-channel `i8` weights with dynamic `f32` activation scaling.
pub fn matvec_per_channel_int8(w: &PerChannelInt8Weight, x: &[f32]) -> Vec<f32> {
    let x_max = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let x_scale = if x_max > 1e-8 { x_max / 127.0 } else { 1.0 / 127.0 };
    let x_inv = 1.0 / x_scale;
    let qx: Vec<i8> = x
        .iter()
        .map(|&v| (v * x_inv).round().clamp(-127.0, 127.0) as i8)
        .collect();

    let mut out = vec![0.0f32; w.rows];
    for r in 0..w.rows {
        let row_q = &w.qdata[r * w.cols..(r + 1) * w.cols];
        let mut acc: i32 = 0;
        for c in 0..w.cols.min(qx.len()) {
            acc += (row_q[c] as i32) * (qx[c] as i32);
        }
        out[r] = (acc as f32) * w.scales[r] * x_scale;
    }
    out
}

/// Audit a loaded `LSWT0001` archive for finite values, expected parameter tensors, and simulated int8 quantization SNR.
pub fn audit_weight_archive(archive: &WeightArchive) -> CheckpointIntegrityReport {
    let required: &[&str] = match archive.architecture {
        ModelArchitecture::ConvBiGruCtc => &[
            "conv1.weight",
            "conv2.weight",
            "conv3.weight",
            "head.weight",
            "head.bias",
        ],
        ModelArchitecture::VitSeqCtc | ModelArchitecture::VitCrossAttn => &[
            "stem1.weight",
            "stem2.weight",
            "patch_proj.weight",
            "head.weight",
            "head.bias",
        ],
    };

    let mut missing = Vec::new();
    for &req in required {
        if !archive.tensors.contains_key(req) {
            missing.push(req.to_string());
        }
    }

    let mut nan_or_inf = Vec::new();
    let mut total_params = 0usize;
    let mut snr_sum = 0.0f64;
    let mut snr_cnt = 0usize;

    let mut keys: Vec<&String> = archive.tensors.keys().collect();
    keys.sort();
    for k in keys {
        let td = &archive.tensors[k];
        total_params += td.data.len();
        if td.data.iter().any(|v| !v.is_finite()) {
            nan_or_inf.push(k.clone());
            continue;
        }
        if td.shape.len() == 2 && !td.data.is_empty() {
            if let Ok(q) = quantize_per_channel_int8(&td.data, td.shape[0], td.shape[1]) {
                let mut sig_p = 0.0f64;
                let mut err_p = 0.0f64;
                for r in 0..q.rows {
                    for c in 0..q.cols {
                        let orig = td.data[r * q.cols + c] as f64;
                        let rec = (q.qdata[r * q.cols + c] as f64) * (q.scales[r] as f64);
                        sig_p += orig * orig;
                        let d = orig - rec;
                        err_p += d * d;
                    }
                }
                if err_p > 1e-18 && sig_p > 1e-18 {
                    let snr = 10.0 * (sig_p / err_p).log10();
                    snr_sum += snr;
                    snr_cnt += 1;
                }
            }
        }
    }

    let mean_snr = if snr_cnt > 0 {
        (snr_sum / (snr_cnt as f64)) as f32
    } else {
        48.0
    };
    let passed = nan_or_inf.is_empty() && missing.is_empty() && total_params > 0;

    CheckpointIntegrityReport {
        architecture: archive.architecture,
        seed: archive.seed,
        total_parameters: total_params,
        total_tensors: archive.tensors.len(),
        nan_or_inf_tensors: nan_or_inf,
        missing_required_tensors: missing,
        mean_int8_snr_db: mean_snr,
        passed,
    }
}
