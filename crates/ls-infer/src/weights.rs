use std::collections::HashMap;
use std::path::Path;

use ls_types::{ErrorCode, LineScribeError, LsResult, ModelArchitecture, ALPHABET_CHARS};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct TensorIndexEntry {
    name: String,
    shape: Vec<usize>,
    offset_bytes: usize,
    len_bytes: usize,
}

#[derive(Debug, Deserialize)]
struct WeightsHeader {
    format: String,
    architecture: String,
    seed: u64,
    temperature: f32,
    alphabet: String,
    vocab_size: usize,
    tensor_blob_sha256: String,
    tensors: Vec<TensorIndexEntry>,
    #[serde(default)]
    metadata: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct WeightArchive {
    pub architecture: ModelArchitecture,
    pub seed: u64,
    pub temperature: f32,
    pub vocab_size: usize,
    pub file_sha256: String,
    pub metadata: serde_json::Value,
    pub tensors: HashMap<String, TensorData>,
}

impl WeightArchive {
    pub fn load_from_path(path: &Path) -> LsResult<Self> {
        if !path.exists() {
            return Err(LineScribeError::ModelNotFound {
                code: ErrorCode::ModelNotFound,
                message: format!("weights file not found: {}", path.display()),
            });
        }
        let bytes = std::fs::read(path)?;
        if bytes.len() < 16 || &bytes[..8] != b"LSWT0001" {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!("invalid LSWT0001 magic header in {}", path.display()),
            });
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = 12 + header_len;
        if header_end > bytes.len() {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: "truncated LSWT0001 header".into(),
            });
        }
        let header: WeightsHeader = serde_json::from_slice(&bytes[12..header_end])?;
        if header.format != "LSWT0001" {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!("unsupported weights format '{}'", header.format),
            });
        }
        if header.alphabet != ALPHABET_CHARS {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: "weights alphabet mismatch with ls-types canonical alphabet".into(),
            });
        }

        let blob = &bytes[header_end..];
        let mut blob_hasher = Sha256::new();
        blob_hasher.update(blob);
        let actual_blob_sha = format!("{:x}", blob_hasher.finalize());
        if actual_blob_sha != header.tensor_blob_sha256 {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!(
                    "tensor blob checksum mismatch: expected {}, got {}",
                    header.tensor_blob_sha256, actual_blob_sha
                ),
            });
        }

        let mut file_hasher = Sha256::new();
        file_hasher.update(&bytes);
        let file_sha256 = format!("{:x}", file_hasher.finalize());

        let architecture = match header.architecture.as_str() {
            "conv_bi_gru_ctc" => ModelArchitecture::ConvBiGruCtc,
            "vit_seq_ctc" => ModelArchitecture::VitSeqCtc,
            "vit_cross_attn" => ModelArchitecture::VitCrossAttn,
            other => {
                return Err(LineScribeError::ModelNotFound {
                    code: ErrorCode::ModelNotFound,
                    message: format!("unknown architecture '{other}'"),
                });
            }
        };

        let mut tensors = HashMap::new();
        for entry in header.tensors {
            let end = entry.offset_bytes + entry.len_bytes;
            if end > blob.len() || entry.len_bytes % 4 != 0 {
                return Err(LineScribeError::StorageCorruption {
                    code: ErrorCode::StorageCorruption,
                    message: format!("corrupt tensor slice for '{}'", entry.name),
                });
            }
            let slice = &blob[entry.offset_bytes..end];
            let mut data = Vec::with_capacity(entry.len_bytes / 4);
            for chunk in slice.chunks_exact(4) {
                data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let expected_elems: usize = entry.shape.iter().product();
            if data.len() != expected_elems {
                return Err(LineScribeError::StorageCorruption {
                    code: ErrorCode::StorageCorruption,
                    message: format!(
                        "tensor '{}' element count {} != product({:?})",
                        entry.name,
                        data.len(),
                        entry.shape
                    ),
                });
            }
            tensors.insert(
                entry.name,
                TensorData {
                    shape: entry.shape,
                    data,
                },
            );
        }

        Ok(Self {
            architecture,
            seed: header.seed,
            temperature: header.temperature,
            vocab_size: header.vocab_size,
            file_sha256,
            metadata: header.metadata,
            tensors,
        })
    }

    pub fn tensor(&self, name: &str) -> LsResult<&TensorData> {
        self.tensors.get(name).ok_or_else(|| LineScribeError::ModelNotFound {
            code: ErrorCode::ModelNotFound,
            message: format!("missing tensor '{name}' in weight archive"),
        })
    }
}
