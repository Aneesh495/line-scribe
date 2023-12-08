use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ErrorCode, LineScribeError, LsResult};

pub const WIRE_FRAME_MAGIC: &[u8; 4] = b"LSWF";
pub const CURRENT_WIRE_VERSION: u16 = 2;

/// Self-verifying binary wire envelope for crash-safe snapshots, IPC payloads, and corpus shards.
/// Layout: `LSWF (4B) | version u16 LE (2B) | flags u16 LE (2B) | payload_len u32 LE (4B) | sha256 (32B) | payload JSON`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireFrameSummary {
    pub version: u16,
    pub flags: u16,
    pub payload_bytes: usize,
    pub payload_sha256: String,
    pub schema_tag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionedPayload<T> {
    pub schema_tag: String,
    pub schema_version: u16,
    pub data: T,
}

/// Encode any serializable struct into a SHA-256 checksummed binary wire frame.
pub fn encode_wire_frame<T: Serialize>(schema_tag: &str, value: &T) -> LsResult<Vec<u8>> {
    let wrapped = VersionedPayload {
        schema_tag: schema_tag.to_string(),
        schema_version: CURRENT_WIRE_VERSION,
        data: value,
    };
    let payload = serde_json::to_vec(&wrapped)?;
    let digest: [u8; 32] = Sha256::digest(&payload).into();

    let mut out = Vec::with_capacity(4 + 2 + 2 + 4 + 32 + payload.len());
    out.extend_from_slice(WIRE_FRAME_MAGIC);
    out.extend_from_slice(&CURRENT_WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decode and cryptographically verify a `LSWF` wire frame back into `(WireFrameSummary, T)`.
pub fn decode_wire_frame<T: DeserializeOwned>(
    bytes: &[u8],
    expected_schema: Option<&str>,
) -> LsResult<(WireFrameSummary, T)> {
    const HEADER_LEN: usize = 44;
    if bytes.len() < HEADER_LEN {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: format!("truncated LSWF frame ({} < {HEADER_LEN} bytes)", bytes.len()),
        });
    }
    if &bytes[0..4] != WIRE_FRAME_MAGIC {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: "invalid wire frame magic bytes".into(),
        });
    }

    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if version == 0 || version > CURRENT_WIRE_VERSION {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: format!("unsupported wire version {version}"),
        });
    }
    if bytes.len() != HEADER_LEN + len {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: format!("wire payload length mismatch: expected {len}, got {}", bytes.len() - HEADER_LEN),
        });
    }

    let payload = &bytes[HEADER_LEN..];
    let computed: [u8; 32] = Sha256::digest(payload).into();
    if computed != bytes[12..44] {
        return Err(LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: "wire frame SHA-256 digest mismatch (corruption or tampering)".into(),
        });
    }

    let parsed: VersionedPayload<T> = serde_json::from_slice(payload)?;
    if let Some(exp) = expected_schema {
        if parsed.schema_tag != exp {
            return Err(LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!("schema tag mismatch: expected '{exp}', got '{}'", parsed.schema_tag),
            });
        }
    }

    let sha_hex = computed.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let summary = WireFrameSummary {
        version,
        flags,
        payload_bytes: len,
        payload_sha256: sha_hex,
        schema_tag: parsed.schema_tag,
    };
    Ok((summary, parsed.data))
}

/// Serialize a slice of records into canonical deterministic NDJSON / JSONL bytes.
pub fn encode_jsonl_records<T: Serialize>(items: &[T]) -> LsResult<Vec<u8>> {
    let mut out = String::new();
    for it in items {
        out.push_str(&serde_json::to_string(it)?);
        out.push('\n');
    }
    Ok(out.into_bytes())
}

/// Parse non-empty JSONL lines into `Vec<T>`, failing with line number context on malformed input.
pub fn decode_jsonl_records<T: DeserializeOwned>(raw: &str) -> LsResult<Vec<T>> {
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: T = serde_json::from_str(trimmed).map_err(|e| {
            LineScribeError::invalid_input(format!("JSONL line {} parse failed: {e}", idx + 1))
        })?;
        items.push(val);
    }
    Ok(items)
}
