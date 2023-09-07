use serde::{Deserialize, Serialize};

use crate::alphabet::{default_script_gates, ScriptCode, ScriptGatePolicy, ScriptGateStatus};
use crate::config::{LineScribeConfig, CURRENT_CONFIG_VERSION};
use crate::error::{ErrorCode, LineScribeError, LsResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityDescriptor {
    pub schema_version: u32,
    pub product: String,
    pub active_scripts: Vec<ScriptCode>,
    pub gated_scripts: Vec<ScriptGatePolicy>,
    pub supported_exports: Vec<String>,
    pub supported_architectures: Vec<String>,
    pub max_storage_bytes: u64,
}

impl CapabilityDescriptor {
    pub fn current() -> Self {
        let gates = default_script_gates();
        let active_scripts = gates
            .iter()
            .filter(|g| g.status == ScriptGateStatus::Active)
            .map(|g| g.script.clone())
            .collect();
        Self {
            schema_version: CURRENT_CONFIG_VERSION,
            product: "line-scribe".into(),
            active_scripts,
            gated_scripts: gates,
            supported_exports: vec![
                "plain_text".into(),
                "alto_v4_xml".into(),
                "searchable_pdf_1_4".into(),
                "hocr_xhtml".into(),
                "page_xml_2019".into(),
                "tei_p5_xml".into(),
                "svg_geometry".into(),
            ],
            supported_architectures: vec![
                "conv_bi_gru_ctc".into(),
                "vit_seq_ctc".into(),
                "vit_cross_attn".into(),
            ],
            max_storage_bytes: 5_000_000_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionedEnvelope<T> {
    pub schema_version: u32,
    pub kind: String,
    pub payload: T,
}

impl<T> VersionedEnvelope<T> {
    pub fn new(kind: impl Into<String>, payload: T) -> Self {
        Self {
            schema_version: CURRENT_CONFIG_VERSION,
            kind: kind.into(),
            payload,
        }
    }

    pub fn validate_version(&self) -> LsResult<()> {
        if self.schema_version != CURRENT_CONFIG_VERSION {
            return Err(LineScribeError::InvalidConfig {
                code: ErrorCode::InvalidConfig,
                message: format!(
                    "envelope '{}' schema_version {} != supported {}",
                    self.kind, self.schema_version, CURRENT_CONFIG_VERSION
                ),
            });
        }
        Ok(())
    }
}

/// Validate that a serialized JSON configuration matches the active schema version
/// and passes all domain bounds before mutating workbench state.
pub fn parse_and_validate_config_json(raw: &str) -> LsResult<LineScribeConfig> {
    let cfg: LineScribeConfig = serde_json::from_str(raw)?;
    cfg.validate()?;
    Ok(cfg)
}
