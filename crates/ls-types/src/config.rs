use serde::{Deserialize, Serialize};

use crate::alphabet::ScriptCode;
use crate::error::{ErrorCode, LineScribeError, LsResult};

pub const CURRENT_CONFIG_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    ConvBiGruCtc,
    VitSeqCtc,
    VitCrossAttn,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceBounds {
    pub max_image_bytes: u64,
    pub max_image_width: u32,
    pub max_image_height: u32,
    pub max_batch_pages: usize,
    pub max_lines_per_page: usize,
    pub max_memory_mb: u64,
    pub max_runtime_seconds: u64,
    pub storage_cap_bytes: u64,
}

impl Default for ResourceBounds {
    fn default() -> Self {
        Self {
            max_image_bytes: 50_000_000,
            max_image_width: 8192,
            max_image_height: 8192,
            max_batch_pages: 500,
            max_lines_per_page: 256,
            max_memory_mb: 4096,
            max_runtime_seconds: 1800,
            storage_cap_bytes: 5_000_000_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineScribeConfig {
    pub config_version: u32,
    pub script: ScriptCode,
    pub architecture: ModelArchitecture,
    pub target_line_height: u32,
    pub beam_width: usize,
    pub use_lexicon: bool,
    pub protect_numerals_and_names: bool,
    pub quality_rejection_threshold: f32,
    pub uncertain_char_threshold: f32,
    pub round_trip_tolerance_px: f64,
    pub temperature: f32,
    pub bounds: ResourceBounds,
}

impl Default for LineScribeConfig {
    fn default() -> Self {
        Self {
            config_version: CURRENT_CONFIG_VERSION,
            script: ScriptCode::LatinEnglish,
            architecture: ModelArchitecture::ConvBiGruCtc,
            target_line_height: 48,
            beam_width: 8,
            use_lexicon: true,
            protect_numerals_and_names: true,
            quality_rejection_threshold: 0.42,
            uncertain_char_threshold: 0.72,
            round_trip_tolerance_px: 1.5,
            temperature: 1.0,
            bounds: ResourceBounds::default(),
        }
    }
}

impl LineScribeConfig {
    /// Validate configuration before mutating any state or starting processing.
    pub fn validate(&self) -> LsResult<()> {
        if self.config_version != CURRENT_CONFIG_VERSION {
            return Err(LineScribeError::invalid_config(format!(
                "unsupported config_version {}; expected {}",
                self.config_version, CURRENT_CONFIG_VERSION
            )));
        }
        if self.script != ScriptCode::LatinEnglish {
            return Err(LineScribeError::UnsupportedScript {
                code: ErrorCode::UnsupportedScript,
                script: format!("{:?}", self.script),
                message: "only English Latin handwriting is currently active; non-Latin scripts are gated pending independent corpus validation".to_string(),
            });
        }
        if self.target_line_height < 24 || self.target_line_height > 128 {
            return Err(LineScribeError::invalid_config(format!(
                "target_line_height {} out of bounds [24, 128]",
                self.target_line_height
            )));
        }
        if self.beam_width == 0 || self.beam_width > 64 {
            return Err(LineScribeError::invalid_config(format!(
                "beam_width {} out of bounds [1, 64]",
                self.beam_width
            )));
        }
        if !(0.0..=1.0).contains(&self.quality_rejection_threshold) {
            return Err(LineScribeError::invalid_config(
                "quality_rejection_threshold must be in [0.0, 1.0]",
            ));
        }
        if !(0.0..=1.0).contains(&self.uncertain_char_threshold) {
            return Err(LineScribeError::invalid_config(
                "uncertain_char_threshold must be in [0.0, 1.0]",
            ));
        }
        if !self.round_trip_tolerance_px.is_finite() || self.round_trip_tolerance_px <= 0.0 {
            return Err(LineScribeError::invalid_config(
                "round_trip_tolerance_px must be positive and finite",
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.05 || self.temperature > 10.0 {
            return Err(LineScribeError::invalid_config(
                "temperature must be in (0.05, 10.0]",
            ));
        }
        if self.bounds.max_image_width == 0 || self.bounds.max_image_height == 0 {
            return Err(LineScribeError::invalid_config(
                "max image dimensions must be positive",
            ));
        }
        if self.bounds.storage_cap_bytes > 5_000_000_000 {
            return Err(LineScribeError::invalid_config(
                "storage_cap_bytes cannot exceed 5,000,000,000 bytes",
            ));
        }
        Ok(())
    }
}
