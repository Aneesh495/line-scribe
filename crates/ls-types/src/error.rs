use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Machine-readable error categories for CLI, HTTP API, and evidence bundles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidConfig,
    UnsupportedScript,
    InvalidInput,
    CoordinateRoundTripViolation,
    QualityRejected,
    RevisionInvariantViolation,
    LeakageDetected,
    StorageCorruption,
    DuplicateInput,
    ResourceBoundExceeded,
    ModelNotFound,
    VerificationFailed,
    IoError,
}

/// Typed domain error returned across all Line Scribe crates.
#[derive(Debug, Error)]
pub enum LineScribeError {
    #[error("[{code:?}] invalid configuration: {message}")]
    InvalidConfig { code: ErrorCode, message: String },

    #[error("[{code:?}] unsupported script '{script}': {message}")]
    UnsupportedScript {
        code: ErrorCode,
        script: String,
        message: String,
    },

    #[error("[{code:?}] invalid input: {message}")]
    InvalidInput { code: ErrorCode, message: String },

    #[error("[{code:?}] coordinate round-trip error {error_px:.4} px exceeds tolerance {tolerance_px:.4} px at ({x:.2}, {y:.2})")]
    CoordinateRoundTripViolation {
        code: ErrorCode,
        x: f64,
        y: f64,
        error_px: f64,
        tolerance_px: f64,
    },

    #[error("[{code:?}] quality rejected for line '{line_id}': score={score:.4} < threshold={threshold:.4} ({reason})")]
    QualityRejected {
        code: ErrorCode,
        line_id: String,
        score: f32,
        threshold: f32,
        reason: String,
    },

    #[error("[{code:?}] revision invariant violation: {message}")]
    RevisionInvariantViolation { code: ErrorCode, message: String },

    #[error("[{code:?}] dataset split leakage detected: {message}")]
    LeakageDetected { code: ErrorCode, message: String },

    #[error("[{code:?}] storage corruption or checksum mismatch: {message}")]
    StorageCorruption { code: ErrorCode, message: String },

    #[error("[{code:?}] duplicate input detected (sha256={sha256}): {message}")]
    DuplicateInput {
        code: ErrorCode,
        sha256: String,
        message: String,
    },

    #[error("[{code:?}] resource bound exceeded ({resource}: {observed} > {limit})")]
    ResourceBoundExceeded {
        code: ErrorCode,
        resource: String,
        observed: u64,
        limit: u64,
    },

    #[error("[{code:?}] model artifact missing or incompatible: {message}")]
    ModelNotFound { code: ErrorCode, message: String },

    #[error("[{code:?}] verification failed: {message}")]
    VerificationFailed { code: ErrorCode, message: String },

    #[error("[{code:?}] io error: {message}")]
    Io { code: ErrorCode, message: String },
}

impl LineScribeError {
    pub fn code(&self) -> ErrorCode {
        match self {
            Self::InvalidConfig { code, .. }
            | Self::UnsupportedScript { code, .. }
            | Self::InvalidInput { code, .. }
            | Self::CoordinateRoundTripViolation { code, .. }
            | Self::QualityRejected { code, .. }
            | Self::RevisionInvariantViolation { code, .. }
            | Self::LeakageDetected { code, .. }
            | Self::StorageCorruption { code, .. }
            | Self::DuplicateInput { code, .. }
            | Self::ResourceBoundExceeded { code, .. }
            | Self::ModelNotFound { code, .. }
            | Self::VerificationFailed { code, .. }
            | Self::Io { code, .. } => *code,
        }
    }

    pub fn invalid_config(msg: impl Into<String>) -> Self {
        Self::InvalidConfig {
            code: ErrorCode::InvalidConfig,
            message: msg.into(),
        }
    }

    pub fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput {
            code: ErrorCode::InvalidInput,
            message: msg.into(),
        }
    }

    pub fn revision_violation(msg: impl Into<String>) -> Self {
        Self::RevisionInvariantViolation {
            code: ErrorCode::RevisionInvariantViolation,
            message: msg.into(),
        }
    }

    pub fn leakage(msg: impl Into<String>) -> Self {
        Self::LeakageDetected {
            code: ErrorCode::LeakageDetected,
            message: msg.into(),
        }
    }

    pub fn verification(msg: impl Into<String>) -> Self {
        Self::VerificationFailed {
            code: ErrorCode::VerificationFailed,
            message: msg.into(),
        }
    }

    pub fn http_status(&self) -> u16 {
        match self.code() {
            ErrorCode::InvalidConfig
            | ErrorCode::UnsupportedScript
            | ErrorCode::InvalidInput
            | ErrorCode::RevisionInvariantViolation
            | ErrorCode::LeakageDetected => 400,
            ErrorCode::DuplicateInput => 409,
            ErrorCode::ModelNotFound => 404,
            ErrorCode::ResourceBoundExceeded => 413,
            ErrorCode::QualityRejected | ErrorCode::VerificationFailed => 422,
            ErrorCode::CoordinateRoundTripViolation | ErrorCode::StorageCorruption | ErrorCode::IoError => 500,
        }
    }
}

impl From<std::io::Error> for LineScribeError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            code: ErrorCode::IoError,
            message: err.to_string(),
        }
    }
}

impl From<serde_json::Error> for LineScribeError {
    fn from(err: serde_json::Error) -> Self {
        Self::InvalidInput {
            code: ErrorCode::InvalidInput,
            message: err.to_string(),
        }
    }
}

pub type LsResult<T> = Result<T, LineScribeError>;
