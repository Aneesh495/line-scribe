use std::time::Instant;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTiming {
    pub stage: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PipelineProfile {
    pub page_id: String,
    pub stages: Vec<StageTiming>,
    pub total_ms: f64,
    pub host_os: String,
    pub host_arch: String,
}

impl PipelineProfile {
    pub fn new(page_id: impl Into<String>) -> Self {
        Self {
            page_id: page_id.into(),
            stages: Vec::new(),
            total_ms: 0.0,
            host_os: std::env::consts::OS.to_string(),
            host_arch: std::env::consts::ARCH.to_string(),
        }
    }

    pub fn measure<T, F: FnOnce() -> T>(&mut self, stage: &str, f: F) -> T {
        let t0 = Instant::now();
        let out = f();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.total_ms += ms;
        self.stages.push(StageTiming {
            stage: stage.to_string(),
            elapsed_ms: ms,
        });
        out
    }
}
