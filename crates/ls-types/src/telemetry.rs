use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryAndStorageLedger {
    pub project_bytes_used: u64,
    pub project_cap_bytes: u64,
    pub peak_rss_mb: f64,
    pub max_memory_mb: u64,
    pub active_temp_files: usize,
}

impl MemoryAndStorageLedger {
    pub fn within_bounds(&self) -> bool {
        self.project_bytes_used <= self.project_cap_bytes
            && self.peak_rss_mb <= (self.max_memory_mb as f64)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageObservabilityMetric {
    pub stage_name: String,
    pub items_processed: usize,
    pub wall_ms: f64,
    pub error_count: usize,
    pub degraded_mode_active: bool,
    pub degraded_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageObservabilitySnapshot {
    pub page_id: String,
    pub stages: Vec<StageObservabilityMetric>,
    pub total_wall_ms: f64,
    pub ledger: MemoryAndStorageLedger,
}
