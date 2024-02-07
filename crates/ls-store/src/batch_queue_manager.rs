use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;

use ls_types::WorklistStatus;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedPageJob {
    pub page_id: String,
    pub source_filename: String,
    pub priority: u8,
    pub attempts: u32,
    pub max_attempts: u32,
    pub stage: WorklistStatus,
    pub elapsed_ms: Vec<u64>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueTelemetrySummary {
    pub pending_count: usize,
    pub completed_count: usize,
    pub dead_letter_count: usize,
    pub mean_elapsed_ms: f64,
    pub p95_elapsed_ms: u64,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct HeapTask {
    priority: u8,
    attempts: u32,
    page_id: String,
}

impl Ord for HeapTask {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.attempts.cmp(&self.attempts))
            .then_with(|| other.page_id.cmp(&self.page_id))
    }
}

impl PartialOrd for HeapTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Priority-scheduled persistent worklist queue with bounded retries, dead-letter isolation,
/// crash-recovery stage resumption, and execution-time percentile tracking.
#[derive(Debug, Default)]
pub struct PersistentQueueCoordinator {
    jobs: HashMap<String, QueuedPageJob>,
    ready_heap: BinaryHeap<HeapTask>,
}

impl PersistentQueueCoordinator {
    pub fn enqueue(&mut self, page_id: &str, filename: &str, priority: u8, max_attempts: u32) -> bool {
        if self.jobs.contains_key(page_id) {
            return false;
        }
        let job = QueuedPageJob {
            page_id: page_id.to_string(),
            source_filename: filename.to_string(),
            priority,
            attempts: 0,
            max_attempts: max_attempts.max(1),
            stage: WorklistStatus::Pending,
            elapsed_ms: Vec::new(),
            last_error: None,
        };
        self.jobs.insert(page_id.to_string(), job);
        self.ready_heap.push(HeapTask {
            priority,
            attempts: 0,
            page_id: page_id.to_string(),
        });
        true
    }

    /// Pop the next ready job (`Pending` or `Interrupted`) in priority order.
    pub fn pop_next_ready(&mut self) -> Option<QueuedPageJob> {
        while let Some(task) = self.ready_heap.pop() {
            if let Some(job) = self.jobs.get_mut(&task.page_id) {
                if matches!(job.stage, WorklistStatus::Pending | WorklistStatus::Interrupted)
                    && job.attempts < job.max_attempts
                {
                    job.attempts += 1;
                    return Some(job.clone());
                }
            }
        }
        None
    }

    pub fn mark_stage_succeeded(&mut self, page_id: &str, stage: WorklistStatus, duration_ms: u64) {
        if let Some(job) = self.jobs.get_mut(page_id) {
            job.stage = stage;
            job.elapsed_ms.push(duration_ms);
            job.last_error = None;
        }
    }

    /// Record an execution failure and re-enqueue immediately if attempts remain; otherwise move to `Failed` dead-letter.
    pub fn mark_failed(&mut self, page_id: &str, err: &str, duration_ms: u64) -> WorklistStatus {
        if let Some(job) = self.jobs.get_mut(page_id) {
            job.elapsed_ms.push(duration_ms);
            job.last_error = Some(err.to_string());
            if job.attempts < job.max_attempts {
                job.stage = WorklistStatus::Interrupted;
                self.ready_heap.push(HeapTask {
                    priority: job.priority,
                    attempts: job.attempts,
                    page_id: job.page_id.clone(),
                });
            } else {
                job.stage = WorklistStatus::Failed;
            }
            job.stage
        } else {
            WorklistStatus::Failed
        }
    }

    /// Resume interrupted or pending jobs cleanly after process restart without touching finished ones.
    pub fn requeue_interrupted(&mut self) -> usize {
        let mut count = 0usize;
        for job in self.jobs.values_mut() {
            if matches!(job.stage, WorklistStatus::Pending | WorklistStatus::Interrupted)
                && job.attempts < job.max_attempts
            {
                self.ready_heap.push(HeapTask {
                    priority: job.priority,
                    attempts: job.attempts,
                    page_id: job.page_id.clone(),
                });
                count += 1;
            }
        }
        count
    }

    pub fn summary(&self) -> QueueTelemetrySummary {
        let mut pending = 0usize;
        let mut completed = 0usize;
        let mut dead = 0usize;
        let mut all_ms = Vec::new();

        for j in self.jobs.values() {
            for &ms in &j.elapsed_ms {
                all_ms.push(ms);
            }
            match j.stage {
                WorklistStatus::Pending | WorklistStatus::Interrupted | WorklistStatus::Preprocessed | WorklistStatus::Segmented => pending += 1,
                WorklistStatus::Recognized | WorklistStatus::Reviewed | WorklistStatus::Exported => completed += 1,
                WorklistStatus::Failed => dead += 1,
            }
        }

        all_ms.sort_unstable();
        let mean_ms = if all_ms.is_empty() {
            0.0
        } else {
            (all_ms.iter().sum::<u64>() as f64) / (all_ms.len() as f64)
        };
        let p95 = if all_ms.is_empty() {
            0
        } else {
            all_ms[((all_ms.len() * 95) / 100).min(all_ms.len() - 1)]
        };

        QueueTelemetrySummary {
            pending_count: pending,
            completed_count: completed,
            dead_letter_count: dead,
            mean_elapsed_ms: mean_ms,
            p95_elapsed_ms: p95,
        }
    }
}
