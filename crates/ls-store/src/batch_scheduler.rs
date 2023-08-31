use std::collections::VecDeque;

use ls_types::WorklistStatus;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledPageJob {
    pub page_id: String,
    pub source_path: String,
    pub priority: u8,
    pub attempts: u32,
    pub max_attempts: u32,
    pub status: WorklistStatus,
    pub last_error: Option<String>,
}

/// Bounded priority-queued batch worklist scheduler supporting interruption,
/// retry budgets, and checkpointed resumption.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchScheduler {
    pub batch_id: String,
    pub queue: VecDeque<ScheduledPageJob>,
    pub completed: Vec<ScheduledPageJob>,
    pub failed: Vec<ScheduledPageJob>,
}

impl BatchScheduler {
    pub fn new(batch_id: impl Into<String>) -> Self {
        Self {
            batch_id: batch_id.into(),
            queue: VecDeque::new(),
            completed: Vec::new(),
            failed: Vec::new(),
        }
    }

    pub fn enqueue(&mut self, job: ScheduledPageJob) {
        if matches!(
            job.status,
            WorklistStatus::Recognized | WorklistStatus::Reviewed | WorklistStatus::Exported
        ) {
            self.completed.push(job);
            return;
        }
        // Insert high priority earlier
        let pos = self
            .queue
            .iter()
            .position(|existing| existing.priority < job.priority)
            .unwrap_or(self.queue.len());
        self.queue.insert(pos, job);
    }

    pub fn next_job(&mut self) -> Option<ScheduledPageJob> {
        self.queue.pop_front()
    }

    pub fn mark_completed(&mut self, mut job: ScheduledPageJob, status: WorklistStatus) {
        job.status = status;
        job.last_error = None;
        self.completed.push(job);
    }

    pub fn mark_failed_or_retry(&mut self, mut job: ScheduledPageJob, err: String) {
        job.attempts += 1;
        job.last_error = Some(err);
        if job.attempts < job.max_attempts {
            job.status = WorklistStatus::Interrupted;
            self.queue.push_back(job);
        } else {
            job.status = WorklistStatus::Failed;
            self.failed.push(job);
        }
    }

    pub fn progress_fraction(&self) -> f64 {
        let total = self.queue.len() + self.completed.len() + self.failed.len();
        if total == 0 {
            1.0
        } else {
            (self.completed.len() as f64) / (total as f64)
        }
    }
}
