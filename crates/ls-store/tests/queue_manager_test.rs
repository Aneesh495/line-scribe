use ls_store::*;
use ls_types::WorklistStatus;

#[test]
fn persistent_queue_coordinator_prioritizes_retries_and_resumes() {
    let mut q = PersistentQueueCoordinator::default();
    assert!(q.enqueue("p-low", "low.png", 1, 2));
    assert!(q.enqueue("p-high", "high.png", 10, 2));

    let j1 = q.pop_next_ready().unwrap();
    assert_eq!(j1.page_id, "p-high");
    let st = q.mark_failed("p-high", "transient decode err", 12);
    assert_eq!(st, WorklistStatus::Interrupted);

    // Retry re-enqueued with same high priority
    let j2 = q.pop_next_ready().unwrap();
    assert_eq!(j2.page_id, "p-high");
    q.mark_stage_succeeded("p-high", WorklistStatus::Reviewed, 45);

    let j3 = q.pop_next_ready().unwrap();
    assert_eq!(j3.page_id, "p-low");
    q.mark_stage_succeeded("p-low", WorklistStatus::Recognized, 30);

    let sum = q.summary();
    assert_eq!(sum.completed_count, 2);
    assert_eq!(sum.dead_letter_count, 0);
}
