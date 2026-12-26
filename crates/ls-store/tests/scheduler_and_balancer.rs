use ls_store::*;
use ls_types::*;

#[test]
fn scheduler_retries_and_stratum_balancer_work() {
    let mut sched = BatchScheduler::new("b-test");
    sched.enqueue(ScheduledPageJob {
        page_id: "p-low".into(),
        source_path: "a.png".into(),
        priority: 1,
        attempts: 0,
        max_attempts: 2,
        status: WorklistStatus::Pending,
        last_error: None,
    });
    sched.enqueue(ScheduledPageJob {
        page_id: "p-high".into(),
        source_path: "b.png".into(),
        priority: 10,
        attempts: 0,
        max_attempts: 2,
        status: WorklistStatus::Pending,
        last_error: None,
    });
    let first = sched.next_job().unwrap();
    assert_eq!(first.page_id, "p-high");
    sched.mark_failed_or_retry(first, "transient io".into());
    let second = sched.next_job().unwrap();
    assert_eq!(second.page_id, "p-low");
    sched.mark_completed(second, WorklistStatus::Recognized);
    assert!(sched.progress_fraction() > 0.4);

    let recs = vec![
        ActiveLearningRecord {
            sample_id: "s1".into(),
            consented: true,
            page_id: "p1".into(),
            line_id: "l1".into(),
            word_id: None,
            writer_id: "w1".into(),
            document_id: "d1".into(),
            template_id: "t1".into(),
            preprocessing_spec: "v1".into(),
            recognized_text: "a".into(),
            corrected_text: "b".into(),
            image_crop_sha256: "h1".into(),
            split_tag: "al".into(),
        },
        ActiveLearningRecord {
            sample_id: "s2".into(),
            consented: true,
            page_id: "p2".into(),
            line_id: "l1".into(),
            word_id: None,
            writer_id: "w1".into(),
            document_id: "d2".into(),
            template_id: "t2".into(),
            preprocessing_spec: "v1".into(),
            recognized_text: "c".into(),
            corrected_text: "d".into(),
            image_crop_sha256: "h2".into(),
            split_tag: "al".into(),
        },
    ];
    let (bal, sum) = balance_active_learning_strata(&recs, 1, None).unwrap();
    assert_eq!(bal.len(), 1);
    assert_eq!(sum.writers_covered, 1);
}
