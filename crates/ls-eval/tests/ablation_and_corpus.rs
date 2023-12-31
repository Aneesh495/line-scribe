use ls_eval::*;
use ls_geom::GrayBuffer;
use ls_types::LineScribeConfig;

#[test]
fn paired_lexicon_ablation_and_corpus_matrix_work() {
    let cfg = LineScribeConfig::default();
    let crop = GrayBuffer::new(160, 48, 0.95);
    let samples = vec![
        (crop.clone(), "ledger entry #104".to_string(), vec!["Calabi".to_string()]),
        (crop, "Calabi contour".to_string(), vec!["Calabi".to_string()]),
    ];
    let outcome = run_paired_lexicon_ablation(&samples, None, &cfg).unwrap();
    assert_eq!(outcome.samples_evaluated, 2);
    assert!(outcome.lexicon_preserved_or_improved);

    let docs = vec![generate_oblique_demo_page_doc(&cfg).unwrap()];
    let matrix = compute_corpus_health_matrix(&docs);
    assert_eq!(matrix.overall.page_count, 1);
    assert!(matrix.overall.max_round_trip_err_px <= cfg.round_trip_tolerance_px);
}

fn generate_oblique_demo_page_doc(cfg: &LineScribeConfig) -> ls_types::LsResult<ls_types::PageDocument> {
    let scene = generate_oblique_two_column_demo();
    let (doc, _) = process_page_image(
        &scene.image,
        &scene.png_bytes,
        None,
        cfg,
        PageProcessOptions::default(),
    )?;
    Ok(doc)
}
