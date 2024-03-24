use ls_eval::*;
use ls_geom::GrayBuffer;
use ls_store::apply_word_correction;
use ls_types::{LineScribeConfig, ResourceBounds};

#[test]
fn end_to_end_pipeline_audit_verifies_invariants_and_catches_tampering() {
    let scene = generate_oblique_two_column_demo();
    let dyn_img = image::load_from_memory(&scene.png_bytes).unwrap();
    let gray = GrayBuffer::from_dynamic_image(&dyn_img, &ResourceBounds::default()).unwrap();

    let cfg = LineScribeConfig::default();
    let opts = PageProcessOptions {
        page_id: Some("e2e-audit-page".into()),
        source_filename: "oblique_demo.png".into(),
        writer_id: "w-demo".into(),
        document_id: "doc-demo".into(),
        template_id: "tmpl-demo".into(),
        consented_for_active_learning: false,
        explicit_quad: Some(scene.quad),
        exclusion_masks: vec![],
        user_dictionary: vec![],
        glossary: vec!["ledger".into()],
    };

    let (mut doc, _dewarped) = process_page_image(&gray, &scene.png_bytes, None, &cfg, opts).unwrap();

    // Apply a valid human word correction if words are present, keeping recognized_text untouched
    if let Some((line_id, word_id)) = doc
        .lines
        .first()
        .and_then(|l| l.words.first().map(|w| (l.line_id.clone(), w.id.clone())))
    {
        apply_word_correction(&mut doc, &line_id, &word_id, "Ledger", "tester", "canon").unwrap();
    }

    let report = run_end_to_end_pipeline_audit(&doc, &gray, &cfg).unwrap();
    assert!(report.geometry.passed);
    assert!(report.provenance.recognized_text_immutable);
    assert!(report.provenance.confidence_lineage_stable);
    assert!(report.guards.passed);
    assert!(report.exports.pdf_alignment_passed);
    assert!(report.exports.pdf_xref_valid);
    assert!(report.exports.alto_valid);

    // Semantic negative check: tampering effective_text without corrected_text breaks provenance
    if let Some(line) = doc.lines.first_mut() {
        line.effective_text = "FORGED_PROJECTION".into();
        let bad_prov = audit_document_provenance(&doc);
        assert!(!bad_prov.recognized_text_immutable);
        assert!(!bad_prov.violations.is_empty());
    }
}
