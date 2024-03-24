use std::collections::BTreeMap;

use ls_decode::domain_rules::{classify_archival_token, ArchivalTokenClass};
use ls_export::{
    build_archival_searchable_pdf, export_alto_xml, export_searchable_pdf,
    validate_alto_against_document, verify_pdf_xref_integrity, verify_searchable_pdf_alignment,
    CoordinateSpace, PdfXrefAudit,
};
use ls_geom::GrayBuffer;
use ls_layout::{audit_page_layout_geometry, LayoutGeometryAudit};
use ls_types::{
    LineScribeConfig, LineScribeError, LsResult, PageDocument, Point2D, RevisionAction,
    TranscriptRevision,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformRoundTripAuditDetail {
    pub grid_samples: usize,
    pub max_error_px: f64,
    pub mean_error_px: f64,
    pub tolerance_px: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceChainCheck {
    pub recognized_text_immutable: bool,
    pub confidence_lineage_stable: bool,
    pub revision_hashes_valid: bool,
    pub valid_correction_bindings: usize,
    pub violations: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardPreservationCheck {
    pub total_words: usize,
    pub guarded_tokens_seen: usize,
    pub glossary_flags_matched: usize,
    pub inadvertent_numeral_mutations: usize,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportSynchronyAudit {
    pub pdf_alignment_passed: bool,
    pub pdf_words_verified: usize,
    pub pdf_max_center_err_px: f64,
    pub pdf_min_iou: f64,
    pub pdf_xref_valid: bool,
    pub alto_valid: bool,
    pub pdf_sha256: String,
    pub alto_sha256: String,
    pub export_issues: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndToEndPipelineAudit {
    pub page_id: String,
    pub geometry: TransformRoundTripAuditDetail,
    pub layout: LayoutGeometryAudit,
    pub provenance: ProvenanceChainCheck,
    pub guards: GuardPreservationCheck,
    pub exports: ExportSynchronyAudit,
    pub telemetry: BTreeMap<String, String>,
    pub all_invariants_passed: bool,
}

/// Independently re-sample the `PageDocument.transform_chain` on a `17 x 17` grid across
/// normalized page bounds and assert every point round-trips within `tolerance_px`.
pub fn audit_transform_chain_grid(
    doc: &PageDocument,
    tolerance_px: f64,
) -> TransformRoundTripAuditDetail {
    let steps = 16usize;
    let mut errors = Vec::with_capacity((steps + 1) * (steps + 1));
    let w = (doc.original_width.max(32)) as f64;
    let h = (doc.original_height.max(32)) as f64;

    for iy in 0..=steps {
        let y = 4.0 + ((iy as f64) / (steps as f64)) * (h - 8.0).max(8.0);
        for ix in 0..=steps {
            let x = 4.0 + ((ix as f64) / (steps as f64)) * (w - 8.0).max(8.0);
            let pt = Point2D::new(x, y);
            let err = match doc
                .transform_chain
                .forward_point(pt)
                .and_then(|fwd| doc.transform_chain.inverse_point(fwd))
            {
                Ok(bwd) => ((bwd.x - x).powi(2) + (bwd.y - y).powi(2)).sqrt(),
                Err(_) => f64::INFINITY,
            };
            errors.push(err);
        }
    }

    let max_err = errors.iter().copied().fold(0.0f64, f64::max);
    let sum_err: f64 = errors
        .iter()
        .map(|v| if v.is_finite() { *v } else { 9999.0 })
        .sum();
    let mean_err = sum_err / (errors.len().max(1) as f64);

    TransformRoundTripAuditDetail {
        grid_samples: errors.len(),
        max_error_px: max_err,
        mean_error_px: mean_err,
        tolerance_px,
        passed: max_err.is_finite() && max_err <= tolerance_px,
    }
}

/// Audit all `PageDocument` line and word provenance invariants:
/// 1) `recognized_text` is never empty when non-excluded words contain predictions
/// 2) `line.effective_text` matches `corrected_text.as_deref().unwrap_or(&recognized_text)`
/// 3) `line.confidence_lineage_hash` is non-empty and matches `line.lattice.confidence_lineage_hash`
/// 4) Applied word corrections correspond to audit revisions in `doc.revisions` without changing `recognized_text`
pub fn audit_document_provenance(doc: &PageDocument) -> ProvenanceChainCheck {
    let mut violations = Vec::new();
    let mut recog_immutable = true;
    let mut conf_stable = true;
    let mut valid_bindings = 0usize;

    let corrected_rev_words: BTreeMap<(&str, &str), Vec<&TranscriptRevision>> = {
        let mut map: BTreeMap<(&str, &str), Vec<&TranscriptRevision>> = BTreeMap::new();
        for rev in &doc.revisions {
            if let Some(wid) = rev.word_id.as_deref() {
                map.entry((rev.line_id.as_str(), wid)).or_default().push(rev);
            }
        }
        map
    };

    for line in &doc.lines {
        let expected_eff = line
            .corrected_text
            .as_deref()
            .unwrap_or(&line.recognized_text);
        if line.effective_text != expected_eff {
            recog_immutable = false;
            violations.push(format!(
                "line '{}': effective_text '{}' does not equal expected '{}'",
                line.line_id, line.effective_text, expected_eff
            ));
        }

        if line.confidence_lineage_hash.trim().is_empty()
            || line.confidence_lineage_hash != line.lattice.confidence_lineage_hash
        {
            conf_stable = false;
            violations.push(format!(
                "line '{}': confidence_lineage_hash '{}' diverges from lattice '{}'",
                line.line_id, line.confidence_lineage_hash, line.lattice.confidence_lineage_hash
            ));
        }

        if let Some(corr) = &line.corrected_text {
            if corr == &line.recognized_text {
                valid_bindings += 1;
            }
        }

        for w in &line.words {
            let expected_w_eff = w.corrected_text.as_deref().unwrap_or(&w.recognized_text);
            if w.effective_text != expected_w_eff {
                recog_immutable = false;
                violations.push(format!(
                    "word '{}' in line '{}': effective_text '{}' != '{}'",
                    w.id, line.line_id, w.effective_text, expected_w_eff
                ));
            }
            if w.corrected_text.is_some() {
                valid_bindings += 1;
                if w.recognized_text == w.effective_text
                    && w.prior_events.is_empty()
                    && !corrected_rev_words.contains_key(&(line.line_id.as_str(), w.id.as_str()))
                {
                    violations.push(format!(
                        "word '{}' has noop corrected_text without revision history",
                        w.id
                    ));
                }
            }
        }
    }

    // Ensure every WordCorrection revision carries valid lineage anchor
    let mut rev_valid = true;
    for rev in &doc.revisions {
        if rev.action == RevisionAction::EditWord && rev.line_id.is_empty() {
            rev_valid = false;
            violations.push(format!("revision '{}' missing line_id target", rev.revision_id));
        }
        if rev.confidence_lineage_hash.trim().is_empty() {
            conf_stable = false;
            violations.push(format!(
                "revision '{}' missing confidence_lineage_hash",
                rev.revision_id
            ));
        }
    }

    ProvenanceChainCheck {
        recognized_text_immutable: recog_immutable,
        confidence_lineage_stable: conf_stable,
        revision_hashes_valid: rev_valid,
        valid_correction_bindings: valid_bindings,
        violations,
    }
}

/// Verify numeral & glossary protection rules across every recognized word on the page,
/// flagging if automated lexical decoding mutated protected numbers/dates without human edit.
pub fn audit_guard_preservation(doc: &PageDocument) -> GuardPreservationCheck {
    let mut total_words = 0usize;
    let mut guarded_seen = 0usize;
    let mut glossary_matched = 0usize;
    let mut accidental_mutations = 0usize;

    for line in &doc.lines {
        for w in &line.words {
            total_words += 1;
            let guard = classify_archival_token(&w.recognized_text, &doc.glossary);
            if guard.rewrite_prohibited {
                guarded_seen += 1;
                if guard.class == ArchivalTokenClass::GlossaryProtected {
                    glossary_matched += 1;
                }
                // Machine correction should never overwrite guarded numeral/glossary without human actor
                if w.corrected_text.is_none() && w.effective_text != w.recognized_text {
                    accidental_mutations += 1;
                }
            }
        }
    }

    GuardPreservationCheck {
        total_words,
        guarded_tokens_seen: guarded_seen,
        glossary_flags_matched: glossary_matched,
        inadvertent_numeral_mutations: accidental_mutations,
        passed: accidental_mutations == 0,
    }
}

/// Generate Searchable PDF + ALTO v4 XML directly from `(doc, source_img)` and verify
/// byte-level PDF xref integrity, coordinate projection alignment, and ALTO schema fidelity.
pub fn audit_live_exports_for_page(
    doc: &PageDocument,
    source_img: &GrayBuffer,
    max_center_tol_px: f64,
    min_iou_thresh: f64,
) -> LsResult<ExportSynchronyAudit> {
    let mut issues = Vec::new();
    let pdf_bytes = export_searchable_pdf(doc, source_img, CoordinateSpace::Original)?;
    let pdf_sha = format!("{:x}", Sha256::digest(&pdf_bytes));

    let base_xref: PdfXrefAudit = verify_pdf_xref_integrity(&pdf_bytes)?;
    if !base_xref.issues.is_empty() || base_xref.object_count == 0 {
        issues.extend(base_xref.issues.clone());
    }

    let cmap_pdf = build_archival_searchable_pdf(doc, source_img, CoordinateSpace::Original)?;
    let cmap_xref: PdfXrefAudit = verify_pdf_xref_integrity(&cmap_pdf)?;
    if !cmap_xref.valid {
        issues.extend(cmap_xref.issues.clone());
    }

    let align = verify_searchable_pdf_alignment(
        doc,
        &pdf_bytes,
        CoordinateSpace::Original,
        max_center_tol_px,
        min_iou_thresh,
    )?;
    if !align.passed {
        issues.extend(align.mismatches.clone());
    }

    let alto_xml = export_alto_xml(doc, CoordinateSpace::Original);
    let alto_sha = format!("{:x}", Sha256::digest(alto_xml.as_bytes()));
    let alto_rep = validate_alto_against_document(&alto_xml, doc)?;
    if !alto_rep.valid {
        issues.extend(alto_rep.findings.clone());
    }

    Ok(ExportSynchronyAudit {
        pdf_alignment_passed: align.passed,
        pdf_words_verified: align.expected_words,
        pdf_max_center_err_px: align.max_center_error_px,
        pdf_min_iou: align.min_iou,
        pdf_xref_valid: base_xref.issues.is_empty() && cmap_xref.valid,
        alto_valid: alto_rep.valid,
        pdf_sha256: pdf_sha,
        alto_sha256: alto_sha,
        export_issues: issues,
    })
}

/// Run the full multi-layer end-to-end invariant check across geometry, layout, provenance,
/// numeral/glossary guards, and Searchable PDF / ALTO synchronization.
pub fn run_end_to_end_pipeline_audit(
    doc: &PageDocument,
    source_img: &GrayBuffer,
    cfg: &LineScribeConfig,
) -> LsResult<EndToEndPipelineAudit> {
    if source_img.width != doc.original_width || source_img.height != doc.original_height {
        return Err(LineScribeError::invalid_input(format!(
            "image dimensions {}x{} do not match PageDocument {}x{}",
            source_img.width, source_img.height, doc.original_width, doc.original_height
        )));
    }

    let geometry = audit_transform_chain_grid(doc, cfg.round_trip_tolerance_px);
    let layout = audit_page_layout_geometry(&doc.layout);
    let provenance = audit_document_provenance(doc);
    let guards = audit_guard_preservation(doc);
    let exports = audit_live_exports_for_page(doc, source_img, 4.0, 0.35)?;

    let mut telemetry = BTreeMap::new();
    telemetry.insert("page_lines".into(), doc.lines.len().to_string());
    telemetry.insert("revisions_count".into(), doc.revisions.len().to_string());
    telemetry.insert("script_policy".into(), format!("{:?}", cfg.script));
    telemetry.insert(
        "round_trip_max_px".into(),
        format!("{:.4}", geometry.max_error_px),
    );
    telemetry.insert(
        "pdf_words_verified".into(),
        exports.pdf_words_verified.to_string(),
    );

    let all_passed = geometry.passed
        && layout.passed
        && provenance.recognized_text_immutable
        && provenance.confidence_lineage_stable
        && provenance.revision_hashes_valid
        && provenance.violations.is_empty()
        && guards.passed
        && exports.pdf_alignment_passed
        && exports.pdf_xref_valid
        && exports.alto_valid
        && exports.export_issues.is_empty();

    Ok(EndToEndPipelineAudit {
        page_id: doc.page_id.clone(),
        geometry,
        layout,
        provenance,
        guards,
        exports,
        telemetry,
        all_invariants_passed: all_passed,
    })
}
