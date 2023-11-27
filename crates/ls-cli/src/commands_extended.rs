use std::path::Path;

use ls_eval::run_golden_archetype_suite;
use ls_export::{
    validate_alto_against_document, write_verified_export_bundle, CoordinateSpace,
};
use ls_geom::{load_gray_file, GrayBuffer};
use ls_infer::{audit_weight_archive, LoadedModel};
use ls_store::{apply_sqlite_migrations, write_atomic_bytes, WorkbenchStore};
use ls_types::{LineScribeConfig, LineScribeError, LsResult, ResourceBounds};

/// Execute 6-archetype golden geometry/layout regression benchmark from the CLI.
pub fn run_golden_cli(out_json: Option<&Path>, cfg: &LineScribeConfig) -> LsResult<()> {
    let summary = run_golden_archetype_suite(cfg)?;
    let bytes = serde_json::to_vec_pretty(&summary)?;
    if let Some(p) = out_json {
        write_atomic_bytes(p, &bytes)?;
    }
    println!("{}", String::from_utf8_lossy(&bytes));
    if !summary.all_passed {
        return Err(LineScribeError::verification(format!(
            "golden benchmark failed: {}/{} passed",
            summary.passed_count, summary.total_archetypes
        )));
    }
    Ok(())
}

/// Export all 8 archival/verified formats (TXT, ALTO, PAGE-XML, TEI, hOCR, SVG, MD, PDF) for a stored page.
pub fn run_export_bundle_cli(
    state_dir: &Path,
    page_id: &str,
    out_dir: &Path,
    image_override: Option<&Path>,
) -> LsResult<()> {
    let store = WorkbenchStore::open(state_dir)?;
    let doc = store.load_page(page_id)?;
    let gray = match image_override {
        Some(p) => load_gray_file(p, &ResourceBounds::default())?.0,
        None => {
            let bytes = store.load_page_image_bytes(page_id)?;
            let dyn_img = image::load_from_memory(&bytes)
                .map_err(|e| LineScribeError::invalid_input(format!("decode stored page image: {e}")))?;
            GrayBuffer::from_dynamic_image(&dyn_img, &ResourceBounds::default())?
        }
    };
    let receipt = write_verified_export_bundle(&doc, &gray, CoordinateSpace::Original, out_dir)?;
    let alto = ls_export::export_alto_xml(&doc, CoordinateSpace::Original);
    let alto_rep = validate_alto_against_document(&alto, &doc)?;
    if !alto_rep.valid || !receipt.pdf_alignment_passed {
        return Err(LineScribeError::verification("export bundle validation failed"));
    }
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

/// Inspect a `LSWT0001` checkpoint file and run SQLite maintenance checks.
pub fn audit_model_and_store_cli(checkpoint: &Path, state_dir: Option<&Path>) -> LsResult<()> {
    let model = LoadedModel::load(checkpoint)?;
    let rep = audit_weight_archive(&model.archive);
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if !rep.passed {
        return Err(LineScribeError::verification("model checkpoint audit failed"));
    }
    if let Some(sd) = state_dir {
        let mstat = apply_sqlite_migrations(&sd.join("workbench.sqlite3"))?;
        println!("{}", serde_json::to_string_pretty(&mstat)?);
    }
    Ok(())
}
