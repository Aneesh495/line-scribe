use std::path::Path;

use ls_export::{
    build_corpus_concordance, export_concordance_csv, export_multipage_html_flipbook, CoordinateSpace,
};
use ls_store::{
    compile_operator_forensics, export_revisions_audit_csv, write_atomic_bytes, WorkbenchStore,
};
use ls_types::{build_script_capability_matrix, LsResult};

/// Export standalone archival HTML flipbook and KWIC concordance CSV across all pages in `state_dir`.
pub fn run_flipbook_and_concordance_cli(state_dir: &Path, out_dir: &Path) -> LsResult<()> {
    let store = WorkbenchStore::open(state_dir)?;
    let docs = store.list_all_documents()?;
    let html = export_multipage_html_flipbook("Line Scribe Archival Flipbook", &docs);
    write_atomic_bytes(&out_dir.join("flipbook.html"), html.as_bytes())?;

    let conc = build_corpus_concordance(&docs, CoordinateSpace::Original, 3);
    let csv = export_concordance_csv(&conc);
    write_atomic_bytes(&out_dir.join("concordance.csv"), csv.as_bytes())?;

    println!(
        "Exported flipbook ({} pages) and concordance ({} terms) to {}",
        docs.len(),
        conc.unique_terms,
        out_dir.display()
    );
    Ok(())
}

/// Emit operator revision forensics JSON + CSV audit ledger without mutating store state.
pub fn run_forensics_audit_cli(state_dir: &Path, out_dir: &Path) -> LsResult<()> {
    let store = WorkbenchStore::open(state_dir)?;
    let docs = store.list_all_documents()?;
    let forensics = compile_operator_forensics(&docs);
    write_atomic_bytes(
        &out_dir.join("operator_forensics.json"),
        &serde_json::to_vec_pretty(&forensics)?,
    )?;
    let csv = export_revisions_audit_csv(&docs);
    write_atomic_bytes(&out_dir.join("revisions_audit.csv"), csv.as_bytes())?;
    println!("{}", serde_json::to_string_pretty(&forensics)?);
    Ok(())
}

/// Print active vs gated script capability matrix cleanly to stdout.
pub fn print_script_capabilities_cli() -> LsResult<()> {
    let matrix = build_script_capability_matrix();
    println!("{}", serde_json::to_string_pretty(&matrix)?);
    Ok(())
}
