use std::path::Path;

use ls_eval::{
    compare_checkpoints_on_crops, format_benchmark_markdown, list_lsweights_in_dir,
    run_12_scenario_torture_suite,
};
use ls_export::verify_pdf_xref_integrity;
use ls_geom::GrayBuffer;
use ls_store::{pack_compacted_archive_shard, unpack_and_verify_archive_shard, write_atomic_bytes, WorkbenchStore};
use ls_types::{LineScribeConfig, LineScribeError, LsResult};

/// Execute all 12 handwriting torture scenarios and write JSON telemetry report.
pub fn run_torture_suite_cli(out_json: Option<&Path>, cfg: &LineScribeConfig) -> LsResult<()> {
    let report = run_12_scenario_torture_suite(cfg)?;
    let bytes = serde_json::to_vec_pretty(&report)?;
    if let Some(p) = out_json {
        write_atomic_bytes(p, &bytes)?;
    }
    println!("{}", String::from_utf8_lossy(&bytes));
    if report.passed_scenarios != report.total_scenarios {
        return Err(LineScribeError::verification(format!(
            "torture suite had {}/{} failures",
            report.total_scenarios - report.passed_scenarios,
            report.total_scenarios
        )));
    }
    Ok(())
}

/// Compare all discovered checkpoints in `models_dir` across standard probe crops.
pub fn compare_models_cli(models_dir: &Path, cfg: &LineScribeConfig) -> LsResult<()> {
    let paths = list_lsweights_in_dir(models_dir);
    if paths.is_empty() {
        return Err(LineScribeError::verification(format!(
            "no .lsweights files found in {}",
            models_dir.display()
        )));
    }
    let samples = vec![
        (GrayBuffer::new(160, 48, 0.94), "ledger sample".to_string()),
        (GrayBuffer::new(200, 48, 0.94), "baseline contour".to_string()),
    ];
    let matrix = compare_checkpoints_on_crops(&paths, &samples, cfg)?;
    println!("{}", format_benchmark_markdown(&matrix));
    Ok(())
}

/// Compact all stored workbench pages into a checksummed `LSWF` portable binary archive shard.
pub fn pack_archive_cli(state_dir: &Path, shard_id: &str, out_file: &Path) -> LsResult<()> {
    let store = WorkbenchStore::open(state_dir)?;
    let docs = store.list_all_documents()?;
    let report = pack_compacted_archive_shard(out_file, shard_id, &docs)?;
    let unpacked = unpack_and_verify_archive_shard(out_file)?;
    println!(
        "Packed {} pages ({} duplicate inputs skipped, {} provenances verified) -> {}",
        report.pages_packed,
        report.duplicate_inputs_skipped,
        unpacked.provenances.len(),
        out_file.display()
    );
    Ok(())
}

/// Independently audit byte-level PDF xref offsets and `/ToUnicode` table presence on a PDF file.
pub fn verify_pdf_xref_cli(pdf_path: &Path) -> LsResult<()> {
    let bytes = std::fs::read(pdf_path)?;
    let audit = verify_pdf_xref_integrity(&bytes)?;
    println!("{}", serde_json::to_string_pretty(&audit)?);
    if !audit.valid {
        return Err(LineScribeError::verification(format!(
            "PDF xref validation failed: {:?}",
            audit.issues
        )));
    }
    Ok(())
}
