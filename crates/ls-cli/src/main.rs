mod audit_cli;
mod commands_extended;
mod diagnostics_commands;

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ls_eval::{
    discover_models, generate_oblique_two_column_demo, process_page_image, run_acceptance_campaign,
    run_demo_bundle, run_negative_controls, verify_evidence_bundle, PageProcessOptions,
};
use ls_export::{
    export_alto_xml, export_plain_text, export_searchable_pdf, verify_searchable_pdf_alignment,
    CoordinateSpace,
};
use ls_geom::load_gray_file;
use ls_infer::LoadedModel;
use ls_store::{
    apply_word_correction, export_active_learning_dataset, write_atomic_bytes, BatchWorklist,
    WorkbenchStore, WorklistItem,
};
use ls_types::{LineScribeConfig, LineScribeError, WorklistStatus};

#[derive(Parser)]
#[command(name = "line-scribe", version, about = "Line Scribe handwriting-to-text workbench CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize workbench state directory and generate deterministic bootstrap sample inputs
    Bootstrap {
        #[arg(long, default_value = "data/bootstrap")]
        out_dir: PathBuf,
    },
    /// Run seeded end-to-end oblique two-column cursive demo with PDF alignment verification
    Demo {
        #[arg(long, default_value = "first-demo")]
        run_id: String,
        #[arg(long, default_value = "evidence/first-demo")]
        out_dir: PathBuf,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long, default_value = "HEAD")]
        source_revision: String,
    },
    /// Process a single photographed page into SQLite workbench state + TXT/ALTO/PDF exports
    Process {
        #[arg(long)]
        image: PathBuf,
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        consented: bool,
        #[arg(long)]
        allow_duplicate: bool,
    },
    /// Batch import a directory of images with crash-safe resume tracking
    Batch {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long, default_value = "batch-default")]
        batch_id: String,
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        stop_after: Option<usize>,
    },
    /// Resume an interrupted batch worklist without reprocessing completed pages
    Resume {
        #[arg(long, default_value = "batch-default")]
        batch_id: String,
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Apply a word correction to a stored page and re-export verified PDF/ALTO/TXT
    Correct {
        #[arg(long)]
        page_id: String,
        #[arg(long)]
        line_id: String,
        #[arg(long)]
        word_id: String,
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long)]
        export_dir: Option<PathBuf>,
    },
    /// Export consented active learning records into an isolated dataset directory
    ExportActiveLearning {
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long, default_value = "data/active_learning")]
        out_dir: PathBuf,
    },
    /// Run full G01-G06 acceptance campaign
    Acceptance {
        #[arg(long, default_value = "evidence/acceptance")]
        out_dir: PathBuf,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        training_summary: Option<PathBuf>,
        #[arg(long, default_value = "HEAD")]
        source_revision: String,
    },
    /// Independently verify an evidence bundle (checksums, PDF alignment, ALTO, round-trip, G02-G04)
    Verify {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run 5 semantic negative controls against an acceptance bundle
    NegControls {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Launch interactive Web Workbench UI & API server
    Serve {
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long, default_value = "models/trained")]
        models_dir: PathBuf,
        #[arg(long, default_value = "web/dist")]
        web_dist: PathBuf,
        #[arg(long, default_value_t = 8775)]
        port: u16,
    },
    /// Package verified release evidence and verify bundle integrity
    Release {
        #[arg(long)]
        tag: String,
        #[arg(long, default_value = "dist_pkg/release")]
        out_dir: PathBuf,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        training_summary: Option<PathBuf>,
        #[arg(long, default_value = "HEAD")]
        source_revision: String,
    },
    /// Run 6-archetype golden geometry/layout regression benchmark
    BenchmarkGolden {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export full 8-format archival bundle with verification receipt for a stored page
    ExportBundle {
        #[arg(long)]
        page_id: String,
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long, default_value = "evidence/export_bundle")]
        out_dir: PathBuf,
        #[arg(long)]
        image: Option<PathBuf>,
    },
    /// Audit an LSWT0001 model checkpoint and verify SQLite schema/integrity
    AuditModel {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        state_dir: Option<PathBuf>,
    },
    /// Run all 12 handwriting torture scenarios and audit round-trip bounds
    TortureSuite {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compare all discovered trained checkpoints head-to-head
    CompareModels {
        #[arg(long, default_value = "models/trained")]
        models_dir: PathBuf,
    },
    /// Compact stored workbench pages into a SHA-256 verified LSWF archive shard
    PackArchive {
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long, default_value = "shard-01")]
        shard_id: String,
        #[arg(long, default_value = "evidence/archive.lswf")]
        out_file: PathBuf,
    },
    /// Verify byte-level PDF xref offsets and ToUnicode table on a PDF file
    VerifyPdfXref {
        #[arg(long)]
        pdf: PathBuf,
    },
    /// Export standalone HTML flipbook and KWIC concordance CSV across stored pages
    FlipbookExport {
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long, default_value = "evidence/flipbook")]
        out_dir: PathBuf,
    },
    /// Emit operator revision forensics JSON and CSV audit ledger
    ForensicsAudit {
        #[arg(long, default_value = "data/workbench")]
        state_dir: PathBuf,
        #[arg(long, default_value = "evidence/forensics")]
        out_dir: PathBuf,
    },
    /// Print active and gated script capability policy matrix
    ScriptCapabilities,
}

fn load_best_model(models_dir: Option<&PathBuf>) -> Option<LoadedModel> {
    let paths = discover_models(models_dir.map(|p| p.as_path()));
    ["conv_bi_gru_ctc_seed303", "conv_bi_gru_ctc_seed202", "conv_bi_gru_ctc_seed101"]
        .iter()
        .find_map(|pat| {
            paths
                .iter()
                .find(|p| p.to_string_lossy().contains(pat))
                .and_then(|p| LoadedModel::load(p).ok())
        })
        .or_else(|| paths.first().and_then(|p| LoadedModel::load(p).ok()))
}

fn run() -> Result<(), LineScribeError> {
    let cli = Cli::parse();
    let cfg = LineScribeConfig::default();

    match cli.command {
        Commands::Bootstrap { out_dir } => {
            fs::create_dir_all(&out_dir)?;
            let scene = generate_oblique_two_column_demo();
            write_atomic_bytes(&out_dir.join("oblique_two_column_demo.png"), &scene.png_bytes)?;
            let meta = serde_json::json!({
                "sample": "oblique_two_column_demo.png",
                "expected_col1": scene.expected_col1,
                "expected_col2": scene.expected_col2,
                "expected_margin": scene.expected_margin,
            });
            write_atomic_bytes(
                &out_dir.join("bootstrap_manifest.json"),
                &serde_json::to_vec_pretty(&meta)?,
            )?;
            println!("Bootstrapped deterministic demo fixtures in {}", out_dir.display());
        }
        Commands::Demo {
            run_id,
            out_dir,
            models_dir,
            source_revision,
        } => {
            let manifest = run_demo_bundle(
                &run_id,
                &out_dir,
                models_dir.as_deref(),
                &source_revision,
            )?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }
        Commands::Process {
            image,
            state_dir,
            models_dir,
            out_dir,
            consented,
            allow_duplicate,
        } => {
            let (gray, raw) = load_gray_file(&image, &cfg.bounds)?;
            let model = load_best_model(models_dir.as_ref());
            let (doc, _) = process_page_image(
                &gray,
                &raw,
                model.as_ref(),
                &cfg,
                PageProcessOptions {
                    source_filename: image
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("page.png")
                        .to_string(),
                    consented_for_active_learning: consented,
                    ..Default::default()
                },
            )?;
            let store = WorkbenchStore::open(&state_dir)?;
            store.save_page(&doc, Some(&raw), allow_duplicate)?;

            if let Some(od) = out_dir {
                fs::create_dir_all(&od)?;
                let pdf = export_searchable_pdf(&doc, &gray, CoordinateSpace::Original)?;
                let alto = export_alto_xml(&doc, CoordinateSpace::Original);
                let txt = export_plain_text(&doc, true);
                write_atomic_bytes(&od.join(format!("{}.pdf", doc.page_id)), &pdf)?;
                write_atomic_bytes(&od.join(format!("{}.alto.xml", doc.page_id)), alto.as_bytes())?;
                write_atomic_bytes(&od.join(format!("{}.txt", doc.page_id)), txt.as_bytes())?;
            }
            println!("{}", serde_json::to_string_pretty(&doc)?);
        }
        Commands::Batch {
            input_dir,
            batch_id,
            state_dir,
            models_dir,
            stop_after,
        } => {
            let store = WorkbenchStore::open(&state_dir)?;
            let model = load_best_model(models_dir.as_ref());
            let mut files: Vec<PathBuf> = fs::read_dir(&input_dir)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| matches!(ext.to_lowercase().as_str(), "png" | "jpg" | "jpeg"))
                })
                .collect();
            files.sort();
            let mut items = Vec::new();
            for (idx, f) in files.iter().enumerate() {
                let raw = fs::read(f)?;
                let sha = ls_store::sha256_bytes(&raw);
                let page_id = format!("{batch_id}-{idx:04}");
                items.push(WorklistItem {
                    page_id,
                    source_filename: f.to_string_lossy().to_string(),
                    input_sha256: sha,
                    status: WorklistStatus::Pending,
                    updated_at: String::new(),
                });
            }
            let mut batch = BatchWorklist {
                batch_id: batch_id.clone(),
                items,
                interrupted: false,
                created_at: chrono::Utc::now().to_rfc3339(),
                updated_at: chrono::Utc::now().to_rfc3339(),
            };
            let limit = stop_after.unwrap_or(batch.items.len());
            for (idx, item) in batch.items.iter_mut().enumerate() {
                if idx >= limit {
                    item.status = WorklistStatus::Interrupted;
                    batch.interrupted = true;
                    continue;
                }
                let p = PathBuf::from(&item.source_filename);
                let (gray, raw) = load_gray_file(&p, &cfg.bounds)?;
                let (doc, _) = process_page_image(
                    &gray,
                    &raw,
                    model.as_ref(),
                    &cfg,
                    PageProcessOptions {
                        page_id: Some(item.page_id.clone()),
                        source_filename: p.file_name().unwrap_or_default().to_string_lossy().to_string(),
                        ..Default::default()
                    },
                )?;
                store.save_page(&doc, Some(&raw), true)?;
                item.status = doc.status;
                item.updated_at = doc.updated_at;
            }
            store.save_batch(&batch)?;
            println!("{}", serde_json::to_string_pretty(&batch)?);
        }
        Commands::Resume {
            batch_id,
            state_dir,
            models_dir,
        } => {
            let store = WorkbenchStore::open(&state_dir)?;
            let model = load_best_model(models_dir.as_ref());
            let mut batch = store.load_batch(&batch_id)?;
            for item in &mut batch.items {
                if matches!(item.status, WorklistStatus::Recognized | WorklistStatus::Reviewed | WorklistStatus::Exported) {
                    continue;
                }
                let p = PathBuf::from(&item.source_filename);
                let (gray, raw) = load_gray_file(&p, &cfg.bounds)?;
                let (doc, _) = process_page_image(
                    &gray,
                    &raw,
                    model.as_ref(),
                    &cfg,
                    PageProcessOptions {
                        page_id: Some(item.page_id.clone()),
                        source_filename: p.file_name().unwrap_or_default().to_string_lossy().to_string(),
                        ..Default::default()
                    },
                )?;
                store.save_page(&doc, Some(&raw), true)?;
                item.status = doc.status;
                item.updated_at = doc.updated_at;
            }
            batch.interrupted = false;
            batch.updated_at = chrono::Utc::now().to_rfc3339();
            store.save_batch(&batch)?;
            println!("{}", serde_json::to_string_pretty(&batch)?);
        }
        Commands::Correct {
            page_id,
            line_id,
            word_id,
            text,
            state_dir,
            export_dir,
        } => {
            let store = WorkbenchStore::open(&state_dir)?;
            let mut doc = store.load_page(&page_id)?;
            apply_word_correction(&mut doc, &line_id, &word_id, &text, "cli-operator", "cli edit")?;
            store.save_page(&doc, None, true)?;
            if let Some(ed) = export_dir {
                fs::create_dir_all(&ed)?;
                let img_bytes = store.load_page_image_bytes(&page_id)?;
                let dyn_img = image::load_from_memory(&img_bytes)
                    .map_err(|e| LineScribeError::invalid_input(e.to_string()))?;
                let gray = ls_geom::GrayBuffer::from_dynamic_image(&dyn_img, &cfg.bounds)?;
                let pdf = export_searchable_pdf(&doc, &gray, CoordinateSpace::Original)?;
                let audit = verify_searchable_pdf_alignment(&doc, &pdf, CoordinateSpace::Original, 3.5, 0.70)?;
                write_atomic_bytes(&ed.join(format!("{page_id}.pdf")), &pdf)?;
                write_atomic_bytes(&ed.join(format!("{page_id}.alto.xml")), export_alto_xml(&doc, CoordinateSpace::Original).as_bytes())?;
                write_atomic_bytes(&ed.join(format!("{page_id}.txt")), export_plain_text(&doc, true).as_bytes())?;
                write_atomic_bytes(&ed.join(format!("{page_id}_audit.json")), &serde_json::to_vec_pretty(&audit)?)?;
            }
            println!("Updated word '{}' in page '{}'", word_id, page_id);
        }
        Commands::ExportActiveLearning { state_dir, out_dir } => {
            let store = WorkbenchStore::open(&state_dir)?;
            let docs = store.list_all_documents()?;
            let rep = export_active_learning_dataset(&docs, &out_dir, None, "dewarp-v1-h48")?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::Acceptance {
            out_dir,
            models_dir,
            training_summary,
            source_revision,
        } => {
            let manifest = run_acceptance_campaign(
                &out_dir,
                models_dir.as_deref(),
                training_summary.as_deref(),
                &source_revision,
            )?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }
        Commands::Verify { bundle, out } => {
            let rep = verify_evidence_bundle(&bundle)?;
            let json = serde_json::to_vec_pretty(&rep)?;
            if let Some(op) = out {
                write_atomic_bytes(&op, &json)?;
            }
            println!("{}", String::from_utf8_lossy(&json));
            if !rep.verified {
                return Err(LineScribeError::verification(format!(
                    "verification failed with {} findings",
                    rep.findings.len()
                )));
            }
        }
        Commands::NegControls { bundle, out } => {
            let res = run_negative_controls(&bundle)?;
            let json = serde_json::to_vec_pretty(&res)?;
            if let Some(op) = out {
                write_atomic_bytes(&op, &json)?;
            }
            println!("{}", String::from_utf8_lossy(&json));
            if res.iter().any(|r| !r.verifier_rejected) {
                return Err(LineScribeError::verification(
                    "at least one negative control failed to reject",
                ));
            }
        }
        Commands::Serve {
            state_dir,
            models_dir,
            web_dist,
            port,
        } => {
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(ls_server::run_server(state_dir, models_dir, web_dist, port))?;
        }
        Commands::Release {
            tag,
            out_dir,
            models_dir,
            training_summary,
            source_revision,
        } => {
            let ev_dir = out_dir.join("evidence");
            let manifest = run_acceptance_campaign(
                &ev_dir,
                models_dir.as_deref(),
                training_summary.as_deref(),
                &source_revision,
            )?;
            let rep = verify_evidence_bundle(&ev_dir)?;
            write_atomic_bytes(
                &ev_dir.join("verification_report.json"),
                &serde_json::to_vec_pretty(&rep)?,
            )?;
            let ncs = run_negative_controls(&ev_dir)?;
            write_atomic_bytes(
                &ev_dir.join("negative_controls.json"),
                &serde_json::to_vec_pretty(&ncs)?,
            )?;
            let release_md = format!(
                "# Line Scribe Release Evidence ({tag})\n\nSource revision: `{source_revision}`\nVerified: {}\nNegative controls rejected: {}/{}\n",
                rep.verified,
                ncs.iter().filter(|n| n.verifier_rejected).count(),
                ncs.len()
            );
            write_atomic_bytes(&out_dir.join("RELEASE_EVIDENCE.md"), release_md.as_bytes())?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }
        Commands::BenchmarkGolden { out } => {
            commands_extended::run_golden_cli(out.as_deref(), &cfg)?;
        }
        Commands::ExportBundle {
            page_id,
            state_dir,
            out_dir,
            image,
        } => {
            commands_extended::run_export_bundle_cli(
                &state_dir,
                &page_id,
                &out_dir,
                image.as_deref(),
            )?;
        }
        Commands::AuditModel {
            checkpoint,
            state_dir,
        } => {
            commands_extended::audit_model_and_store_cli(&checkpoint, state_dir.as_deref())?;
        }
        Commands::TortureSuite { out } => {
            diagnostics_commands::run_torture_suite_cli(out.as_deref(), &cfg)?;
        }
        Commands::CompareModels { models_dir } => {
            diagnostics_commands::compare_models_cli(&models_dir, &cfg)?;
        }
        Commands::PackArchive {
            state_dir,
            shard_id,
            out_file,
        } => {
            diagnostics_commands::pack_archive_cli(&state_dir, &shard_id, &out_file)?;
        }
        Commands::VerifyPdfXref { pdf } => {
            diagnostics_commands::verify_pdf_xref_cli(&pdf)?;
        }
        Commands::FlipbookExport { state_dir, out_dir } => {
            audit_cli::run_flipbook_and_concordance_cli(&state_dir, &out_dir)?;
        }
        Commands::ForensicsAudit { state_dir, out_dir } => {
            audit_cli::run_forensics_audit_cli(&state_dir, &out_dir)?;
        }
        Commands::ScriptCapabilities => {
            audit_cli::print_script_capabilities_cli()?;
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error[{:?}]: {}", err.code(), err);
            ExitCode::from(1)
        }
    }
}
