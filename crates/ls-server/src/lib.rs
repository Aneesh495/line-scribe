pub mod audit_api_routes;
pub mod batch_routes;
pub mod routes_extended;
pub mod search_routes;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::extract::{Multipart, Path as AxumPath, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ls_eval::{discover_models, generate_oblique_two_column_demo, process_page_image, PageProcessOptions};
use ls_export::{
    export_alto_xml, export_plain_text, export_searchable_pdf, verify_searchable_pdf_alignment,
    CoordinateSpace,
};
use ls_geom::GrayBuffer;
use ls_infer::LoadedModel;
use ls_store::{
    apply_group_correction, apply_word_correction, export_active_learning_dataset,
    mark_line_difficult, override_quality_rejection, redo_revision, set_line_excluded,
    undo_revision, WorkbenchStore,
};
use ls_types::{default_script_gates, LineScribeConfig, LineScribeError, PageDocument};
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

pub struct AppState {
    pub store: Mutex<WorkbenchStore>,
    pub model: Option<LoadedModel>,
    pub models_dir: PathBuf,
    pub state_dir: PathBuf,
    pub config: LineScribeConfig,
}

pub struct ApiError(pub LineScribeError);

impl From<LineScribeError> for ApiError {
    fn from(e: LineScribeError) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.0.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = serde_json::json!({
            "error_code": self.0.code(),
            "message": self.0.to_string(),
        });
        (status, Json(body)).into_response()
    }
}

#[derive(Deserialize)]
struct CorrectWordReq {
    line_id: String,
    word_id: String,
    new_text: String,
    #[serde(default = "default_actor")]
    actor: String,
    #[serde(default)]
    note: String,
}

fn default_actor() -> String {
    "workbench-user".into()
}

#[derive(Deserialize)]
struct GroupEditItem {
    line_id: String,
    word_id: String,
    new_text: String,
}

#[derive(Deserialize)]
struct GroupCorrectReq {
    edits: Vec<GroupEditItem>,
    #[serde(default = "default_actor")]
    actor: String,
    #[serde(default)]
    note: String,
}

#[derive(Deserialize)]
struct OverrideQualityReq {
    line_id: String,
    override_reason: String,
    #[serde(default = "default_actor")]
    actor: String,
}

#[derive(Deserialize)]
struct ExcludeLineReq {
    line_id: String,
    excluded: bool,
}

#[derive(Deserialize)]
struct MarkDifficultReq {
    line_id: String,
    note: String,
}

#[derive(Deserialize)]
struct DemoReq {
    #[serde(default)]
    allow_duplicate: bool,
}

#[derive(Serialize)]
struct HealthResp {
    status: String,
    version: String,
    model_loaded: bool,
    model_architecture: Option<String>,
    model_seed: Option<u64>,
    script_gates: Vec<ls_types::ScriptGatePolicy>,
}

async fn health(State(st): State<Arc<AppState>>) -> Json<HealthResp> {
    Json(HealthResp {
        status: "ok".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        model_loaded: st.model.is_some(),
        model_architecture: st.model.as_ref().map(|m| format!("{:?}", m.architecture())),
        model_seed: st.model.as_ref().map(|m| m.seed()),
        script_gates: default_script_gates(),
    })
}

async fn list_pages(State(st): State<Arc<AppState>>) -> Result<Json<Vec<ls_store::WorklistItem>>, ApiError> {
    let store = st.store.lock().unwrap();
    Ok(Json(store.list_pages()?))
}

async fn get_page(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    Ok(Json(store.load_page(&page_id)?))
}

async fn get_page_image(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let bytes = store.load_page_image_bytes(&page_id)?;
    Ok(([(header::CONTENT_TYPE, "image/png")], bytes).into_response())
}

async fn upload_page(
    State(st): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<PageDocument>, ApiError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = "upload.png".to_string();
    let mut consented = false;
    let mut glossary: Vec<String> = Vec::new();
    let mut allow_duplicate = false;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError(LineScribeError::invalid_input(e.to_string())))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            if let Some(fname) = field.file_name() {
                filename = fname.to_string();
            }
            let data = field
                .bytes()
                .await
                .map_err(|e| ApiError(LineScribeError::invalid_input(e.to_string())))?;
            if data.len() as u64 > st.config.bounds.max_image_bytes {
                return Err(ApiError(LineScribeError::ResourceBoundExceeded {
                    code: ls_types::ErrorCode::ResourceBoundExceeded,
                    resource: "image_bytes".into(),
                    observed: data.len() as u64,
                    limit: st.config.bounds.max_image_bytes,
                }));
            }
            file_bytes = Some(data.to_vec());
        } else if name == "consented" {
            let txt = field.text().await.unwrap_or_default();
            consented = txt == "true" || txt == "1";
        } else if name == "allow_duplicate" {
            let txt = field.text().await.unwrap_or_default();
            allow_duplicate = txt == "true" || txt == "1";
        } else if name == "glossary" {
            let txt = field.text().await.unwrap_or_default();
            glossary = txt
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }

    let raw_bytes = file_bytes.ok_or_else(|| ApiError(LineScribeError::invalid_input("missing 'file' multipart field")))?;
    let dyn_img = image::load_from_memory(&raw_bytes)
        .map_err(|e| ApiError(LineScribeError::invalid_input(format!("invalid image: {e}"))))?;
    let gray = GrayBuffer::from_dynamic_image(&dyn_img, &st.config.bounds)?;

    let (doc, _) = process_page_image(
        &gray,
        &raw_bytes,
        st.model.as_ref(),
        &st.config,
        PageProcessOptions {
            source_filename: filename,
            consented_for_active_learning: consented,
            glossary,
            ..Default::default()
        },
    )?;

    let store = st.store.lock().unwrap();
    store.save_page(&doc, Some(&raw_bytes), allow_duplicate)?;
    Ok(Json(doc))
}

async fn load_oblique_demo(
    State(st): State<Arc<AppState>>,
    body: Option<Json<DemoReq>>,
) -> Result<Json<PageDocument>, ApiError> {
    let allow_dup = body.map(|b| b.allow_duplicate).unwrap_or(true);
    let scene = generate_oblique_two_column_demo();
    let (doc, _) = process_page_image(
        &scene.image,
        &scene.png_bytes,
        st.model.as_ref(),
        &st.config,
        PageProcessOptions {
            page_id: Some("oblique-demo-page".into()),
            source_filename: "oblique_two_column_margin.png".into(),
            writer_id: "w_demo_oblique".into(),
            document_id: "doc_demo_oblique".into(),
            template_id: "tmpl_demo_2col".into(),
            consented_for_active_learning: true,
            glossary: vec!["Vance".into(), "ledger".into()],
            ..Default::default()
        },
    )?;
    let store = st.store.lock().unwrap();
    store.save_page(&doc, Some(&scene.png_bytes), allow_dup)?;
    Ok(Json(doc))
}

async fn correct_word(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
    Json(req): Json<CorrectWordReq>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    apply_word_correction(&mut doc, &req.line_id, &req.word_id, &req.new_text, &req.actor, &req.note)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn group_correct(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
    Json(req): Json<GroupCorrectReq>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    let edits: Vec<(String, String, String)> = req
        .edits
        .into_iter()
        .map(|e| (e.line_id, e.word_id, e.new_text))
        .collect();
    apply_group_correction(&mut doc, &edits, &req.actor, &req.note)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn undo_page(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    undo_revision(&mut doc)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn redo_page(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    redo_revision(&mut doc)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn override_quality(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
    Json(req): Json<OverrideQualityReq>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    override_quality_rejection(&mut doc, &req.line_id, &req.override_reason, &req.actor)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn exclude_line(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
    Json(req): Json<ExcludeLineReq>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    set_line_excluded(&mut doc, &req.line_id, req.excluded)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn mark_difficult(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
    Json(req): Json<MarkDifficultReq>,
) -> Result<Json<PageDocument>, ApiError> {
    let store = st.store.lock().unwrap();
    let mut doc = store.load_page(&page_id)?;
    mark_line_difficult(&mut doc, &req.line_id, &req.note)?;
    store.save_page(&doc, None, true)?;
    Ok(Json(doc))
}

async fn export_txt(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let txt = export_plain_text(&doc, true);
    Ok(([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], txt).into_response())
}

async fn export_alto(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let xml = export_alto_xml(&doc, CoordinateSpace::Original);
    Ok(([(header::CONTENT_TYPE, "application/xml; charset=utf-8")], xml).into_response())
}

async fn export_pdf(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let img_bytes = store.load_page_image_bytes(&page_id)?;
    let dyn_img = image::load_from_memory(&img_bytes)
        .map_err(|e| ApiError(LineScribeError::invalid_input(e.to_string())))?;
    let gray = GrayBuffer::from_dynamic_image(&dyn_img, &st.config.bounds)?;
    let pdf = export_searchable_pdf(&doc, &gray, CoordinateSpace::Original)?;
    let audit = verify_searchable_pdf_alignment(&doc, &pdf, CoordinateSpace::Original, 3.5, 0.70)?;
    Ok((
        [
            (header::CONTENT_TYPE, "application/pdf"),
            (
                header::HeaderName::from_static("x-pdf-alignment-passed"),
                if audit.passed { "true" } else { "false" },
            ),
        ],
        pdf,
    )
        .into_response())
}

async fn verify_pdf_endpoint(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<ls_export::PdfAlignmentAudit>, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let img_bytes = store.load_page_image_bytes(&page_id)?;
    let dyn_img = image::load_from_memory(&img_bytes)
        .map_err(|e| ApiError(LineScribeError::invalid_input(e.to_string())))?;
    let gray = GrayBuffer::from_dynamic_image(&dyn_img, &st.config.bounds)?;
    let pdf = export_searchable_pdf(&doc, &gray, CoordinateSpace::Original)?;
    let audit = verify_searchable_pdf_alignment(&doc, &pdf, CoordinateSpace::Original, 3.5, 0.70)?;
    Ok(Json(audit))
}

async fn export_active_learning_endpoint(
    State(st): State<Arc<AppState>>,
) -> Result<Json<ls_store::ActiveLearningExportReport>, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    let al_dir = st.state_dir.join("active_learning_dataset");
    let report = export_active_learning_dataset(&docs, &al_dir, None, "dewarp-v1-h48")?;
    Ok(Json(report))
}

pub fn build_router(state: Arc<AppState>, web_dist_dir: Option<&Path>) -> Router {
    let api = Router::new()
        .route("/api/health", get(health))
        .route("/api/pages", get(list_pages))
        .route("/api/pages/upload", post(upload_page))
        .route("/api/pages/demo-oblique", post(load_oblique_demo))
        .route("/api/pages/:page_id", get(get_page))
        .route("/api/pages/:page_id/image", get(get_page_image))
        .route("/api/pages/:page_id/correct", post(correct_word))
        .route("/api/pages/:page_id/group-correct", post(group_correct))
        .route("/api/pages/:page_id/undo", post(undo_page))
        .route("/api/pages/:page_id/redo", post(redo_page))
        .route("/api/pages/:page_id/override-quality", post(override_quality))
        .route("/api/pages/:page_id/exclude-line", post(exclude_line))
        .route("/api/pages/:page_id/mark-difficult", post(mark_difficult))
        .route("/api/pages/:page_id/export/txt", get(export_txt))
        .route("/api/pages/:page_id/export/alto", get(export_alto))
        .route("/api/pages/:page_id/export/pdf", get(export_pdf))
        .route("/api/pages/:page_id/verify-pdf", get(verify_pdf_endpoint))
        .route("/api/active-learning/export", post(export_active_learning_endpoint))
        .merge(routes_extended::extended_router())
        .merge(search_routes::search_and_provenance_router())
        .merge(batch_routes::batch_and_concordance_router())
        .merge(audit_api_routes::audit_and_compliance_router())
        .layer(CorsLayer::permissive())
        .with_state(state);

    if let Some(dist) = web_dist_dir {
        if dist.exists() {
            let index = dist.join("index.html");
            return api.fallback_service(ServeDir::new(dist).fallback(ServeFile::new(index)));
        }
    }
    api
}

pub async fn run_server(
    state_dir: PathBuf,
    models_dir: PathBuf,
    web_dist_dir: PathBuf,
    port: u16,
) -> ls_types::LsResult<()> {
    let store = WorkbenchStore::open(&state_dir)?;
    let model_paths = discover_models(Some(&models_dir));
    let model = ["conv_bi_gru_ctc_seed303", "conv_bi_gru_ctc_seed202", "conv_bi_gru_ctc_seed101"]
        .iter()
        .find_map(|pat| {
            model_paths
                .iter()
                .find(|p| p.to_string_lossy().contains(pat))
                .and_then(|p| LoadedModel::load(p).ok())
        })
        .or_else(|| model_paths.first().and_then(|p| LoadedModel::load(p).ok()));

    let state = Arc::new(AppState {
        store: Mutex::new(store),
        model,
        models_dir,
        state_dir,
        config: LineScribeConfig::default(),
    });

    let app = build_router(state, Some(&web_dist_dir));
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    println!("Line Scribe workbench listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
