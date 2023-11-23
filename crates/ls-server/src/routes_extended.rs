use std::sync::Arc;

use axum::extract::{Path as AxumPath, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ls_eval::{
    classify_error_taxonomy, discover_models, run_golden_archetype_suite, GoldenSuiteSummary,
};
use ls_export::{
    export_alto_xml, export_geometry_overlay_svg, export_hocr_xhtml,
    export_markdown_inspection_report, export_page_xml, export_tei_p5_xml,
    validate_alto_against_document, AltoValidationReport, CoordinateSpace,
};
use ls_layout::{group_lines_into_paragraphs, validate_reading_order_dag, ParagraphGroup};
use ls_types::LineScribeConfig;
use serde::Serialize;

use crate::{ApiError, AppState};

#[derive(Serialize)]
pub struct DagSummary {
    pub valid: bool,
    pub error: Option<String>,
}

#[derive(Serialize)]
pub struct StructureInspectionResponse {
    pub page_id: String,
    pub paragraphs: Vec<ParagraphGroup>,
    pub dag_validation: DagSummary,
}

#[derive(Serialize)]
pub struct DiscoveredModelsResponse {
    pub models_dir: String,
    pub checkpoints: Vec<String>,
}

async fn export_page_xml_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let xml = export_page_xml(&doc, CoordinateSpace::Original);
    Ok(([(header::CONTENT_TYPE, "application/xml; charset=utf-8")], xml).into_response())
}

async fn export_tei_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let xml = export_tei_p5_xml(&doc);
    Ok(([(header::CONTENT_TYPE, "application/xml; charset=utf-8")], xml).into_response())
}

async fn export_hocr_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let html = export_hocr_xhtml(&doc, CoordinateSpace::Original);
    Ok(([(header::CONTENT_TYPE, "text/html; charset=utf-8")], html).into_response())
}

async fn export_svg_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let svg = export_geometry_overlay_svg(&doc, CoordinateSpace::Original);
    Ok(([(header::CONTENT_TYPE, "image/svg+xml; charset=utf-8")], svg).into_response())
}

async fn export_markdown_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let md = export_markdown_inspection_report(&doc);
    Ok(([(header::CONTENT_TYPE, "text/markdown; charset=utf-8")], md).into_response())
}

async fn validate_alto_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<AltoValidationReport>, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let alto = export_alto_xml(&doc, CoordinateSpace::Original);
    let rep = validate_alto_against_document(&alto, &doc)?;
    Ok(Json(rep))
}

async fn inspect_structure_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<StructureInspectionResponse>, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let paragraphs = group_lines_into_paragraphs(&doc.layout.lines);
    let dag_validation = match validate_reading_order_dag(&doc.layout.lines, &doc.layout.reading_order_edges) {
        Ok(()) => DagSummary { valid: true, error: None },
        Err(e) => DagSummary { valid: false, error: Some(e) },
    };
    Ok(Json(StructureInspectionResponse {
        page_id,
        paragraphs,
        dag_validation,
    }))
}

async fn page_taxonomy_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<ls_eval::ErrorTaxonomyCounts>, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let pairs: Vec<(&str, &str)> = doc
        .lines
        .iter()
        .map(|l| (l.effective_text.as_str(), l.recognized_text.as_str()))
        .collect();
    let counts = classify_error_taxonomy(&pairs);
    Ok(Json(counts))
}

async fn golden_benchmark_ep() -> Result<Json<GoldenSuiteSummary>, ApiError> {
    let cfg = LineScribeConfig::default();
    let summary = run_golden_archetype_suite(&cfg)?;
    Ok(Json(summary))
}

async fn list_models_ep(State(st): State<Arc<AppState>>) -> Json<DiscoveredModelsResponse> {
    let paths = discover_models(Some(&st.models_dir));
    Json(DiscoveredModelsResponse {
        models_dir: st.models_dir.display().to_string(),
        checkpoints: paths.into_iter().map(|p| p.display().to_string()).collect(),
    })
}

pub fn extended_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/pages/:page_id/export/page-xml", get(export_page_xml_ep))
        .route("/api/pages/:page_id/export/tei", get(export_tei_ep))
        .route("/api/pages/:page_id/export/hocr", get(export_hocr_ep))
        .route("/api/pages/:page_id/export/svg", get(export_svg_ep))
        .route("/api/pages/:page_id/export/markdown", get(export_markdown_ep))
        .route("/api/pages/:page_id/validate-alto", get(validate_alto_ep))
        .route("/api/pages/:page_id/structure", get(inspect_structure_ep))
        .route("/api/pages/:page_id/taxonomy", get(page_taxonomy_ep))
        .route("/api/benchmark/golden", get(golden_benchmark_ep))
        .route("/api/models/list", get(list_models_ep))
}
