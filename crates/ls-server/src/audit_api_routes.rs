use std::sync::Arc;

use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ls_export::export_multipage_html_flipbook;
use ls_store::{compile_operator_forensics, export_revisions_audit_csv, OperatorForensicsReport};
use ls_types::{build_script_capability_matrix, ScriptCapabilityMatrix};

use crate::{ApiError, AppState};

async fn operator_forensics_ep(
    State(st): State<Arc<AppState>>,
) -> Result<Json<OperatorForensicsReport>, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    Ok(Json(compile_operator_forensics(&docs)))
}

async fn export_revisions_csv_ep(
    State(st): State<Arc<AppState>>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    let csv = export_revisions_audit_csv(&docs);
    Ok(([(header::CONTENT_TYPE, "text/csv; charset=utf-8")], csv).into_response())
}

async fn export_flipbook_html_ep(
    State(st): State<Arc<AppState>>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    let html = export_multipage_html_flipbook("Line Scribe Archival Flipbook", &docs);
    Ok(([(header::CONTENT_TYPE, "text/html; charset=utf-8")], html).into_response())
}

async fn script_capabilities_ep() -> Json<ScriptCapabilityMatrix> {
    Json(build_script_capability_matrix())
}

pub fn audit_and_compliance_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/audit/forensics", get(operator_forensics_ep))
        .route("/api/audit/revisions.csv", get(export_revisions_csv_ep))
        .route("/api/export/flipbook.html", get(export_flipbook_html_ep))
        .route("/api/capabilities/scripts", get(script_capabilities_ep))
}
