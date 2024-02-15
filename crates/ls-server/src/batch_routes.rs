use std::collections::BTreeMap;
use std::sync::Arc;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ls_export::{
    build_corpus_concordance, export_alto_xml, export_concordance_csv, export_mets_premis_xml,
    export_page_xml, export_plain_text, export_tei_p5_xml, CoordinateSpace, CorpusConcordance,
};
use ls_infer::{profile_architecture_compute, InferenceResourceEstimate};
use ls_types::ModelArchitecture;
use serde::Deserialize;

use crate::{ApiError, AppState};

#[derive(Deserialize)]
pub struct ProfileQuery {
    #[serde(default = "default_profile_width")]
    pub width_px: u32,
}

fn default_profile_width() -> u32 {
    320
}

async fn export_mets_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let txt = export_plain_text(&doc, true);
    let alto = export_alto_xml(&doc, CoordinateSpace::Original);
    let page_xml = export_page_xml(&doc, CoordinateSpace::Original);
    let tei = export_tei_p5_xml(&doc);

    let mut map = BTreeMap::new();
    map.insert("transcript.txt".into(), ("TEXT", "text/plain", txt.as_bytes()));
    map.insert("transcript.alto.xml".into(), ("ALTO", "application/xml", alto.as_bytes()));
    map.insert("layout.page.xml".into(), ("PAGEXML", "application/xml", page_xml.as_bytes()));
    map.insert("transcript.tei.xml".into(), ("TEI", "application/xml", tei.as_bytes()));

    let xml = export_mets_premis_xml(&doc, &map);
    Ok(([(header::CONTENT_TYPE, "application/xml; charset=utf-8")], xml).into_response())
}

async fn concordance_json_ep(
    State(st): State<Arc<AppState>>,
) -> Result<Json<CorpusConcordance>, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    let conc = build_corpus_concordance(&docs, CoordinateSpace::Original, 3);
    Ok(Json(conc))
}

async fn concordance_csv_ep(
    State(st): State<Arc<AppState>>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    let conc = build_corpus_concordance(&docs, CoordinateSpace::Original, 3);
    let csv = export_concordance_csv(&conc);
    Ok(([(header::CONTENT_TYPE, "text/csv; charset=utf-8")], csv).into_response())
}

async fn model_compute_profile_ep(
    Query(q): Query<ProfileQuery>,
) -> Json<Vec<InferenceResourceEstimate>> {
    let profiles = vec![
        profile_architecture_compute(ModelArchitecture::ConvBiGruCtc, q.width_px),
        profile_architecture_compute(ModelArchitecture::VitSeqCtc, q.width_px),
    ];
    Json(profiles)
}

pub fn batch_and_concordance_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/pages/:page_id/export/mets", get(export_mets_ep))
        .route("/api/concordance", get(concordance_json_ep))
        .route("/api/concordance.csv", get(concordance_csv_ep))
        .route("/api/models/profile", get(model_compute_profile_ep))
}
