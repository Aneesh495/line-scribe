use std::sync::Arc;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ls_eval::{compute_corpus_health_matrix, CorpusHealthMatrix};
use ls_export::{
    export_iiif_v3_manifest, export_revision_diff_html, CoordinateSpace,
};
use ls_layout::{extract_ledger_table_from_transcripts, ExtractedLedgerTable};
use ls_store::{
    build_revision_hash_chain, ArchiveSearchIndex, ProvenanceChainReceipt, SearchHit,
};
use serde::{Deserialize, Serialize};

use crate::{ApiError, AppState};

#[derive(Deserialize)]
pub struct SearchQuery {
    pub q: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
}

fn default_limit() -> usize {
    12
}

#[derive(Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub hits: Vec<SearchHit>,
}

async fn search_archive_ep(
    State(st): State<Arc<AppState>>,
    Query(params): Query<SearchQuery>,
) -> Result<Json<SearchResponse>, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    let index = ArchiveSearchIndex::build(&docs);
    let hits = index.search(&params.q, params.limit.clamp(1, 50));
    Ok(Json(SearchResponse {
        query: params.q,
        hits,
    }))
}

async fn export_iiif_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let json = export_iiif_v3_manifest(&doc, "/api/iiif", CoordinateSpace::Original)?;
    Ok((
        [(header::CONTENT_TYPE, "application/ld+json; charset=utf-8")],
        json,
    )
        .into_response())
}

async fn export_diff_html_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let html = export_revision_diff_html(&doc);
    Ok(([(header::CONTENT_TYPE, "text/html; charset=utf-8")], html).into_response())
}

async fn page_ledger_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<ExtractedLedgerTable>, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    let table = extract_ledger_table_from_transcripts(
        &page_id,
        &doc.lines,
        &doc.transform_chain,
        36.0,
    );
    Ok(Json(table))
}

async fn provenance_chain_ep(
    State(st): State<Arc<AppState>>,
    AxumPath(page_id): AxumPath<String>,
) -> Result<Json<ProvenanceChainReceipt>, ApiError> {
    let store = st.store.lock().unwrap();
    let doc = store.load_page(&page_id)?;
    Ok(Json(build_revision_hash_chain(&doc.page_id, &doc.revisions)))
}

async fn corpus_health_ep(
    State(st): State<Arc<AppState>>,
) -> Result<Json<CorpusHealthMatrix>, ApiError> {
    let store = st.store.lock().unwrap();
    let docs = store.list_all_documents()?;
    Ok(Json(compute_corpus_health_matrix(&docs)))
}

pub fn search_and_provenance_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/search", get(search_archive_ep))
        .route("/api/pages/:page_id/export/iiif", get(export_iiif_ep))
        .route("/api/pages/:page_id/export/diff-html", get(export_diff_html_ep))
        .route("/api/pages/:page_id/ledger", get(page_ledger_ep))
        .route("/api/pages/:page_id/provenance-chain", get(provenance_chain_ep))
        .route("/api/corpus/health", get(corpus_health_ep))
}
