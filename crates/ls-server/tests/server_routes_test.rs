use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ls_server::{build_router, AppState};
use ls_store::{SafeTempDir, WorkbenchStore};
use ls_types::LineScribeConfig;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn http_request(addr: &str, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = if body.is_empty() {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    let raw = String::from_utf8_lossy(&buf).to_string();
    let status = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);
    let body_text = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    (status, body_text)
}

#[tokio::test]
async fn server_endpoints_serve_demo_exports_and_validation() {
    let tmp = SafeTempDir::new("ls-server-http").unwrap();
    let store = WorkbenchStore::open(&tmp.path).unwrap();
    let state = Arc::new(AppState {
        store: Mutex::new(store),
        model: None,
        models_dir: PathBuf::from("../../models/trained"),
        state_dir: tmp.path.clone(),
        config: LineScribeConfig::default(),
    });
    let app = build_router(state, None);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (st, health_body) = http_request(&addr, "GET", "/api/health", "").await;
    assert_eq!(st, 200);
    assert!(health_body.contains("status"));

    let (st2, demo_body) =
        http_request(&addr, "POST", "/api/pages/demo-oblique", r#"{"allow_duplicate":true}"#).await;
    assert_eq!(st2, 200, "demo err: {demo_body}");
    assert!(demo_body.contains("oblique-demo-page"));

    let (st3, alto_val) = http_request(&addr, "GET", "/api/pages/oblique-demo-page/validate-alto", "").await;
    assert_eq!(st3, 200, "alto val err: {alto_val}");
    assert!(alto_val.contains("\"valid\":true"));

    let (st4, tei) = http_request(&addr, "GET", "/api/pages/oblique-demo-page/export/tei", "").await;
    assert_eq!(st4, 200);
    assert!(tei.contains("http://www.tei-c.org/ns/1.0"));

    let (st5, struct_json) = http_request(&addr, "GET", "/api/pages/oblique-demo-page/structure", "").await;
    assert_eq!(st5, 200);
    assert!(struct_json.contains("paragraphs"));

    let (st6, golden) = http_request(&addr, "GET", "/api/benchmark/golden", "").await;
    assert_eq!(st6, 200);
    assert!(golden.contains("\"all_passed\":true"));

    let (st7, iiif) = http_request(&addr, "GET", "/api/pages/oblique-demo-page/export/iiif", "").await;
    assert_eq!(st7, 200);
    assert!(iiif.contains("Manifest"));

    let (st8, search_res) = http_request(&addr, "GET", "/api/search?q=Vance", "").await;
    assert_eq!(st8, 200);
    assert!(search_res.contains("hits"));

    let (st9, health_mat) = http_request(&addr, "GET", "/api/corpus/health", "").await;
    assert_eq!(st9, 200);
    assert!(health_mat.contains("overall"));

    let (st10, mets_xml) = http_request(&addr, "GET", "/api/pages/oblique-demo-page/export/mets", "").await;
    assert_eq!(st10, 200);
    assert!(mets_xml.contains("http://www.loc.gov/METS/"));

    let (st11, conc) = http_request(&addr, "GET", "/api/concordance", "").await;
    assert_eq!(st11, 200);
    assert!(conc.contains("unique_terms"));

    let (st12, prof) = http_request(&addr, "GET", "/api/models/profile?width_px=320", "").await;
    assert_eq!(st12, 200);
    assert!(prof.contains("total_macs"));

    let (st13, forensics) = http_request(&addr, "GET", "/api/audit/forensics", "").await;
    assert_eq!(st13, 200);
    assert!(forensics.contains("total_pages"));

    let (st14, flipbook) = http_request(&addr, "GET", "/api/export/flipbook.html", "").await;
    assert_eq!(st14, 200);
    assert!(flipbook.contains("Line Scribe Archival Flipbook"));

    let (st15, scripts) = http_request(&addr, "GET", "/api/capabilities/scripts", "").await;
    assert_eq!(st15, 200);
    assert!(scripts.contains("active_scripts"));
    assert!(scripts.contains("gated_scripts"));
    assert!(scripts.to_lowercase().contains("latin"));
}
