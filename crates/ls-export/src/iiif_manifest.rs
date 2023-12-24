use ls_types::{LsResult, PageDocument};
use serde_json::json;

use crate::alto::CoordinateSpace;

/// Export IIIF Presentation API v3.0 Manifest JSON-LD with W3C Web Annotation line and word targets,
/// enabling archival digital humanities viewers (Mirador / Universal Viewer) to overlay Line Scribe
/// transcripts directly on photographed manuscript canvases.
pub fn export_iiif_v3_manifest(
    doc: &PageDocument,
    canvas_base_uri: &str,
    space: CoordinateSpace,
) -> LsResult<String> {
    let (cw, ch, space_tag) = match space {
        CoordinateSpace::Original => (doc.original_width, doc.original_height, "original"),
        CoordinateSpace::Dewarped => (doc.dewarped_width, doc.dewarped_height, "dewarped"),
    };
    let base = canvas_base_uri.trim_end_matches('/');
    let canvas_id = format!("{base}/canvases/{}", doc.page_id);

    let mut items = Vec::new();
    let mut sorted = doc.lines.clone();
    sorted.sort_by_key(|l| l.reading_order);

    for l in &sorted {
        let excluded = doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == l.line_id)
            .is_some_and(|s| s.excluded);
        if excluded {
            continue;
        }
        let b = match space {
            CoordinateSpace::Original => l.original_bbox,
            CoordinateSpace::Dewarped => l.dewarped_bbox,
        };
        let xywh = format!(
            "#xywh={},{},{},{}",
            b.x.round() as i64,
            b.y.round() as i64,
            b.width.round().max(1.0) as i64,
            b.height.round().max(1.0) as i64
        );
        items.push(json!({
            "id": format!("{canvas_id}/annotations/{}", l.line_id),
            "type": "Annotation",
            "motivation": "supplementing",
            "body": {
                "type": "TextualBody",
                "value": l.effective_text,
                "recognized_text": l.recognized_text,
                "corrected": l.corrected_text.is_some(),
                "confidence": l.confidence,
                "confidence_lineage_hash": l.confidence_lineage_hash,
                "format": "text/plain",
                "language": "en"
            },
            "target": format!("{canvas_id}{xywh}")
        }));
    }

    let manifest = json!({
        "@context": "http://iiif.io/api/presentation/3/context.json",
        "id": format!("{base}/manifests/{}.json", doc.page_id),
        "type": "Manifest",
        "label": { "en": [format!("Line Scribe Page: {}", doc.source_filename)] },
        "metadata": [
            { "label": { "en": ["Input SHA-256"] }, "value": { "none": [doc.input_sha256] } },
            { "label": { "en": ["Coordinate Space"] }, "value": { "en": [space_tag] } },
            { "label": { "en": ["Round-Trip Max Error px"] }, "value": { "none": [format!("{:.4}", doc.round_trip_audit.max_error_px)] } }
        ],
        "items": [{
            "id": canvas_id,
            "type": "Canvas",
            "width": cw,
            "height": ch,
            "annotations": [{
                "id": format!("{canvas_id}/annopage/1"),
                "type": "AnnotationPage",
                "items": items
            }]
        }]
    });
    Ok(serde_json::to_string_pretty(&manifest)?)
}
