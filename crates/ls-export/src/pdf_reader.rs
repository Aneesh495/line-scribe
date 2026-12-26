use std::io::Read;

use flate2::read::ZlibDecoder;
use ls_types::{BBox, LineScribeError, LsResult};

#[derive(Debug, Clone)]
pub struct ParsedPdfObject {
    pub object_id: usize,
    pub dictionary: String,
    pub stream_raw: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct ParsedPdfDocument {
    pub page_count: usize,
    pub media_boxes: Vec<BBox>,
    pub objects: Vec<ParsedPdfObject>,
    pub decoded_text_blocks: Vec<String>,
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

/// Independent low-level PDF 1.4 structural reader operating on exact byte offsets:
/// parses object headers, decompresses FlateDecode streams, and extracts MediaBox + text blocks.
pub fn parse_pdf_structure(pdf_bytes: &[u8]) -> LsResult<ParsedPdfDocument> {
    if !pdf_bytes.starts_with(b"%PDF-") {
        return Err(LineScribeError::verification("not a valid %PDF- header"));
    }
    if find_bytes(pdf_bytes, b"%%EOF").is_none() || find_bytes(pdf_bytes, b"startxref").is_none() {
        return Err(LineScribeError::verification(
            "PDF missing xref or %%EOF trailer",
        ));
    }

    let mut media_boxes = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = find_bytes(&pdf_bytes[search_from..], b"/MediaBox [") {
        let start = search_from + rel + b"/MediaBox [".len();
        if let Some(end_rel) = find_bytes(&pdf_bytes[start..], b"]") {
            let box_str = String::from_utf8_lossy(&pdf_bytes[start..start + end_rel]);
            let nums: Vec<f64> = box_str
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            if nums.len() == 4 {
                media_boxes.push(BBox::new(
                    nums[0],
                    nums[1],
                    nums[2] - nums[0],
                    nums[3] - nums[1],
                ));
            }
            search_from = start + end_rel;
        } else {
            break;
        }
    }

    let mut objects = Vec::new();
    let mut decoded_text_blocks = Vec::new();
    let mut cursor = 0usize;
    while let Some(obj_rel) = find_bytes(&pdf_bytes[cursor..], b" 0 obj\n") {
        let header_end = cursor + obj_rel + b" 0 obj\n".len();
        let prefix = String::from_utf8_lossy(&pdf_bytes[cursor..cursor + obj_rel]);
        let obj_id = prefix
            .split_whitespace()
            .last()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);

        let Some(end_rel) = find_bytes(&pdf_bytes[header_end..], b"\nendobj") else {
            break;
        };
        let body_end = header_end + end_rel;
        let body_bytes = &pdf_bytes[header_end..body_end];
        let is_image = find_bytes(body_bytes, b"/Subtype /Image").is_some();
        let is_flate = find_bytes(body_bytes, b"/FlateDecode").is_some();

        let dict_end = find_bytes(body_bytes, b"stream\n").unwrap_or(body_bytes.len());
        let dict_str = String::from_utf8_lossy(&body_bytes[..dict_end])
            .lines()
            .next()
            .unwrap_or("")
            .to_string();

        let stream_raw = if let Some(st_rel) = find_bytes(body_bytes, b"stream\n") {
            let st_start = header_end + st_rel + b"stream\n".len();
            if let Some(end_st_rel) = rfind_bytes(&pdf_bytes[st_start..body_end], b"\nendstream") {
                let raw_slice = &pdf_bytes[st_start..st_start + end_st_rel];
                if is_flate && !is_image {
                    let mut dec = ZlibDecoder::new(raw_slice);
                    let mut out = Vec::new();
                    let _ = dec.read_to_end(&mut out);
                    Some(out)
                } else {
                    Some(raw_slice.to_vec())
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(ref sb) = stream_raw {
            if !is_image {
                let s = String::from_utf8_lossy(sb);
                if s.contains("BT\n") && s.contains(" Tj") {
                    decoded_text_blocks.push(s.into_owned());
                }
            }
        }

        objects.push(ParsedPdfObject {
            object_id: obj_id,
            dictionary: dict_str,
            stream_raw,
        });
        cursor = body_end + b"\nendobj".len();
    }

    Ok(ParsedPdfDocument {
        page_count: media_boxes.len(),
        media_boxes,
        objects,
        decoded_text_blocks,
    })
}
