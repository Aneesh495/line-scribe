use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use ls_geom::GrayBuffer;
use ls_types::{BBox, LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

use crate::alto::CoordinateSpace;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdfAlignmentAudit {
    pub coordinate_space: String,
    pub page_width_pt: f64,
    pub page_height_pt: f64,
    pub expected_words: usize,
    pub matched_words: usize,
    pub min_iou: f64,
    pub max_center_error_px: f64,
    pub mean_center_error_px: f64,
    pub passed: bool,
    pub mismatches: Vec<String>,
}

fn pdf_escape_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let ascii = if ch.is_ascii() && !ch.is_ascii_control() {
            ch
        } else {
            '?'
        };
        match ascii {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            _ => out.push(ascii),
        }
    }
    out
}

fn pdf_unescape_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(nxt) = chars.next() {
                out.push(nxt);
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Generate a valid PDF 1.4 searchable document embedding the raster image and an invisible
/// text layer (`3 Tr`) aligned word-for-word to either Original or Dewarped page coordinates.
pub fn export_searchable_pdf(
    doc: &PageDocument,
    page_gray: &GrayBuffer,
    space: CoordinateSpace,
) -> LsResult<Vec<u8>> {
    let pw = page_gray.width as f64;
    let ph = page_gray.height as f64;

    // Compress grayscale image bytes using zlib FlateDecode
    let raw_gray: Vec<u8> = page_gray
        .data
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&raw_gray)?;
    let img_compressed = encoder.finish()?;

    // Build page content stream: draw raster image full page, then overlay invisible aligned text
    let mut content = String::new();
    content.push_str(&format!("q\n{pw:.2} 0 0 {ph:.2} 0 0 cm\n/Im0 Do\nQ\n"));

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);

    for line in &lines_sorted {
        let excluded = doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == line.line_id)
            .is_some_and(|s| s.excluded);
        if excluded {
            continue;
        }
        for w in &line.words {
            let text = w.effective_text.trim();
            if text.is_empty() {
                continue;
            }
            let wb = match space {
                CoordinateSpace::Original => w.original_bbox,
                CoordinateSpace::Dewarped => w.dewarped_bbox,
            };
            let font_size = (wb.height * 0.72).clamp(2.5, 96.0);
            // Approximate Helvetica glyph width ~ 0.52 * font_size per char; scale horizontally to match wb.width
            let est_unscaled_w = (text.chars().count().max(1) as f64) * font_size * 0.52;
            let sx = (wb.width / est_unscaled_w).clamp(0.05, 16.0);
            let pdf_x = wb.x.max(0.0);
            let pdf_y_baseline = (ph - (wb.y + wb.height * 0.80)).clamp(1.0, ph - 1.0);
            content.push_str(&format!(
                "BT\n/F1 {font_size:.3} Tf\n3 Tr\n{sx:.4} 0 0 1 {pdf_x:.3} {pdf_y_baseline:.3} Tm\n({}) Tj\nET\n",
                pdf_escape_literal(text)
            ));
        }
    }

    let content_bytes = content.as_bytes();

    // Assemble PDF objects and cross-reference table cleanly.
    let mut pdf: Vec<u8> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    let mut offsets: Vec<usize> = vec![0]; // obj 0 is free head

    let push_obj = |pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };

    push_obj(
        &mut pdf,
        &mut offsets,
        1,
        b"<< /Type /Catalog /Pages 2 0 R >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        2,
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        3,
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2} {ph:.2}] /Resources << /Font << /F1 4 0 R >> /XObject << /Im0 5 0 R >> >> /Contents 6 0 R >>"
        )
        .as_bytes(),
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        4,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );

    // Obj 5: Image XObject
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
            page_gray.width,
            page_gray.height,
            img_compressed.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&img_compressed);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    // Obj 6: Page content stream (uncompressed for deterministic inspectability + fast verification)
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Length {} >>\nstream\n",
            content_bytes.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(content_bytes);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_offset = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets.iter().skip(1) {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );

    Ok(pdf)
}

#[derive(Debug)]
struct ExtractedPdfWord {
    text: String,
    bbox: BBox,
}

fn extract_pdf_words(pdf_bytes: &[u8]) -> LsResult<(f64, f64, Vec<ExtractedPdfWord>)> {
    let text = String::from_utf8_lossy(pdf_bytes);
    let mb_marker = "/MediaBox [";
    let mb_idx = text
        .find(mb_marker)
        .ok_or_else(|| LineScribeError::verification("PDF missing /MediaBox"))?;
    let mb_rest = &text[mb_idx + mb_marker.len()..];
    let mb_end = mb_rest
        .find(']')
        .ok_or_else(|| LineScribeError::verification("malformed /MediaBox"))?;
    let mb_nums: Vec<f64> = mb_rest[..mb_end]
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if mb_nums.len() != 4 {
        return Err(LineScribeError::verification("invalid /MediaBox coordinates"));
    }
    let pw = mb_nums[2];
    let ph = mb_nums[3];

    let mut extracted = Vec::new();
    let mut cursor = 0usize;
    while let Some(bt_rel) = text[cursor..].find("BT\n") {
        let bt_start = cursor + bt_rel;
        let Some(et_rel) = text[bt_start..].find("\nET") else {
            break;
        };
        let block = &text[bt_start..bt_start + et_rel];
        cursor = bt_start + et_rel + 3;

        let mut font_size = 12.0f64;
        let mut sx = 1.0f64;
        let mut pdf_x = 0.0f64;
        let mut pdf_y_base = 0.0f64;
        let mut word_txt = String::new();

        for line in block.lines() {
            let trimmed = line.trim();
            if trimmed.ends_with(" Tf") {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() >= 3 {
                    font_size = parts[1].parse::<f64>().unwrap_or(12.0);
                }
            } else if trimmed.ends_with(" Tm") {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() >= 7 {
                    sx = parts[0].parse::<f64>().unwrap_or(1.0);
                    pdf_x = parts[4].parse::<f64>().unwrap_or(0.0);
                    pdf_y_base = parts[5].parse::<f64>().unwrap_or(0.0);
                }
            } else if trimmed.starts_with('(') && trimmed.ends_with(") Tj") {
                let inner = &trimmed[1..trimmed.len() - 4];
                word_txt = pdf_unescape_literal(inner);
            }
        }

        if !word_txt.is_empty() {
            let box_h = (font_size / 0.72).max(4.0);
            let box_w = ((word_txt.chars().count().max(1) as f64) * font_size * 0.52 * sx).max(4.0);
            let y_top = ph - pdf_y_base - box_h * 0.80;
            extracted.push(ExtractedPdfWord {
                text: word_txt,
                bbox: BBox::new(pdf_x, y_top, box_w, box_h),
            });
        }
    }

    Ok((pw, ph, extracted))
}

/// Independently verify that every non-excluded word in `doc` appears in the Searchable PDF
/// with matching text and aligned bounding box in the chosen coordinate space.
pub fn verify_searchable_pdf_alignment(
    doc: &PageDocument,
    pdf_bytes: &[u8],
    space: CoordinateSpace,
    max_center_tol_px: f64,
    min_iou_thresh: f64,
) -> LsResult<PdfAlignmentAudit> {
    let (pw, ph, pdf_words) = extract_pdf_words(pdf_bytes)?;

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);

    let mut expected: Vec<(String, BBox)> = Vec::new();
    for line in &lines_sorted {
        let excluded = doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == line.line_id)
            .is_some_and(|s| s.excluded);
        if excluded {
            continue;
        }
        for w in &line.words {
            let t = w.effective_text.trim();
            if t.is_empty() {
                continue;
            }
            let b = match space {
                CoordinateSpace::Original => w.original_bbox,
                CoordinateSpace::Dewarped => w.dewarped_bbox,
            };
            expected.push((t.to_string(), b));
        }
    }

    let mut mismatches = Vec::new();
    if pdf_words.len() != expected.len() {
        mismatches.push(format!(
            "word count mismatch: expected {} words in PDF, found {}",
            expected.len(),
            pdf_words.len()
        ));
    }

    let mut matched = 0usize;
    let mut min_iou = 1.0f64;
    let mut max_center_err = 0.0f64;
    let mut sum_center_err = 0.0f64;

    for (i, (exp_txt, exp_box)) in expected.iter().enumerate() {
        let Some(pw_entry) = pdf_words.get(i) else {
            break;
        };
        if &pw_entry.text != exp_txt {
            mismatches.push(format!(
                "word[{i}] text mismatch: expected '{}', PDF has '{}'",
                exp_txt, pw_entry.text
            ));
            continue;
        }
        let iou = exp_box.iou(&pw_entry.bbox);
        let cerr = exp_box.center().dist(&pw_entry.bbox.center());
        min_iou = min_iou.min(iou);
        max_center_err = max_center_err.max(cerr);
        sum_center_err += cerr;

        if iou < min_iou_thresh || cerr > max_center_tol_px {
            mismatches.push(format!(
                "word[{i}] '{}' alignment drift: iou={iou:.3} (< {min_iou_thresh:.2}), center_err={cerr:.2}px (> {max_center_tol_px:.2}px)",
                exp_txt
            ));
        } else {
            matched += 1;
        }
    }

    let n = expected.len().max(1);
    let passed = mismatches.is_empty() && matched == expected.len();
    Ok(PdfAlignmentAudit {
        coordinate_space: format!("{space:?}"),
        page_width_pt: pw,
        page_height_pt: ph,
        expected_words: expected.len(),
        matched_words: matched,
        min_iou: if expected.is_empty() { 1.0 } else { min_iou },
        max_center_error_px: max_center_err,
        mean_center_error_px: sum_center_err / (n as f64),
        passed,
        mismatches,
    })
}
