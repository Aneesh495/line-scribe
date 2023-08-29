use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use ls_geom::GrayBuffer;
use ls_types::{LineScribeError, LsResult, PageDocument};

use crate::alto::CoordinateSpace;

fn pdf_escape(s: &str) -> String {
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

/// Export a multi-page Searchable PDF book combining multiple processed PageDocuments
/// and their corresponding raster buffers in reading order with page-level outlines.
pub fn export_multipage_searchable_pdf(
    pages: &[(&PageDocument, &GrayBuffer)],
    space: CoordinateSpace,
    document_title: &str,
) -> LsResult<Vec<u8>> {
    if pages.is_empty() {
        return Err(LineScribeError::invalid_input(
            "cannot export multipage PDF with zero pages",
        ));
    }

    let mut pdf: Vec<u8> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    let mut offsets: Vec<usize> = vec![0];

    let push_obj = |pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };

    // Reserve fixed IDs:
    // 1: Catalog, 2: Pages, 3: Font (/Helvetica), 4: Info
    // Per page i (0..N): base = 5 + i*3 -> [PageObj, ImageXObj, ContentObj]
    let n = pages.len();
    let page_ids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 5 + i * 3)).collect();

    push_obj(&mut pdf, &mut offsets, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    push_obj(
        &mut pdf,
        &mut offsets,
        2,
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", page_ids.join(" "), n).as_bytes(),
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        3,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        4,
        format!(
            "<< /Title ({}) /Producer (Line Scribe) >>",
            pdf_escape(document_title)
        )
        .as_bytes(),
    );

    for (i, (doc, gray)) in pages.iter().enumerate() {
        let base_id = 5 + i * 3;
        let page_obj_id = base_id;
        let img_obj_id = base_id + 1;
        let content_obj_id = base_id + 2;

        let pw = gray.width as f64;
        let ph = gray.height as f64;

        let raw_gray: Vec<u8> = gray
            .data
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw_gray)?;
        let img_compressed = enc.finish()?;

        let mut stream = format!("q\n{pw:.2} 0 0 {ph:.2} 0 0 cm\n/Im0 Do\nQ\n");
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
                let txt = w.effective_text.trim();
                if txt.is_empty() {
                    continue;
                }
                let wb = match space {
                    CoordinateSpace::Original => w.original_bbox,
                    CoordinateSpace::Dewarped => w.dewarped_bbox,
                };
                let font_size = (wb.height * 0.72).clamp(6.0, 96.0);
                let est_w = (txt.chars().count().max(1) as f64) * font_size * 0.52;
                let sx = (wb.width / est_w).clamp(0.25, 4.0);
                let px = wb.x.max(0.0);
                let py = (ph - (wb.y + wb.height * 0.80)).clamp(1.0, ph - 1.0);
                stream.push_str(&format!(
                    "BT\n/F1 {font_size:.3} Tf\n3 Tr\n{sx:.4} 0 0 1 {px:.3} {py:.3} Tm\n({}) Tj\nET\n",
                    pdf_escape(txt)
                ));
            }
        }

        push_obj(
            &mut pdf,
            &mut offsets,
            page_obj_id,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2} {ph:.2}] /Resources << /Font << /F1 3 0 R >> /XObject << /Im0 {img_obj_id} 0 R >> >> /Contents {content_obj_id} 0 R >>"
            )
            .as_bytes(),
        );

        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!(
                "{img_obj_id} 0 obj\n<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
                gray.width,
                gray.height,
                img_compressed.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&img_compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        let s_bytes = stream.as_bytes();
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!(
                "{content_obj_id} 0 obj\n<< /Length {} >>\nstream\n",
                s_bytes.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(s_bytes);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }

    let xref_offset = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets.iter().skip(1) {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    Ok(pdf)
}
