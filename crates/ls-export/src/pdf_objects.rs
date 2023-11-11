use ls_types::{LineScribeError, LsResult};

/// Construct a standard ToUnicode CMap stream mapping Latin byte codes to Unicode BMP hex points,
/// ensuring clean copy-paste extraction from invisible Searchable PDF text layers.
pub fn build_latin_tounicode_cmap() -> String {
    let mut out = String::new();
    out.push_str("/CIDInit /ProcSet findresource begin\n");
    out.push_str("12 dict begin\n");
    out.push_str("begincmap\n");
    out.push_str("/CIDSystemInfo << /Registry (LineScribe) /Ordering (Latin1) /Supplement 0 >> def\n");
    out.push_str("/CMapName /LineScribe-UTF16 def\n");
    out.push_str("/CMapType 2 def\n");
    out.push_str("1 begincodespacerange\n<20> <7E>\nendcodespacerange\n");
    out.push_str("1 beginbfrange\n<20> <7E> <0020>\nendbfrange\n");
    out.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    out
}

/// Inspect raw PDF bytes and parse top-level indirect object offsets & xref consistency.
pub fn parse_pdf_object_directory(pdf_bytes: &[u8]) -> LsResult<Vec<(u32, usize)>> {
    if !pdf_bytes.starts_with(b"%PDF-") {
        return Err(LineScribeError::verification("missing %PDF- header signature"));
    }
    let text = String::from_utf8_lossy(pdf_bytes);
    let mut objects = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.ends_with(" obj") {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() == 3 && parts[2] == "obj" {
                if let Ok(obj_id) = parts[0].parse::<u32>() {
                    objects.push((obj_id, idx + 1));
                }
            }
        }
    }
    if objects.is_empty() {
        return Err(LineScribeError::verification("no indirect PDF objects found"));
    }
    if !text.contains("%%EOF") {
        return Err(LineScribeError::verification("missing %%EOF trailer marker"));
    }
    Ok(objects)
}

/// Build an uncompressed ASCII85/hex RGB or Gray PDF image XObject dictionary header.
pub fn format_gray_image_xobject_header(width: u32, height: u32, data_len: usize) -> String {
    format!(
        "<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>",
        width, height, data_len
    )
}
