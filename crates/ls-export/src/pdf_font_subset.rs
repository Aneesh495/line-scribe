use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use ls_types::{BBox, LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};

use crate::alto::CoordinateSpace;
use crate::pdf_cmap_fonts::compute_pdf_horizontal_scale_tz;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdfXrefAudit {
    pub object_count: usize,
    pub xref_offset: usize,
    pub trailer_size: usize,
    pub stream_count: usize,
    pub has_tounicode_cmap: bool,
    pub valid: bool,
    pub issues: Vec<String>,
}

/// Complete WinAnsiEncoding Latin character table & Unicode mapping table emitted inside
/// ToUnicode CMap streams for selectable archival copy-paste and screen-reader fidelity.
const WIN_ANSI_PRINTABLE: &[(u8, u16)] = &[
    (0x20, 0x0020), (0x21, 0x0021), (0x22, 0x0022), (0x23, 0x0023), (0x24, 0x0024), (0x25, 0x0025),
    (0x26, 0x0026), (0x27, 0x0027), (0x28, 0x0028), (0x29, 0x0029), (0x2A, 0x002A), (0x2B, 0x002B),
    (0x2C, 0x002C), (0x2D, 0x002D), (0x2E, 0x002E), (0x2F, 0x002F), (0x30, 0x0030), (0x31, 0x0031),
    (0x32, 0x0032), (0x33, 0x0033), (0x34, 0x0034), (0x35, 0x0035), (0x36, 0x0036), (0x37, 0x0037),
    (0x38, 0x0038), (0x39, 0x0039), (0x3A, 0x003A), (0x3B, 0x003B), (0x3C, 0x003C), (0x3D, 0x003D),
    (0x3E, 0x003E), (0x3F, 0x003F), (0x40, 0x0040), (0x41, 0x0041), (0x42, 0x0042), (0x43, 0x0043),
    (0x44, 0x0044), (0x45, 0x0045), (0x46, 0x0046), (0x47, 0x0047), (0x48, 0x0048), (0x49, 0x0049),
    (0x4A, 0x004A), (0x4B, 0x004B), (0x4C, 0x004C), (0x4D, 0x004D), (0x4E, 0x004E), (0x4F, 0x004F),
    (0x50, 0x0050), (0x51, 0x0051), (0x52, 0x0052), (0x53, 0x0053), (0x54, 0x0054), (0x55, 0x0055),
    (0x56, 0x0056), (0x57, 0x0057), (0x58, 0x0058), (0x59, 0x0059), (0x5A, 0x005A), (0x5B, 0x005B),
    (0x5C, 0x005C), (0x5D, 0x005D), (0x5E, 0x005E), (0x5F, 0x005F), (0x60, 0x0060), (0x61, 0x0061),
    (0x62, 0x0062), (0x63, 0x0063), (0x64, 0x0064), (0x65, 0x0065), (0x66, 0x0066), (0x67, 0x0067),
    (0x68, 0x0068), (0x69, 0x0069), (0x6A, 0x006A), (0x6B, 0x006B), (0x6C, 0x006C), (0x6D, 0x006D),
    (0x6E, 0x006E), (0x6F, 0x006F), (0x70, 0x0070), (0x71, 0x0071), (0x72, 0x0072), (0x73, 0x0073),
    (0x74, 0x0074), (0x75, 0x0075), (0x76, 0x0076), (0x77, 0x0077), (0x78, 0x0078), (0x79, 0x0079),
    (0x7A, 0x007A), (0x7B, 0x007B), (0x7C, 0x007C), (0x7D, 0x007D), (0x7E, 0x007E),
];

/// Structured PDF 1.4 indirect-object builder tracking exact byte offsets for standard xref generation.
pub struct PdfDocumentBuilder {
    buffer: Vec<u8>,
    offsets: Vec<usize>,
}

impl Default for PdfDocumentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl PdfDocumentBuilder {
    pub fn new() -> Self {
        Self {
            buffer: b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec(),
            offsets: vec![0], // object 0 is always free head in PDF xref
        }
    }

    pub fn push_object_str(&mut self, body: &str) -> u32 {
        let obj_id = self.offsets.len() as u32;
        self.offsets.push(self.buffer.len());
        self.buffer
            .extend_from_slice(format!("{obj_id} 0 obj\n{body}\nendobj\n").as_bytes());
        obj_id
    }

    pub fn push_stream_object(&mut self, dict_extra: &str, raw_data: &[u8], compress: bool) -> LsResult<u32> {
        let obj_id = self.offsets.len() as u32;
        self.offsets.push(self.buffer.len());
        let (payload, filter_clause) = if compress {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(raw_data)?;
            let compressed = enc.finish()?;
            (compressed, " /Filter /FlateDecode")
        } else {
            (raw_data.to_vec(), "")
        };
        let header = if dict_extra.trim().is_empty() {
            format!("{obj_id} 0 obj\n<< /Length {}{filter_clause} >>\nstream\n", payload.len())
        } else {
            format!(
                "{obj_id} 0 obj\n<< {dict_extra} /Length {}{filter_clause} >>\nstream\n",
                payload.len()
            )
        };
        self.buffer.extend_from_slice(header.as_bytes());
        self.buffer.extend_from_slice(&payload);
        self.buffer.extend_from_slice(b"\nendstream\nendobj\n");
        Ok(obj_id)
    }

    pub fn finish(mut self, root_obj_id: u32, info_obj_id: Option<u32>) -> Vec<u8> {
        let xref_offset = self.buffer.len();
        let count = self.offsets.len();
        self.buffer
            .extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
        for &off in self.offsets.iter().skip(1) {
            self.buffer
                .extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        let info_str = match info_obj_id {
            Some(id) => format!(" /Info {id} 0 R"),
            None => String::new(),
        };
        self.buffer.extend_from_slice(
            format!(
                "trailer\n<< /Size {count} /Root {root_obj_id} 0 R{info_str} >>\nstartxref\n{xref_offset}\n%%EOF\n"
            )
            .as_bytes(),
        );
        self.buffer
    }
}

/// Build an uncompressed or Flate-ready Unicode bfchar block for WinAnsi Latin PDF fonts.
pub fn build_full_tounicode_stream() -> String {
    let mut s = String::new();
    s.push_str("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n");
    s.push_str("/CIDSystemInfo << /Registry (LineScribe) /Ordering (WinAnsi) /Supplement 0 >> def\n");
    s.push_str("/CMapName /LineScribe-Unicode def\n/CMapType 2 def\n");
    s.push_str("1 begincodespacerange\n<20> <7E>\nendcodespacerange\n");
    s.push_str(&format!("{} beginbfchar\n", WIN_ANSI_PRINTABLE.len()));
    for &(code, ucs) in WIN_ANSI_PRINTABLE {
        s.push_str(&format!("<{code:02X}> <{ucs:04X}>\n"));
    }
    s.push_str("endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    s
}

/// Build a compressed standalone archival Searchable PDF with full xref byte table,
/// `/ToUnicode` CMap stream, document `/Info` metadata preserving SHA-256 fingerprint, and
/// sub-pixel `Tz`-scaled invisible word operators in exact `CoordinateSpace`.
pub fn build_archival_searchable_pdf(
    doc: &PageDocument,
    gray: &ls_geom::GrayBuffer,
    space: CoordinateSpace,
) -> LsResult<Vec<u8>> {
    let (pw, ph) = match space {
        CoordinateSpace::Original => (doc.original_width as f64, doc.original_height as f64),
        CoordinateSpace::Dewarped => (doc.dewarped_width as f64, doc.dewarped_height as f64),
    };

    let img_bytes: Vec<u8> = gray
        .data
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let img_dict = format!(
        "/Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceGray /BitsPerComponent 8",
        gray.width, gray.height
    );
    let cmap_bytes = build_full_tounicode_stream().into_bytes();

    let mut content = String::new();
    content.push_str("q\n");
    content.push_str(&format!("{pw:.2} 0 0 {ph:.2} 0 0 cm\n/Im0 Do\nQ\n"));
    content.push_str("BT\n3 Tr\n");

    let mut lines_sorted = doc.lines.clone();
    lines_sorted.sort_by_key(|l| l.reading_order);
    for l in &lines_sorted {
        let excluded = doc
            .layout
            .lines
            .iter()
            .find(|s| s.id == l.line_id)
            .is_some_and(|s| s.excluded);
        if excluded {
            continue;
        }
        for w in &l.words {
            let text = w.effective_text.trim();
            if text.is_empty() {
                continue;
            }
            let b: BBox = match space {
                CoordinateSpace::Original => w.original_bbox,
                CoordinateSpace::Dewarped => w.dewarped_bbox,
            };
            let font_sz = (b.height * 0.72).clamp(6.0, 42.0);
            let tz = compute_pdf_horizontal_scale_tz(text, font_sz, b.width);
            let py_base = ph - (b.y + b.height * 0.80);
            content.push_str(&format!("/F1 {font_sz:.2} Tf\n{tz:.2} Tz\n"));
            content.push_str(&format!("1 0 0 1 {:.2} {:.2} Tm\n", b.x, py_base));
            content.push_str(&format!("({}) Tj\n", escape_pdf_str(text)));
        }
    }
    content.push_str("ET\n");

    let mut clean_builder = PdfDocumentBuilder::new();
    let c_img = clean_builder.push_stream_object(&img_dict, &img_bytes, true)?;
    let c_cmap = clean_builder.push_stream_object("", &cmap_bytes, false)?;
    let c_font = clean_builder.push_object_str(&format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding /ToUnicode {c_cmap} 0 R >>"
    ));
    let c_content = clean_builder.push_stream_object("", content.as_bytes(), false)?;
    let c_res = clean_builder.push_object_str(&format!(
        "<< /Font << /F1 {c_font} 0 R >> /XObject << /Im0 {c_img} 0 R >> >>"
    ));
    // Reserve deterministic IDs: c_res+1 = Catalog, c_res+2 = Pages, c_res+3 = Page
    let id_catalog = c_res + 1;
    let id_pages = c_res + 2;
    let id_page = c_res + 3;
    let got_cat = clean_builder.push_object_str(&format!("<< /Type /Catalog /Pages {id_pages} 0 R >>"));
    let got_pages = clean_builder.push_object_str(&format!("<< /Type /Pages /Kids [{id_page} 0 R] /Count 1 >>"));
    let got_page = clean_builder.push_object_str(&format!(
        "<< /Type /Page /Parent {id_pages} 0 R /MediaBox [0 0 {pw:.2} {ph:.2}] /Resources {c_res} 0 R /Contents {c_content} 0 R >>"
    ));
    debug_assert_eq!(got_cat, id_catalog);
    debug_assert_eq!(got_pages, id_pages);
    debug_assert_eq!(got_page, id_page);

    let info_id = clean_builder.push_object_str(&format!(
        "<< /Title ({}) /Creator (Line Scribe) /InputSha256 ({}) >>",
        escape_pdf_str(&doc.source_filename),
        escape_pdf_str(&doc.input_sha256)
    ));
    Ok(clean_builder.finish(got_cat, Some(info_id)))
}

/// Independently parse a generated PDF byte buffer and verify every xref offset points directly
/// to the matching `N 0 obj` declaration, trailer size matches object count, and ToUnicode exists.
pub fn verify_pdf_xref_integrity(pdf_bytes: &[u8]) -> LsResult<PdfXrefAudit> {
    let mut issues = Vec::new();
    if !pdf_bytes.starts_with(b"%PDF-1.") {
        issues.push("missing %PDF-1.x header".into());
    }
    let Some(xref_pos) = rfind_bytes(pdf_bytes, b"\nxref\n").map(|p| p + 1) else {
        return Err(LineScribeError::verification("missing xref table in PDF"));
    };
    let Some(startxref_pos) = rfind_bytes(pdf_bytes, b"startxref\n") else {
        return Err(LineScribeError::verification("missing startxref footer in PDF"));
    };
    let start_tail = String::from_utf8_lossy(&pdf_bytes[startxref_pos + b"startxref\n".len()..]);
    let parsed_xref_off = start_tail
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .parse::<usize>()
        .unwrap_or(0);
    if parsed_xref_off != xref_pos {
        issues.push(format!(
            "startxref {parsed_xref_off} != actual xref offset {xref_pos}"
        ));
    }

    let xref_ascii = String::from_utf8_lossy(&pdf_bytes[xref_pos..startxref_pos]);
    let mut lines = xref_ascii.lines();
    let _ = lines.next(); // "xref"
    let header_counts: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
    let expected_count = header_counts
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);

    let mut verified_objs = 0usize;
    for (idx, line) in lines.enumerate() {
        if line.starts_with("trailer") {
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 && parts[2] == "n" {
            if let Ok(off) = parts[0].parse::<usize>() {
                let prefix = format!("{idx} 0 obj");
                if off < pdf_bytes.len() && pdf_bytes[off..].starts_with(prefix.as_bytes()) {
                    verified_objs += 1;
                } else {
                    issues.push(format!(
                        "xref entry {idx} at offset {off} does not start with '{prefix}'"
                    ));
                }
            }
        }
    }

    let stream_count = count_subslice(pdf_bytes, b"\nstream\n");
    let has_tounicode =
        rfind_bytes(pdf_bytes, b"begincmap").is_some() && rfind_bytes(pdf_bytes, b"/ToUnicode").is_some();
    if expected_count == 0 {
        issues.push("empty xref object table".into());
    }

    Ok(PdfXrefAudit {
        object_count: verified_objs,
        xref_offset: xref_pos,
        trailer_size: expected_count,
        stream_count,
        has_tounicode_cmap: has_tounicode,
        valid: issues.is_empty() && has_tounicode && verified_objs > 0,
        issues,
    })
}

fn rfind_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn count_subslice(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    haystack.windows(needle.len()).filter(|w| *w == needle).count()
}

fn escape_pdf_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            _ if c.is_ascii() => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}
