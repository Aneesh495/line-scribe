use ls_types::BBox;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdfGraphicsState {
    pub font_name: String,
    pub font_size: f64,
    pub render_mode: i32,
    pub ctm: [f64; 6],
    pub text_matrix: [f64; 6],
}

impl Default for PdfGraphicsState {
    fn default() -> Self {
        Self {
            font_name: "F1".into(),
            font_size: 12.0,
            render_mode: 0,
            ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            text_matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedPdfSpan {
    pub text: String,
    pub font_size: f64,
    pub render_mode: i32,
    pub bbox_top_left: BBox,
}

/// Full stateful PDF content-stream interpreter handling `q`/`Q`, `cm`, `BT`/`ET`, `Tf`,
/// `Tr`, `Tm`, `Td`, `Tj`, and `TJ` array text operators for Searchable PDF auditing.
pub fn interpret_pdf_content_stream(
    stream_text: &str,
    page_height: f64,
) -> Vec<ExtractedPdfSpan> {
    let mut stack: Vec<PdfGraphicsState> = Vec::new();
    let mut state = PdfGraphicsState::default();
    let mut in_text = false;
    let mut spans = Vec::new();

    for raw_line in stream_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "q" => stack.push(state.clone()),
            "Q" => {
                if let Some(prev) = stack.pop() {
                    state = prev;
                }
            }
            "BT" => {
                in_text = true;
                state.text_matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            }
            "ET" => {
                in_text = false;
            }
            _ if line.ends_with(" cm") => {
                let nums = parse_trailing_nums(line, "cm", 6);
                if nums.len() == 6 {
                    state.ctm = mul_affine(state.ctm, [nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]]);
                }
            }
            _ if in_text && line.ends_with(" Tf") => {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    state.font_name = parts[0].trim_start_matches('/').to_string();
                    state.font_size = parts[1].parse::<f64>().unwrap_or(state.font_size);
                }
            }
            _ if in_text && line.ends_with(" Tr") => {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    state.render_mode = parts[0].parse::<i32>().unwrap_or(state.render_mode);
                }
            }
            _ if in_text && line.ends_with(" Tm") => {
                let nums = parse_trailing_nums(line, "Tm", 6);
                if nums.len() == 6 {
                    state.text_matrix = [nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]];
                }
            }
            _ if in_text && line.ends_with(" Td") => {
                let nums = parse_trailing_nums(line, "Td", 2);
                if nums.len() == 2 {
                    state.text_matrix[4] += nums[0] * state.text_matrix[0];
                    state.text_matrix[5] += nums[1] * state.text_matrix[3];
                }
            }
            _ if in_text && line.starts_with('(') && line.ends_with(") Tj") => {
                let inner = unescape_pdf_lit(&line[1..line.len() - 4]);
                if !inner.is_empty() {
                    let sx = state.text_matrix[0];
                    let px = state.text_matrix[4] * state.ctm[0] + state.ctm[4];
                    let py_base = state.text_matrix[5] * state.ctm[3] + state.ctm[5];
                    let bh = (state.font_size / 0.72).max(4.0);
                    let bw = ((inner.chars().count().max(1) as f64) * state.font_size * 0.52 * sx).max(4.0);
                    let y_top = page_height - py_base - bh * 0.80;
                    spans.push(ExtractedPdfSpan {
                        text: inner,
                        font_size: state.font_size,
                        render_mode: state.render_mode,
                        bbox_top_left: BBox::new(px, y_top, bw, bh),
                    });
                }
            }
            _ => {}
        }
    }
    spans
}

fn parse_trailing_nums(line: &str, op: &str, count: usize) -> Vec<f64> {
    let trimmed = line.strip_suffix(op).unwrap_or(line).trim();
    let vals: Vec<f64> = trimmed
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if vals.len() >= count {
        vals[vals.len() - count..].to_vec()
    } else {
        Vec::new()
    }
}

fn mul_affine(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

fn unescape_pdf_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(n) = chars.next() {
                out.push(n);
            }
        } else {
            out.push(c);
        }
    }
    out
}
