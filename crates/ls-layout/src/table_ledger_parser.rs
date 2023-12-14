use ls_types::{BBox, LineTranscript, TransformChain};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedLedgerCell {
    pub row_index: usize,
    pub col_index: usize,
    pub text: String,
    pub recognized_text: String,
    pub confidence: f32,
    pub is_numeric_entry: bool,
    pub dewarped_bbox: BBox,
    pub original_bbox: BBox,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedLedgerTable {
    pub page_id: String,
    pub num_rows: usize,
    pub num_columns: usize,
    pub column_x_centers: Vec<f64>,
    pub cells: Vec<ParsedLedgerCell>,
}

/// Group transcribed `LineTranscript` word spans into a structured tabular ledger grid
/// by clustering word x-centers into column tracks and sorting lines top-to-bottom.
pub fn extract_ledger_table_from_transcripts(
    page_id: &str,
    lines: &[LineTranscript],
    chain: &TransformChain,
    col_merge_thresh_px: f64,
) -> ExtractedLedgerTable {
    let mut main_lines: Vec<&LineTranscript> = lines
        .iter()
        .filter(|l| !l.is_margin_annotation && !l.words.is_empty())
        .collect();
    main_lines.sort_by(|a, b| a.dewarped_bbox.y.total_cmp(&b.dewarped_bbox.y));

    if main_lines.is_empty() {
        return ExtractedLedgerTable {
            page_id: page_id.to_string(),
            num_rows: 0,
            num_columns: 0,
            column_x_centers: Vec::new(),
            cells: Vec::new(),
        };
    }

    // 1) Collect all word x-start anchors and cluster within `col_merge_thresh_px`
    let mut x_anchors: Vec<f64> = main_lines
        .iter()
        .flat_map(|l| l.words.iter().map(|w| w.dewarped_bbox.x))
        .collect();
    x_anchors.sort_by(|a, b| a.total_cmp(b));

    let merge_gap = col_merge_thresh_px.max(18.0);
    let mut clusters: Vec<(f64, usize)> = Vec::new();
    for x in x_anchors {
        if let Some((mean_x, cnt)) = clusters.last_mut() {
            if (x - *mean_x).abs() <= merge_gap {
                *mean_x = (*mean_x * (*cnt as f64) + x) / ((*cnt + 1) as f64);
                *cnt += 1;
                continue;
            }
        }
        clusters.push((x, 1));
    }
    let col_centers: Vec<f64> = clusters.into_iter().map(|(x, _)| x).collect();

    // 2) Assign every word span to its nearest column track within row `r`
    let mut cells = Vec::new();
    for (row_idx, line) in main_lines.iter().enumerate() {
        let mut by_col: Vec<(usize, Vec<&ls_types::WordSpan>)> = Vec::new();
        for w in &line.words {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (ci, &cx) in col_centers.iter().enumerate() {
                let d = (w.dewarped_bbox.x - cx).abs();
                if d < best_d {
                    best_d = d;
                    best_c = ci;
                }
            }
            if let Some((_, list)) = by_col.iter_mut().find(|(c, _)| *c == best_c) {
                list.push(w);
            } else {
                by_col.push((best_c, vec![w]));
            }
        }
        by_col.sort_by_key(|(c, _)| *c);

        for (col_idx, words) in by_col {
            let eff = words
                .iter()
                .map(|w| w.effective_text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let rec = words
                .iter()
                .map(|w| w.recognized_text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let conf = words.iter().map(|w| w.confidence).sum::<f32>() / (words.len() as f32);

            let mut x1 = f64::INFINITY;
            let mut y1 = f64::INFINITY;
            let mut x2 = f64::NEG_INFINITY;
            let mut y2 = f64::NEG_INFINITY;
            for w in &words {
                x1 = x1.min(w.dewarped_bbox.x);
                y1 = y1.min(w.dewarped_bbox.y);
                x2 = x2.max(w.dewarped_bbox.x2());
                y2 = y2.max(w.dewarped_bbox.y2());
            }
            let dw_box = BBox::new(x1, y1, (x2 - x1).max(1.0), (y2 - y1).max(1.0));
            let orig_box = chain
                .inverse_bbox_to_polygon_and_bbox(dw_box)
                .map(|(_, b)| b)
                .unwrap_or(dw_box);
            let is_numeric = eff.chars().any(|c| c.is_ascii_digit());

            cells.push(ParsedLedgerCell {
                row_index: row_idx,
                col_index: col_idx,
                text: eff,
                recognized_text: rec,
                confidence: conf,
                is_numeric_entry: is_numeric,
                dewarped_bbox: dw_box,
                original_bbox: orig_box,
            });
        }
    }

    ExtractedLedgerTable {
        page_id: page_id.to_string(),
        num_rows: main_lines.len(),
        num_columns: col_centers.len(),
        column_x_centers: col_centers,
        cells,
    }
}
