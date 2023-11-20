use ls_geom::{assess_capture_quality, dewarp_page, GrayBuffer};
use ls_layout::segment_page_layout;
use ls_types::{LineScribeConfig, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::fixtures::render_handwritten_line_into;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenArchetypeResult {
    pub archetype: String,
    pub passed: bool,
    pub detected_columns: usize,
    pub detected_lines: usize,
    pub detected_margins: usize,
    pub round_trip_max_px: f64,
    pub sharpness_var: f64,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenSuiteSummary {
    pub total_archetypes: usize,
    pub passed_count: usize,
    pub max_round_trip_px: f64,
    pub all_passed: bool,
    pub results: Vec<GoldenArchetypeResult>,
}

fn synth_archetype_page(kind: usize) -> (GrayBuffer, [Point2D; 4], &'static str) {
    let w = 880u32;
    let h = 520u32;
    let (bg, ink, ruled, two_col, has_margin) = match kind {
        0 => (0.95, 0.12, false, false, false), // crisp clean cursive single-col
        1 => (0.93, 0.15, true, false, false),  // ruled paper ledger
        2 => (0.85, 0.34, true, false, true),   // faded ink + margin callout
        3 => (0.94, 0.14, false, true, true),   // two-column + difficult right margin
        4 => (0.90, 0.18, true, true, false),   // ruled two-column archive
        _ => (0.92, 0.20, false, true, true),   // slanted mixed script & numerals
    };

    let mut page = GrayBuffer::new(w, h, bg);
    if ruled {
        for y in (50..h).step_by(62) {
            for x in 20..w - 20 {
                page.set(x, y, (bg - 0.12).max(0.45));
            }
        }
    }

    let slant = 0.09 + (kind as f64) * 0.015;
    if two_col {
        let left_lines = ["Calabi curvature 104", "baseline contour A"];
        let right_lines = ["Eleanor Vance 08/26", "willow clasp #209"];
        for (idx, txt) in left_lines.iter().enumerate() {
            render_handwritten_line_into(
                &mut page,
                txt,
                40.0,
                70.0 + (idx as f64) * 105.0,
                44.0,
                slant,
                ink,
                true,
            );
        }
        for (idx, txt) in right_lines.iter().enumerate() {
            render_handwritten_line_into(
                &mut page,
                txt,
                450.0,
                70.0 + (idx as f64) * 105.0,
                44.0,
                slant,
                ink,
                true,
            );
        }
    } else {
        for (idx, txt) in ["archive minimum 104", "ledger sample clasp", "ribbon density 7.4"]
            .iter()
            .enumerate()
        {
            render_handwritten_line_into(
                &mut page,
                txt,
                60.0,
                75.0 + (idx as f64) * 105.0,
                46.0,
                slant,
                ink,
                true,
            );
        }
    }

    if has_margin {
        render_handwritten_line_into(&mut page, "NB: check folio", 720.0, 265.0, 34.0, 0.05, ink, true);
    }

    // Apply shaded diagonal gradient across page
    for y in 0..h {
        for x in 0..w {
            let cur = page.get(x, y);
            let grad = 0.06 * ((x as f32) / (w as f32));
            page.set(x, y, (cur - grad).clamp(0.05, 1.0));
        }
    }

    let quad = [
        Point2D::new(0.0, 0.0),
        Point2D::new((w - 1) as f64, 0.0),
        Point2D::new((w - 1) as f64, (h - 1) as f64),
        Point2D::new(0.0, (h - 1) as f64),
    ];
    let name = match kind {
        0 => "clean_single_column",
        1 => "ruled_ledger_paper",
        2 => "faded_ink_with_margin",
        3 => "two_column_marginalia",
        4 => "ruled_two_column",
        _ => "slanted_numeral_archive",
    };
    (page, quad, name)
}

/// Run the 6-archetype golden geometry and layout regression benchmark suite (G01 validation).
pub fn run_golden_archetype_suite(cfg: &LineScribeConfig) -> LsResult<GoldenSuiteSummary> {
    let mut results = Vec::with_capacity(6);
    let mut max_rt = 0.0f64;

    for kind in 0..6 {
        let (buf, quad, name) = synth_archetype_page(kind);
        let qmetrics = assess_capture_quality(&buf);
        let dw = dewarp_page(&buf, cfg, Some(quad))?;
        let layout = segment_page_layout(&format!("golden-{kind}"), &dw, &[], cfg)?;
        let rt_err = dw.round_trip_audit.max_error_px;
        max_rt = max_rt.max(rt_err);
        let passed = dw.round_trip_audit.passed
            && !layout.lines.is_empty()
            && !layout.columns.is_empty()
            && rt_err <= cfg.round_trip_tolerance_px;

        results.push(GoldenArchetypeResult {
            archetype: name.to_string(),
            passed,
            detected_columns: layout.columns.len(),
            detected_lines: layout.lines.len(),
            detected_margins: layout.margin_annotations.len(),
            round_trip_max_px: rt_err,
            sharpness_var: qmetrics.sharpness_laplacian_var,
            notes: if qmetrics.advisories.is_empty() {
                "nominal capture".into()
            } else {
                qmetrics.advisories.join("; ")
            },
        });
    }

    let passed_count = results.iter().filter(|r| r.passed).count();
    Ok(GoldenSuiteSummary {
        total_archetypes: results.len(),
        passed_count,
        max_round_trip_px: max_rt,
        all_passed: passed_count == results.len(),
        results,
    })
}
