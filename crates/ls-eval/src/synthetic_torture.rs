use ls_geom::{assess_capture_quality, compute_homography, dewarp_page, GrayBuffer};
use ls_layout::segment_page_layout;
use ls_types::{LineScribeConfig, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::fixtures::render_handwritten_line_into;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TortureScenarioKind {
    CleanBaseline,
    ObliquePerspective16Deg,
    RuledNotebookBlueInk,
    FadedPencilLowContrast,
    CoffeeStainOcclusion,
    CreasedDiagonalShadow,
    TwoColumnWithMarginNote,
    HeavyCursiveSlant,
    NumeralCatalogSerials,
    GlossaryScientificNames,
    DenseMultiParagraph,
    CombinedMultiDegradation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TortureScenarioResult {
    pub scenario_id: usize,
    pub kind: TortureScenarioKind,
    pub width: u32,
    pub height: u32,
    pub expected_line_count: usize,
    pub detected_line_count: usize,
    pub round_trip_max_px: f64,
    pub sharpness_laplacian_var: f64,
    pub ruled_detected: bool,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TortureSuiteReport {
    pub total_scenarios: usize,
    pub passed_scenarios: usize,
    pub worst_round_trip_px: f64,
    pub scenarios: Vec<TortureScenarioResult>,
}

/// Generate a realistic degraded page fixture for one of 12 handwriting torture scenarios.
pub fn generate_torture_page(
    kind: TortureScenarioKind,
) -> LsResult<(GrayBuffer, [Point2D; 4], Vec<String>)> {
    let w = 880u32;
    let h = 560u32;
    let (bg, ink, ruled, two_col, slant, coffee, oblique) = match kind {
        TortureScenarioKind::CleanBaseline => (0.96, 0.12, false, false, 0.08, false, false),
        TortureScenarioKind::ObliquePerspective16Deg => (0.94, 0.14, false, true, 0.12, false, true),
        TortureScenarioKind::RuledNotebookBlueInk => (0.93, 0.18, true, false, 0.10, false, false),
        TortureScenarioKind::FadedPencilLowContrast => (0.85, 0.36, true, false, 0.09, false, false),
        TortureScenarioKind::CoffeeStainOcclusion => (0.94, 0.15, false, false, 0.11, true, false),
        TortureScenarioKind::CreasedDiagonalShadow => (0.92, 0.16, true, false, 0.14, true, false),
        TortureScenarioKind::TwoColumnWithMarginNote => (0.95, 0.14, false, true, 0.15, false, false),
        TortureScenarioKind::HeavyCursiveSlant => (0.94, 0.14, true, false, 0.28, false, false),
        TortureScenarioKind::NumeralCatalogSerials => (0.95, 0.13, false, false, 0.06, false, false),
        TortureScenarioKind::GlossaryScientificNames => (0.95, 0.14, false, false, 0.12, false, false),
        TortureScenarioKind::DenseMultiParagraph => (0.94, 0.15, true, true, 0.10, false, false),
        TortureScenarioKind::CombinedMultiDegradation => (0.87, 0.32, true, true, 0.22, true, true),
    };

    let mut page = GrayBuffer::new(w, h, bg);
    if ruled {
        for ry in (56..h - 32).step_by(68) {
            for x in 24..w - 24 {
                page.set(x, ry, (bg - 0.13).max(0.42));
            }
        }
    }
    if coffee {
        // Soft circular tea/coffee ring blotch in top-right quarter (non-fatal translucent stain)
        let cx = 640.0f64;
        let cy = 140.0f64;
        for y in 40..240 {
            for x in 520..760 {
                let r = (((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2)).sqrt();
                if r < 72.0 {
                    let ring = if (r - 58.0).abs() < 6.0 { 0.18 } else { 0.08 };
                    let cur = page.get(x, y);
                    page.set(x, y, (cur - ring as f32).max(0.48));
                }
            }
        }
    }

    let lines_text: Vec<String> = match kind {
        TortureScenarioKind::NumeralCatalogSerials => vec![
            "Catalog #104-B $1,250.50".into(),
            "Serial 08/26/2026 Lot 902".into(),
            "Index XIV caliper 12.5mm".into(),
        ],
        TortureScenarioKind::GlossaryScientificNames => vec![
            "Calabi Yau curvature trace".into(),
            "Eleanor Vance manifold note".into(),
            "Hamiltonian willow baseline".into(),
        ],
        _ => vec![
            "archive ledger minimum 104".into(),
            "confirm reading column order".into(),
            "ribbon sample caliper #209".into(),
        ],
    };

    let mut expected = Vec::new();
    if two_col {
        for (i, t) in lines_text.iter().enumerate() {
            let y = 55.0 + (i as f64) * 120.0;
            render_handwritten_line_into(&mut page, t, 36.0, y, 44.0, slant, ink, true);
            render_handwritten_line_into(&mut page, "confirm eastern folio", 445.0, y + 6.0, 44.0, slant, ink, true);
            expected.push(t.clone());
            expected.push("confirm eastern folio".into());
        }
        render_handwritten_line_into(&mut page, "NB: check", 735.0, 240.0, 32.0, slant, ink, true);
        expected.push("NB: check".into());
    } else {
        for (i, t) in lines_text.iter().enumerate() {
            let y = 60.0 + (i as f64) * 125.0;
            render_handwritten_line_into(&mut page, t, 48.0, y, 46.0, slant, ink, true);
            expected.push(t.clone());
        }
    }

    if !oblique {
        let quad = [
            Point2D::new(0.0, 0.0),
            Point2D::new((w - 1) as f64, 0.0),
            Point2D::new((w - 1) as f64, (h - 1) as f64),
            Point2D::new(0.0, (h - 1) as f64),
        ];
        return Ok((page, quad, expected));
    }

    let out_w = w + 100;
    let out_h = h + 90;
    let mut photo = GrayBuffer::new(out_w, out_h, 0.22);
    let quad = [
        Point2D::new(58.0, 28.0),
        Point2D::new((out_w - 38) as f64, 62.0),
        Point2D::new((out_w - 22) as f64, (out_h - 24) as f64),
        Point2D::new(26.0, (out_h - 52) as f64),
    ];
    let src4 = [
        Point2D::new(0.0, 0.0),
        Point2D::new((w - 1) as f64, 0.0),
        Point2D::new((w - 1) as f64, (h - 1) as f64),
        Point2D::new(0.0, (h - 1) as f64),
    ];
    let h_inv = compute_homography(src4, quad)?.inverse()?;
    for y in 0..out_h {
        for x in 0..out_w {
            if let Ok(sp) = h_inv.apply(Point2D::new(x as f64, y as f64)) {
                if sp.x >= 0.0 && sp.y >= 0.0 && sp.x < (w as f64) && sp.y < (h as f64) {
                    photo.set(x, y, page.sample_bilinear(sp.x, sp.y, bg));
                }
            }
        }
    }
    Ok((photo, quad, expected))
}

/// Run all 12 handwriting torture scenarios verifying invertible dewarping and non-empty segmentation.
pub fn run_12_scenario_torture_suite(cfg: &LineScribeConfig) -> LsResult<TortureSuiteReport> {
    let all_kinds = [
        TortureScenarioKind::CleanBaseline,
        TortureScenarioKind::ObliquePerspective16Deg,
        TortureScenarioKind::RuledNotebookBlueInk,
        TortureScenarioKind::FadedPencilLowContrast,
        TortureScenarioKind::CoffeeStainOcclusion,
        TortureScenarioKind::CreasedDiagonalShadow,
        TortureScenarioKind::TwoColumnWithMarginNote,
        TortureScenarioKind::HeavyCursiveSlant,
        TortureScenarioKind::NumeralCatalogSerials,
        TortureScenarioKind::GlossaryScientificNames,
        TortureScenarioKind::DenseMultiParagraph,
        TortureScenarioKind::CombinedMultiDegradation,
    ];

    let mut scenarios = Vec::with_capacity(all_kinds.len());
    let mut worst_rt = 0.0f64;

    for (idx, &kind) in all_kinds.iter().enumerate() {
        let (buf, quad, expected) = generate_torture_page(kind)?;
        let qm = assess_capture_quality(&buf);
        let dw = dewarp_page(&buf, cfg, Some(quad))?;
        let layout = segment_page_layout(&format!("torture-{idx}"), &dw, &[], cfg)?;
        let rt_err = dw.round_trip_audit.max_error_px;
        worst_rt = worst_rt.max(rt_err);

        let passed = dw.round_trip_audit.passed
            && rt_err <= cfg.round_trip_tolerance_px
            && !layout.lines.is_empty();

        scenarios.push(TortureScenarioResult {
            scenario_id: idx,
            kind,
            width: buf.width,
            height: buf.height,
            expected_line_count: expected.len(),
            detected_line_count: layout.lines.len(),
            round_trip_max_px: rt_err,
            sharpness_laplacian_var: qm.sharpness_laplacian_var,
            ruled_detected: layout.ruled_lines_detected,
            passed,
        });
    }

    let passed_count = scenarios.iter().filter(|s| s.passed).count();
    Ok(TortureSuiteReport {
        total_scenarios: scenarios.len(),
        passed_scenarios: passed_count,
        worst_round_trip_px: worst_rt,
        scenarios,
    })
}
