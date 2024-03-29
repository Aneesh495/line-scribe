use ls_types::{LineScribeConfig, LsResult, Point2D, RoundTripAudit, TransformChain};

use crate::curl::estimate_and_remove_vertical_curl;
use crate::deskew::{apply_affine_rotation, estimate_deskew_angle_deg};
use crate::image_ops::{
    normalize_illumination_and_contrast, sauvola_binarize, suppress_ruled_lines, GrayBuffer,
};
use crate::perspective::{detect_page_quad, warp_perspective};

#[derive(Debug, Clone)]
pub struct DewarpedPage {
    pub original_width: u32,
    pub original_height: u32,
    pub normalized_gray: GrayBuffer,
    pub line_suppressed_gray: GrayBuffer,
    pub binarized: GrayBuffer,
    pub transform_chain: TransformChain,
    pub round_trip_audit: RoundTripAudit,
    pub faded_paper_score: f32,
    pub ruled_lines_detected: bool,
    pub detected_rotation_deg: f64,
}

/// Run full preprocessing + invertible geometric dewarping pipeline on an input grayscale page.
/// If `explicit_quad` is provided, uses it for perspective rectification before deskew & curl removal.
pub fn dewarp_page(
    raw_gray: &GrayBuffer,
    config: &LineScribeConfig,
    explicit_quad: Option<[Point2D; 4]>,
) -> LsResult<DewarpedPage> {
    config.validate()?;

    let orig_w = raw_gray.width;
    let orig_h = raw_gray.height;

    let mut steps = Vec::new();
    let mut working = raw_gray.clone();

    // 1. Perspective homography dewarp on raw photo before local illumination division
    //    so dark desk background borders stay separated from paper interior.
    if let Some(quad) = explicit_quad.or_else(|| detect_page_quad(&working)) {
        let top_w = quad[0].dist(&quad[1]);
        let bot_w = quad[3].dist(&quad[2]);
        let left_h = quad[0].dist(&quad[3]);
        let right_h = quad[1].dist(&quad[2]);
        let dst_w = (top_w.max(bot_w).round() as u32).clamp(64, config.bounds.max_image_width);
        let dst_h = (left_h.max(right_h).round() as u32).clamp(64, config.bounds.max_image_height);
        let (warped, persp_step) = warp_perspective(&working, quad, dst_w, dst_h)?;
        steps.push(persp_step);
        working = warped;
    }

    let (norm0, faded_score) = normalize_illumination_and_contrast(&working);
    working = norm0;

    // 2. Fine deskew angle estimation & affine rotation
    let bin_for_angle = sauvola_binarize(&working, 15, 0.20);
    let angle_deg = estimate_deskew_angle_deg(&bin_for_angle);
    if angle_deg.abs() >= 0.15 {
        let (deskewed, rot_step) = apply_affine_rotation(&working, angle_deg.to_radians());
        steps.push(rot_step);
        working = deskewed;
    }

    // 3. Nonlinear page curl estimation & removal
    let bin_for_curl = sauvola_binarize(&working, 15, 0.20);
    let (uncurled, curl_opt) = estimate_and_remove_vertical_curl(&working, &bin_for_curl);
    if let Some(curl_step) = curl_opt {
        steps.push(curl_step);
        working = uncurled;
    }

    let (line_suppressed, ruled_detected) = suppress_ruled_lines(&working);
    let final_bin = sauvola_binarize(&line_suppressed, 15, 0.20);

    let chain = TransformChain {
        original_width: orig_w,
        original_height: orig_h,
        dewarped_width: working.width,
        dewarped_height: working.height,
        steps,
    };
    let round_trip_audit = chain.verify_round_trip(config.round_trip_tolerance_px)?;

    Ok(DewarpedPage {
        original_width: orig_w,
        original_height: orig_h,
        normalized_gray: working,
        line_suppressed_gray: line_suppressed,
        binarized: final_bin,
        transform_chain: chain,
        round_trip_audit,
        faded_paper_score: faded_score,
        ruled_lines_detected: ruled_detected,
        detected_rotation_deg: angle_deg,
    })
}
