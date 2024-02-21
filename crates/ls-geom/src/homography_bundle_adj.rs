use ls_types::{LineScribeError, LsResult, Point2D};
use serde::{Deserialize, Serialize};

use crate::perspective_ransac::apply_homography;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleAdjustmentResult {
    pub refined_homography: [f64; 9],
    pub initial_rms_px: f64,
    pub final_rms_px: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Huber robust IRLS weight reducing influence of minor corner detection outliers (`k` in px).
fn huber_weight(residual: f64, delta: f64) -> f64 {
    let a = residual.abs();
    if a <= delta {
        1.0
    } else {
        delta / a.max(1e-9)
    }
}

/// Levenberg-Marquardt / Huber IRLS nonlinear refinement of an initial 3x3 homography `init_h`
/// over `(src, dst)` landmark pairs minimizing Euclidean geometric reprojection error.
pub fn refine_homography_levenberg_marquardt(
    init_h: [f64; 9],
    src: &[Point2D],
    dst: &[Point2D],
    huber_delta_px: f64,
    max_iters: usize,
) -> LsResult<BundleAdjustmentResult> {
    if src.len() != dst.len() || src.len() < 4 {
        return Err(LineScribeError::invalid_input(
            "bundle adjustment requires >= 4 correspondence pairs",
        ));
    }

    let mut params = [0.0f64; 8];
    let scale = if init_h[8].abs() > 1e-12 {
        1.0 / init_h[8]
    } else {
        1.0
    };
    for i in 0..8 {
        params[i] = init_h[i] * scale;
    }

    let eval_rms = |p: &[f64; 8]| -> f64 {
        let h = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1.0];
        let mut sum_sq = 0.0f64;
        for (s, d) in src.iter().zip(dst.iter()) {
            let Ok(proj) = apply_homography(&h, *s) else {
                return 1e9;
            };
            let dx = proj.x - d.x;
            let dy = proj.y - d.y;
            sum_sq += dx * dx + dy * dy;
        }
        (sum_sq / (src.len() as f64)).sqrt()
    };

    let init_rms = eval_rms(&params);
    let mut current_rms = init_rms;
    let mut lambda = 1e-3f64;
    let mut iters_done = 0usize;
    let mut converged = false;

    for it in 0..max_iters.clamp(4, 40) {
        iters_done = it + 1;
        let h_cur = [
            params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7],
            1.0,
        ];

        // Normal equations J^T * W * J * dp = -J^T * W * r (8x8)
        let mut jtwj = [[0.0f64; 8]; 8];
        let mut jtwr = [0.0f64; 8];

        for (s, d) in src.iter().zip(dst.iter()) {
            let Ok(proj0) = apply_homography(&h_cur, *s) else {
                continue;
            };
            let rx = proj0.x - d.x;
            let ry = proj0.y - d.y;
            let dist = (rx * rx + ry * ry).sqrt();
            let w = huber_weight(dist, huber_delta_px.max(0.5));

            let mut jx = [0.0f64; 8];
            let mut jy = [0.0f64; 8];
            let eps = 1e-6;
            for k in 0..8 {
                let mut p_eps = params;
                let step = eps * (1.0 + p_eps[k].abs());
                p_eps[k] += step;
                let hk = [
                    p_eps[0], p_eps[1], p_eps[2], p_eps[3], p_eps[4], p_eps[5], p_eps[6], p_eps[7],
                    1.0,
                ];
                if let Ok(pk) = apply_homography(&hk, *s) {
                    jx[k] = (pk.x - proj0.x) / step;
                    jy[k] = (pk.y - proj0.y) / step;
                }
            }

            for r in 0..8 {
                jtwr[r] -= w * (jx[r] * rx + jy[r] * ry);
                for c in 0..8 {
                    jtwj[r][c] += w * (jx[r] * jx[c] + jy[r] * jy[c]);
                }
            }
        }

        for d_idx in 0..8 {
            jtwj[d_idx][d_idx] += lambda * jtwj[d_idx][d_idx].abs().max(1.0);
        }

        if let Some(dp) = solve_8x8_lm(jtwj, jtwr) {
            let mut cand = params;
            let mut step_sq = 0.0;
            for k in 0..8 {
                cand[k] += dp[k];
                step_sq += dp[k] * dp[k];
            }
            let cand_rms = eval_rms(&cand);
            if cand_rms < current_rms {
                params = cand;
                let improvement = current_rms - cand_rms;
                current_rms = cand_rms;
                lambda = (lambda * 0.35).max(1e-7);
                if improvement < 1e-6 && step_sq < 1e-12 {
                    converged = true;
                    break;
                }
            } else {
                lambda = (lambda * 4.0).min(1e4);
            }
        } else {
            lambda = (lambda * 5.0).min(1e4);
        }
    }

    let final_h = [
        params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7], 1.0,
    ];
    Ok(BundleAdjustmentResult {
        refined_homography: final_h,
        initial_rms_px: init_rms,
        final_rms_px: current_rms,
        iterations: iters_done,
        converged: converged || current_rms <= init_rms + 1e-6,
    })
}

fn solve_8x8_lm(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..8 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                pivot = r;
            }
        }
        if best < 1e-14 || !best.is_finite() {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let inv = 1.0 / a[col][col];
        for c in col..8 {
            a[col][c] *= inv;
        }
        b[col] *= inv;
        for r in 0..8 {
            if r != col {
                let f = a[r][col];
                if f.abs() > 1e-15 {
                    for c in col..8 {
                        a[r][c] -= f * a[col][c];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
    }
    Some(b)
}
