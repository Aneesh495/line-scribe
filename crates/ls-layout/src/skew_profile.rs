use ls_geom::GrayBuffer;
use ls_types::LineSegment;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalLineSkew {
    pub line_id: String,
    pub local_angle_deg: f64,
    pub vertical_drift_px: f64,
}

/// Measure residual per-line skew and vertical baseline drift on segmented lines
/// (handles mixed writers or uneven notebooks where individual lines tilt independently).
pub fn profile_local_line_skews(binarized: &GrayBuffer, lines: &[LineSegment]) -> Vec<LocalLineSkew> {
    let mut out = Vec::with_capacity(lines.len());
    for seg in lines {
        let x0 = (seg.dewarped_bbox.x.max(0.0) as usize).min(binarized.width as usize);
        let x1 = (seg.dewarped_bbox.x2().ceil() as usize).min(binarized.width as usize);
        let y0 = (seg.dewarped_bbox.y.max(0.0) as usize).min(binarized.height as usize);
        let y1 = (seg.dewarped_bbox.y2().ceil() as usize).min(binarized.height as usize);
        let lw = x1.saturating_sub(x0);
        if lw < 24 || y1 <= y0 + 4 {
            out.push(LocalLineSkew {
                line_id: seg.id.clone(),
                local_angle_deg: 0.0,
                vertical_drift_px: 0.0,
            });
            continue;
        }
        let mid_x = x0 + lw / 2;
        let centroid = |xs: usize, xe: usize| -> Option<f64> {
            let mut sy = 0.0f64;
            let mut n = 0.0f64;
            for y in y0..y1 {
                for x in xs..xe {
                    if binarized.get(x as u32, y as u32) < 0.5 {
                        sy += y as f64;
                        n += 1.0;
                    }
                }
            }
            if n >= 4.0 { Some(sy / n) } else { None }
        };
        let (ang, drift) = match (centroid(x0, mid_x), centroid(mid_x, x1)) {
            (Some(yl), Some(yr)) => {
                let dy = yr - yl;
                let dx = (lw as f64) * 0.5;
                ((dy / dx).atan().to_degrees(), dy.abs())
            }
            _ => (0.0, 0.0),
        };
        out.push(LocalLineSkew {
            line_id: seg.id.clone(),
            local_angle_deg: ang,
            vertical_drift_px: drift,
        });
    }
    out
}
