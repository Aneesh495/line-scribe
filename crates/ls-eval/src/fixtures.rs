use image::{GrayImage, Luma};
use ls_geom::{compute_homography, GrayBuffer};
use ls_types::{BBox, Point2D};

fn stroke_points(ch: char) -> Vec<Vec<(f64, f64)>> {
    match ch {
        ' ' => vec![],
        'a' => vec![vec![(0.75, 0.42), (0.50, 0.36), (0.24, 0.46), (0.20, 0.65), (0.45, 0.73), (0.72, 0.62), (0.76, 0.38), (0.78, 0.72), (0.90, 0.70)]],
        'b' => vec![vec![(0.22, 0.12), (0.24, 0.72), (0.48, 0.74), (0.76, 0.64), (0.74, 0.44), (0.48, 0.38), (0.24, 0.50)]],
        'c' => vec![vec![(0.76, 0.43), (0.52, 0.36), (0.24, 0.46), (0.24, 0.66), (0.52, 0.73), (0.82, 0.68)]],
        'd' => vec![vec![(0.74, 0.42), (0.48, 0.37), (0.22, 0.48), (0.24, 0.67), (0.50, 0.73), (0.74, 0.60), (0.78, 0.12), (0.78, 0.72), (0.90, 0.70)]],
        'e' => vec![vec![(0.22, 0.56), (0.74, 0.52), (0.72, 0.40), (0.46, 0.36), (0.22, 0.48), (0.24, 0.67), (0.52, 0.73), (0.82, 0.68)]],
        'f' => vec![vec![(0.76, 0.16), (0.56, 0.10), (0.42, 0.22), (0.42, 0.88), (0.28, 0.94)], vec![(0.20, 0.44), (0.72, 0.42)]],
        'g' => vec![vec![(0.74, 0.42), (0.48, 0.37), (0.22, 0.48), (0.24, 0.66), (0.50, 0.72), (0.74, 0.60), (0.76, 0.38), (0.74, 0.88), (0.50, 0.96), (0.24, 0.90)]],
        'h' => vec![vec![(0.22, 0.12), (0.24, 0.72)], vec![(0.24, 0.50), (0.46, 0.38), (0.72, 0.42), (0.76, 0.72), (0.88, 0.70)]],
        'i' => vec![vec![(0.46, 0.39), (0.48, 0.72), (0.64, 0.70)], vec![(0.45, 0.24), (0.49, 0.24)]],
        'j' => vec![vec![(0.56, 0.39), (0.54, 0.88), (0.36, 0.95), (0.20, 0.88)], vec![(0.55, 0.24), (0.59, 0.24)]],
        'k' => vec![vec![(0.24, 0.12), (0.24, 0.72)], vec![(0.74, 0.38), (0.26, 0.55), (0.78, 0.72)]],
        'l' => vec![vec![(0.44, 0.12), (0.46, 0.68), (0.64, 0.72)]],
        'm' => vec![vec![(0.14, 0.40), (0.16, 0.72)], vec![(0.16, 0.46), (0.32, 0.37), (0.48, 0.44), (0.48, 0.72)], vec![(0.48, 0.46), (0.64, 0.37), (0.80, 0.44), (0.82, 0.72), (0.92, 0.70)]],
        'n' => vec![vec![(0.22, 0.40), (0.24, 0.72)], vec![(0.24, 0.48), (0.48, 0.37), (0.74, 0.44), (0.76, 0.72), (0.88, 0.70)]],
        'o' => vec![vec![(0.50, 0.37), (0.24, 0.46), (0.24, 0.66), (0.50, 0.73), (0.76, 0.64), (0.76, 0.45), (0.50, 0.37)]],
        'p' => vec![vec![(0.24, 0.39), (0.22, 0.95)], vec![(0.24, 0.46), (0.50, 0.37), (0.76, 0.46), (0.74, 0.66), (0.48, 0.72), (0.24, 0.64)]],
        'q' => vec![vec![(0.74, 0.42), (0.48, 0.37), (0.24, 0.47), (0.24, 0.66), (0.50, 0.72), (0.74, 0.62), (0.76, 0.38), (0.76, 0.95), (0.88, 0.86)]],
        'r' => vec![vec![(0.24, 0.40), (0.26, 0.72)], vec![(0.26, 0.50), (0.46, 0.38), (0.72, 0.40)]],
        's' => vec![vec![(0.74, 0.42), (0.48, 0.36), (0.26, 0.44), (0.34, 0.54), (0.68, 0.58), (0.74, 0.68), (0.48, 0.73), (0.22, 0.68)]],
        't' => vec![vec![(0.46, 0.16), (0.48, 0.68), (0.68, 0.72)], vec![(0.22, 0.39), (0.74, 0.38)]],
        'u' => vec![vec![(0.22, 0.40), (0.24, 0.66), (0.48, 0.73), (0.72, 0.64), (0.74, 0.40), (0.78, 0.72), (0.90, 0.70)]],
        'v' => vec![vec![(0.20, 0.39), (0.48, 0.72), (0.80, 0.39)]],
        'w' => vec![vec![(0.14, 0.39), (0.32, 0.72), (0.50, 0.44), (0.68, 0.72), (0.86, 0.39)]],
        'x' => vec![vec![(0.22, 0.39), (0.78, 0.72)], vec![(0.78, 0.39), (0.22, 0.72)]],
        'y' => vec![vec![(0.22, 0.39), (0.48, 0.70)], vec![(0.78, 0.39), (0.44, 0.90), (0.24, 0.95)]],
        'z' => vec![vec![(0.22, 0.39), (0.76, 0.39), (0.22, 0.72), (0.78, 0.72)]],
        'A' => vec![vec![(0.18, 0.72), (0.50, 0.12), (0.82, 0.72)], vec![(0.29, 0.50), (0.71, 0.50)]],
        'B' => vec![vec![(0.22, 0.12), (0.22, 0.72)], vec![(0.22, 0.12), (0.64, 0.14), (0.74, 0.27), (0.60, 0.40), (0.22, 0.42), (0.68, 0.44), (0.78, 0.58), (0.64, 0.72), (0.22, 0.72)]],
        'C' => vec![vec![(0.80, 0.22), (0.54, 0.12), (0.26, 0.24), (0.20, 0.46), (0.28, 0.66), (0.56, 0.73), (0.82, 0.64)]],
        'D' => vec![vec![(0.22, 0.12), (0.22, 0.72)], vec![(0.22, 0.12), (0.62, 0.16), (0.80, 0.36), (0.78, 0.58), (0.58, 0.72), (0.22, 0.72)]],
        'E' => vec![vec![(0.76, 0.13), (0.24, 0.13), (0.24, 0.72), (0.78, 0.72)], vec![(0.24, 0.42), (0.66, 0.42)]],
        'F' => vec![vec![(0.76, 0.13), (0.24, 0.13), (0.24, 0.72)], vec![(0.24, 0.42), (0.66, 0.42)]],
        'G' => vec![vec![(0.78, 0.22), (0.52, 0.12), (0.24, 0.24), (0.20, 0.50), (0.30, 0.70), (0.60, 0.73), (0.80, 0.62), (0.80, 0.44), (0.54, 0.44)]],
        'H' => vec![vec![(0.22, 0.12), (0.22, 0.72)], vec![(0.78, 0.12), (0.78, 0.72)], vec![(0.22, 0.42), (0.78, 0.42)]],
        'I' => vec![vec![(0.50, 0.12), (0.50, 0.72)], vec![(0.30, 0.13), (0.70, 0.13)], vec![(0.30, 0.72), (0.70, 0.72)]],
        'J' => vec![vec![(0.68, 0.13), (0.66, 0.60), (0.48, 0.73), (0.26, 0.68), (0.22, 0.54)]],
        'K' => vec![vec![(0.22, 0.12), (0.22, 0.72)], vec![(0.78, 0.12), (0.24, 0.44), (0.80, 0.72)]],
        'L' => vec![vec![(0.24, 0.12), (0.24, 0.72), (0.78, 0.72)]],
        'M' => vec![vec![(0.16, 0.72), (0.22, 0.13), (0.50, 0.50), (0.78, 0.13), (0.84, 0.72)]],
        'N' => vec![vec![(0.22, 0.72), (0.22, 0.13), (0.78, 0.72), (0.78, 0.13)]],
        'O' => vec![vec![(0.50, 0.12), (0.22, 0.24), (0.20, 0.52), (0.34, 0.70), (0.64, 0.72), (0.80, 0.52), (0.78, 0.24), (0.50, 0.12)]],
        'P' => vec![vec![(0.24, 0.12), (0.24, 0.72)], vec![(0.24, 0.13), (0.68, 0.15), (0.78, 0.29), (0.66, 0.43), (0.24, 0.44)]],
        'Q' => vec![vec![(0.50, 0.12), (0.22, 0.24), (0.20, 0.52), (0.34, 0.70), (0.64, 0.72), (0.80, 0.52), (0.78, 0.24), (0.50, 0.12)], vec![(0.54, 0.54), (0.84, 0.78)]],
        'R' => vec![vec![(0.24, 0.12), (0.24, 0.72)], vec![(0.24, 0.13), (0.68, 0.15), (0.76, 0.29), (0.64, 0.42), (0.24, 0.44), (0.78, 0.72)]],
        'S' => vec![vec![(0.76, 0.20), (0.50, 0.12), (0.24, 0.22), (0.30, 0.36), (0.68, 0.46), (0.76, 0.62), (0.50, 0.73), (0.22, 0.64)]],
        'T' => vec![vec![(0.18, 0.13), (0.82, 0.13)], vec![(0.50, 0.13), (0.50, 0.72)]],
        'U' => vec![vec![(0.22, 0.13), (0.24, 0.58), (0.48, 0.73), (0.74, 0.58), (0.76, 0.13)]],
        'V' => vec![vec![(0.20, 0.13), (0.50, 0.72), (0.80, 0.13)]],
        'W' => vec![vec![(0.14, 0.13), (0.32, 0.72), (0.50, 0.34), (0.68, 0.72), (0.86, 0.13)]],
        'X' => vec![vec![(0.20, 0.13), (0.80, 0.72)], vec![(0.80, 0.13), (0.20, 0.72)]],
        'Y' => vec![vec![(0.20, 0.13), (0.50, 0.44), (0.80, 0.13)], vec![(0.50, 0.44), (0.50, 0.72)]],
        'Z' => vec![vec![(0.20, 0.13), (0.80, 0.13), (0.20, 0.72), (0.80, 0.72)]],
        '0' => vec![vec![(0.50, 0.14), (0.26, 0.26), (0.24, 0.54), (0.40, 0.72), (0.66, 0.70), (0.78, 0.48), (0.74, 0.22), (0.50, 0.14)], vec![(0.34, 0.58), (0.68, 0.26)]],
        '1' => vec![vec![(0.32, 0.24), (0.52, 0.13), (0.52, 0.72)], vec![(0.30, 0.72), (0.72, 0.72)]],
        '2' => vec![vec![(0.24, 0.25), (0.46, 0.13), (0.72, 0.20), (0.74, 0.36), (0.24, 0.72), (0.80, 0.72)]],
        '3' => vec![vec![(0.24, 0.20), (0.50, 0.12), (0.74, 0.24), (0.52, 0.40), (0.76, 0.56), (0.52, 0.73), (0.22, 0.66)]],
        '4' => vec![vec![(0.64, 0.72), (0.64, 0.13), (0.20, 0.52), (0.82, 0.52)]],
        '5' => vec![vec![(0.76, 0.13), (0.28, 0.13), (0.26, 0.40), (0.56, 0.38), (0.76, 0.52), (0.68, 0.69), (0.42, 0.73), (0.22, 0.66)]],
        '6' => vec![vec![(0.68, 0.16), (0.44, 0.14), (0.24, 0.36), (0.24, 0.62), (0.48, 0.73), (0.74, 0.64), (0.72, 0.46), (0.46, 0.40), (0.24, 0.50)]],
        '7' => vec![vec![(0.22, 0.14), (0.78, 0.14), (0.40, 0.72)], vec![(0.36, 0.44), (0.66, 0.44)]],
        '8' => vec![vec![(0.50, 0.40), (0.28, 0.28), (0.34, 0.14), (0.66, 0.14), (0.72, 0.28), (0.50, 0.40), (0.24, 0.56), (0.34, 0.72), (0.66, 0.72), (0.76, 0.56), (0.50, 0.40)]],
        '9' => vec![vec![(0.74, 0.32), (0.50, 0.44), (0.26, 0.36), (0.28, 0.18), (0.54, 0.13), (0.76, 0.24), (0.74, 0.60), (0.52, 0.73), (0.28, 0.70)]],
        '.' => vec![vec![(0.46, 0.68), (0.54, 0.68), (0.54, 0.74), (0.46, 0.74)]],
        ',' => vec![vec![(0.52, 0.66), (0.48, 0.80), (0.38, 0.86)]],
        ':' => vec![vec![(0.48, 0.42), (0.52, 0.42)], vec![(0.48, 0.68), (0.52, 0.68)]],
        '-' => vec![vec![(0.24, 0.52), (0.76, 0.52)]],
        '/' => vec![vec![(0.72, 0.14), (0.28, 0.78)]],
        '#' => vec![vec![(0.36, 0.18), (0.30, 0.70)], vec![(0.66, 0.18), (0.60, 0.70)], vec![(0.18, 0.36), (0.80, 0.36)], vec![(0.16, 0.54), (0.78, 0.54)]],
        '(' => vec![vec![(0.64, 0.12), (0.40, 0.32), (0.40, 0.58), (0.64, 0.80)]],
        ')' => vec![vec![(0.36, 0.12), (0.60, 0.32), (0.60, 0.58), (0.36, 0.80)]],
        '%' => vec![vec![(0.72, 0.16), (0.28, 0.72)], vec![(0.30, 0.24), (0.38, 0.24)], vec![(0.64, 0.64), (0.72, 0.64)]],
        '=' => vec![vec![(0.24, 0.42), (0.76, 0.42)], vec![(0.24, 0.58), (0.76, 0.58)]],
        _ => vec![vec![(0.25, 0.42), (0.75, 0.42), (0.25, 0.68), (0.75, 0.68)]],
    }
}

fn draw_thick_segment(buf: &mut GrayBuffer, x0: f64, y0: f64, x1: f64, y1: f64, radius: f64, ink: f32) {
    let steps = (x0 - x1).hypot(y0 - y1).ceil().max(1.0) as usize * 2;
    let r_ceil = radius.ceil() as i32;
    for s in 0..=steps {
        let t = (s as f64) / (steps as f64);
        let px = x0 + (x1 - x0) * t;
        let py = y0 + (y1 - y0) * t;
        let ix0 = (px.floor() as i32) - r_ceil;
        let ix1 = (px.ceil() as i32) + r_ceil;
        let iy0 = (py.floor() as i32) - r_ceil;
        let iy1 = (py.ceil() as i32) + r_ceil;
        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                if ix >= 0 && iy >= 0 && ix < buf.width as i32 && iy < buf.height as i32 {
                    let d = (ix as f64 - px).hypot(iy as f64 - py);
                    if d <= radius {
                        let cur = buf.get(ix as u32, iy as u32);
                        buf.set(ix as u32, iy as u32, cur.min(ink));
                    }
                }
            }
        }
    }
}

pub fn render_handwritten_line_into(
    buf: &mut GrayBuffer,
    text: &str,
    x_start: f64,
    y_top: f64,
    line_h: f64,
    slant: f64,
    ink: f32,
    cursive: bool,
) -> BBox {
    let cell_h = line_h * 0.86;
    let adv_base = cell_h * 0.48;
    let mut cx = x_start;
    let mut prev_exit: Option<(f64, f64)> = None;
    let mut prev_ch = ' ';

    for ch in text.chars() {
        let adv = if ch == ' ' {
            adv_base * 0.85
        } else if matches!(ch, 'i' | 'l' | '.' | ',' | ':') {
            adv_base * 0.62
        } else if matches!(ch, 'm' | 'w' | 'M' | 'W') {
            adv_base * 1.15
        } else {
            adv_base * 0.94
        };

        let char_w = (adv * 1.04).max(8.0);
        let strokes = stroke_points(ch);
        let mut first_entry: Option<(f64, f64)> = None;
        let mut last_exit: Option<(f64, f64)> = None;

        for st in &strokes {
            let mapped: Vec<(f64, f64)> = st
                .iter()
                .map(|&(gx, gy)| {
                    let sx = cx + gx * char_w + (0.72 - gy) * cell_h * slant;
                    let sy = y_top + gy * cell_h;
                    (sx, sy)
                })
                .collect();
            if first_entry.is_none() {
                first_entry = mapped.first().copied();
            }
            if let Some(&last) = mapped.last() {
                last_exit = Some(last);
            }
            for win in mapped.windows(2) {
                draw_thick_segment(buf, win[0].0, win[0].1, win[1].0, win[1].1, 1.05, ink);
            }
        }

        if cursive && prev_ch.is_lowercase() && ch.is_lowercase() {
            if let (Some(p0), Some(p1)) = (prev_exit, first_entry) {
                let mid = (0.5 * (p0.0 + p1.0), p0.1.max(p1.1) + 1.2);
                draw_thick_segment(buf, p0.0, p0.1, mid.0, mid.1, 0.85, ink);
                draw_thick_segment(buf, mid.0, mid.1, p1.0, p1.1, 0.85, ink);
            }
        }

        prev_exit = if ch == ' ' { None } else { last_exit };
        prev_ch = ch;
        cx += adv;
    }

    BBox::new(x_start, y_top, (cx - x_start).max(10.0), line_h)
}

pub fn encode_gray_png(buf: &GrayBuffer) -> Vec<u8> {
    let mut img = GrayImage::new(buf.width, buf.height);
    for y in 0..buf.height {
        for x in 0..buf.width {
            let v = (buf.get(x, y).clamp(0.0, 1.0) * 255.0).round() as u8;
            img.put_pixel(x, y, Luma([v]));
        }
    }
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
    out
}

#[derive(Debug, Clone)]
pub struct ObliqueDemoScene {
    pub image: GrayBuffer,
    pub png_bytes: Vec<u8>,
    pub quad: [Point2D; 4],
    pub expected_col1: Vec<String>,
    pub expected_col2: Vec<String>,
    pub expected_margin: Vec<String>,
}

/// Generate the required Portfolio Distinction demonstration page:
/// An oblique phone photo of two-column cursive notes with ruled lines, shadow gradient,
/// and a difficult right-margin annotation.
pub fn generate_oblique_two_column_demo() -> ObliqueDemoScene {
    let page_w = 1020u32;
    let page_h = 560u32;
    let mut flat = GrayBuffer::new(page_w, page_h, 0.94);

    // Subtle uneven lighting gradient & ruled lines across flat notebook page
    for y in 0..page_h {
        let ruled = y >= 50 && (y % 64) == 44;
        for x in 0..page_w {
            let shadow = 0.95 - 0.14 * ((x as f32) / (page_w as f32)) - 0.06 * ((y as f32) / (page_h as f32));
            let v = if ruled { shadow - 0.14 } else { shadow };
            flat.set(x, y, v.clamp(0.0, 1.0));
        }
    }

    let col1 = vec![
        "archive ledger #104".to_string(),
        "clamber willow baseline".to_string(),
        "Eleanor Vance 08/14".to_string(),
        "minimum figure 12.4".to_string(),
    ];
    let col2 = vec![
        "confirm contour margin".to_string(),
        "ribbon clasp sample".to_string(),
        "caliper density 9.8".to_string(),
        "written records match".to_string(),
    ];
    let margin = vec![
        "check #104".to_string(),
        "verify p.9".to_string(),
    ];

    for (i, line) in col1.iter().enumerate() {
        render_handwritten_line_into(
            &mut flat,
            line,
            42.0,
            60.0 + (i as f64) * 96.0,
            44.0,
            0.16,
            0.14,
            true,
        );
    }
    for (i, line) in col2.iter().enumerate() {
        render_handwritten_line_into(
            &mut flat,
            line,
            445.0,
            60.0 + (i as f64) * 96.0,
            44.0,
            0.14,
            0.15,
            true,
        );
    }
    // Narrow right margin callout (x ~ 845..985)
    for (i, line) in margin.iter().enumerate() {
        render_handwritten_line_into(
            &mut flat,
            line,
            840.0,
            148.0 + (i as f64) * 86.0,
            38.0,
            0.22,
            0.22,
            true,
        );
    }

    // Project onto an oblique phone-camera quadrilateral on a dark desk background
    let out_w = 1140u32;
    let out_h = 680u32;
    let mut photo = GrayBuffer::new(out_w, out_h, 0.24);
    let quad = [
        Point2D::new(72.0, 44.0),
        Point2D::new(1078.0, 68.0),
        Point2D::new(1102.0, 624.0),
        Point2D::new(38.0, 598.0),
    ];
    let src_corners = [
        Point2D::new(0.0, 0.0),
        Point2D::new((page_w - 1) as f64, 0.0),
        Point2D::new((page_w - 1) as f64, (page_h - 1) as f64),
        Point2D::new(0.0, (page_h - 1) as f64),
    ];
    let h_inv = compute_homography(src_corners, quad).unwrap().inverse().unwrap();

    for y in 0..out_h {
        for x in 0..out_w {
            if let Ok(sp) = h_inv.apply(Point2D::new(x as f64, y as f64)) {
                if sp.x >= 0.0 && sp.y >= 0.0 && sp.x < (page_w as f64) && sp.y < (page_h as f64) {
                    photo.set(x, y, flat.sample_bilinear(sp.x, sp.y, 0.94));
                }
            }
        }
    }

    let png_bytes = encode_gray_png(&photo);
    ObliqueDemoScene {
        image: photo,
        png_bytes,
        quad,
        expected_col1: col1,
        expected_col2: col2,
        expected_margin: margin,
    }
}

/// Generate a diverse hard writing page (used for G04 100+ page campaign).
pub fn generate_hard_page(page_idx: usize) -> (GrayBuffer, Vec<u8>, Vec<String>, bool) {
    let w = 820u32;
    let h = 440u32;
    let faded = page_idx % 3 == 0;
    let ruled = page_idx % 2 == 0;
    let two_col = page_idx % 4 == 1;
    let bg = if faded { 0.86 } else { 0.95 };
    let ink = if faded { 0.34 } else { 0.14 };
    let slant = ((page_idx % 5) as f64 - 2.0) * 0.08 + 0.10;

    let mut page = GrayBuffer::new(w, h, bg);
    for y in 0..h {
        let is_rule = ruled && y > 40 && (y % 58) == 36;
        for x in 0..w {
            let shade = bg - 0.09 * ((x as f32) / (w as f32));
            page.set(x, y, if is_rule { (shade - 0.12).max(0.4) } else { shade });
        }
    }

    let phrases = [
        "baseline contour 104",
        "Eleanor Vance p.12",
        "minimum willow clasp",
        "confirm ledger 08/26",
        "archive density 7.4",
        "ribbon sample #209",
    ];

    let mut expected = Vec::new();
    if two_col {
        for r in 0..3 {
            let t1 = phrases[(page_idx + r) % phrases.len()].to_string();
            let t2 = phrases[(page_idx + r + 3) % phrases.len()].to_string();
            render_handwritten_line_into(&mut page, &t1, 30.0, 48.0 + (r as f64) * 90.0, 42.0, slant, ink, true);
            render_handwritten_line_into(&mut page, &t2, 420.0, 48.0 + (r as f64) * 90.0, 42.0, slant, ink, true);
            expected.push(t1);
            expected.push(t2);
        }
    } else {
        for r in 0..4 {
            let t = phrases[(page_idx + r) % phrases.len()].to_string();
            render_handwritten_line_into(&mut page, &t, 42.0, 46.0 + (r as f64) * 86.0, 44.0, slant, ink, true);
            expected.push(t);
        }
    }

    // Apply small oblique tilt every 3rd page
    let final_buf = if page_idx % 3 == 2 {
        let mut tilted = GrayBuffer::new(w + 60, h + 60, 0.25);
        let quad = [
            Point2D::new(34.0, 22.0),
            Point2D::new((w + 26) as f64, 38.0),
            Point2D::new((w + 36) as f64, (h + 36) as f64),
            Point2D::new(20.0, (h + 24) as f64),
        ];
        let src = [
            Point2D::new(0.0, 0.0),
            Point2D::new((w - 1) as f64, 0.0),
            Point2D::new((w - 1) as f64, (h - 1) as f64),
            Point2D::new(0.0, (h - 1) as f64),
        ];
        let h_inv = compute_homography(src, quad).unwrap().inverse().unwrap();
        for y in 0..tilted.height {
            for x in 0..tilted.width {
                if let Ok(sp) = h_inv.apply(Point2D::new(x as f64, y as f64)) {
                    if sp.x >= 0.0 && sp.y >= 0.0 && sp.x < w as f64 && sp.y < h as f64 {
                        tilted.set(x, y, page.sample_bilinear(sp.x, sp.y, bg));
                    }
                }
            }
        }
        tilted
    } else {
        page
    };

    let png = encode_gray_png(&final_buf);
    (final_buf, png, expected, two_col)
}
