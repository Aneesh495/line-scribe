/// Standard Helvetica AFM-based character advance widths (in 1/1000 em units) for printable ASCII `0x20..=0x7E`,
/// enabling sub-pixel Searchable PDF horizontal text scaling (`Tz`) alignment across proportional text layers.
pub fn helvetica_char_width_em(ch: char) -> f64 {
    match ch {
        ' ' => 278.0,
        '!' | 'i' | 'l' | '|' | '.' | ',' | ':' | ';' | '\'' | '`' => 278.0,
        '"' => 355.0,
        'I' | 'j' => 278.0,
        't' | 'f' | 'r' | '(' | ')' | '[' | ']' | '{' | '}' | '-' | '/' | '\\' => 333.0,
        'c' | 's' | 'z' | 'v' | 'x' | 'y' | 'k' | 'e' => 500.0,
        'a' | 'b' | 'd' | 'g' | 'h' | 'n' | 'o' | 'p' | 'q' | 'u' => 556.0,
        '0'..='9' => 556.0,
        'L' | 'J' | 'F' | 'T' | 'Z' => 611.0,
        'E' | 'B' | 'P' | 'S' | 'K' | 'V' | 'X' | 'Y' | 'A' | 'R' => 667.0,
        'C' | 'D' | 'H' | 'N' | 'U' => 722.0,
        'G' | 'O' | 'Q' => 778.0,
        'm' => 833.0,
        'w' | 'M' => 833.0,
        'W' => 944.0,
        '#' | '$' | '%' | '&' | '+' | '=' | '<' | '>' | '?' => 584.0,
        '@' => 1015.0,
        _ => 556.0,
    }
}

/// Measure total unscaled width of a Latin string in points at `font_size_pt`.
pub fn measure_helvetica_string_width_pt(text: &str, font_size_pt: f64) -> f64 {
    let units: f64 = text.chars().map(helvetica_char_width_em).sum();
    (units / 1000.0) * font_size_pt
}

/// Compute PDF `Tz` horizontal scaling percentage (e.g. `112.4`) so an invisible text run
/// of `text` at `font_size_pt` fills exact target width `target_width_pt`.
pub fn compute_pdf_horizontal_scale_tz(text: &str, font_size_pt: f64, target_width_pt: f64) -> f64 {
    let natural = measure_helvetica_string_width_pt(text, font_size_pt);
    if natural <= 1e-4 {
        return 100.0;
    }
    ((target_width_pt / natural) * 100.0).clamp(20.0, 500.0)
}
