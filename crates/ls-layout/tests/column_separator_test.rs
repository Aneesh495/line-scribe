use ls_geom::GrayBuffer;
use ls_layout::*;

#[test]
fn column_separator_detects_clear_two_column_and_right_margin() {
    let mut page = GrayBuffer::new(600, 200, 0.96);
    // Column 1 ink block x=30..220
    for y in 40..160 {
        for x in 30..220 {
            if y % 28 < 8 {
                page.set(x, y, 0.1);
            }
        }
    }
    // Column 2 ink block x=275..460
    for y in 40..160 {
        for x in 275..460 {
            if y % 28 < 8 {
                page.set(x, y, 0.1);
            }
        }
    }
    // Margin block x=510..585
    for y in 80..120 {
        for x in 510..585 {
            if y % 20 < 6 {
                page.set(x, y, 0.1);
            }
        }
    }

    let decomp = find_vertical_column_gutters(&page, 0.5, 24, 0.02);
    assert!(decomp.column_boxes.len() >= 2, "cols={:?}", decomp.column_boxes);
    assert!(decomp.right_margin_cut_x.is_some());
}
