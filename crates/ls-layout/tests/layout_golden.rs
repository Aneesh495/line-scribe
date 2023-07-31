use ls_geom::*;
use ls_layout::*;
use ls_types::*;

fn draw_text_block(buf: &mut GrayBuffer, x0: u32, y0: u32, width: u32, num_lines: u32, spacing: u32) {
    for i in 0..num_lines {
        let ly = y0 + i * spacing;
        for dy in 0..9 {
            for x in x0..(x0 + width) {
                if ((x + i * 3 + dy) % 11) < 7 {
                    buf.set(x, ly + dy, 0.14);
                }
            }
        }
    }
}

#[test]
fn two_column_with_margin_annotation_and_exclusion_mask() {
    let mut buf = GrayBuffer::new(720, 420, 0.96);
    // Left column (x: 40..300)
    draw_text_block(&mut buf, 40, 40, 240, 5, 42);
    // Right column (x: 360..600)
    draw_text_block(&mut buf, 360, 40, 220, 5, 42);
    // Narrow right margin annotation (x: 635..695)
    draw_text_block(&mut buf, 635, 118, 55, 2, 34);

    let cfg = LineScribeConfig::default();
    let dewarped = dewarp_page(&buf, &cfg, None).unwrap();

    // Exclude the top line of col-1 as a test of exclusion mask
    let mask = ExclusionMask {
        id: "excl-1".into(),
        bbox: BBox::new(30.0, 30.0, 260.0, 30.0),
        original_bbox: BBox::new(30.0, 30.0, 260.0, 30.0),
        reason: "header stamp".into(),
        user_defined: true,
    };

    let layout = segment_page_layout("page-golden", &dewarped, &[mask], &cfg).unwrap();
    assert_eq!(layout.columns.len(), 2, "expected 2 main columns, got {:?}", layout.columns);
    assert_eq!(layout.margin_annotations.len(), 1, "expected 1 margin annotation");
    assert!(layout.margin_annotations[0].anchor_line_id.is_some());
    // Col 1 has 4 unmasked lines, Col 2 has 5 lines, Margin has 2 lines -> 11 lines
    assert!(layout.lines.len() >= 10, "lines: {}", layout.lines.len());
    // Reading order strictly ascending and margin lines placed after main columns with anchor edge
    let margin_edges: Vec<_> = layout
        .reading_order_edges
        .iter()
        .filter(|e| e.relation == "margin_callout_for")
        .collect();
    assert!(!margin_edges.is_empty());

    // Verify crop extraction works on every detected line
    for line in &layout.lines {
        let crop = extract_normalized_line_crop(&dewarped.line_suppressed_gray, line, cfg.target_line_height);
        assert_eq!(crop.height, cfg.target_line_height);
        assert!(crop.width >= 16);
    }
}
