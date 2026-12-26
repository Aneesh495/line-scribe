use serde::{Deserialize, Serialize};

use crate::geometry::{BBox, Polygon};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarginSide {
    Left,
    Right,
    Top,
    Bottom,
    Overlapping,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusionMask {
    pub id: String,
    pub bbox: BBox,
    pub original_bbox: BBox,
    pub reason: String,
    pub user_defined: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutColumn {
    pub id: String,
    pub column_index: usize,
    pub bbox: BBox,
    pub original_bbox: BBox,
    pub reading_rank: usize,
    pub line_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarginAnnotation {
    pub id: String,
    pub side: MarginSide,
    pub bbox: BBox,
    pub original_bbox: BBox,
    pub anchor_line_id: Option<String>,
    pub overlaps_main_text: bool,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadingOrderEdge {
    pub from_line_id: String,
    pub to_line_id: String,
    pub relation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineSegment {
    pub id: String,
    pub column_id: String,
    pub reading_order: usize,
    pub is_margin_annotation: bool,
    pub is_difficult_hand: bool,
    pub excluded: bool,
    pub baseline_y: f64,
    pub x_height_px: f64,
    pub ascender_y: f64,
    pub descender_y: f64,
    pub dewarped_bbox: BBox,
    pub original_bbox: BBox,
    pub original_polygon: Polygon,
    pub seam_top: Vec<f64>,
    pub seam_bottom: Vec<f64>,
    pub contrast_score: f32,
    pub slant_deg: f32,
    pub difficulty_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageLayout {
    pub page_id: String,
    pub columns: Vec<LayoutColumn>,
    pub margin_annotations: Vec<MarginAnnotation>,
    pub exclusion_masks: Vec<ExclusionMask>,
    pub lines: Vec<LineSegment>,
    pub reading_order_edges: Vec<ReadingOrderEdge>,
    pub ruled_lines_detected: bool,
    pub faded_paper_score: f32,
    pub detected_rotation_deg: f64,
}
