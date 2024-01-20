export interface Point2D {
  x: number;
  y: number;
}

export interface BBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Polygon {
  points: Point2D[];
}

export interface CharSpan {
  char_index: number;
  ch: string;
  frame_start: number;
  frame_end: number;
  x_px: number;
  width_px: number;
  confidence: number;
  entropy: number;
  uncertain: boolean;
  is_ambiguous: boolean;
  ambiguity_pair: string | null;
  ligature_hint: string | null;
  attn_peak_frame: number | null;
}

export interface PriorRewriteEvent {
  word_index: number;
  char_index: number;
  original_char: string;
  proposed_char: string;
  original_word: string;
  proposed_word: string;
  prior_score_delta: number;
  outcome:
    | 'applied_lexicon_fix'
    | 'blocked_by_numeral_guard'
    | 'blocked_by_glossary_protection'
    | 'flagged_ambiguous'
    | 'rejected_low_margin';
  reason: string;
}

export interface WordSpan {
  id: string;
  line_id: string;
  word_index: number;
  recognized_text: string;
  corrected_text: string | null;
  effective_text: string;
  dewarped_bbox: BBox;
  original_bbox: BBox;
  confidence: number;
  uncertain: boolean;
  flagged_ambiguous: boolean;
  protected_by_glossary: boolean;
  prior_events: PriorRewriteEvent[];
  char_spans: CharSpan[];
}

export interface FrameEmission {
  frame_idx: number;
  x_start_px: number;
  x_end_px: number;
  top_k: { ch: string; prob: number; log_prob: number }[];
  blank_prob: number;
  entropy: number;
}

export interface LineLattice {
  line_id: string;
  model_architecture: string;
  model_seed: number;
  model_version: string;
  temperature: number;
  num_frames: number;
  raw_ctc_text: string;
  beam_top_k: [string, number][];
  frames: FrameEmission[];
  mean_confidence: number;
  min_char_confidence: number;
  mean_entropy: number;
  confidence_lineage_hash: string;
}

export type ReviewMarker =
  | { kind: 'none' }
  | { kind: 'quality_rejected'; reason: string; score: number; threshold: number }
  | { kind: 'difficult_hand'; note: string }
  | { kind: 'user_overridden'; previous_reason: string; override_reason: string; actor: string; timestamp: string };

export interface LineTranscript {
  line_id: string;
  reading_order: number;
  is_margin_annotation: boolean;
  recognized_text: string;
  corrected_text: string | null;
  effective_text: string;
  dewarped_bbox: BBox;
  original_bbox: BBox;
  confidence: number;
  confidence_lineage_hash: string;
  review_marker: ReviewMarker;
  words: WordSpan[];
  char_spans: CharSpan[];
  lattice: LineLattice;
}

export interface LineSegment {
  id: string;
  column_id: string;
  reading_order: number;
  is_margin_annotation: boolean;
  is_difficult_hand: boolean;
  excluded: boolean;
  baseline_y: number;
  dewarped_bbox: BBox;
  original_bbox: BBox;
  original_polygon: Polygon;
  contrast_score: number;
  slant_deg: number;
  difficulty_score: number;
}

export interface PageLayout {
  page_id: string;
  columns: { id: string; column_index: number; bbox: BBox; original_bbox: BBox; reading_rank: number }[];
  margin_annotations: { id: string; side: string; bbox: BBox; original_bbox: BBox; anchor_line_id: string | null }[];
  exclusion_masks?: { id: string; bbox: BBox; original_bbox: BBox; reason: string; user_defined: boolean }[];
  lines: LineSegment[];
  reading_order_edges: { from_line_id: string; to_line_id: string; relation: string }[];
  ruled_lines_detected: boolean;
  faded_paper_score: number;
  detected_rotation_deg: number;
}

export interface TranscriptRevision {
  revision_id: string;
  action: string;
  line_id: string;
  word_id: string | null;
  recognized_text: string;
  corrected_text: string | null;
  created_at: string;
}

export interface PageDocument {
  page_id: string;
  source_filename: string;
  input_sha256: string;
  consented_for_active_learning: boolean;
  original_width: number;
  original_height: number;
  dewarped_width: number;
  dewarped_height: number;
  status: string;
  round_trip_audit: {
    samples: number;
    max_error_px: number;
    mean_error_px: number;
    tolerance_px: number;
    passed: boolean;
  };
  layout: PageLayout;
  lines: LineTranscript[];
  revisions: TranscriptRevision[];
  undo_cursor: number;
  glossary: string[];
  updated_at: string;
}

export interface WorklistItem {
  page_id: string;
  source_filename: string;
  input_sha256: string;
  status: string;
  updated_at: string;
}

export interface PdfAlignmentAudit {
  coordinate_space: string;
  page_width_pt: number;
  page_height_pt: number;
  expected_words: number;
  matched_words: number;
  min_iou: number;
  max_center_error_px: number;
  mean_center_error_px: number;
  passed: boolean;
  mismatches: string[];
}
