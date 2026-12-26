# Data Contracts

## 1. Versioned Configuration (`LineScribeConfig`, `config_version = 1`)
Defined in [config.rs](../crates/ls-types/src/config.rs). Any unknown `config_version`, non-Latin active script selection, out-of-range threshold, or storage limit above `5,000,000,000` bytes is rejected by `LineScribeConfig::validate()` before state mutation.

## 2. Page Document (`PageDocument`)
Defined in [revision.rs](../crates/ls-types/src/revision.rs):
- `page_id`, `source_filename`, `input_sha256`
- `writer_id`, `document_id`, `template_id`, `consented_for_active_learning`
- `transform_chain`: ordered invertible `TransformStep` list (`PerspectiveHomography`, `AffineRotation`, `Translate`, `VerticalCurl`)
- `round_trip_audit`: 81-point forward/inverse verification summary (`max_error_px`, `passed`)
- `layout`: `columns`, `margin_annotations`, `exclusion_masks`, `lines` (with `original_polygon`, `original_bbox`, `dewarped_bbox`), `reading_order_edges`
- `lines`: `LineTranscript` entries preserving `recognized_text` and `confidence_lineage_hash` separately from `corrected_text` and `effective_text`
- `revisions` and `undo_cursor`: ordered `TranscriptRevision` log

## 3. Binary Model Archive (`LSWT0001`)
Defined in [export_weights.py](../python/linescribe_ml/export_weights.py) and [weights.rs](../crates/ls-infer/src/weights.rs):
- Bytes `0..8`: ASCII magic `LSWT0001`
- Bytes `8..12`: little-endian `u32` header length `L`
- Bytes `12..12+L`: UTF-8 JSON header (`architecture`, `seed`, `temperature`, `alphabet`, `vocab_size`, `tensor_blob_sha256`, `tensors`)
- Remaining bytes: concatenated little-endian `f32` tensor payloads verified against `tensor_blob_sha256`.

## 4. Active Learning Export (`records.jsonl`)
Defined in [active_learning.rs](../crates/ls-store/src/active_learning.rs):
Each line is a JSON `ActiveLearningRecord` containing `sample_id`, `consented: true`, `page_id`, `line_id`, `word_id`, `writer_id`, `document_id`, `template_id`, `preprocessing_spec`, `recognized_text`, `corrected_text`, `image_crop_sha256`, and `split_tag`.
