# Failure Modes and Recovery Examples

## 1. Invalid Configuration or Unsupported Script
- Trigger: Passing `config_version != 1` or `script = Arabic`.
- Behavior: `LineScribeConfig::validate()` fails immediately before reading images or opening mutable state (`ErrorCode::InvalidConfig` or `ErrorCode::UnsupportedScript`, HTTP 400).
- Recovery: Supply `config_version = 1` and `script = LatinEnglish`.

## 2. Duplicate Image Ingestion
- Trigger: Uploading or importing a file whose `input_sha256` already exists in `workbench.db`.
- Behavior: `WorkbenchStore::save_page` rejects the duplicate with `ErrorCode::DuplicateInput` (HTTP 409) unless `allow_duplicate = true`.
- Recovery: Inspect the existing `page_id` returned in the error message or explicitly pass `allow_duplicate = true`.

## 3. Crash Midway Through File Write
- Trigger: Process interruption while writing PDF, ALTO XML, PNG image, or evidence manifest.
- Behavior: `write_atomic_bytes` writes to a unique `.tmp.<uuid>` sibling file and invokes `sync_all()` before atomic `rename`; failed writes clean up the temporary file and never leave half-written target artifacts.

## 4. Revision Invariant Violation
- Trigger: Attempting to alter `recognized_text`, mutate `confidence_lineage_hash`, or submit an out-of-bounds or non-overlapping `original_bbox`.
- Behavior: `TranscriptRevision::validate_against_line` rejects the mutation with `ErrorCode::RevisionInvariantViolation` (HTTP 400), leaving the stored `PageDocument` untouched.

## 5. Quality Rejection on Low-Contrast or Degraded Lines
- Trigger: Line `quality_score < quality_rejection_threshold` (default `0.42`).
- Behavior: Line receives `ReviewMarker::QualityRejected` and stands out in the UI and JSON exports.
- Recovery: Reviewer visually inspects the crop and invokes `override_quality_rejection`, transitioning the marker to `ReviewMarker::UserOverridden` with actor and timestamp audit metadata.
