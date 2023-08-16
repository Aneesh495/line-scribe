# Limitations and Unfavorable Results

## 1. Script Coverage Boundary
Only English Latin handwriting (`ScriptCode::LatinEnglish`) is active. Cyrillic, Greek, Arabic, Devanagari, and CJK scripts are explicitly gated behind `ScriptGateStatus::GatedPendingCorpus` and rejected before inference until independent writer-disjoint corpora and script-specific alignment rules are validated.

## 2. Severe Non-Linear Page Fold Geometry
`TransformChain` models perspective keystoning (3x3 projective homography), affine rotation, and a quadratic vertical curl field `y'(x)`. Sharply creased book spines with discontinuous folds or large local horizontal stretching violate the smooth vertical displacement assumption and can exceed the `1.5 px` round-trip tolerance unless cropped per page half.

## 3. Overlapping Cross-Outs and Dense Annotations
While `detect_columns_and_margins` separates distinct outer margin callouts, ink strokes that strike directly through or collide vertically with main-line ascenders require manual `ExclusionMask` placement or line exclusion toggles in the workbench UI.

## 4. Synthetic Training Corpus vs Unseen Real Camera Noise
The random-init models trained in `models/trained/` learn from our CC0 procedural writer-disjoint handwriting synthesizer (`60` writers with cursive Bezier ligatures, ruled lines, shadows, and slant variations). Generalization to arbitrary unseen real-world penmanship outside the procedural stroke distribution degrades without domain-matched fine-tuning on consented real captures, which is why calibration (`ECE`), quality rejection markers, and isolated active learning exports are enforced by default.
