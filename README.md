# Line Scribe

Line Scribe is a handwriting-to-text workbench for photographed pages, handwritten notes, cursive and mixed print lines, ruled or faded paper, and margin annotations. It pairs invertible geometric dewarping and Viterbi seam-carved line extraction in Rust with random-initialization Conv-BiGRU-CTC and ViT-Seq-CTC recognizers, per-line CTC lattice decoding, numeral and glossary protection guards, and verifiable exports to plain text, Library of Congress ALTO v4 XML, and Searchable PDF.

![Line Scribe System Pipeline](docs/diagrams/01_system_architecture.png)

## Scope and Portfolio Distinction

Line Scribe focuses on handwritten geometry preservation and traceable transcript revision under uncertain handwriting:
- Every dewarped line polygon and word bounding box maps back to original camera coordinates via an audited invertible `TransformChain` (`ls-types` / `ls-geom`).
- Recognized text and confidence lineage hashes remain immutable while user corrections, group edits, quality overrides, and undo/redo history live in a separate revision layer (`ls-store`).
- Automatic language priors never silently rewrite digits, measurement codes, proper names, or user glossary terms (`ls-decode`).
- Active learning exports isolate consented corrections into a separate dataset verified for zero writer, document, or template leakage.
- English Latin handwriting is active (`ScriptCode::LatinEnglish`); Cyrillic, Greek, Arabic, Devanagari, and CJK scripts are explicitly gated behind `GatedPendingCorpus`.

## Architecture

| Component | Language | Responsibility |
| :--- | :--- | :--- |
| `crates/ls-types` | Rust | Versioned configs, typed errors, invertible geometry, ALTO/revision schemas |
| `crates/ls-geom` | Rust | Shadow normalization, Sauvola binarization, ruled-line suppression, DLT homography, deskew, curl dewarp |
| `crates/ls-layout` | Rust | XY-cut column/margin detection, Viterbi seam carving, reading-order DAG, normalized line crops |
| `crates/ls-infer` | Rust | `LSWT0001` checksummed weight loader and pure-Rust forward pass (`ConvBiGruCtc` and `VitSeqCtc`) |
| `crates/ls-decode` | Rust | Temperature-calibrated CTC prefix beam lattice, Shannon entropy, ligature hints, numeral/glossary guard |
| `crates/ls-export` | Rust | Plain text, ALTO v4 XML, Searchable PDF (`3 Tr`), and independent PDF stream alignment verifier |
| `crates/ls-store` | Rust | Crash-safe SQLite WAL worklist, atomic writes, SHA-256 deduplication, undo/redo, active learning export |
| `crates/ls-eval` | Rust | Oblique 2-column demo, 104-page hard-page campaign, lexicon ablation, G01-G06 runner, 5 negative controls |
| `crates/ls-server` | Rust | Axum HTTP API and static web workbench host |
| `crates/ls-cli` | Rust | Unified CLI (`bootstrap`, `demo`, `process`, `batch`, `resume`, `correct`, `acceptance`, `verify`, `neg-controls`, `serve`, `release`) |
| `python/linescribe_ml` | Python | Writer/document/template-disjoint procedural corpus builder, random-init PyTorch training, ECE calibration, `LSWT0001` export |
| `web/src` | TypeScript / React | Interactive workbench canvas, confidence heatmap editor, lattice inspector, and export verifier |

## Quick Start

### 1. Build and Test
```bash
cargo build --workspace --release
cargo test --workspace --release
cd web && npm install && npm run build && cd ..
```

### 2. Run the Oblique Two-Column Cursive Demo and Verify Alignment
```bash
./target/release/line-scribe demo --run-id quickstart --out-dir evidence/quickstart
./target/release/line-scribe verify --bundle evidence/quickstart --out evidence/quickstart/verification_report.json
```

### 3. Train Random-Init Models Across Three Seeds (Optional if using included rights-cleared weights)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy pillow pytest
PYTHONPATH=python .venv/bin/python -m linescribe_ml.train_suite --out-dir models/trained --data-dir data/corpus
```

### 4. Run Full Acceptance Campaign and Semantic Negative Controls
```bash
./target/release/line-scribe acceptance --out-dir evidence/acceptance
./target/release/line-scribe verify --bundle evidence/acceptance --out evidence/acceptance/verification_report.json
./target/release/line-scribe neg-controls --bundle evidence/acceptance --out evidence/acceptance/negative_controls.json
```

### 5. Launch the Interactive Workbench UI
```bash
./target/release/line-scribe serve --state-dir data/workbench --models-dir models/trained --web-dist web/dist --port 8775
```
Open `http://127.0.0.1:8775` and click **Load Oblique 2-Column Demo** or upload a photographed handwritten page.

## Acceptance Gates and Verification

- **G01**: Golden layout, reading-order DAG, and 81-point coordinate round-trip (`<= 1.5 px`) across oblique perspective, columns, margin callouts, ruled lines, and faded paper.
- **G02**: Three random-init seeds (`101`, `202`, `303`) across `ConvBiGruCtc` and `VitSeqCtc` evaluated on writer-, document-, and template-disjoint unseen splits with ECE calibration and digit-subset reporting.
- **G03**: Full-split lexicon vs no-lexicon comparison tracking CER, WER, digit-CER, latency, and `PriorRewriteEvent` counts (`BlockedByNumeralGuard`, `BlockedByGlossaryProtection`).
- **G04**: 104 hard writing pages with simulated double-annotation agreement and verified Searchable PDF alignment.
- **G05**: End-to-end oblique two-column user correction workflow rejecting alternate text projections, invalid bounding boxes, and altered confidence lineage hashes, followed by Searchable PDF span alignment audit.
- **G06**: Rights-cleared `LSWT0001` model artifacts, hardware telemetry, and active English Latin script gate policy.

## Documentation

- [Architecture Decision Records](docs/adr/README.md) (12 ADRs)
- [Source-Linked Walkthroughs](docs/walkthroughs/README.md) (4 walkthroughs)
- [Glyph Alignment and Ligature Ambiguity](docs/GLYPH_ALIGNMENT_AND_AMBIGUITY.md)
- [Data Contracts](docs/DATA_CONTRACTS.md)
- [Operator Runbook](docs/RUNBOOK.md)
- [Performance and Bounds](docs/PERFORMANCE_AND_BOUNDS.md)
- [Failure Modes and Recovery](docs/FAILURE_RECOVERY.md)
- [Limitations and Unfavorable Results](docs/LIMITATIONS.md)
