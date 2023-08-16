# Operator Runbook

## 1. Prerequisites and Build
- Rust toolchain (`cargo`, `rustc >= 1.88`)
- Python 3.12 with `.venv` (`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy pillow pytest`)
- Node.js 22 (`cd web && npm install && npm run build`)
- Graphviz `dot` for diagram rendering (`python3 scripts/render_diagrams.py`)

## 2. Standard Entry Points
- Build release workspace: `make build`
- Run unit + integration tests: `make test`
- Bootstrap deterministic demo fixtures: `make bootstrap`
- Run seeded oblique two-column demo: `make demo`
- Train 2 architectures x 3 random-init seeds: `make train`
- Run G01-G06 acceptance campaign: `make acceptance`
- Independently verify an evidence bundle: `make verify EVIDENCE=evidence/acceptance`
- Run 5 semantic negative controls: `make neg-controls`
- Launch Web Workbench UI + API server: `make serve` (`http://127.0.0.1:8775`)

## 3. Interrupted Batch Recovery
1. Start a bounded batch: `./target/release/line-scribe batch --input-dir <dir> --batch-id b1 --stop-after 5`
2. Resume from SQLite checkpoint: `./target/release/line-scribe resume --batch-id b1`
Completed pages (`Recognized`, `Reviewed`, `Exported`) are skipped automatically; only `Pending` or `Interrupted` items run.
