.PHONY: build test bootstrap demo train evaluate acceptance verify neg-controls diagrams lint serve release clean

RUN_ID ?= first-demo
EVIDENCE ?= evidence/$(RUN_ID)
PORT ?= 8775

build:
	cargo build --workspace --release

test:
	cargo test --workspace
	.venv/bin/python -m pytest tests/python

bootstrap:
	cargo run --release -p ls-cli -- bootstrap --out-dir data/bootstrap

demo:
	cargo run --release -p ls-cli -- demo --run-id $(RUN_ID) --out-dir $(EVIDENCE)

train:
	.venv/bin/python -m linescribe_ml.train_suite --out-dir models/trained --data-dir data/corpus

evaluate:
	cargo run --release -p ls-cli -- evaluate --models-dir models/trained --out-dir evidence/eval

acceptance:
	cargo run --release -p ls-cli -- acceptance --out-dir evidence/acceptance

verify:
	cargo run --release -p ls-cli -- verify --bundle $(EVIDENCE) --out $(EVIDENCE)/verification_report.json

neg-controls:
	cargo run --release -p ls-cli -- neg-controls --bundle evidence/acceptance --out evidence/acceptance/negative_controls.json

diagrams:
	python3 scripts/render_diagrams.py

lint:
	python3 scripts/lint_docs.py
	cargo clippy --workspace --all-targets -- -D warnings

serve:
	cargo run --release -p ls-cli -- serve --state-dir data/workbench --models-dir models/trained --port $(PORT)

release:
	cargo run --release -p ls-cli -- release --tag dev-local --out-dir release/local

clean:
	cargo clean
	rm -rf evidence dist_pkg upload_assets release
