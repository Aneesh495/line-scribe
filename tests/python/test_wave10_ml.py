import pathlib

from linescribe_ml.active_learning_exporter import (
    ConsentedSample,
    compute_double_annotation_kappa,
    filter_and_export_consented_al,
)
from linescribe_ml.dataset_diagnostics import audit_dataset_coverage
from linescribe_ml.synthetic_benchmarks import (
    paired_bootstrap_ci,
    summarize_training_runs_markdown,
)


def test_al_exporter_coverage_and_bootstrap_work(tmp_path: pathlib.Path) -> None:
    qa = compute_double_annotation_kappa(
        ["Calabi contour 104", "willow clasp"],
        ["Calabi contour 104", "willow clamp"],
    )
    assert qa["line_agreement"] == 0.5
    assert qa["kappa"] > 0.7

    samples = [
        ConsentedSample("s1", "w_al_1", "d1", "t1", "w0rld", "world", "sha1", True),
        ConsentedSample("s2", "w_al_1", "d1", "t1", "w0rld", "world", "sha1", True),
        ConsentedSample("s3", "w_test", "d2", "t2", "foo", "bar", "sha2", True),
        ConsentedSample("s4", "w_al_2", "d3", "t3", "baz", "qux", "sha3", False),
    ]
    manifest = filter_and_export_consented_al(
        samples,
        heldout_writers={"w_test"},
        heldout_docs=set(),
        heldout_templates=set(),
        out_dir=tmp_path / "al_out",
    )
    assert manifest["exported_records"] == 1
    assert manifest["skipped_leakage"] == 1
    assert manifest["skipped_unconsented"] == 1
    assert manifest["skipped_duplicate"] == 1

    cov = audit_dataset_coverage(
        [{"text": "Archive ledger #104 Calabi", "writer_id": "w1", "width": 220}]
    )
    assert cov.vocab_chars_covered > 10
    assert cov.digit_token_ratio > 0.0

    mean_d, lo, hi = paired_bootstrap_ci([0.05, 0.04, 0.06], [0.02, 0.01, 0.03], n_resamples=100)
    assert mean_d < 0.0 and lo <= hi

    summary_file = pathlib.Path("models/trained/training_summary.json")
    if summary_file.exists():
        md = summarize_training_runs_markdown(summary_file)
        assert "Multi-Seed Training Summary" in md
