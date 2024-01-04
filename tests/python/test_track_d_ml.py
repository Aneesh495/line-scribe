import pathlib

from linescribe_ml.curriculum_scheduler import (
    CurriculumSampleMeta,
    compute_epoch_sampling_weights,
    cosine_lr_with_linear_warmup,
)
from linescribe_ml.error_analysis import analyze_handwriting_errors
from linescribe_ml.onnx_bridge import load_lsweights_tensors


def test_curriculum_scheduler_and_error_analysis() -> None:
    samples = [
        CurriculumSampleMeta("easy", "w1", slant_abs=0.05, cursive_prob=0.1, faded_score=0.05, ruled=False, numeral_density=0.0),
        CurriculumSampleMeta("hard", "w2", slant_abs=0.30, cursive_prob=0.95, faded_score=0.80, ruled=True, numeral_density=0.2),
    ]
    w_early = compute_epoch_sampling_weights(samples, epoch=0, total_epochs=10)
    w_late = compute_epoch_sampling_weights(samples, epoch=9, total_epochs=10)
    assert w_early[0] > w_early[1]
    assert w_late[1] > w_late[0]
    assert cosine_lr_with_linear_warmup(0, 100, 10, 1e-3) < 1e-3

    rep = analyze_handwriting_errors([("ledger #104", "ledger #1O4"), ("willow", "willow")])
    assert rep.digit_errors == 1
    assert rep.top_confusions[0][0] == "0" and rep.top_confusions[0][1] == "O"

    ckpt = pathlib.Path("models/trained/conv_bi_gru_ctc_seed303.lsweights")
    if ckpt.exists():
        hdr, tensors = load_lsweights_tensors(ckpt)
        assert hdr["architecture"] == "conv_bi_gru_ctc"
        assert "head.weight" in tensors
