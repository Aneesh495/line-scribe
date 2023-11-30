import numpy as np
import torch

from linescribe_ml.alphabet import ALPHABET_CHARS, CHAR_TO_IDX, VOCAB_SIZE
from linescribe_ml.conformer_ctc import ConformerCtc
from linescribe_ml.diagnostics_plots import (
    render_reliability_svg,
    render_risk_coverage_svg,
    render_seed_comparison_svg,
)
from linescribe_ml.lattice_tools import (
    fit_temperature_nll,
    prefix_beam_decode,
    verify_split_disjointness,
)
from linescribe_ml.page_photo_sim import (
    generate_oblique_archival_page,
    verify_quad_round_trip_error,
)


def test_conformer_ctc_forward_and_param_count() -> None:
    model = ConformerCtc(vocab_size=VOCAB_SIZE, d_model=64, n_layers=2, n_heads=4, seed=101)
    x = torch.randn(2, 1, 48, 160)
    out = model(x)
    assert out.shape == (2, 40, VOCAB_SIZE)
    assert model.count_parameters() > 50_000


def test_oblique_page_sim_and_round_trip_tolerance() -> None:
    sim = generate_oblique_archival_page(seed=7, ruled=True, faded=False)
    assert sim.image_u8.shape[0] == 690
    assert sim.image_u8.shape[1] == 1040
    assert len(sim.lines_metadata) == 9
    max_err = verify_quad_round_trip_error(sim.homography_flat_to_photo, 960, 620)
    assert max_err < 1e-6


def test_diagnostics_svg_and_lattice_tools() -> None:
    svg_rel = render_reliability_svg([0.2, 0.5, 0.8, 0.95], [0.22, 0.48, 0.79, 0.94], ece=0.014)
    assert "<svg" in svg_rel and "ECE=0.0140" in svg_rel

    svg_seed = render_seed_comparison_svg(
        [
            {"architecture": "conv_bi_gru_ctc", "seed": 303, "test_cer": 0.0012},
            {"architecture": "vit_seq_ctc", "seed": 101, "test_cer": 0.0446},
        ]
    )
    assert "ConvGRU s303" in svg_seed and "VitSeq s101" in svg_seed

    svg_rc = render_risk_coverage_svg([0.4, 0.7, 1.0], [0.002, 0.008, 0.02], [0.01, 0.03, 0.06])
    assert "<polyline" in svg_rc

    logits = np.full((6, VOCAB_SIZE), -4.0, dtype=np.float32)
    for step, ch in enumerate(["n", "o", "t"]):
        logits[step * 2, CHAR_TO_IDX[ch]] = 5.0
        logits[step * 2 + 1, 0] = 4.5
    hyps = prefix_beam_decode(logits, beam_width=4)
    assert hyps[0][0] == "not"

    t_opt = fit_temperature_nll(logits[:3], np.array([CHAR_TO_IDX["n"], 0, CHAR_TO_IDX["o"]]))
    assert 0.5 <= t_opt <= 2.5

    overlaps = verify_split_disjointness(
        [
            {"split": "train", "writer_id": "w1", "document_id": "d1", "template_id": "t1"},
            {"split": "test", "writer_id": "w2", "document_id": "d2", "template_id": "t2"},
        ]
    )
    assert not overlaps["writer"] and not overlaps["doc"] and not overlaps["template"]
