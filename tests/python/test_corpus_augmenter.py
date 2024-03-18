import numpy as np

from linescribe_ml.corpus_augmenter import (
    apply_elastic_handwriting_warp,
    apply_paper_fiber_grain,
    synthesize_reverse_bleed_through,
)


def test_corpus_augmenter_degradations_preserve_shape_and_range() -> None:
    front = np.full((48, 160), 0.94, dtype=np.float32)
    front[20:26, 30:120] = 0.12
    reverse = np.full((48, 160), 0.96, dtype=np.float32)
    reverse[15:20, 40:100] = 0.15

    bleed = synthesize_reverse_bleed_through(front, reverse, attenuation=0.18)
    fiber = apply_paper_fiber_grain(bleed, amplitude=0.03, seed=5)
    warped = apply_elastic_handwriting_warp(fiber, alpha=1.8, wavelength=18.0, seed=9)
    assert warped.shape == front.shape
    assert float(warped.min()) >= 0.0 and float(warped.max()) <= 1.0
