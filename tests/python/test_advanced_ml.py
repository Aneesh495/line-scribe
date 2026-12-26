import pathlib
import numpy as np
import torch

from linescribe_ml.alphabet import VOCAB_SIZE
from linescribe_ml.augmentations import augment_phone_line
from linescribe_ml.calibration_analysis import paired_bootstrap_ci
from linescribe_ml.hard_pages_suite import build_hard_pages_corpus
from linescribe_ml.vit_cross_attn import VitCrossAttn


def test_augmentations_and_cross_attn_forward(tmp_path: pathlib.Path):
    rng = np.random.default_rng(7)
    arr = np.full((48, 128), 0.9, dtype=np.float32)
    arr[18:30, 20:100] = 0.2
    aug = augment_phone_line(arr, rng)
    assert aug.shape == (48, 128)
    assert 0.0 <= float(aug.min()) and float(aug.max()) <= 1.0

    m = VitCrossAttn(VOCAB_SIZE)
    x = torch.rand((2, 1, 48, 128), dtype=torch.float32)
    tgt = torch.randint(0, VOCAB_SIZE + 2, (2, 10))
    dec_logits, ctc_logits, cw = m(x, tgt)
    assert dec_logits.shape == (2, 10, VOCAB_SIZE + 2)
    assert ctc_logits.shape == (2, 32, VOCAB_SIZE)
    assert cw.shape == (2, 10, 32)

    ci = paired_bootstrap_ci([0.15, 0.14, 0.16, 0.17], [0.09, 0.08, 0.10, 0.11], n_boot=100, seed=1)
    assert ci["mean_delta"] < 0.0

    manifest = build_hard_pages_corpus(tmp_path / "hard", num_pages=6, seed=11)
    assert manifest["pages_count"] == 6
    assert (tmp_path / "hard" / "hard_pages_manifest.json").exists()
