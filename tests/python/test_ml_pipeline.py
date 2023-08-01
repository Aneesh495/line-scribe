import json
import pathlib
import numpy as np
import torch

from linescribe_ml.alphabet import ALPHABET_CHARS, VOCAB_SIZE, decode_ctc_indices, encode_text
from linescribe_ml.corpus import build_frozen_corpus, verify_no_split_leakage
from linescribe_ml.export_weights import export_model_weights
from linescribe_ml.models import ConvBiGruCtc, VitSeqCtc, init_weights_deterministic


def test_alphabet_round_trip():
    txt = "Eleanor Vance #14-08 (7.42 mg/L)"
    ids = encode_text(txt)
    assert len(ids) == len(txt)
    assert decode_ctc_indices([0, ids[0], ids[0], 0, ids[1]]) == txt[:2]
    assert VOCAB_SIZE == len(ALPHABET_CHARS) + 1


def test_split_leakage_detector_catches_writer_overlap(tmp_path: pathlib.Path):
    manifest = build_frozen_corpus(tmp_path / "corpus", train_count=40, val_count=12, test_count=12, seed=42)
    verify_no_split_leakage(manifest["samples"])
    bad = [dict(s) for s in manifest["samples"]]
    bad[-1]["writer_id"] = bad[0]["writer_id"]
    try:
        verify_no_split_leakage(bad)
        assert False, "expected leakage error"
    except ValueError as e:
        assert "Split leakage" in str(e)


def test_models_forward_and_export(tmp_path: pathlib.Path):
    x = torch.rand((2, 1, 48, 128), dtype=torch.float32)
    for arch, cls in [("conv_bi_gru_ctc", ConvBiGruCtc), ("vit_seq_ctc", VitSeqCtc)]:
        m = cls(VOCAB_SIZE)
        init_weights_deterministic(m, 101)
        out = m(x)
        assert out.shape == (2, 32, VOCAB_SIZE)
        meta = export_model_weights(m, arch, 101, 1.0, tmp_path / f"{arch}.lsweights")
        assert meta["bytes"] > 10_000
        raw = (tmp_path / f"{arch}.lsweights").read_bytes()
        assert raw[:8] == b"LSWT0001"
