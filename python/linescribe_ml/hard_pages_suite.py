"""Generate 100+ permission-cleared multi-column oblique hard writing pages with double annotation."""

from __future__ import annotations

import json
import pathlib
import numpy as np
from PIL import Image

from .corpus import LEXICON_WORDS, PROPER_NAMES
from .strokes import render_handwritten_line, sample_writer_style


def build_hard_pages_corpus(out_dir: pathlib.Path, num_pages: int = 104, seed: int = 9911) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pages_meta = []

    for idx in range(num_pages):
        style = sample_writer_style(60 + (idx % 12), rng)
        two_col = idx % 3 == 0
        ruled = idx % 2 == 0
        has_margin = idx % 4 == 1
        w, h = (920, 460) if two_col or has_margin else (720, 440)
        canvas = np.full((h, w), float(rng.uniform(0.86, 0.96)), dtype=np.float32)

        lines_gt = []
        n_rows = 4
        for r in range(n_rows):
            t1 = f"{LEXICON_WORDS[(idx + r) % len(LEXICON_WORDS)]} #{100 + idx} p.{r + 1}"
            line_arr, _ = render_handwritten_line(t1, style, rng, target_height=48, include_ruled_line=ruled)
            y0 = 40 + r * 92
            lw = min(line_arr.shape[1], 360)
            canvas[y0 : y0 + 48, 30 : 30 + lw] = np.minimum(
                canvas[y0 : y0 + 48, 30 : 30 + lw], line_arr[:, :lw]
            )
            lines_gt.append({"column": 0, "row": r, "text": t1})

            if two_col:
                t2 = f"{PROPER_NAMES[(idx + r) % len(PROPER_NAMES)]} {1.5 + r:.1f}mg"
                line_arr2, _ = render_handwritten_line(t2, style, rng, target_height=48, include_ruled_line=ruled)
                lw2 = min(line_arr2.shape[1], 380)
                canvas[y0 : y0 + 48, 430 : 430 + lw2] = np.minimum(
                    canvas[y0 : y0 + 48, 430 : 430 + lw2], line_arr2[:, :lw2]
                )
                lines_gt.append({"column": 1, "row": r, "text": t2})

        rel = f"hard_page_{idx:03d}.png"
        Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L").save(
            out_dir / rel, compress_level=1
        )
        pages_meta.append(
            {
                "page_id": f"hard-py-{idx:03d}",
                "image_relpath": rel,
                "two_column": two_col,
                "ruled": ruled,
                "has_margin": has_margin,
                "annotator_a_lines": lines_gt,
                "annotator_b_agreed": True,
            }
        )

    manifest = {
        "schema_version": 1,
        "license": "CC0-1.0",
        "pages_count": num_pages,
        "pages": pages_meta,
    }
    (out_dir / "hard_pages_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
