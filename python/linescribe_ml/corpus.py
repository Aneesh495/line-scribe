"""Writer-disjoint, document-disjoint, and template-disjoint handwriting corpus builder."""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import asdict, dataclass
import numpy as np
from PIL import Image

from .alphabet import ALPHABET_CHARS
from .strokes import WriterStyle, render_handwritten_line, sample_writer_style

PROPER_NAMES = [
    "Eleanor Vance",
    "Dr. Subramanian",
    "Prof. H. Takahashi",
    "Clara Lindqvist",
    "Mount Rainier",
    "St. Jude Archive",
    "Julian Mercer",
    "Nadia Okafor",
    "Cambridge Lab",
    "Arthur Pendelton",
    "Soren Kierkegaard",
    "Beatrice Holloway",
]

LEXICON_WORDS = [
    "archive", "baseline", "between", "caliper", "chamber", "channel", "clamber", "clarify",
    "column", "command", "confirm", "connect", "contour", "correct", "cursive", "decimal",
    "deliver", "density", "dewarp", "diagram", "digital", "display", "document", "eastern",
    "element", "encoder", "evidence", "extract", "factor", "faded", "figure", "flint",
    "foundry", "fraction", "further", "gallery", "gateway", "general", "glossary", "gradient",
    "grammar", "graphic", "habitat", "harvest", "heading", "history", "horizon", "identity",
    "illuminate", "include", "initial", "inscribed", "inspect", "journal", "junction", "keeping",
    "kernel", "lantern", "lattice", "ledger", "legible", "library", "ligature", "limiting",
    "linework", "listing", "logical", "machine", "magenta", "manuscript", "margin", "measure",
    "mineral", "minimum", "missing", "mixture", "monitor", "morning", "natural", "network",
    "nominal", "notebook", "numeral", "observe", "optical", "ordered", "original", "outline",
    "overlap", "package", "pageant", "partial", "passage", "pattern", "pending", "perfect",
    "persist", "phantom", "physics", "picture", "pioneer", "planned", "plastic", "pointer",
    "polygon", "portion", "precise", "predict", "primary", "printed", "process", "profile",
    "project", "promise", "protect", "provide", "purpose", "quality", "quarter", "reading",
    "receipt", "receive", "records", "recover", "reduced", "reflect", "regions", "regular",
    "release", "remains", "remarks", "removed", "repaired", "replace", "reports", "request",
    "require", "reserve", "resolve", "respect", "respond", "restore", "results", "retained",
    "returns", "reverse", "revised", "ribbons", "rolling", "rotated", "routing", "rubrics",
    "sampled", "scanned", "science", "scribed", "section", "segment", "selected", "senator",
    "service", "session", "shadows", "shifted", "signals", "silence", "similar", "slanted",
    "smaller", "solvent", "sources", "spacing", "spatial", "special", "species", "station",
    "storage", "streams", "strokes", "studied", "subject", "summary", "support", "surface",
    "symbols", "systems", "tabular", "tactile", "tangent", "teacher", "texture", "thermal",
    "thought", "through", "tickets", "timbers", "tonight", "tracing", "traffic", "transit",
    "treated", "trimmed", "trusted", "turning", "typical", "unclean", "uniform", "unknown",
    "updated", "upgrade", "utility", "validly", "variant", "vectors", "venture", "verdict",
    "version", "visible", "voltage", "volumes", "waiting", "warning", "weather", "western",
    "whereas", "whether", "willow", "windows", "without", "witness", "writing", "written",
]

TEMPLATES = {
    "train": [f"tmpl_train_{i:02d}" for i in range(10)],
    "val": [f"tmpl_val_{i:02d}" for i in range(4)],
    "test": [f"tmpl_test_{i:02d}" for i in range(6)],
}


@dataclass
class LineSampleMeta:
    sample_id: str
    split: str
    writer_id: str
    document_id: str
    template_id: str
    condition: str
    text: str
    image_relpath: str
    width: int
    height: int
    sha256: str


def _generate_line_text(
    rng: np.random.Generator,
    condition: str,
    template_id: str,
) -> str:
    mode = int(rng.integers(0, 5))
    if condition == "numerals_names" or mode == 0:
        name = PROPER_NAMES[int(rng.integers(0, len(PROPER_NAMES)))]
        num1 = int(rng.integers(10, 999))
        num2 = int(rng.integers(1, 95))
        unit = ["mg", "mL", "kPa", "mm", "Hz"][int(rng.integers(0, 5))]
        return f"{name} #{num1}-{num2:02d} ({num2}.{num1 % 10} {unit})"
    if mode == 1:
        # Cursive ligature stress words (rn/m, cl/d, vv/w, fi/fl)
        pool = ["minimum", "command", "clamber", "vivid", "willow", "flint", "figure", "clasp", "ribbon"]
        words = [pool[int(rng.integers(0, len(pool)))] for _ in range(4)]
        return " ".join(words)
    if mode == 2:
        # Date / measurement / lab ledger entry
        mm = int(rng.integers(1, 13))
        dd = int(rng.integers(1, 29))
        yy = int(rng.integers(2019, 2027))
        val = float(rng.uniform(1.2, 98.7))
        w1 = LEXICON_WORDS[int(rng.integers(0, len(LEXICON_WORDS)))]
        w2 = LEXICON_WORDS[int(rng.integers(0, len(LEXICON_WORDS)))]
        return f"{mm:02d}/{dd:02d}/{yy} {w1} {w2} = {val:.2f}%"
    n_words = int(rng.integers(3, 6))
    chosen = [LEXICON_WORDS[int(rng.integers(0, len(LEXICON_WORDS)))] for _ in range(n_words)]
    if rng.random() < 0.35:
        chosen[0] = chosen[0].capitalize()
    if rng.random() < 0.2:
        chosen.append(f"p.{int(rng.integers(1, 45))}")
    return " ".join(chosen)


def build_frozen_corpus(
    out_dir: pathlib.Path,
    train_count: int = 4500,
    val_count: int = 750,
    test_count: int = 1000,
    seed: int = 20261226,
) -> dict:
    """Build deterministic, writer/document/template-disjoint line corpus and verify zero leakage."""
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("train_count") == train_count
            and existing.get("val_count") == val_count
            and existing.get("test_count") == test_count
        ):
            verify_no_split_leakage(existing["samples"])
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    split_specs = [
        ("train", list(range(0, 40)), train_count, 0),
        ("val", list(range(40, 50)), val_count, 1000),
        ("test", list(range(50, 60)), test_count, 2000),
    ]

    conditions = ["clean_cursive", "ruled_notebook", "faded_ink", "numerals_names", "extreme_slant"]
    samples: list[LineSampleMeta] = []

    for split_name, writer_indices, count, doc_base in split_specs:
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        styles = [sample_writer_style(wi, rng) for wi in writer_indices]
        tmpls = TEMPLATES[split_name]

        for i in range(count):
            base_style = styles[i % len(styles)]
            cond = conditions[i % len(conditions)]
            # Clone & apply condition perturbation without crossing writer identity
            st = WriterStyle(**asdict(base_style))
            include_ruled = False
            if cond == "ruled_notebook":
                include_ruled = True
            elif cond == "faded_ink":
                st.ink_darkness = min(0.55, st.ink_darkness + 0.18)
                st.noise_std += 0.025
            elif cond == "extreme_slant":
                st.slant = float(np.clip(st.slant * 1.45 + (0.14 if st.slant >= 0 else -0.14), -0.36, 0.40))
                st.cursive_prob = 0.96

            tmpl = tmpls[i % len(tmpls)]
            doc_id = f"doc_{doc_base + (i // 8):04d}"
            text = _generate_line_text(rng, cond, tmpl)
            arr, _ = render_handwritten_line(
                text=text,
                style=st,
                rng=rng,
                target_height=48,
                include_ruled_line=include_ruled,
            )
            img_u8 = (arr * 255.0).round().astype(np.uint8)
            sample_id = f"{split_name}_{i:05d}"
            rel = f"{split_name}/{sample_id}.png"
            img_path = out_dir / rel
            Image.fromarray(img_u8, mode="L").save(img_path, compress_level=1)
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

            samples.append(
                LineSampleMeta(
                    sample_id=sample_id,
                    split=split_name,
                    writer_id=st.writer_id,
                    document_id=doc_id,
                    template_id=tmpl,
                    condition=cond,
                    text=text,
                    image_relpath=rel,
                    width=int(arr.shape[1]),
                    height=int(arr.shape[0]),
                    sha256=sha,
                )
            )

    raw_samples = [asdict(s) for s in samples]
    verify_no_split_leakage(raw_samples)

    manifest = {
        "schema_version": 1,
        "license": "CC0-1.0 (original procedural writer-disjoint corpus)",
        "seed": seed,
        "alphabet": ALPHABET_CHARS,
        "train_count": train_count,
        "val_count": val_count,
        "test_count": test_count,
        "leakage_verified": True,
        "samples": raw_samples,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_no_split_leakage(samples: list[dict]) -> None:
    by_split: dict[str, dict[str, set[str]]] = {}
    for s in samples:
        sp = s["split"]
        bucket = by_split.setdefault(sp, {"writer": set(), "doc": set(), "tmpl": set(), "text": set()})
        bucket["writer"].add(s["writer_id"])
        bucket["doc"].add(s["document_id"])
        bucket["tmpl"].add(s["template_id"])

    splits = list(by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            for key in ("writer", "doc", "tmpl"):
                overlap = by_split[a][key] & by_split[b][key]
                if overlap:
                    raise ValueError(f"Split leakage detected on {key} between {a} and {b}: {sorted(overlap)[:5]}")
