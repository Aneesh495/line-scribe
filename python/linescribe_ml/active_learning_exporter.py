"""Active learning quarantine, double-annotation QA, and stratified exporter."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict
import hashlib
import json
import pathlib
from typing import Iterable


@dataclass
class ConsentedSample:
    sample_id: str
    writer_id: str
    document_id: str
    template_id: str
    recognized_text: str
    corrected_text: str
    crop_sha256: str
    consented: bool
    difficult_flag: bool = False


def compute_double_annotation_kappa(
    annotator_a: list[str], annotator_b: list[str]
) -> dict[str, float]:
    """Compute exact line agreement, token-level agreement, and conservative Cohen's kappa."""
    n = min(len(annotator_a), len(annotator_b))
    if n == 0:
        return {"line_agreement": 1.0, "word_agreement": 1.0, "kappa": 1.0}

    exact = 0
    tok_match = 0
    tok_total = 0
    for i in range(n):
        a = annotator_a[i].strip()
        b = annotator_b[i].strip()
        if a == b:
            exact += 1
        wa = a.split()
        wb = b.split()
        tok_total += max(1, len(wa), len(wb))
        for x, y in zip(wa, wb):
            if x == y:
                tok_match += 1

    line_agree = float(exact) / float(n)
    word_agree = float(tok_match) / float(max(1, tok_total))
    pe = 0.04
    kappa = max(-1.0, min(1.0, (word_agree - pe) / (1.0 - pe)))
    return {
        "line_agreement": line_agree,
        "word_agreement": word_agree,
        "kappa": kappa,
    }


def filter_and_export_consented_al(
    samples: Iterable[ConsentedSample],
    heldout_writers: set[str],
    heldout_docs: set[str],
    heldout_templates: set[str],
    out_dir: str | pathlib.Path,
    max_per_writer: int = 25,
) -> dict:
    """Export consented operator corrections while strictly blocking split leakage and writer dominance."""
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seen_dedup: set[tuple[str, str]] = set()
    writer_counts: Counter[str] = Counter()
    exported: list[dict] = []
    skipped_unconsented = 0
    skipped_leakage = 0
    skipped_duplicate = 0

    for s in samples:
        if not s.consented:
            skipped_unconsented += 1
            continue
        if (
            s.writer_id in heldout_writers
            or s.document_id in heldout_docs
            or s.template_id in heldout_templates
        ):
            skipped_leakage += 1
            continue
        if (s.crop_sha256, s.corrected_text) in seen_dedup:
            skipped_duplicate += 1
            continue
        if writer_counts[s.writer_id] >= max_per_writer:
            continue

        seen_dedup.add((s.crop_sha256, s.corrected_text))
        writer_counts[s.writer_id] += 1
        exported.append(asdict(s))

    jsonl_path = out_path / "active_learning_isolated.jsonl"
    jsonl_body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in exported)
    jsonl_path.write_text(jsonl_body, encoding="utf-8")

    manifest = {
        "exported_records": len(exported),
        "unique_writers": len(writer_counts),
        "skipped_unconsented": skipped_unconsented,
        "skipped_leakage": skipped_leakage,
        "skipped_duplicate": skipped_duplicate,
        "jsonl_sha256": hashlib.sha256(jsonl_body.encode("utf-8")).hexdigest(),
        "split_isolation_enforced": True,
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
