"""Optional non-commercial external corpus evaluator (IAM-line format)."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass


@dataclass
class ExternalCorpusLicenseNotice:
    corpus_name: str
    license_class: str
    redistributable: bool
    citation: str


IAM_NOTICE = ExternalCorpusLicenseNotice(
    corpus_name="IAM Handwriting Database",
    license_class="Non-commercial research and educational use only",
    redistributable=False,
    citation="Marti & Bunke (2002), IJDAR, doi:10.1007/s100320200071",
)


def load_iam_lines_manifest(lines_txt: pathlib.Path, images_root: pathlib.Path) -> tuple[ExternalCorpusLicenseNotice, list[dict]]:
    if not lines_txt.exists():
        raise FileNotFoundError(f"IAM lines.txt not found at {lines_txt}")
    entries: list[dict] = []
    for raw in lines_txt.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(" ", 8)
        if len(parts) < 9 or parts[1] != "ok":
            continue
        line_id = parts[0]
        transcript = parts[8].replace("|", " ")
        segs = line_id.split("-")
        img_rel = f"{segs[0]}/{segs[0]}-{segs[1]}/{line_id}.png" if len(segs) >= 2 else f"{line_id}.png"
        entries.append(
            {
                "sample_id": line_id,
                "image_path": str(images_root / img_rel),
                "transcript": transcript,
                "redistributable": False,
            }
        )
    return IAM_NOTICE, entries
