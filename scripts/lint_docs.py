#!/usr/bin/env python3
"""Lint README and docs for em dashes, missing rendered diagrams, and broken relative links."""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def main() -> int:
    errors: list[str] = []
    md_files = [ROOT / "README.md"] + sorted((ROOT / "docs").rglob("*.md"))
    for md in md_files:
        if not md.exists():
            continue
        text = md.read_text(encoding="utf-8", errors="replace")
        if "\u2014" in text or "\u2013" in text:
            errors.append(f"{md.relative_to(ROOT)}: contains forbidden em/en dash character")
        for m in LINK_RE.finditer(text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean = target.split("#", 1)[0]
            if not clean:
                continue
            resolved = (md.parent / clean).resolve()
            if not resolved.exists():
                errors.append(f"{md.relative_to(ROOT)}: broken relative link '{target}'")

    diag_dir = ROOT / "docs" / "diagrams"
    dots = sorted(diag_dir.glob("*.dot"))
    if len(dots) < 12:
        errors.append(f"expected >= 12 diagrams in docs/diagrams, found {len(dots)}")
    for d in dots:
        if not d.with_suffix(".svg").exists() or not d.with_suffix(".png").exists():
            errors.append(f"missing rendered SVG/PNG for {d.name}")

    adrs = sorted((ROOT / "docs" / "adr").glob("ADR-*.md"))
    if len(adrs) < 12:
        errors.append(f"expected >= 12 ADRs in docs/adr, found {len(adrs)}")

    wts = sorted((ROOT / "docs" / "walkthroughs").glob("WT-*.md"))
    if len(wts) < 4:
        errors.append(f"expected >= 4 walkthroughs in docs/walkthroughs, found {len(wts)}")

    if errors:
        for e in errors:
            print(f"LINT ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Docs lint passed: {len(md_files)} markdown files, {len(dots)} diagrams, {len(adrs)} ADRs, {len(wts)} walkthroughs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
