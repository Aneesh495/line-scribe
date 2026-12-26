#!/usr/bin/env python3
"""Render all editable Graphviz .dot diagrams in docs/diagrams to SVG and PNG."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIAG_DIR = ROOT / "docs" / "diagrams"


def main() -> int:
    dot_bin = shutil.which("dot")
    if dot_bin is None:
        print("ERROR: Graphviz 'dot' binary not found on PATH", file=sys.stderr)
        return 1

    dots = sorted(DIAG_DIR.glob("*.dot"))
    if len(dots) < 12:
        print(f"ERROR: expected at least 12 .dot diagrams, found {len(dots)}", file=sys.stderr)
        return 1

    for src in dots:
        svg_out = src.with_suffix(".svg")
        png_out = src.with_suffix(".png")
        subprocess.run([dot_bin, "-Tsvg", str(src), "-o", str(svg_out)], check=True)
        subprocess.run([dot_bin, "-Tpng", str(src), "-o", str(png_out)], check=True)
        print(f"Rendered {src.name} -> {svg_out.name}, {png_out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
