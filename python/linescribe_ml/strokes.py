"""Procedural vector-stroke handwriting synthesizer with cursive connectors and writer physics."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .alphabet import ALPHABET_CHARS

# Polyline stroke definitions in normalized glyph box:
# x in [0.0, 1.0], y in [0.0, 1.0] where:
#   y=0.12 ascender top, y=0.38 x-height top, y=0.72 baseline, y=0.95 descender bottom.
Stroke = list[tuple[float, float]]

GLYPH_STROKES: dict[str, list[Stroke]] = {
    " ": [],
    "a": [[(0.75, 0.42), (0.50, 0.36), (0.24, 0.46), (0.20, 0.65), (0.45, 0.73), (0.72, 0.62), (0.76, 0.38), (0.78, 0.72), (0.90, 0.70)]],
    "b": [[(0.22, 0.12), (0.24, 0.72), (0.48, 0.74), (0.76, 0.64), (0.74, 0.44), (0.48, 0.38), (0.24, 0.50)]],
    "c": [[(0.76, 0.43), (0.52, 0.36), (0.24, 0.46), (0.24, 0.66), (0.52, 0.73), (0.82, 0.68)]],
    "d": [[(0.74, 0.42), (0.48, 0.37), (0.22, 0.48), (0.24, 0.67), (0.50, 0.73), (0.74, 0.60), (0.78, 0.12), (0.78, 0.72), (0.90, 0.70)]],
    "e": [[(0.22, 0.56), (0.74, 0.52), (0.72, 0.40), (0.46, 0.36), (0.22, 0.48), (0.24, 0.67), (0.52, 0.73), (0.82, 0.68)]],
    "f": [[(0.76, 0.16), (0.56, 0.10), (0.42, 0.22), (0.42, 0.88), (0.28, 0.94)], [(0.20, 0.44), (0.72, 0.42)]],
    "g": [[(0.74, 0.42), (0.48, 0.37), (0.22, 0.48), (0.24, 0.66), (0.50, 0.72), (0.74, 0.60), (0.76, 0.38), (0.74, 0.88), (0.50, 0.96), (0.24, 0.90)]],
    "h": [[(0.22, 0.12), (0.24, 0.72)], [(0.24, 0.50), (0.46, 0.38), (0.72, 0.42), (0.76, 0.72), (0.88, 0.70)]],
    "i": [[(0.46, 0.39), (0.48, 0.72), (0.64, 0.70)], [(0.45, 0.24), (0.49, 0.24)]],
    "j": [[(0.56, 0.39), (0.54, 0.88), (0.36, 0.95), (0.20, 0.88)], [(0.55, 0.24), (0.59, 0.24)]],
    "k": [[(0.24, 0.12), (0.24, 0.72)], [(0.74, 0.38), (0.26, 0.55), (0.78, 0.72)]],
    "l": [[(0.44, 0.12), (0.46, 0.68), (0.64, 0.72)]],
    "m": [[(0.14, 0.40), (0.16, 0.72)], [(0.16, 0.46), (0.32, 0.37), (0.48, 0.44), (0.48, 0.72)], [(0.48, 0.46), (0.64, 0.37), (0.80, 0.44), (0.82, 0.72), (0.92, 0.70)]],
    "n": [[(0.22, 0.40), (0.24, 0.72)], [(0.24, 0.48), (0.48, 0.37), (0.74, 0.44), (0.76, 0.72), (0.88, 0.70)]],
    "o": [[(0.50, 0.37), (0.24, 0.46), (0.24, 0.66), (0.50, 0.73), (0.76, 0.64), (0.76, 0.45), (0.50, 0.37)]],
    "p": [[(0.24, 0.39), (0.22, 0.95)], [(0.24, 0.46), (0.50, 0.37), (0.76, 0.46), (0.74, 0.66), (0.48, 0.72), (0.24, 0.64)]],
    "q": [[(0.74, 0.42), (0.48, 0.37), (0.24, 0.47), (0.24, 0.66), (0.50, 0.72), (0.74, 0.62), (0.76, 0.38), (0.76, 0.95), (0.88, 0.86)]],
    "r": [[(0.24, 0.40), (0.26, 0.72)], [(0.26, 0.50), (0.46, 0.38), (0.72, 0.40)]],
    "s": [[(0.74, 0.42), (0.48, 0.36), (0.26, 0.44), (0.34, 0.54), (0.68, 0.58), (0.74, 0.68), (0.48, 0.73), (0.22, 0.68)]],
    "t": [[(0.46, 0.16), (0.48, 0.68), (0.68, 0.72)], [(0.22, 0.39), (0.74, 0.38)]],
    "u": [[(0.22, 0.40), (0.24, 0.66), (0.48, 0.73), (0.72, 0.64), (0.74, 0.40), (0.78, 0.72), (0.90, 0.70)]],
    "v": [[(0.20, 0.39), (0.48, 0.72), (0.80, 0.39)]],
    "w": [[(0.14, 0.39), (0.32, 0.72), (0.50, 0.44), (0.68, 0.72), (0.86, 0.39)]],
    "x": [[(0.22, 0.39), (0.78, 0.72)], [(0.78, 0.39), (0.22, 0.72)]],
    "y": [[(0.22, 0.39), (0.48, 0.70)], [(0.78, 0.39), (0.44, 0.90), (0.24, 0.95)]],
    "z": [[(0.22, 0.39), (0.76, 0.39), (0.22, 0.72), (0.78, 0.72)]],
    "A": [[(0.18, 0.72), (0.50, 0.12), (0.82, 0.72)], [(0.29, 0.50), (0.71, 0.50)]],
    "B": [[(0.22, 0.12), (0.22, 0.72)], [(0.22, 0.12), (0.64, 0.14), (0.74, 0.27), (0.60, 0.40), (0.22, 0.42), (0.68, 0.44), (0.78, 0.58), (0.64, 0.72), (0.22, 0.72)]],
    "C": [[(0.80, 0.22), (0.54, 0.12), (0.26, 0.24), (0.20, 0.46), (0.28, 0.66), (0.56, 0.73), (0.82, 0.64)]],
    "D": [[(0.22, 0.12), (0.22, 0.72)], [(0.22, 0.12), (0.62, 0.16), (0.80, 0.36), (0.78, 0.58), (0.58, 0.72), (0.22, 0.72)]],
    "E": [[(0.76, 0.13), (0.24, 0.13), (0.24, 0.72), (0.78, 0.72)], [(0.24, 0.42), (0.66, 0.42)]],
    "F": [[(0.76, 0.13), (0.24, 0.13), (0.24, 0.72)], [(0.24, 0.42), (0.66, 0.42)]],
    "G": [[(0.78, 0.22), (0.52, 0.12), (0.24, 0.24), (0.20, 0.50), (0.30, 0.70), (0.60, 0.73), (0.80, 0.62), (0.80, 0.44), (0.54, 0.44)]],
    "H": [[(0.22, 0.12), (0.22, 0.72)], [(0.78, 0.12), (0.78, 0.72)], [(0.22, 0.42), (0.78, 0.42)]],
    "I": [[(0.50, 0.12), (0.50, 0.72)], [(0.30, 0.13), (0.70, 0.13)], [(0.30, 0.72), (0.70, 0.72)]],
    "J": [[(0.68, 0.13), (0.66, 0.60), (0.48, 0.73), (0.26, 0.68), (0.22, 0.54)]],
    "K": [[(0.22, 0.12), (0.22, 0.72)], [(0.78, 0.12), (0.24, 0.44), (0.80, 0.72)]],
    "L": [[(0.24, 0.12), (0.24, 0.72), (0.78, 0.72)]],
    "M": [[(0.16, 0.72), (0.22, 0.13), (0.50, 0.50), (0.78, 0.13), (0.84, 0.72)]],
    "N": [[(0.22, 0.72), (0.22, 0.13), (0.78, 0.72), (0.78, 0.13)]],
    "O": [[(0.50, 0.12), (0.22, 0.24), (0.20, 0.52), (0.34, 0.70), (0.64, 0.72), (0.80, 0.52), (0.78, 0.24), (0.50, 0.12)]],
    "P": [[(0.24, 0.12), (0.24, 0.72)], [(0.24, 0.13), (0.68, 0.15), (0.78, 0.29), (0.66, 0.43), (0.24, 0.44)]],
    "Q": [[(0.50, 0.12), (0.22, 0.24), (0.20, 0.52), (0.34, 0.70), (0.64, 0.72), (0.80, 0.52), (0.78, 0.24), (0.50, 0.12)], [(0.54, 0.54), (0.84, 0.78)]],
    "R": [[(0.24, 0.12), (0.24, 0.72)], [(0.24, 0.13), (0.68, 0.15), (0.76, 0.29), (0.64, 0.42), (0.24, 0.44), (0.78, 0.72)]],
    "S": [[(0.76, 0.20), (0.50, 0.12), (0.24, 0.22), (0.30, 0.36), (0.68, 0.46), (0.76, 0.62), (0.50, 0.73), (0.22, 0.64)]],
    "T": [[(0.18, 0.13), (0.82, 0.13)], [(0.50, 0.13), (0.50, 0.72)]],
    "U": [[(0.22, 0.13), (0.24, 0.58), (0.48, 0.73), (0.74, 0.58), (0.76, 0.13)]],
    "V": [[(0.20, 0.13), (0.50, 0.72), (0.80, 0.13)]],
    "W": [[(0.14, 0.13), (0.32, 0.72), (0.50, 0.34), (0.68, 0.72), (0.86, 0.13)]],
    "X": [[(0.20, 0.13), (0.80, 0.72)], [(0.80, 0.13), (0.20, 0.72)]],
    "Y": [[(0.20, 0.13), (0.50, 0.44), (0.80, 0.13)], [(0.50, 0.44), (0.50, 0.72)]],
    "Z": [[(0.20, 0.13), (0.80, 0.13), (0.20, 0.72), (0.80, 0.72)]],
    "0": [[(0.50, 0.14), (0.26, 0.26), (0.24, 0.54), (0.40, 0.72), (0.66, 0.70), (0.78, 0.48), (0.74, 0.22), (0.50, 0.14)], [(0.34, 0.58), (0.68, 0.26)]],
    "1": [[(0.32, 0.24), (0.52, 0.13), (0.52, 0.72)], [(0.30, 0.72), (0.72, 0.72)]],
    "2": [[(0.24, 0.25), (0.46, 0.13), (0.72, 0.20), (0.74, 0.36), (0.24, 0.72), (0.80, 0.72)]],
    "3": [[(0.24, 0.20), (0.50, 0.12), (0.74, 0.24), (0.52, 0.40), (0.76, 0.56), (0.52, 0.73), (0.22, 0.66)]],
    "4": [[(0.64, 0.72), (0.64, 0.13), (0.20, 0.52), (0.82, 0.52)]],
    "5": [[(0.76, 0.13), (0.28, 0.13), (0.26, 0.40), (0.56, 0.38), (0.76, 0.52), (0.68, 0.69), (0.42, 0.73), (0.22, 0.66)]],
    "6": [[(0.68, 0.16), (0.44, 0.14), (0.24, 0.36), (0.24, 0.62), (0.48, 0.73), (0.74, 0.64), (0.72, 0.46), (0.46, 0.40), (0.24, 0.50)]],
    "7": [[(0.22, 0.14), (0.78, 0.14), (0.40, 0.72)], [(0.36, 0.44), (0.66, 0.44)]],
    "8": [[(0.50, 0.40), (0.28, 0.28), (0.34, 0.14), (0.66, 0.14), (0.72, 0.28), (0.50, 0.40), (0.24, 0.56), (0.34, 0.72), (0.66, 0.72), (0.76, 0.56), (0.50, 0.40)]],
    "9": [[(0.74, 0.32), (0.50, 0.44), (0.26, 0.36), (0.28, 0.18), (0.54, 0.13), (0.76, 0.24), (0.74, 0.60), (0.52, 0.73), (0.28, 0.70)]],
    ".": [[(0.46, 0.68), (0.54, 0.68), (0.54, 0.74), (0.46, 0.74), (0.46, 0.68)]],
    ",": [[(0.52, 0.66), (0.48, 0.80), (0.38, 0.86)]],
    ";": [[(0.50, 0.44), (0.54, 0.44)], [(0.52, 0.66), (0.48, 0.80), (0.38, 0.86)]],
    ":": [[(0.48, 0.42), (0.52, 0.42)], [(0.48, 0.68), (0.52, 0.68)]],
    "'": [[(0.50, 0.14), (0.46, 0.30)]],
    '"': [[(0.38, 0.14), (0.35, 0.28)], [(0.62, 0.14), (0.59, 0.28)]],
    "!": [[(0.50, 0.14), (0.50, 0.54)], [(0.50, 0.68), (0.50, 0.73)]],
    "?": [[(0.28, 0.24), (0.48, 0.13), (0.72, 0.22), (0.64, 0.38), (0.48, 0.48), (0.48, 0.56)], [(0.48, 0.68), (0.48, 0.73)]],
    "(": [[(0.64, 0.12), (0.40, 0.32), (0.40, 0.58), (0.64, 0.80)]],
    ")": [[(0.36, 0.12), (0.60, 0.32), (0.60, 0.58), (0.36, 0.80)]],
    "-": [[(0.24, 0.52), (0.76, 0.52)]],
    "/": [[(0.72, 0.14), (0.28, 0.78)]],
    "+": [[(0.50, 0.28), (0.50, 0.68)], [(0.26, 0.48), (0.74, 0.48)]],
    "&": [[(0.76, 0.72), (0.32, 0.36), (0.38, 0.16), (0.60, 0.20), (0.24, 0.56), (0.46, 0.72), (0.78, 0.54)]],
    "%": [[(0.72, 0.16), (0.28, 0.72)], [(0.30, 0.24), (0.38, 0.24)], [(0.64, 0.64), (0.72, 0.64)]],
    "$": [[(0.72, 0.22), (0.48, 0.16), (0.28, 0.26), (0.40, 0.42), (0.68, 0.52), (0.64, 0.68), (0.34, 0.70)], [(0.50, 0.10), (0.50, 0.78)]],
    "#": [[(0.36, 0.18), (0.30, 0.70)], [(0.66, 0.18), (0.60, 0.70)], [(0.18, 0.36), (0.80, 0.36)], [(0.16, 0.54), (0.78, 0.54)]],
    "@": [[(0.64, 0.48), (0.44, 0.42), (0.36, 0.56), (0.54, 0.62), (0.68, 0.46), (0.66, 0.26), (0.42, 0.20), (0.20, 0.38), (0.24, 0.68), (0.64, 0.74)]],
    "*": [[(0.50, 0.20), (0.50, 0.54)], [(0.32, 0.28), (0.68, 0.46)], [(0.68, 0.28), (0.32, 0.46)]],
    "=": [[(0.24, 0.42), (0.76, 0.42)], [(0.24, 0.58), (0.76, 0.58)]],
}

# Verify complete alphabet coverage at import time.
for _ch in ALPHABET_CHARS:
    assert _ch in GLYPH_STROKES, f"Missing stroke definition for {_ch!r}"


@dataclass
class WriterStyle:
    writer_id: str
    slant: float  # dx per unit height (-0.28 to +0.34)
    stroke_width: float  # 1.2 to 2.6 px at 48px line height
    cursive_prob: float  # probability of smooth ligature bridge between lowercase letters
    x_scale: float  # horizontal glyph stretch (0.82 to 1.22)
    y_jitter: float  # baseline drift amplitude
    ink_darkness: float  # 0.08 to 0.45
    noise_std: float  # 0.01 to 0.06
    blur_radius: float  # 0.0 to 0.65
    ruled_prob: float


def sample_writer_style(writer_idx: int, rng: np.random.Generator) -> WriterStyle:
    local_rng = np.random.default_rng(10_000 + writer_idx * 97)
    return WriterStyle(
        writer_id=f"w{writer_idx:02d}",
        slant=float(local_rng.uniform(-0.24, 0.32) + rng.normal(0.0, 0.02)),
        stroke_width=float(local_rng.uniform(1.35, 2.55)),
        cursive_prob=float(local_rng.uniform(0.15, 0.96)),
        x_scale=float(local_rng.uniform(0.84, 1.20)),
        y_jitter=float(local_rng.uniform(0.5, 2.2)),
        ink_darkness=float(local_rng.uniform(0.08, 0.38)),
        noise_std=float(local_rng.uniform(0.01, 0.05)),
        blur_radius=float(local_rng.uniform(0.0, 0.55)),
        ruled_prob=float(local_rng.uniform(0.1, 0.55)),
    )


def _catmull_resample(pts: list[tuple[float, float]], samples_per_seg: int = 4) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    out: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(len(pts) - 1, i + 2)]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


def render_handwritten_line(
    text: str,
    style: WriterStyle,
    rng: np.random.Generator,
    target_height: int = 48,
    include_ruled_line: bool | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    """Render a handwritten line image (float32 in [0,1], 0=ink, 1=paper) + character x-spans."""
    cell_h = float(target_height) * 0.84
    base_adv = cell_h * 0.48 * style.x_scale
    pad_lr = 10.0

    # Estimate width
    advances: list[float] = []
    for ch in text:
        if ch == " ":
            advances.append(base_adv * float(rng.uniform(0.75, 1.05)))
        elif ch in "il.,;:'!":
            advances.append(base_adv * 0.58)
        elif ch in "mwMW@":
            advances.append(base_adv * 1.18)
        elif ch.isupper() or ch.isdigit():
            advances.append(base_adv * 0.96)
        else:
            advances.append(base_adv * float(rng.uniform(0.84, 1.02)))

    total_w = max(32, int(math.ceil(sum(advances) + 2 * pad_lr + 8)))
    bg_tone = float(rng.uniform(0.88, 0.98))
    img = Image.new("L", (total_w, target_height), int(bg_tone * 255))
    draw = ImageDraw.Draw(img)

    use_ruled = include_ruled_line if include_ruled_line is not None else (rng.random() < style.ruled_prob)
    if use_ruled:
        ry = int(target_height * 0.72)
        rule_val = int(rng.uniform(165, 205))
        draw.line([(0, ry), (total_w, ry)], fill=rule_val, width=1)

    ink_val = int(max(10, min(145, style.ink_darkness * 255 + rng.normal(0, 8))))
    stroke_px = max(1, int(round(style.stroke_width)))

    cx = pad_lr
    y_top = (target_height - cell_h) * 0.5
    phase = float(rng.uniform(0, 2 * math.pi))
    prev_exit: tuple[float, float] | None = None
    prev_ch = " "
    spans: list[tuple[int, int, str]] = []

    for ch, adv in zip(text, advances):
        x0_char = int(max(0, math.floor(cx)))
        strokes = GLYPH_STROKES.get(ch, [])
        drift = style.y_jitter * math.sin(cx * 0.035 + phase)
        char_w = max(8.0, adv * 1.05)

        first_entry: tuple[float, float] | None = None
        last_exit: tuple[float, float] | None = None

        for st in strokes:
            mapped: list[tuple[float, float]] = []
            for gx, gy in st:
                # Apply slant relative to baseline y=0.72
                sx = cx + gx * char_w + (0.72 - gy) * cell_h * style.slant + float(rng.normal(0, 0.35))
                sy = y_top + gy * cell_h + drift + float(rng.normal(0, 0.35))
                mapped.append((sx, sy))
            smooth_pts = _catmull_resample(mapped, samples_per_seg=3)
            if first_entry is None and smooth_pts:
                first_entry = smooth_pts[0]
            if smooth_pts:
                last_exit = smooth_pts[-1]
            if len(smooth_pts) >= 2:
                draw.line(smooth_pts, fill=ink_val, width=stroke_px, joint="curve")

        # Draw smooth cursive connector ligature between adjacent lowercase letters
        if (
            prev_exit is not None
            and first_entry is not None
            and prev_ch.islower()
            and ch.islower()
            and rng.random() < style.cursive_prob
        ):
            mx = 0.5 * (prev_exit[0] + first_entry[0])
            my = max(prev_exit[1], first_entry[1]) + float(rng.uniform(0.5, 2.5))
            bridge = _catmull_resample([prev_exit, (mx, my), first_entry], samples_per_seg=3)
            draw.line(bridge, fill=ink_val, width=max(1, stroke_px - 0), joint="curve")

        prev_exit = last_exit if ch != " " else None
        prev_ch = ch
        x1_char = int(min(total_w, math.ceil(cx + adv)))
        spans.append((x0_char, x1_char, ch))
        cx += adv

    if style.blur_radius > 0.12:
        img = img.filter(ImageFilter.GaussianBlur(radius=style.blur_radius))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Add uneven illumination gradient and paper grain
    grad_dir = rng.uniform(-0.08, 0.08)
    x_grid = np.linspace(-0.5, 0.5, total_w, dtype=np.float32)[None, :]
    arr = arr + grad_dir * x_grid
    if style.noise_std > 0:
        arr = arr + rng.normal(0.0, style.noise_std, size=arr.shape).astype(np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return arr, spans
