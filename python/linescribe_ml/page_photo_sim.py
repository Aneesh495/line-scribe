"""Oblique smartphone capture simulator producing warped cursive multi-column pages + invertible quad metadata."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw

from .strokes import WriterStyle, render_handwritten_line, sample_writer_style


@dataclass
class SimulatedPagePhoto:
    image_u8: np.ndarray
    flat_u8: np.ndarray
    homography_flat_to_photo: np.ndarray
    quad_corners: list[tuple[float, float]]
    lines_metadata: list[dict]
    faded_score: float
    ruled_lines: bool


def solve_homography_4pt(
    src: list[tuple[float, float]], dst: list[tuple[float, float]]
) -> np.ndarray:
    """Solve 3x3 projective matrix mapping `src[i] -> dst[i]` via linear equations."""
    a_rows = []
    b_vals = []
    for (x, y), (u, v) in zip(src, dst):
        a_rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        b_vals.append(u)
        a_rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        b_vals.append(v)
    a = np.asarray(a_rows, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    sol = np.linalg.solve(a, b)
    return np.array(
        [[sol[0], sol[1], sol[2]], [sol[3], sol[4], sol[5]], [sol[6], sol[7], 1.0]],
        dtype=np.float64,
    )


def apply_homography_pts(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Vectorized projective transform for `(N, 2)` points."""
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([pts, ones], axis=1) @ h.T
    denom = np.where(np.abs(hom[:, 2:3]) < 1e-8, 1e-8, hom[:, 2:3])
    return hom[:, :2] / denom


def generate_oblique_archival_page(
    seed: int = 42,
    width: int = 960,
    height: int = 620,
    ruled: bool = True,
    faded: bool = False,
) -> SimulatedPagePhoto:
    """Render a realistic two-column cursive archival page with right margin callout and phone-camera perspective."""
    rng = np.random.default_rng(seed)
    paper_base = 0.85 if faded else 0.95
    ink_darkness = 0.34 if faded else 0.14

    flat = np.full((height, width), paper_base, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    # Soft directional phone shadow + ambient vignette
    flat -= 0.09 * (xx / float(width)) + 0.05 * (yy / float(height))
    flat += rng.normal(0.0, 0.012, size=(height, width)).astype(np.float32)

    if ruled:
        for ry in range(72, height - 40, 68):
            flat[ry : ry + 2, 28 : width - 28] -= 0.13
    flat = np.clip(flat, 0.05, 1.0)

    col1_texts = [
        "Baseline contour 104",
        "Eleanor Vance p.12",
        "caliper willow clasp",
        "archive density 7.4",
    ]
    col2_texts = [
        "confirm ledger 08/26",
        "ribbon sample #209",
        "manuscript dewarp",
        "Calabi curvature",
    ]
    margin_text = "NB check #104"

    style = WriterStyle(
        writer_id=f"sim_{seed}",
        slant=0.14,
        stroke_width=1.8,
        cursive_prob=0.82,
        x_scale=0.98,
        y_jitter=1.0,
        ink_darkness=ink_darkness,
        noise_std=0.015,
        blur_radius=0.15,
        ruled_prob=0.0,
    )

    lines_meta: list[dict] = []
    for i, text in enumerate(col1_texts):
        y0 = 60 + i * 110
        crop, _ = render_handwritten_line(
            text, style, rng, target_height=46, include_ruled_line=False
        )
        ch, cw = crop.shape
        x0 = 42
        x1 = min(x0 + cw, 410)
        flat[y0 : y0 + ch, x0:x1] = np.minimum(flat[y0 : y0 + ch, x0:x1], crop[:, : x1 - x0])
        lines_meta.append(
            {
                "line_id": f"c1-l{i+1}",
                "column": 0,
                "margin": False,
                "text": text,
                "flat_bbox": [x0, y0, x1 - x0, ch],
            }
        )

    for i, text in enumerate(col2_texts):
        y0 = 66 + i * 110
        crop, _ = render_handwritten_line(
            text, style, rng, target_height=46, include_ruled_line=False
        )
        ch, cw = crop.shape
        x0 = 440
        x1 = min(x0 + cw, width - 175)
        flat[y0 : y0 + ch, x0:x1] = np.minimum(flat[y0 : y0 + ch, x0:x1], crop[:, : x1 - x0])
        lines_meta.append(
            {
                "line_id": f"c2-l{i+1}",
                "column": 1,
                "margin": False,
                "text": text,
                "flat_bbox": [x0, y0, x1 - x0, ch],
            }
        )

    # Slanted margin annotation
    m_style = sample_writer_style(seed + 5, rng)
    mcrop, _ = render_handwritten_line(
        margin_text, m_style, rng, target_height=34, include_ruled_line=False
    )
    mh, mw = mcrop.shape
    mx0, my0 = width - 160, 235
    mx1 = min(mx0 + mw, width - 14)
    flat[my0 : my0 + mh, mx0:mx1] = np.minimum(flat[my0 : my0 + mh, mx0:mx1], mcrop[:, : mx1 - mx0])
    lines_meta.append(
        {
            "line_id": "margin-1",
            "column": 2,
            "margin": True,
            "text": margin_text,
            "flat_bbox": [mx0, my0, mx1 - mx0, mh],
        }
    )

    # Apply oblique perspective homography onto a slightly larger table frame
    out_w, out_h = width + 80, height + 70
    quad = [
        (46.0 + float(rng.uniform(-6, 6)), 22.0 + float(rng.uniform(-4, 4))),
        (float(out_w - 42), 54.0 + float(rng.uniform(-6, 6))),
        (float(out_w - 22), float(out_h - 24)),
        (18.0, float(out_h - 46)),
    ]
    src4 = [(0.0, 0.0), (float(width - 1), 0.0), (float(width - 1), float(height - 1)), (0.0, float(height - 1))]
    h_fwd = solve_homography_4pt(src4, quad)
    h_inv = np.linalg.inv(h_fwd)

    # Vectorized inverse bilinear warp
    gx, gy = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    mapped = apply_homography_pts(h_inv, coords)
    sx = mapped[:, 0].reshape(out_h, out_w)
    sy = mapped[:, 1].reshape(out_h, out_w)

    inside = (sx >= 0.0) & (sy >= 0.0) & (sx <= width - 1.001) & (sy <= height - 1.001)
    ix = np.clip(np.floor(sx).astype(np.int32), 0, width - 2)
    iy = np.clip(np.floor(sy).astype(np.int32), 0, height - 2)
    fx = np.clip(sx - ix, 0.0, 1.0).astype(np.float32)
    fy = np.clip(sy - iy, 0.0, 1.0).astype(np.float32)

    v00 = flat[iy, ix]
    v10 = flat[iy, ix + 1]
    v01 = flat[iy + 1, ix]
    v11 = flat[iy + 1, ix + 1]
    sampled = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
    photo = np.where(inside, sampled, 0.24).astype(np.float32)

    return SimulatedPagePhoto(
        image_u8=np.clip(photo * 255.0, 0, 255).astype(np.uint8),
        flat_u8=np.clip(flat * 255.0, 0, 255).astype(np.uint8),
        homography_flat_to_photo=h_fwd,
        quad_corners=quad,
        lines_metadata=lines_meta,
        faded_score=0.72 if faded else 0.14,
        ruled_lines=ruled,
    )


def verify_quad_round_trip_error(h_fwd: np.ndarray, width: int, height: int) -> float:
    """Measure max round-trip pixel error over an 81-point interior grid."""
    h_inv = np.linalg.inv(h_fwd)
    xs = np.linspace(0.0, float(width - 1), 9)
    ys = np.linspace(0.0, float(height - 1), 9)
    pts = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)
    photo_pts = apply_homography_pts(h_fwd, pts)
    back_pts = apply_homography_pts(h_inv, photo_pts)
    errs = np.linalg.norm(pts - back_pts, axis=1)
    return float(errs.max())
