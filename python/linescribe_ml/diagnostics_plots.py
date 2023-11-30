"""Pure-Python SVG visual diagnostics: reliability curve, seed comparison bars, and AURC charts."""

from __future__ import annotations

from typing import Sequence


def _svg_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_reliability_svg(
    bin_confidences: Sequence[float],
    bin_accuracies: Sequence[float],
    ece: float,
    title: str = "Calibration Reliability Diagram",
) -> str:
    """Render an accessible standalone SVG reliability bar chart against the y=x diagonal."""
    w, h = 540, 360
    pad_l, pad_r, pad_t, pad_b = 58, 28, 44, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n = max(1, min(len(bin_confidences), len(bin_accuracies)))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="#f8fafc" rx="8"/>',
        f'<text x="{pad_l}" y="26" font-family="sans-serif" font-size="15" font-weight="600" fill="#0f172a">{_svg_escape(title)} (ECE={ece:.4f})</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1"/>',
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t}" stroke="#94a3b8" stroke-dasharray="5 4" stroke-width="1.5"/>',
    ]

    bar_w = pw / float(n)
    for i in range(n):
        acc = max(0.0, min(1.0, float(bin_accuracies[i])))
        conf = max(0.0, min(1.0, float(bin_confidences[i])))
        bh = acc * ph
        bx = pad_l + i * bar_w + 2.0
        by = pad_t + ph - bh
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 4.0):.1f}" height="{bh:.1f}" fill="#2563eb" opacity="0.82"/>'
        )
        cx = pad_l + conf * pw
        cy = pad_t + ph - acc * ph
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="#0f172a"/>')

    parts.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#334155">Mean Predicted Confidence</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_t + ph / 2:.1f}" transform="rotate(-90 16 {pad_t + ph / 2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#334155">Empirical Accuracy</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_seed_comparison_svg(runs: Sequence[dict]) -> str:
    """Render grouped ConvBiGRU vs VitSeq multi-seed test CER bars from training_summary runs."""
    w, h = 620, 340
    pad_l, pad_r, pad_t, pad_b = 58, 28, 46, 68
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n = max(1, len(runs))
    max_cer = max([float(r.get("test_cer", 0.05)) for r in runs] + [0.05]) * 1.15

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="#f8fafc" rx="8"/>',
        f'<text x="{pad_l}" y="28" font-family="sans-serif" font-size="15" font-weight="600" fill="#0f172a">Cross-Seed Character Error Rate (Disjoint Splits)</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1"/>',
    ]

    slot_w = pw / float(n)
    for i, run in enumerate(runs):
        cer = float(run.get("test_cer", 0.0))
        arch = str(run.get("architecture", "model"))
        seed = run.get("seed", i)
        color = "#0d9488" if "conv" in arch else "#6366f1"
        bh = (cer / max_cer) * ph
        bx = pad_l + i * slot_w + slot_w * 0.18
        bw = slot_w * 0.64
        by = pad_t + ph - bh
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, bh):.1f}" fill="{color}" rx="3"/>'
        )
        parts.append(
            f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="monospace" font-size="11" fill="#0f172a">{cer:.4f}</text>'
        )
        label = f"{'ConvGRU' if 'conv' in arch else 'VitSeq'} s{seed}"
        parts.append(
            f'<text x="{bx + bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">{_svg_escape(label)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_risk_coverage_svg(
    coverages: Sequence[float],
    with_lex_err: Sequence[float],
    no_lex_err: Sequence[float],
) -> str:
    """Render dual AURC polyline comparing selective error with and without lexicon priors."""
    w, h = 560, 340
    pad_l, pad_r, pad_t, pad_b = 58, 24, 44, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_e = max(list(with_lex_err) + list(no_lex_err) + [0.05]) * 1.15

    def build_pts(errs: Sequence[float]) -> str:
        pts = []
        for c, e in zip(coverages, errs):
            px = pad_l + max(0.0, min(1.0, float(c))) * pw
            py = pad_t + ph - (float(e) / max_e) * ph
            pts.append(f"{px:.1f},{py:.1f}")
        return " ".join(pts)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="#f8fafc" rx="8"/>',
        f'<text x="{pad_l}" y="26" font-family="sans-serif" font-size="15" font-weight="600" fill="#0f172a">Selective Risk-Coverage Ablation</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1"/>',
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{build_pts(with_lex_err)}"/>',
        f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6 4" points="{build_pts(no_lex_err)}"/>',
        f'<text x="{pad_l + 10}" y="{pad_t + 20}" font-family="sans-serif" font-size="11" fill="#2563eb">Solid Blue: Lexicon + Guard</text>',
        f'<text x="{pad_l + 10}" y="{pad_t + 38}" font-family="sans-serif" font-size="11" fill="#dc2626">Dashed Red: No-Lexicon Raw Lattice</text>',
        "</svg>",
    ]
    return "\n".join(parts)
