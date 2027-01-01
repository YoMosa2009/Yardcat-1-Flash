#!/usr/bin/env python3
"""Render Fig. 2 — Head-to-Head Local Frontier & Unseen OOD General Work Showdown SVG.

Thinking Machines Lab x DeepSeek Whitepaper x Teenage Engineering editorial design:
- Warm off-white paper (#F5F4F0), crisp white cards (#FFFFFF), 1px hairlines (#D8D5CD)
- Primary charcoal ink (#111112), muted secondary ink (#5A5955 / #8A8882)
- Single precision Vermilion accent (#FF3B1F) ONLY for YardCat-1-Flash highlight bars
- Supports BOTH the 72-task Frontier Suite AND the 20-task Unseen OOD General Work Suite
  (`ood_general_work_acc`) with ZERO fabricated numbers.

Usage:
    python render_showdown_svg.py --input benchmark_showdown.json --output ../assets/benchmark-showdown.svg
    python render_showdown_svg.py --write-schema benchmark_showdown.template.json
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

PAPER_BG = "#F5F4F0"
CARD_BG = "#FFFFFF"
CARD_HL = "#FFFBF9"
HAIRLINE = "#D8D5CD"
GRID_SOFT = "#ECE9E2"
INK = "#111112"
INK_MUTED = "#5A5955"
INK_SUBTLE = "#8A8882"
VERMILION = "#FF3B1F"
VERMILION_SOFT = "#E0634F"
SLATE_BAR = "#A8A59D"
SLATE_BAR_DARK = "#6F6D67"
TRACK_BG = "#F0EEE8"


SAMPLE_SCHEMA: dict[str, Any] = {
    "figure_label": "FIG. 2  ·  COLAB A100 VERIFIED SHOWDOWN  ·  72-TASK FRONTIER + 20-TASK UNSEEN OOD GENERAL WORK",
    "title": "Head-to-Head: Local Frontier & Unseen OOD General Work",
    "subtitle": "Identical evaluation harness, prompting template, and scoring across YardCat-1-Flash and local baselines",
    "harness_note": "YardCat AI  ·  github.com/YoMosa2009/yardcat-1  ·  huggingface.co/MalxTech/YardCat-1-Flash-GGUF",
    "metrics": [
        {"key": "overall", "label": "72-Task Frontier Overall", "unit": "%"},
        {"key": "ood_general_work_acc", "label": "20-Task Unseen OOD General Work", "unit": "%"},
        {"key": "math", "label": "AIME / Math", "unit": "%"},
        {"key": "coding", "label": "HumanEval+ / Code", "unit": "%"},
        {"key": "stem", "label": "GPQA + MMLU-Pro", "unit": "%"},
    ],
    "models": [
        {
            "name": "YardCat-1-Flash (72E-Pocket)",
            "subtitle": "Native 320.6B->72E · ~21 GB IQ1_KT · 0 B/s disk I/O",
            "highlight": True,
            "size_gb": 21.0,
            "avg_think_tokens": None,
            "tok_per_sec": None,
            "scores": {
                "overall": None,
                "ood_general_work_acc": None,
                "math": None,
                "coding": None,
                "stem": None,
            },
        },
        {
            "name": "YardCat-1-Flash (152E-Balanced)",
            "subtitle": "Native 320.6B->152E · ~47 GB Direct-I/O",
            "highlight": True,
            "size_gb": 47.0,
            "avg_think_tokens": None,
            "tok_per_sec": None,
            "scores": {
                "overall": None,
                "ood_general_work_acc": None,
                "math": None,
                "coding": None,
                "stem": None,
            },
        },
        {
            "name": "Stock GLM-5.3-Flash",
            "subtitle": "Unmodified Base (320.6B / 18B Active MoE)",
            "highlight": False,
            "size_gb": None,
            "avg_think_tokens": None,
            "tok_per_sec": None,
            "scores": {
                "overall": None,
                "ood_general_work_acc": None,
                "math": None,
                "coding": None,
                "stem": None,
            },
        },
        {
            "name": "Qwen4-35B-A3B",
            "subtitle": "35B Total / 3B Active MoE Baseline",
            "highlight": False,
            "size_gb": None,
            "avg_think_tokens": None,
            "tok_per_sec": None,
            "scores": {
                "overall": None,
                "ood_general_work_acc": None,
                "math": None,
                "coding": None,
                "stem": None,
            },
        },
        {
            "name": "Inkling-2-Mini",
            "subtitle": "Local Reasoning Baseline",
            "highlight": False,
            "size_gb": None,
            "avg_think_tokens": None,
            "tok_per_sec": None,
            "scores": {
                "overall": None,
                "ood_general_work_acc": None,
                "math": None,
                "coding": None,
                "stem": None,
            },
        },
        {
            "name": "Muse-Glimmer-1.5-30B",
            "subtitle": "30B Local Baseline",
            "highlight": False,
            "size_gb": None,
            "avg_think_tokens": None,
            "tok_per_sec": None,
            "scores": {
                "overall": None,
                "ood_general_work_acc": None,
                "math": None,
                "coding": None,
                "stem": None,
            },
        },
    ],
}


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _fmt_num(val: Any, suffix: str = "", decimals: int = 1) -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return _esc(val)


def _get_ood_score(model: dict[str, Any]) -> float | None:
    scores = model.get("scores") or {}
    val = scores.get("ood_general_work_acc")
    if val is None:
        val = model.get("ood_general_work_acc")
    return float(val) if val is not None else None


def render_svg(data: dict[str, Any]) -> str:
    fig_label = _esc(
        data.get(
            "figure_label",
            "FIG. 2  ·  COLAB A100 VERIFIED SHOWDOWN  ·  72-TASK FRONTIER + 20-TASK UNSEEN OOD GENERAL WORK",
        )
    )
    title = _esc(data.get("title", "Head-to-Head: Local Frontier & Unseen OOD General Work"))
    subtitle = _esc(data.get("subtitle", "Identical harness, prompting, and scoring"))
    harness_note = _esc(
        data.get(
            "harness_note",
            "YardCat AI  ·  github.com/YoMosa2009/yardcat-1  ·  huggingface.co/MalxTech/YardCat-1-Flash-GGUF",
        )
    )
    metrics: list[dict[str, Any]] = data.get("metrics") or SAMPLE_SCHEMA["metrics"]
    models: list[dict[str, Any]] = data.get("models") or SAMPLE_SCHEMA["models"]

    width = 1280
    header_h = 148
    row_h = 68
    main_panel_h = 92 + len(models) * row_h + 24

    submetric_cols = [m for m in metrics if m["key"] not in ("overall", "ood_general_work_acc")][:3]
    sub_panel_h = 72 + len(models) * 42 + 22 if submetric_cols else 0
    footer_h = 62
    height = header_h + main_panel_h + (24 + sub_panel_h if sub_panel_h else 0) + footer_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{title}">',
        f'  <rect width="{width}" height="{height}" fill="{PAPER_BG}"/>',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" fill="none" stroke="{HAIRLINE}" stroke-width="1"/>',
        # Hairline registration crosshairs & corner brackets
        '  <g stroke="#CFCBC2" stroke-width="1" fill="none">',
        f'    <path d="M24 44 V24 H44 M{width - 24} 44 V24 H{width - 44} M24 {height - 44} V{height - 24} H44 M{width - 24} {height - 44} V{height - 24} H{width - 44}"/>',
        f'    <path d="M{width // 2 - 40} 24 H{width // 2 + 40} M{width // 2} 14 V34"/>',
        "  </g>",
        # Dot-matrix top-right accent
        '  <g fill="#C8C4BB">',
        '    <circle cx="1196" cy="40" r="1.3"/><circle cx="1206" cy="40" r="1.3"/><circle cx="1216" cy="40" r="1.3"/><circle cx="1226" cy="40" r="1.3"/>',
        '    <circle cx="1226" cy="50" r="1.3"/><circle cx="1226" cy="60" r="1.3"/><circle cx="1226" cy="70" r="1.3"/>',
        "  </g>",
        # Header block
        '  <g transform="translate(56, 52)">',
        f'    <rect x="0" y="3" width="9" height="9" rx="1.5" fill="{VERMILION}"/>',
        f'    <text x="20" y="12" fill="{INK_MUTED}" font-family="\'JetBrains Mono\',\'Cascadia Mono\',\'Consolas\',monospace" font-size="11.5" font-weight="600" letter-spacing="1.3">{fig_label}</text>',
        f'    <text x="0" y="50" fill="{INK}" font-family="\'Inter\',\'Helvetica Neue\',\'Segoe UI\',Arial,sans-serif" font-size="32" font-weight="700" letter-spacing="-0.7">{title}</text>',
        f'    <text x="0" y="76" fill="{INK_MUTED}" font-family="\'Inter\',\'Helvetica Neue\',\'Segoe UI\',Arial,sans-serif" font-size="14">{subtitle}</text>',
        "  </g>",
        f'  <line x1="56" y1="{header_h - 8}" x2="1224" y2="{header_h - 8}" stroke="{HAIRLINE}" stroke-width="1"/>',
    ]

    # PANEL A: Dual Primary Showdown (72-Task Frontier Overall + 20-Task Unseen OOD General Work + Specs)
    p1_y = header_h + 10
    lines.append(f'  <g transform="translate(56, {p1_y})">')
    lines.append(
        f'    <rect x="0" y="0" width="1168" height="{main_panel_h}" fill="{CARD_BG}" stroke="{HAIRLINE}" stroke-width="1"/>'
    )
    lines.append(
        f'    <text x="24" y="32" fill="{INK}" font-family="\'Inter\',\'Segoe UI\',sans-serif" font-size="16" font-weight="700">A. Primary Evaluation Suites (72-Task Frontier &amp; 20-Task Unseen OOD General Work)</text>'
    )
    # Legend
    lines.append('    <g transform="translate(766, 20)" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10.5">')
    lines.append(f'      <rect x="0" y="2" width="11" height="9" fill="{VERMILION}"/>')
    lines.append(f'      <text x="17" y="10" fill="{INK}" font-weight="600">YardCat-1-Flash</text>')
    lines.append(f'      <rect x="148" y="2" width="11" height="9" fill="{SLATE_BAR}"/>')
    lines.append(f'      <text x="165" y="10" fill="{INK_MUTED}">Baselines / Contenders</text>')
    lines.append("    </g>")

    # Column Headers
    lines.append(f'    <g font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10.5" font-weight="600" fill="{INK_SUBTLE}" letter-spacing="0.6">')
    lines.append('      <text x="24" y="64">MODEL</text>')
    lines.append('      <text x="336" y="64">72-TASK FRONTIER</text>')
    lines.append('      <text x="646" y="64">20-TASK UNSEEN OOD</text>')
    lines.append('      <text x="978" y="64" text-anchor="end">SIZE</text>')
    lines.append('      <text x="1064" y="64" text-anchor="end">THINK TOK</text>')
    lines.append('      <text x="1144" y="64" text-anchor="end">TOK/S</text>')
    lines.append("    </g>")
    lines.append(f'    <line x1="24" y1="74" x2="1144" y2="74" stroke="{INK}" stroke-width="1"/>')

    bar1_w = 220
    bar2_w = 220

    for idx, model in enumerate(models):
        ry = 86 + idx * row_h
        is_hl = bool(model.get("highlight"))
        scores = model.get("scores") or {}
        overall = scores.get("overall")
        ood = _get_ood_score(model)
        name = _esc(model.get("name", f"Model {idx + 1}"))
        sub = _esc(model.get("subtitle", ""))
        size_str = _fmt_num(model.get("size_gb"), " GB", 1)
        tok_str = _fmt_num(model.get("avg_think_tokens"), "", 0)
        tps_str = _fmt_num(model.get("tok_per_sec"), "", 1)

        row_bg = CARD_HL if is_hl else CARD_BG
        bar_col = VERMILION if (is_hl and idx == 0) else (VERMILION_SOFT if is_hl else SLATE_BAR)

        lines.append(f'    <g transform="translate(24, {ry})">')
        lines.append(f'      <rect x="0" y="0" width="1120" height="{row_h - 8}" fill="{row_bg}" stroke="{GRID_SOFT}" stroke-width="1"/>')
        if is_hl:
            lines.append(f'      <rect x="0" y="0" width="3" height="{row_h - 8}" fill="{VERMILION}"/>')

        lines.append(
            f'      <text x="14" y="24" fill="{INK}" font-family="\'Inter\',\'Segoe UI\',sans-serif" font-size="14" font-weight="{"700" if is_hl else "600"}">{name}</text>'
        )
        lines.append(
            f'      <text x="14" y="44" fill="{INK_SUBTLE}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10.5">{sub}</text>'
        )

        # Bar 1: 72-Task Frontier
        b1x = 312
        lines.append(f'      <rect x="{b1x}" y="22" width="{bar1_w}" height="16" fill="{TRACK_BG}"/>')
        if overall is not None:
            pct = max(0.0, min(100.0, float(overall)))
            bw = bar1_w * (pct / 100.0)
            lines.append(f'      <rect x="{b1x}" y="22" width="{bw:.1f}" height="16" fill="{bar_col}"/>')
            lines.append(
                f'      <text x="{b1x + bar1_w + 10}" y="35" fill="{VERMILION if is_hl else INK}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="12.5" font-weight="700">{pct:.1f}%</text>'
            )
        else:
            lines.append(
                f'      <rect x="{b1x}" y="22" width="{bar1_w}" height="16" fill="none" stroke="#CCC8BF" stroke-dasharray="4 3"/>'
            )
            lines.append(
                f'      <text x="{b1x + bar1_w / 2:.1f}" y="34" text-anchor="middle" fill="{INK_SUBTLE}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10">PENDING COLAB RUN</text>'
            )
            lines.append(
                f'      <text x="{b1x + bar1_w + 10}" y="35" fill="{INK_SUBTLE}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="11.5">—</text>'
            )

        # Bar 2: 20-Task Unseen OOD General Work
        b2x = 622
        lines.append(f'      <rect x="{b2x}" y="22" width="{bar2_w}" height="16" fill="{TRACK_BG}"/>')
        if ood is not None:
            pct2 = max(0.0, min(100.0, float(ood)))
            bw2 = bar2_w * (pct2 / 100.0)
            lines.append(f'      <rect x="{b2x}" y="22" width="{bw2:.1f}" height="16" fill="{bar_col}"/>')
            lines.append(
                f'      <text x="{b2x + bar2_w + 10}" y="35" fill="{VERMILION if is_hl else INK}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="12.5" font-weight="700">{pct2:.1f}%</text>'
            )
        else:
            lines.append(
                f'      <rect x="{b2x}" y="22" width="{bar2_w}" height="16" fill="none" stroke="#CCC8BF" stroke-dasharray="4 3"/>'
            )
            lines.append(
                f'      <text x="{b2x + bar2_w / 2:.1f}" y="34" text-anchor="middle" fill="{INK_SUBTLE}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10">PENDING OOD RUN</text>'
            )
            lines.append(
                f'      <text x="{b2x + bar2_w + 10}" y="35" fill="{INK_SUBTLE}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="11.5">—</text>'
            )

        # Right Spec Columns
        lines.append(
            f'      <text x="954" y="35" text-anchor="end" fill="{INK_MUTED}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="12">{size_str}</text>'
        )
        lines.append(
            f'      <text x="1040" y="35" text-anchor="end" fill="{INK_MUTED}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="12">{tok_str}</text>'
        )
        lines.append(
            f'      <text x="1116" y="35" text-anchor="end" fill="{INK_MUTED}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="12">{tps_str}</text>'
        )
        lines.append("    </g>")

    lines.append("  </g>")

    # PANEL B: Domain Breakdown Cards (AIME / Math, HumanEval+ / Code, GPQA + MMLU-Pro)
    if submetric_cols:
        p2_y = p1_y + main_panel_h + 22
        gap = 20
        card_w = (1168 - gap * (len(submetric_cols) - 1)) / len(submetric_cols)
        lines.append(f'  <g transform="translate(56, {p2_y})">')
        for c_idx, metric in enumerate(submetric_cols):
            cx = c_idx * (card_w + gap)
            m_key = metric["key"]
            m_label = _esc(metric.get("label", m_key))
            m_unit = _esc(metric.get("unit", "%"))
            lines.append(f'    <g transform="translate({cx:.1f}, 0)">')
            lines.append(
                f'      <rect x="0" y="0" width="{card_w:.1f}" height="{sub_panel_h}" fill="{CARD_BG}" stroke="{HAIRLINE}" stroke-width="1"/>'
            )
            lines.append(
                f'      <text x="20" y="32" fill="{INK}" font-family="\'Inter\',\'Segoe UI\',sans-serif" font-size="14.5" font-weight="700">{m_label}</text>'
            )
            lines.append(f'      <line x1="20" y1="45" x2="{card_w - 20:.1f}" y2="45" stroke="{HAIRLINE}"/>')

            sub_bar_w = card_w - 102
            for m_idx, model in enumerate(models):
                my = 60 + m_idx * 42
                is_hl = bool(model.get("highlight"))
                m_val = (model.get("scores") or {}).get(m_key)
                short_name = _esc(model.get("name", ""))
                lines.append(
                    f'      <text x="20" y="{my + 11}" fill="{INK if is_hl else INK_MUTED}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10.5" font-weight="{"700" if is_hl else "500"}">{short_name}</text>'
                )
                lines.append(f'      <rect x="20" y="{my + 17}" width="{sub_bar_w:.1f}" height="10" fill="{TRACK_BG}"/>')
                if m_val is not None:
                    pct = max(0.0, min(100.0, float(m_val)))
                    bw = sub_bar_w * (pct / 100.0)
                    bfill = VERMILION if is_hl else SLATE_BAR_DARK
                    lines.append(f'      <rect x="20" y="{my + 17}" width="{bw:.1f}" height="10" fill="{bfill}"/>')
                    vtxt = f"{pct:.1f}{m_unit}"
                    vcol = VERMILION if is_hl else INK
                else:
                    lines.append(
                        f'      <rect x="20" y="{my + 17}" width="{sub_bar_w:.1f}" height="10" fill="none" stroke="#CCC8BF" stroke-dasharray="3 3"/>'
                    )
                    vtxt = "PENDING"
                    vcol = INK_SUBTLE
                lines.append(
                    f'      <text x="{card_w - 20:.1f}" y="{my + 26}" text-anchor="end" fill="{vcol}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="10.5" font-weight="600">{vtxt}</text>'
                )
            lines.append("    </g>")
        lines.append("  </g>")

    # Editorial Footer
    lines.append(f'  <line x1="56" y1="{height - 42}" x2="1224" y2="{height - 42}" stroke="{HAIRLINE}" stroke-width="1"/>')
    lines.append(
        f'  <text x="56" y="{height - 20}" fill="{INK_MUTED}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="11">{harness_note}</text>'
    )
    lines.append(
        f'  <text x="1224" y="{height - 20}" text-anchor="end" fill="{INK_SUBTLE}" font-family="\'JetBrains Mono\',\'Consolas\',monospace" font-size="11">Weights: MIT  ·  Code: Apache-2.0</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", type=Path, help="Path to benchmark_showdown.json")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "benchmark-showdown.svg",
        help="Output SVG file path",
    )
    parser.add_argument(
        "--write-schema",
        type=Path,
        help="Write a blank benchmark_showdown.json template with null scores and exit",
    )
    args = parser.parse_args()

    if args.write_schema:
        args.write_schema.parent.mkdir(parents=True, exist_ok=True)
        args.write_schema.write_text(json.dumps(SAMPLE_SCHEMA, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote showdown JSON template to {args.write_schema}")
        return

    if not args.input:
        data = SAMPLE_SCHEMA
        print("[INFO] No --input provided; rendering PENDING placeholder SVG from schema.")
    else:
        data = json.loads(args.input.read_text(encoding="utf-8"))

    svg = render_svg(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")
    print(f"[OK] Rendered showdown SVG -> {args.output}")


if __name__ == "__main__":
    main()
