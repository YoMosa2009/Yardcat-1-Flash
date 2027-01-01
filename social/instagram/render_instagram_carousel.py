"""Render the 7-slide YardCat-1-Flash Instagram carousel (1080x1350 portrait 4:5).

Visual system strictly matches the YardCat AI whitepaper aesthetic:
  - Archival warm paper (#F5F4F0), crisp white cards (#FFFFFF), hairline borders (#D8D5CD / #E2E0D8)
  - Obsidian ink (#111112), technical muted ink (#5C5B57 / #8A8882)
  - Signature Vermilion accent (#FF3B1F) used sparingly for status LEDs, YardCat bars & emphasis
  - Drafting corner L-ticks, top-center crosshair, and micro dot-matrix corner accents
  - Local JPG brand marks cropped and alpha-masked into crisp transparent PNG data URIs

Renders each slide via headless Microsoft Edge at 2x scale and LANCZOS-downsamples to 1080x1350.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Tuple

from PIL import Image

ROOT = Path(r"F:\glm53-local-frontier\release")
OUT_DIR = ROOT / "instagram"
HTML_DIR = OUT_DIR / "_html"
RAW_DIR = OUT_DIR / "_raw"
BENCH_JSON = ROOT / "benchmarks" / "benchmark_showdown.json"
WORDMARK_JPG = ROOT / "assets" / "yardcat-wordmark.jpg"
ICON_JPG = ROOT / "assets" / "yardcat-icon.jpg"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

SLIDE_W = 1080
SLIDE_H = 1350
TOTAL_SLIDES = 7


def make_transparent_png_data_uri(
    img_path: Path,
    crop_box: Tuple[int, int, int, int],
    bg_threshold: int = 224,
    feather: int = 28,
    max_width: int = 1000,
) -> str:
    """Crop brand asset and convert light warm-paper background to alpha transparency.

    Preserves dark obsidian ink and saturated vermilion accents cleanly.
    """
    im = Image.open(img_path).convert("RGB").crop(crop_box)
    if im.width > max_width:
        new_h = int(round(im.height * (max_width / im.width)))
        im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)

    rgba = im.convert("RGBA")
    px = rgba.load()
    w, h = rgba.size
    low = bg_threshold - feather

    for y in range(h):
        for x in range(w):
            r, g, b, _ = px[x, y]
            # Keep strongly saturated pixels (e.g., #FF3B1F vermilion mark) fully opaque
            sat = max(r, g, b) - min(r, g, b)
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if sat > 45:
                alpha = 255
            elif lum >= bg_threshold:
                alpha = 0
            elif lum <= low:
                alpha = 255
            else:
                alpha = int(round(255 * (bg_threshold - lum) / feather))
            px[x, y] = (r, g, b, alpha)

    buf = io.BytesIO()
    rgba.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def shared_css() -> str:
    return """
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body {
      width: 1080px;
      height: 1350px;
      overflow: hidden;
      background: #F5F4F0;
      color: #111112;
      font-family: 'Inter', 'Segoe UI Variable Display', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
      -webkit-font-smoothing: antialiased;
      text-rendering: geometricPrecision;
    }
    .canvas {
      position: relative;
      width: 1080px;
      height: 1350px;
      background: #F5F4F0;
      border: 1px solid #D8D5CD;
      padding: 58px 60px 46px 60px;
      display: flex;
      flex-direction: column;
    }
    /* Subtle drafting chrome */
    .ticks {
      position: absolute;
      inset: 0;
      width: 1080px;
      height: 1350px;
      pointer-events: none;
    }
    .mono {
      font-family: 'JetBrains Mono', 'Cascadia Mono', 'Cascadia Code', 'Consolas', monospace;
      font-variant-numeric: tabular-nums;
    }
    .top-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 18px;
      border-bottom: 1px solid #D8D5CD;
      position: relative;
      z-index: 2;
    }
    .eyebrow {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 14.5px;
      font-weight: 700;
      letter-spacing: 1.5px;
      color: #5C5B57;
      text-transform: uppercase;
    }
    .led {
      width: 11px;
      height: 11px;
      border-radius: 2px;
      background: #FF3B1F;
      flex-shrink: 0;
    }
    .slide-pill {
      font-size: 15px;
      font-weight: 700;
      letter-spacing: 1px;
      color: #111112;
      background: #ECEAE3;
      border: 1px solid #D8D5CD;
      padding: 5px 12px;
    }
    .slide-pill span { color: #8A8882; font-weight: 500; }
    .body {
      flex: 1;
      display: flex;
      flex-direction: column;
      position: relative;
      z-index: 2;
      min-height: 0;
    }
    .footer {
      margin-top: auto;
      padding-top: 18px;
      border-top: 1px solid #D8D5CD;
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: relative;
      z-index: 2;
    }
    .footer-brand {
      font-size: 14px;
      font-weight: 600;
      color: #5C5B57;
      letter-spacing: 0.4px;
    }
    .progress {
      display: flex;
      align-items: center;
      gap: 7px;
    }
    .seg {
      width: 26px;
      height: 4px;
      background: #DCD9D0;
    }
    .seg.active {
      width: 42px;
      background: #FF3B1F;
    }
    .seg.done {
      background: #111112;
    }
    .swipe {
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 1.1px;
      color: #111112;
      text-transform: uppercase;
    }
    .swipe .arrow { color: #FF3B1F; }
    .card {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
    }
    .card-vermilion {
      background: #FFFBF9;
      border: 1px solid #E2CFC9;
      border-left: 4px solid #FF3B1F;
    }
    .h1 {
      font-size: 56px;
      font-weight: 800;
      letter-spacing: -1.8px;
      line-height: 1.04;
      color: #111112;
    }
    .lead {
      font-size: 21px;
      line-height: 1.42;
      color: #5C5B57;
      font-weight: 450;
    }
    .vermilion { color: #FF3B1F; }
    .muted { color: #8A8882; }
    """


def drafting_ticks_svg() -> str:
    return """
    <svg class="ticks" viewBox="0 0 1080 1350" xmlns="http://www.w3.org/2000/svg">
      <g stroke="#CBC7BE" stroke-width="1.2" fill="none">
        <!-- Corner L-registration marks -->
        <path d="M22 46 V22 H46"/>
        <path d="M1058 46 V22 H1034"/>
        <path d="M22 1304 V1328 H46"/>
        <path d="M1058 1304 V1328 H1034"/>
        <!-- Top & bottom center crosshairs -->
        <path d="M500 22 H580 M540 12 V32"/>
        <path d="M500 1328 H580 M540 1318 V1338"/>
      </g>
      <!-- Micro dot-matrix corner accents -->
      <g fill="#C4C0B6">
        <circle cx="994" cy="36" r="1.6"/><circle cx="1006" cy="36" r="1.6"/><circle cx="1018" cy="36" r="1.6"/><circle cx="1030" cy="36" r="1.6"/>
        <circle cx="1030" cy="48" r="1.6"/><circle cx="1030" cy="60" r="1.6"/><circle cx="1030" cy="72" r="1.6"/>
        <circle cx="50" cy="1278" r="1.5"/><circle cx="50" cy="1290" r="1.5"/><circle cx="50" cy="1302" r="1.5"/><circle cx="50" cy="1314" r="1.5"/>
        <circle cx="62" cy="1314" r="1.5"/><circle cx="74" cy="1314" r="1.5"/><circle cx="86" cy="1314" r="1.5"/>
      </g>
    </svg>
    """


def wrap_slide(
    index: int,
    eyebrow: str,
    inner_html: str,
    extra_css: str = "",
    footer_right: str | None = None,
    footer_left: str = "YardCat AI · YardCat-1-Flash",
) -> str:
    segs = []
    for i in range(1, TOTAL_SLIDES + 1):
        cls = "seg active" if i == index else ("seg done" if i < index else "seg")
        segs.append(f'<div class="{cls}"></div>')
    progress_html = "".join(segs)
    right_html = (
        footer_right
        if footer_right is not None
        else 'SWIPE <span class="arrow">→</span>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
{shared_css()}
{extra_css}
</style>
</head>
<body>
  <div class="canvas">
    {drafting_ticks_svg()}
    <div class="top-bar">
      <div class="eyebrow mono"><span class="led"></span>{eyebrow}</div>
      <div class="slide-pill mono">{index:02d} <span>/ {TOTAL_SLIDES:02d}</span></div>
    </div>
    <div class="body">
      {inner_html}
    </div>
    <div class="footer">
      <div class="footer-brand mono">{footer_left}</div>
      <div class="progress">{progress_html}</div>
      <div class="swipe mono">{right_html}</div>
    </div>
  </div>
</body>
</html>"""


def build_slide_1(wordmark_uri: str, icon_uri: str) -> str:
    extra = """
    .cover-top {
      margin-top: 38px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .status-tag {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      background: #111112;
      color: #F5F4F0;
      padding: 8px 16px;
      font-size: 13.5px;
      font-weight: 700;
      letter-spacing: 1.4px;
    }
    .status-tag .sq { width: 8px; height: 8px; background: #FF3B1F; }
    .spec-badge {
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.8px;
      color: #5C5B57;
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 8px 15px;
    }
    .specimen {
      margin-top: 36px;
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 46px 48px 40px 48px;
      position: relative;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 28px;
    }
    .specimen-mark {
      width: 196px;
      height: 196px;
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #F5F4F0;
      border: 1px solid #E2E0D8;
      position: relative;
    }
    .specimen-mark img {
      width: 150px;
      height: auto;
      display: block;
    }
    .specimen-dot {
      position: absolute;
      top: 12px;
      right: 12px;
      width: 10px;
      height: 10px;
      background: #FF3B1F;
      border-radius: 2px;
    }
    .specimen-meta {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 11px;
    }
    .meta-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px dashed #E2E0D8;
      padding-bottom: 8px;
      font-size: 15px;
    }
    .meta-row:last-child { border-bottom: none; padding-bottom: 0; }
    .meta-k { color: #8A8882; font-weight: 600; letter-spacing: 0.7px; }
    .meta-v { color: #111112; font-weight: 700; text-align: right; }
    .hero-block {
      margin-top: 48px;
    }
    .hero-wordmark {
      height: 54px;
      width: auto;
      margin-bottom: 18px;
      display: block;
    }
    .hero-title {
      font-size: 92px;
      font-weight: 800;
      letter-spacing: -3.4px;
      line-height: 0.96;
      color: #111112;
    }
    .hero-title .dot { color: #FF3B1F; }
    .hero-sub {
      margin-top: 24px;
      font-size: 36px;
      font-weight: 700;
      letter-spacing: -0.9px;
      line-height: 1.18;
      color: #2B2A27;
    }
    .hero-sub span { color: #FF3B1F; }
    .hero-desc {
      margin-top: 20px;
      font-size: 21px;
      line-height: 1.48;
      color: #5C5B57;
      max-width: 880px;
    }
    .kpi-grid {
      margin-top: auto;
      margin-bottom: 34px;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 18px;
    }
    .kpi {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 24px 24px 22px 24px;
      position: relative;
    }
    .kpi.accent {
      border-left: 4px solid #FF3B1F;
      background: #FFFBF9;
    }
    .kpi-label {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 1px;
      color: #8A8882;
      text-transform: uppercase;
    }
    .kpi-val {
      margin-top: 10px;
      font-size: 52px;
      font-weight: 800;
      letter-spacing: -1.6px;
      line-height: 1;
      color: #111112;
    }
    .kpi.accent .kpi-val { color: #FF3B1F; }
    .kpi-foot {
      margin-top: 12px;
      font-size: 14.5px;
      font-weight: 600;
      color: #5C5B57;
    }
    .kpi-foot.hot { color: #FF3B1F; }
    .cover-note {
      margin-bottom: 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 14px;
      color: #8A8882;
      padding: 12px 18px;
      border: 1px solid #E2E0D8;
      background: #EFECE6;
    }
    """
    inner = f"""
      <div class="cover-top">
        <div class="status-tag mono"><span class="sq"></span>RELEASE 01 · OPEN WEIGHTS</div>
        <div class="spec-badge mono">NATIVE 320.6B / 18B MoE</div>
      </div>

      <div class="hero-block">
        <img class="hero-wordmark" src="{wordmark_uri}" alt="YardCat AI" />
        <div class="hero-title">YardCat-1<br/>Flash<span class="dot">.</span></div>
        <div class="hero-sub">Think Less. Think Smarter.<br/><span>Run Anywhere.</span></div>
        <div class="hero-desc">
          Anti-overthinking RL on native <strong>zai-org/GLM-5.3-Flash</strong> — not a distilled student model. Unedited Colab A100 results. Open weights, code &amp; raw eval JSONs.
        </div>
      </div>

      <div class="specimen">
        <div class="specimen-mark">
          <div class="specimen-dot"></div>
          <img src="{icon_uri}" alt="YardCat Icon" />
        </div>
        <div class="specimen-meta mono">
          <div class="meta-row"><span class="meta-k">BASE ARCH</span><span class="meta-v">GLM-5.3-Flash (288E)</span></div>
          <div class="meta-row"><span class="meta-k">QUANT / SIZE</span><span class="meta-v">UD-Q2_K_XL · 102 GiB</span></div>
          <div class="meta-row"><span class="meta-k">MIN HARDWARE</span><span class="meta-v">12 GB VRAM + 16 GB RAM</span></div>
          <div class="meta-row"><span class="meta-k">CONTEXT WINDOW</span><span class="meta-v">128K (q8_0 KV Cache)</span></div>
          <div class="meta-row"><span class="meta-k">RL CASH COST</span><span class="meta-v" style="color:#FF3B1F;">$0 · Fireworks Free Tier</span></div>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi accent">
          <div class="kpi-label mono">Frontier #1</div>
          <div class="kpi-val mono">84.7%</div>
          <div class="kpi-foot hot mono">+5.5 pts vs Stock</div>
        </div>
        <div class="kpi">
          <div class="kpi-label mono">Unseen OOD</div>
          <div class="kpi-val mono">95.0%</div>
          <div class="kpi-foot mono">9.6 mean think tok</div>
        </div>
        <div class="kpi">
          <div class="kpi-label mono">Loop Rate</div>
          <div class="kpi-val mono">0.0%</div>
          <div class="kpi-foot mono">72 / 72 clean exits</div>
        </div>
      </div>

      <div class="cover-note mono">
        <span>MIT WEIGHTS · APACHE-2.0 CODE</span>
        <span>92-TASK SHOWDOWN →</span>
      </div>
    """
    return wrap_slide(1, "YARDCAT AI · OPEN-WEIGHT RESEARCH LAB", inner, extra)


def build_slide_2(data: dict) -> str:
    models_by_key = {
        "yardcat": data["models"][0],
        "stock": data["models"][2],
        "qwen": data["models"][3],
        "inkling": data["models"][4],
        "muse": data["models"][1],
    }
    rows = [
        (
            "YardCat-1-Flash-288E",
            "Native 320.6B/18B · UD-Q2_K_XL",
            models_by_key["yardcat"]["ood_think_tokens"],
            models_by_key["yardcat"]["scores"]["ood_general_work_acc"],
            True,
            "BASELINE 1×",
        ),
        (
            "Stock GLM-5.3-Flash",
            "Unmodified Base · 0 RL",
            models_by_key["stock"]["ood_think_tokens"],
            models_by_key["stock"]["scores"]["ood_general_work_acc"],
            False,
            "1.3× · −15 pts acc",
        ),
        (
            "Qwen4-35B-A3B",
            "35B/3B MoE · UD-Q4_K_XL",
            models_by_key["qwen"]["ood_think_tokens"],
            models_by_key["qwen"]["scores"]["ood_general_work_acc"],
            False,
            "22× more tokens",
        ),
        (
            "Inkling-2-Mini",
            "Dense 17.6 GB · UD-Q4_K_XL",
            models_by_key["inkling"]["ood_think_tokens"],
            models_by_key["inkling"]["scores"]["ood_general_work_acc"],
            False,
            "42× · −10 pts acc",
        ),
        (
            "Muse-Glimmer-1.5-30B",
            "30B MoE · UD-Q4_K_XL",
            models_by_key["muse"]["ood_think_tokens"],
            models_by_key["muse"]["scores"]["ood_general_work_acc"],
            False,
            "58× more tokens",
        ),
    ]

    max_tok = 600.0
    bar_rows_html = []
    for name, sub, tok, acc, is_yc, mult in rows:
        pct = max(tok / max_tok * 100.0, 1.8)
        row_cls = "trow yc" if is_yc else "trow"
        bar_cls = "tbar-fill yc" if is_yc else "tbar-fill"
        tok_color = "color:#FF3B1F;" if is_yc else "color:#111112;"
        mult_cls = "mult hot" if ("58×" in mult or "22×" in mult) else ("mult yc-pill" if is_yc else "mult")
        bar_rows_html.append(f"""
          <div class="{row_cls}">
            <div class="trow-head">
              <div>
                <div class="trow-name">{name}</div>
                <div class="trow-sub mono">{sub}</div>
              </div>
              <div class="trow-right">
                <span class="acc-chip mono {'yc' if is_yc else ''}">{acc:.1f}% OOD</span>
                <span class="{mult_cls} mono">{mult}</span>
              </div>
            </div>
            <div class="tbar-line">
              <div class="tbar-track">
                <div class="{bar_cls}" style="width:{pct:.2f}%;"></div>
              </div>
              <div class="tbar-val mono" style="{tok_color}">{tok:.1f} tok</div>
            </div>
          </div>
        """)

    extra = """
    .s2-head { margin-top: 22px; }
    .s2-head .h1 { font-size: 52px; }
    .s2-head .lead { margin-top: 12px; max-width: 900px; font-size: 19.5px; }
    .chart-card {
      margin-top: 20px;
      padding: 20px 26px 16px 26px;
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      padding-bottom: 12px;
      border-bottom: 1.5px solid #111112;
      margin-bottom: 14px;
    }
    .card-title {
      font-size: 21px;
      font-weight: 700;
      color: #111112;
      letter-spacing: -0.4px;
    }
    .card-sub {
      font-size: 13px;
      color: #8A8882;
      font-weight: 600;
      letter-spacing: 0.6px;
      text-transform: uppercase;
    }
    .trow {
      padding: 11px 16px;
      border: 1px solid #ECE9E2;
      margin-bottom: 9px;
      background: #FFFFFF;
    }
    .trow:last-of-type { margin-bottom: 8px; }
    .trow.yc {
      background: #FFFBF9;
      border-color: #E6CFC8;
      border-left: 4px solid #FF3B1F;
    }
    .trow-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
    }
    .trow-name { font-size: 19.5px; font-weight: 700; color: #111112; }
    .trow-sub { font-size: 12.5px; color: #8A8882; margin-top: 1px; }
    .trow-right { display: flex; align-items: center; gap: 8px; }
    .acc-chip {
      font-size: 13px;
      font-weight: 700;
      padding: 3px 9px;
      background: #F5F4F0;
      border: 1px solid #D8D5CD;
      color: #111112;
    }
    .acc-chip.yc {
      background: #FF3B1F;
      border-color: #FF3B1F;
      color: #FFFFFF;
    }
    .mult {
      font-size: 12.5px;
      font-weight: 700;
      color: #5C5B57;
      padding: 3px 9px;
      background: #F5F4F0;
      border: 1px solid #E2E0D8;
    }
    .mult.hot { color: #111112; background: #ECEAE3; border-color: #C9C5BC; }
    .mult.yc-pill { color: #FF3B1F; background: #FFF2EE; border-color: #F4C4BA; }
    .tbar-line {
      display: flex;
      align-items: center;
      gap: 16px;
    }
    .tbar-track {
      flex: 1;
      height: 18px;
      background: #F0EEE8;
      position: relative;
      background-image: linear-gradient(to right, rgba(17,17,18,0.06) 1px, transparent 1px);
      background-size: 25% 100%;
    }
    .tbar-fill { height: 100%; background: #A8A59D; }
    .tbar-fill.yc { background: #FF3B1F; }
    .tbar-val {
      width: 124px;
      text-align: right;
      font-size: 19px;
      font-weight: 800;
    }
    .axis-row {
      display: flex;
      justify-content: space-between;
      padding-right: 140px;
      margin-top: 4px;
      font-size: 12.5px;
      color: #8A8882;
    }
    .callout-pair {
      margin-top: 18px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    .callout {
      padding: 18px 22px;
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      border-top: 4px solid #111112;
    }
    .callout.ver { border-top-color: #FF3B1F; background: #FFFBF9; }
    .callout-num {
      font-size: 48px;
      font-weight: 800;
      letter-spacing: -1.6px;
      line-height: 1;
    }
    .callout.ver .callout-num { color: #FF3B1F; }
    .callout-label {
      margin-top: 6px;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.9px;
      color: #111112;
      text-transform: uppercase;
    }
    .callout-txt {
      margin-top: 8px;
      font-size: 15.5px;
      line-height: 1.38;
      color: #5C5B57;
    }
    .thesis-strip {
      margin-top: 16px;
      margin-bottom: 18px;
      padding: 15px 22px;
      background: #111112;
      color: #F5F4F0;
      font-size: 16.5px;
      line-height: 1.36;
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .thesis-strip .dot { width: 10px; height: 10px; background: #FF3B1F; flex-shrink: 0; }
    """
    inner = f"""
      <div class="s2-head">
        <div class="h1">Reasoning models<br/>think <span class="vermilion">too much.</span></div>
        <div class="lead">On everyday unseen tasks, rival local models burn <strong>22×–58× more thinking tokens</strong> just to tie the exact same <strong>95.0% accuracy</strong>.</div>
      </div>

      <div class="card chart-card">
        <div class="card-head">
          <div class="card-title">Mean Thinking Tokens — 20-Task Unseen OOD</div>
          <div class="card-sub mono">LOWER IS BETTER</div>
        </div>
        {''.join(bar_rows_html)}
        <div class="axis-row mono">
          <span>0</span><span>150</span><span>300</span><span>450</span><span>600 tok</span>
        </div>
      </div>

      <div class="callout-pair">
        <div class="callout ver">
          <div class="callout-num mono">58×</div>
          <div class="callout-label mono">Fewer OOD Thinking Tokens</div>
          <div class="callout-txt">9.6 tok (YardCat) vs 558.9 tok (Muse-Glimmer-1.5-30B) — exact same 95.0% unseen accuracy.</div>
        </div>
        <div class="callout">
          <div class="callout-num mono">647</div>
          <div class="callout-label mono">Lowest Frontier Mean Budget</div>
          <div class="callout-txt">Also lowest on hard 72-task Frontier (vs 721 Stock · 758 Qwen4 · 1,487 Inkling · 1,686 Muse).</div>
        </div>
      </div>

      <div class="thesis-strip">
        <span class="dot"></span>
        <span><strong>Calibrated effort:</strong> ~10 tokens on trivial prompts, full depth on AIME math &amp; GPQA when it counts.</span>
      </div>
    """
    return wrap_slide(2, "FIG. 01 · THE OVERTHINKING TAX", inner, extra)


def build_slide_3(data: dict) -> str:
    models = data["models"]
    # Short labels for crisp vertical chart columns
    short_labels = [
        ("YardCat-1", "Flash 288E"),
        ("Muse-Glimmer", "1.5-30B"),
        ("Stock GLM", "5.3-Flash"),
        ("Qwen4", "35B-A3B"),
        ("Inkling-2", "Mini"),
    ]

    # Build crisp SVG vertical grouped bar chart (Frontier % vs Unseen OOD %)
    svg_w, svg_h = 898, 392
    pad_l, pad_r, pad_t, pad_b = 58, 18, 42, 74
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    y_min, y_max = 50.0, 100.0

    def y_pos(val: float) -> float:
        return pad_t + (y_max - val) / (y_max - y_min) * plot_h

    grid_svg = []
    for tick in [50, 60, 70, 80, 90, 100]:
        yy = y_pos(tick)
        sw = 1.6 if tick == 50 else 1.0
        col = "#111112" if tick == 50 else "#E8E5DE"
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{svg_w - pad_r}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"/>'
        )
        grid_svg.append(
            f'<text x="{pad_l - 12}" y="{yy + 5:.1f}" text-anchor="end" fill="#8A8882" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="13.5" font-weight="600">{tick}%</text>'
        )

    # Dashed reference line for Full 320 GB FP8 Stock GLM-5.3-Flash (79.2%)
    # Rendered ON TOP of bars cleanly in the empty sky above Stock GLM!
    fp8_y = y_pos(79.2)
    stock_cx = pad_l + 2 * (plot_w / len(models)) + (plot_w / len(models)) / 2
    fp8_overlay_svg = (
        f'<line x1="{pad_l}" y1="{fp8_y:.1f}" x2="{svg_w - pad_r}" y2="{fp8_y:.1f}" '
        f'stroke="#111112" stroke-width="1.4" stroke-dasharray="6 5" opacity="0.72"/>'
        f'<line x1="{stock_cx:.1f}" y1="{y_pos(92.0):.1f}" x2="{stock_cx:.1f}" y2="{fp8_y:.1f}" '
        f'stroke="#111112" stroke-width="1.1"/>'
        f'<circle cx="{stock_cx:.1f}" cy="{fp8_y:.1f}" r="3.2" fill="#111112"/>'
        f'<rect x="{stock_cx - 96:.1f}" y="{y_pos(96.6):.1f}" width="192" height="24" fill="#FFFFFF" stroke="#111112" stroke-width="1.1"/>'
        f'<text x="{stock_cx:.1f}" y="{y_pos(96.6) + 16:.1f}" text-anchor="middle" fill="#111112" '
        f'font-family="JetBrains Mono, Consolas, monospace" font-size="11.5" font-weight="800">320 GB FP8 Stock: 79.2%</text>'
    )

    group_w = plot_w / len(models)
    bars_svg = []
    for i, m in enumerate(models):
        cx = pad_l + i * group_w + group_w / 2
        f_val = m["scores"]["overall"]
        o_val = m["scores"]["ood_general_work_acc"]
        is_yc = m["highlight"]

        bw = 44
        gap = 8
        fx = cx - bw - gap / 2
        ox = cx + gap / 2
        fy = y_pos(f_val)
        oy = y_pos(o_val)
        base_y = y_pos(y_min)

        f_col = "#FF3B1F" if is_yc else "#6E6C66"
        o_col = "#FF8B7A" if is_yc else "#C9C6BE"
        o_stroke = "#FF3B1F" if is_yc else "#A29F97"

        bars_svg.append(
            f'<rect x="{fx:.1f}" y="{fy:.1f}" width="{bw}" height="{base_y - fy:.1f}" fill="{f_col}"/>'
        )
        bars_svg.append(
            f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{bw}" height="{base_y - oy:.1f}" fill="{o_col}" stroke="{o_stroke}" stroke-width="1"/>'
        )

        # Value labels on top of bars
        bars_svg.append(
            f'<text x="{fx + bw/2:.1f}" y="{fy - 9:.1f}" text-anchor="middle" '
            f'fill="{"#FF3B1F" if is_yc else "#111112"}" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="13.5" font-weight="800">{f_val:.1f}</text>'
        )
        bars_svg.append(
            f'<text x="{ox + bw/2:.1f}" y="{oy - 9:.1f}" text-anchor="middle" '
            f'fill="{"#C9331B" if is_yc else "#5C5B57"}" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="13.5" font-weight="700">{o_val:.0f}</text>'
        )

        if is_yc:
            # #1 highlight badge above YardCat
            bars_svg.append(
                f'<rect x="{cx - 28:.1f}" y="{pad_t - 34:.1f}" width="56" height="22" fill="#FF3B1F"/>'
                f'<text x="{cx:.1f}" y="{pad_t - 18:.1f}" text-anchor="middle" fill="#FFFFFF" '
                f'font-family="JetBrains Mono, Consolas, monospace" font-size="12.5" font-weight="800">#1</text>'
            )

        l1, l2 = short_labels[i]
        bars_svg.append(
            f'<text x="{cx:.1f}" y="{base_y + 27:.1f}" text-anchor="middle" '
            f'fill="{"#111112" if is_yc else "#2B2A27"}" '
            f'font-family="Inter, Segoe UI, sans-serif" font-size="16" font-weight="{"800" if is_yc else "600"}">{l1}</text>'
        )
        bars_svg.append(
            f'<text x="{cx:.1f}" y="{base_y + 47:.1f}" text-anchor="middle" '
            f'fill="{"#FF3B1F" if is_yc else "#8A8882"}" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="13" font-weight="600">{l2}</text>'
        )

    chart_svg = f"""
    <svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">
      {''.join(grid_svg)}
      {''.join(bars_svg)}
      {fp8_overlay_svg}
    </svg>
    """

    # Bottom triptych mini-panels matching reference Fig. 2
    def mini_panel(title: str, metric_key: str, badge: str) -> str:
        items = []
        for i, m in enumerate(models):
            val = m["scores"][metric_key]
            is_yc = m["highlight"]
            nm = short_labels[i][0]
            col = "#FF3B1F" if is_yc else "#6E6C66"
            items.append(f"""
              <div class="mp-row">
                <div class="mp-top">
                  <span class="mp-name {'yc' if is_yc else ''}">{nm}</span>
                  <span class="mp-val mono {'yc' if is_yc else ''}">{val:.1f}%</span>
                </div>
                <div class="mp-track">
                  <div class="mp-fill" style="width:{val:.1f}%; background:{col};"></div>
                </div>
              </div>
            """)
        return f"""
          <div class="card mp">
            <div class="mp-head">
              <div class="mp-title">{title}</div>
              <div class="mp-badge mono">{badge}</div>
            </div>
            {''.join(items)}
          </div>
        """

    extra = """
    .s3-head { margin-top: 30px; }
    .s3-head .lead { margin-top: 12px; font-size: 20px; }
    .hero-banner {
      margin-top: 22px;
      padding: 18px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
    }
    .hero-banner-txt { font-size: 19px; color: #111112; font-weight: 600; line-height: 1.32; }
    .hero-banner-txt strong { color: #FF3B1F; }
    .hero-banner-num {
      font-size: 30px;
      font-weight: 800;
      color: #FF3B1F;
      white-space: nowrap;
      letter-spacing: -0.8px;
    }
    .vchart-card {
      margin-top: 20px;
      padding: 22px 30px 16px 30px;
    }
    .vchart-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 12px;
      border-bottom: 1px solid #ECE9E2;
      margin-bottom: 12px;
    }
    .vchart-title { font-size: 21px; font-weight: 700; color: #111112; }
    .legend { display: flex; align-items: center; gap: 18px; font-size: 13px; font-weight: 600; color: #5C5B57; }
    .lg { display: flex; align-items: center; gap: 7px; }
    .sw { width: 13px; height: 13px; display: inline-block; }
    .triptych {
      margin-top: 20px;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }
    .mp { padding: 18px 18px 14px 18px; }
    .mp-head {
      padding-bottom: 10px;
      border-bottom: 1px solid #D8D5CD;
      margin-bottom: 12px;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 6px;
    }
    .mp-title { font-size: 16.5px; font-weight: 700; color: #111112; }
    .mp-badge { font-size: 11px; font-weight: 700; color: #FF3B1F; letter-spacing: 0.4px; }
    .mp-row { margin-bottom: 11px; }
    .mp-row:last-child { margin-bottom: 0; }
    .mp-top {
      display: flex;
      justify-content: space-between;
      font-size: 13.5px;
      margin-bottom: 4px;
    }
    .mp-name { color: #5C5B57; font-weight: 600; }
    .mp-name.yc { color: #111112; font-weight: 800; }
    .mp-val { color: #111112; font-weight: 700; }
    .mp-val.yc { color: #FF3B1F; font-weight: 800; }
    .mp-track { height: 9px; background: #F0EEE8; }
    .mp-fill { height: 100%; }
    .meta-strip {
      margin-top: 18px;
      display: flex;
      justify-content: space-between;
      font-size: 13.5px;
      color: #5C5B57;
      padding: 12px 18px;
      background: #EFECE6;
      border: 1px solid #E2E0D8;
    }
    """
    inner = f"""
      <div class="s3-head">
        <div class="h1">#1 across <span class="vermilion">92 local tasks.</span></div>
        <div class="lead">Identical Colab A100 harness: 72 Frontier + 20 Unseen OOD. Zero benchmaxxing.</div>
      </div>

      <div class="card-vermilion hero-banner">
        <div class="hero-banner-txt">Beats even <strong>Full 320 GB FP8 Stock</strong> GLM-5.3-Flash (79.2%) — inside a <strong>102 GiB</strong> 2-bit GGUF.</div>
        <div class="hero-banner-num mono">+5.5 pts</div>
      </div>

      <div class="card vchart-card">
        <div class="vchart-top">
          <div class="vchart-title">A. Primary Evaluation Suites (%)</div>
          <div class="legend mono">
            <span class="lg"><span class="sw" style="background:#FF3B1F;"></span>72 Frontier</span>
            <span class="lg"><span class="sw" style="background:#FF8B7A;border:1px solid #FF3B1F;"></span>20 Unseen OOD</span>
            <span class="lg"><span class="sw" style="background:#6E6C66;"></span>Baselines</span>
          </div>
        </div>
        {chart_svg}
      </div>

      <div class="triptych">
        {mini_panel("OAA Efficiency", "oaa_auc", "#1")}
        {mini_panel("AIME / Math", "math", "+22.2 vs STK")}
        {mini_panel("GPQA + MMLU-Pro", "stem", "TIE #1")}
      </div>

      <div class="meta-strip mono">
        <span><strong>YardCat:</strong> 102 GiB · 647 tok · 0.0% loops</span>
        <span>HE+: 88.9% (181 tok)</span>
      </div>
    """
    return wrap_slide(3, "FIG. 02 · COLAB A100 VERIFIED SHOWDOWN", inner, extra)


def build_slide_4() -> str:
    # Vertical mini RL progression chart matching reference Fig. 1A
    svg_w, svg_h = 540, 344
    pad_l, pad_r, pad_t, pad_b = 58, 26, 44, 86
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    y_min, y_max = 70.0, 90.0

    def yp(v: float) -> float:
        return pad_t + (y_max - v) / (y_max - y_min) * plot_h

    grid = []
    for t in [70, 75, 80, 85, 90]:
        yy = yp(t)
        col = "#111112" if t == 70 else "#E8E5DE"
        sw = 1.4 if t == 70 else 1.0
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{svg_w - pad_r}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        grid.append(
            f'<text x="{pad_l - 10}" y="{yy + 5:.1f}" text-anchor="end" fill="#8A8882" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="13">{t}%</text>'
        )

    pts = [
        ("Stock Base", "GLM-5.3-Flash", 79.2, "848 tok", "#C6C3BA", "#5C5B57"),
        ("v3-frontier", "+4.8 pts · −9.6% tok", 84.0, "767 tok", "#5A5955", "#111112"),
        ("v4-s6 (Final)", "+6.2 · 0.0% loops", 85.4, "820 tok", "#FF3B1F", "#FF3B1F"),
    ]
    gw = plot_w / 3
    coords = []
    bar_svg = []
    for i, (lbl, sub, val, tok, col, tcol) in enumerate(pts):
        cx = pad_l + i * gw + gw / 2
        bw = 82
        yy = yp(val)
        by = yp(y_min)
        coords.append((cx, yy))
        bar_svg.append(f'<rect x="{cx - bw/2:.1f}" y="{yy:.1f}" width="{bw}" height="{by - yy:.1f}" fill="{col}"/>')
        bar_svg.append(
            f'<text x="{cx:.1f}" y="{yy - 14:.1f}" text-anchor="middle" fill="{tcol}" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="18" font-weight="800">{val:.1f}%</text>'
        )
        # token pill
        pill_bg = "#FFF2EE" if i == 2 else "#F5F4F0"
        pill_bd = "#FF3B1F" if i == 2 else "#D8D5CD"
        bar_svg.append(f'<rect x="{cx - 46:.1f}" y="{by + 14:.1f}" width="92" height="28" fill="{pill_bg}" stroke="{pill_bd}"/>')
        bar_svg.append(
            f'<text x="{cx:.1f}" y="{by + 33:.1f}" text-anchor="middle" fill="{tcol}" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="13.5" font-weight="700">{tok}</text>'
        )
        bar_svg.append(
            f'<text x="{cx:.1f}" y="{by + 61:.1f}" text-anchor="middle" fill="#111112" '
            f'font-family="Inter, Segoe UI, sans-serif" font-size="15.5" font-weight="700">{lbl}</text>'
        )
        bar_svg.append(
            f'<text x="{cx:.1f}" y="{by + 79:.1f}" text-anchor="middle" fill="{"#FF3B1F" if i == 2 else "#8A8882"}" '
            f'font-family="JetBrains Mono, Consolas, monospace" font-size="11.5" font-weight="600">{sub}</text>'
        )

    line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    trend = f'<polyline points="{line_pts}" fill="none" stroke="#111112" stroke-width="1.6" stroke-dasharray="5 4"/>'
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#FFFFFF" stroke="#111112" stroke-width="2"/>'
        for x, y in coords
    )
    rl_svg = f"""
    <svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">
      {''.join(grid)}
      {''.join(bar_svg)}
      {trend}
      {dots}
    </svg>
    """

    extra = """
    .s4-head { margin-top: 32px; }
    .s4-head .lead { margin-top: 14px; }
    .pipe {
      margin-top: 28px;
      display: flex;
      flex-direction: column;
      gap: 0;
    }
    .stage {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 20px 24px;
      display: grid;
      grid-template-columns: 74px 1fr auto;
      gap: 20px;
      align-items: center;
    }
    .stage.final {
      background: #FFFBF9;
      border-color: #E2CFC9;
      border-left: 4px solid #FF3B1F;
    }
    .stage-num {
      font-size: 32px;
      font-weight: 800;
      color: #FF3B1F;
      border-right: 1px solid #E2E0D8;
      padding-right: 16px;
      text-align: center;
    }
    .stage-tag {
      font-size: 12.5px;
      font-weight: 700;
      letter-spacing: 1px;
      color: #8A8882;
      text-transform: uppercase;
    }
    .stage-title {
      margin-top: 3px;
      font-size: 22px;
      font-weight: 800;
      color: #111112;
      letter-spacing: -0.4px;
    }
    .stage-desc {
      margin-top: 5px;
      font-size: 16.5px;
      color: #5C5B57;
      line-height: 1.38;
    }
    .stage-badge {
      font-size: 13px;
      font-weight: 700;
      padding: 7px 12px;
      background: #F5F4F0;
      border: 1px solid #D8D5CD;
      color: #111112;
      text-align: center;
      white-space: nowrap;
    }
    .stage.final .stage-badge {
      background: #111112;
      color: #F5F4F0;
      border-color: #111112;
    }
    .pipe-conn {
      height: 18px;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #8A8882;
      font-size: 14px;
      font-weight: 700;
    }
    .bottom-split {
      margin-top: 24px;
      display: grid;
      grid-template-columns: 1.52fr 1fr;
      gap: 18px;
      align-items: stretch;
    }
    .rl-card {
      padding: 20px 18px 14px 18px;
      display: flex;
      flex-direction: column;
    }
    .rl-head {
      padding: 0 8px 10px 8px;
      border-bottom: 1px solid #ECE9E2;
      margin-bottom: 8px;
    }
    .rl-title { font-size: 18px; font-weight: 700; color: #111112; }
    .rl-sub { font-size: 12.5px; color: #8A8882; margin-top: 2px; }
    .stat-stack {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .stat-box {
      flex: 1;
      padding: 22px 22px;
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    .stat-box.hot {
      background: #FF3B1F;
      border-color: #FF3B1F;
      color: #FFFFFF;
    }
    .stat-eyebrow {
      font-size: 12.5px;
      font-weight: 700;
      letter-spacing: 0.9px;
      text-transform: uppercase;
      color: #8A8882;
    }
    .stat-box.hot .stat-eyebrow { color: rgba(255,255,255,0.85); }
    .stat-big {
      margin-top: 8px;
      font-size: 50px;
      font-weight: 800;
      letter-spacing: -1.8px;
      line-height: 1;
      color: #111112;
    }
    .stat-box.hot .stat-big { color: #FFFFFF; }
    .stat-desc {
      margin-top: 10px;
      font-size: 15.5px;
      line-height: 1.38;
      color: #5C5B57;
    }
    .stat-box.hot .stat-desc { color: rgba(255,255,255,0.92); }
    .cost-strip {
      margin-top: 18px;
      padding: 13px 18px;
      background: #EFECE6;
      border: 1px solid #E2E0D8;
      font-size: 13.5px;
      color: #5C5B57;
      display: flex;
      justify-content: space-between;
    }
    """
    inner = f"""
      <div class="s4-head">
        <div class="h1">Trained with RL.<br/><span class="vermilion">$0 cash</span> spent.</div>
        <div class="lead">Anti-overthinking RL on Fireworks free tier + custom C++ in-flight GGUF merging.</div>
      </div>

      <div class="pipe">
        <div class="stage">
          <div class="stage-num mono">01</div>
          <div>
            <div class="stage-tag mono">Stage One · Reinforcement Learning</div>
            <div class="stage-title">Dr. GRPO + DAPO Clip-Higher + Router Replay</div>
            <div class="stage-desc">MoE-safe LoRA RL on native 320.6B/18B GLM-5.3-Flash. Suppresses overthinking &amp; runaway loops.</div>
          </div>
          <div class="stage-badge mono">$0 COST<br/>FREE TIER</div>
        </div>
        <div class="pipe-conn mono">↓</div>
        <div class="stage">
          <div class="stage-num mono">02</div>
          <div>
            <div class="stage-tag mono">Stage Two · Weight-Space Ensembling</div>
            <div class="stage-title">Trajectory Model-Soup LoRA</div>
            <div class="stage-desc"><span class="mono" style="color:#111112;font-weight:700;">0.65 · v4-s6 + 0.35 · v3-frontier</span> — blends peak accuracy with concise calibration.</div>
          </div>
          <div class="stage-badge mono">0.65 / 0.35<br/>SOUP</div>
        </div>
        <div class="pipe-conn mono">↓</div>
        <div class="stage final">
          <div class="stage-num mono">03</div>
          <div>
            <div class="stage-tag mono" style="color:#FF3B1F;">Stage Three · Custom C++ Engine</div>
            <div class="stage-title">Streaming Unsloth-Imatrix GGUF Merger</div>
            <div class="stage-desc">Bakes LoRA directly into UD-Q2_K_XL quantized tensors in-flight. Exact 102 GiB output.</div>
          </div>
          <div class="stage-badge mono">±0 B<br/>BLOAT</div>
        </div>
      </div>

      <div class="bottom-split">
        <div class="card rl-card">
          <div class="rl-head">
            <div class="rl-title">RL Checkpoint Progression (Fireworks 72-Task Eval)</div>
            <div class="rl-sub mono">Accuracy rises while mean think tokens stay below Stock</div>
          </div>
          {rl_svg}
        </div>
        <div class="stat-stack">
          <div class="stat-box hot">
            <div class="stat-eyebrow mono">Local GGUF Math Gain</div>
            <div class="stat-big mono">+22.2</div>
            <div class="stat-desc">AIME Math pts over Stock GLM-5.3-Flash (<strong>55.6% → 77.8%</strong>).</div>
          </div>
          <div class="stat-box">
            <div class="stat-eyebrow mono">Coding &amp; Stability</div>
            <div class="stat-big mono">88.9%</div>
            <div class="stat-desc">HumanEval+ in just <strong>181 mean tok</strong> · <strong>0.0% loops</strong> on 72 tasks.</div>
          </div>
        </div>
      </div>

      <div class="cost-strip mono">
        <span><strong>FORMULA:</strong> W_soup = 0.65·v4-s6 + 0.35·v3</span>
        <span>EXACT 102 GiB · NO FP16 RE-QUANT</span>
      </div>
    """
    return wrap_slide(4, "FIG. 03 · RL PIPELINE & C++ MERGER", inner, extra)


def build_slide_5() -> str:
    extra = """
    .s5-head { margin-top: 22px; }
    .s5-head .h1 { font-size: 52px; }
    .s5-head .lead { margin-top: 10px; font-size: 19.5px; }
    .abl-list {
      margin-top: 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .abl {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      border-left: 5px solid #9E9B93;
      padding: 16px 22px;
      display: grid;
      grid-template-columns: 1fr 210px;
      gap: 20px;
      align-items: center;
    }
    .abl.ship {
      background: #FFFBF9;
      border-color: #E2CFC9;
      border-left: 5px solid #FF3B1F;
    }
    .abl-stamp {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 11.5px;
      font-weight: 800;
      letter-spacing: 1.0px;
      padding: 3px 9px;
      background: #F2F0EA;
      color: #5C5B57;
      border: 1px solid #D8D5CD;
      text-transform: uppercase;
    }
    .abl.ship .abl-stamp {
      background: #FF3B1F;
      color: #FFFFFF;
      border-color: #FF3B1F;
    }
    .abl-title {
      margin-top: 7px;
      font-size: 22px;
      font-weight: 800;
      color: #111112;
      letter-spacing: -0.4px;
    }
    .abl-desc {
      margin-top: 4px;
      font-size: 15.5px;
      line-height: 1.36;
      color: #5C5B57;
    }
    .abl-right {
      text-align: right;
      border-left: 1px solid #ECE9E2;
      padding-left: 18px;
    }
    .abl-metric {
      font-size: 32px;
      font-weight: 800;
      letter-spacing: -1.1px;
      line-height: 1.05;
      color: #5C5B57;
    }
    .abl.ship .abl-metric { color: #FF3B1F; }
    .abl-mlabel {
      margin-top: 4px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.7px;
      color: #8A8882;
      text-transform: uppercase;
    }
    .abl.ship .abl-mlabel { color: #111112; }
    .abl-bar-card {
      margin-top: 18px;
      padding: 18px 24px;
    }
    .ab-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      padding-bottom: 10px;
      border-bottom: 1px solid #ECE9E2;
      margin-bottom: 12px;
    }
    .ab-title { font-size: 18px; font-weight: 700; color: #111112; }
    .ab-sub { font-size: 12px; color: #8A8882; font-weight: 600; }
    .ab-row {
      display: grid;
      grid-template-columns: 205px 1fr 90px;
      gap: 16px;
      align-items: center;
      margin-bottom: 9px;
    }
    .ab-row:last-child { margin-bottom: 0; }
    .ab-lbl { font-size: 14px; font-weight: 700; color: #5C5B57; }
    .ab-lbl.yc { color: #111112; }
    .ab-track { height: 16px; background: #F0EEE8; }
    .ab-fill { height: 100%; background: #A8A59D; }
    .ab-fill.yc { background: #FF3B1F; }
    .ab-val { font-size: 14.5px; font-weight: 800; text-align: right; color: #5C5B57; }
    .ab-val.yc { color: #FF3B1F; }
    .honesty-strip {
      margin-top: 16px;
      margin-bottom: 18px;
      padding: 15px 22px;
      background: #111112;
      color: #F5F4F0;
      font-size: 16.5px;
      line-height: 1.36;
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .honesty-strip .sq { width: 10px; height: 10px; background: #FF3B1F; flex-shrink: 0; }
    """
    inner = """
      <div class="s5-head">
        <div class="h1">What we tested<br/>and <span class="vermilion">threw away.</span></div>
        <div class="lead">Most labs hide failed compression runs. We publish ours — zero silent lobotomy.</div>
      </div>

      <div class="abl-list">
        <div class="abl">
          <div>
            <div class="abl-stamp mono">✗ REJECTED · EXTREME QUANT</div>
            <div class="abl-title">1.56-bit IQ1_S Quantization</div>
            <div class="abl-desc">Sub-2-bit compression shattered multi-step arithmetic and reasoning chains.</div>
          </div>
          <div class="abl-right">
            <div class="abl-metric mono">5.6%</div>
            <div class="abl-mlabel mono">AIME Math</div>
          </div>
        </div>

        <div class="abl">
          <div>
            <div class="abl-stamp mono">✗ REJECTED · 50% PRUNING</div>
            <div class="abl-title">REAP50 Expert Pruning</div>
            <div class="abl-desc">Dropping half the MoE experts triggered STEM collapse and severe runaway loops.</div>
          </div>
          <div class="abl-right">
            <div class="abl-metric mono">44–72%</div>
            <div class="abl-mlabel mono">Loop Rate</div>
          </div>
        </div>

        <div class="abl">
          <div>
            <div class="abl-stamp mono">✗ REJECTED · 33% PRUNING</div>
            <div class="abl-title">Exact 2nd-Order HOPE Pruning</div>
            <div class="abl-desc">Even Hessian-aware pruning damaged rare-expert routing on hard frontier prompts.</div>
          </div>
          <div class="abl-right">
            <div class="abl-metric mono">16.7%</div>
            <div class="abl-mlabel mono">Probe Score</div>
          </div>
        </div>

        <div class="abl ship">
          <div>
            <div class="abl-stamp mono">✓ SHIPPED · ZERO LOBOTOMY</div>
            <div class="abl-title">Unpruned 288E UD-Q2_K_XL</div>
            <div class="abl-desc">All 288 native experts intact (102 GiB). Beats Full 320 GB FP8 Stock (79.2%) with 0.0% loops.</div>
          </div>
          <div class="abl-right">
            <div class="abl-metric mono">84.7%</div>
            <div class="abl-mlabel mono">Frontier · 95% OOD</div>
          </div>
        </div>
      </div>

      <div class="card abl-bar-card">
        <div class="ab-head">
          <div class="ab-title">Accuracy / Survival Snapshot (%)</div>
          <div class="ab-sub mono">WHY WE KEPT ALL 288 EXPERTS</div>
        </div>
        <div class="ab-row">
          <div class="ab-lbl mono">IQ1_S (Math)</div>
          <div class="ab-track"><div class="ab-fill" style="width:5.6%;"></div></div>
          <div class="ab-val mono">5.6%</div>
        </div>
        <div class="ab-row">
          <div class="ab-lbl mono">HOPE 33% (Probe)</div>
          <div class="ab-track"><div class="ab-fill" style="width:16.7%;"></div></div>
          <div class="ab-val mono">16.7%</div>
        </div>
        <div class="ab-row">
          <div class="ab-lbl mono">REAP50 (Non-Loop)</div>
          <div class="ab-track"><div class="ab-fill" style="width:42%; background:#C6C3BA;"></div></div>
          <div class="ab-val mono">28–56%</div>
        </div>
        <div class="ab-row">
          <div class="ab-lbl yc mono">288E UD-Q2_K_XL</div>
          <div class="ab-track"><div class="ab-fill yc" style="width:84.7%;"></div></div>
          <div class="ab-val yc mono">84.7%</div>
        </div>
      </div>

      <div class="honesty-strip">
        <span class="sq"></span>
        <span><strong>Engineering rule:</strong> If a smaller file quietly breaks reasoning, we don’t ship it.</span>
      </div>
    """
    return wrap_slide(5, "FIG. 04 · HONEST COMPRESSION ABLATIONS", inner, extra)


def build_slide_6() -> str:
    extra = """
    .s6-head { margin-top: 32px; }
    .s6-head .lead { margin-top: 14px; }
    .arch {
      margin-top: 28px;
      display: flex;
      flex-direction: column;
      gap: 0;
    }
    .tier {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 22px 26px 24px 26px;
      position: relative;
    }
    .tier.vram { border-top: 4px solid #FF3B1F; }
    .tier.ram { border-top: 4px solid #111112; }
    .tier.nvme { border-top: 4px solid #8A8882; background: #FAF9F6; }
    .tier-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 16px;
    }
    .tier-left { display: flex; align-items: center; gap: 12px; }
    .tier-tag {
      font-size: 12.5px;
      font-weight: 800;
      letter-spacing: 1px;
      padding: 4px 10px;
      background: #111112;
      color: #F5F4F0;
    }
    .tier.vram .tier-tag { background: #FF3B1F; }
    .tier.nvme .tier-tag { background: #8A8882; }
    .tier-title { font-size: 22px; font-weight: 800; color: #111112; }
    .tier-cap { font-size: 16px; font-weight: 800; color: #5C5B57; }
    .mem-bar {
      height: 70px;
      width: 100%;
      display: flex;
      border: 1.5px solid #111112;
      overflow: hidden;
    }
    .blk {
      display: flex;
      flex-direction: column;
      justify-content: center;
      padding: 0 14px;
      border-right: 1px solid rgba(255,255,255,0.22);
    }
    .blk:last-child { border-right: none; }
    .blk-sz { font-size: 18px; font-weight: 800; line-height: 1.05; }
    .blk-nm { font-size: 12px; font-weight: 700; letter-spacing: 0.4px; margin-top: 3px; opacity: 0.9; text-transform: uppercase; }
    .blk-dark { background: #111112; color: #FFFFFF; }
    .blk-red { background: #FF3B1F; color: #FFFFFF; }
    .blk-slate { background: #5C5B57; color: #FFFFFF; }
    .blk-mid { background: #8A8882; color: #FFFFFF; }
    .blk-light {
      background: repeating-linear-gradient(
        -45deg,
        #F0EEE8,
        #F0EEE8 6px,
        #E4E1D9 6px,
        #E4E1D9 12px
      );
      color: #5C5B57;
    }
    .tier-legend {
      margin-top: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 18px;
      font-size: 14px;
      color: #5C5B57;
    }
    .tl-item { display: flex; align-items: center; gap: 8px; }
    .tl-sq { width: 11px; height: 11px; display: inline-block; flex-shrink: 0; }
    .link-bus {
      height: 44px;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 14px;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.9px;
      color: #5C5B57;
      position: relative;
    }
    .bus-line {
      height: 1px;
      flex: 1;
      border-top: 1px dashed #C8C4BB;
    }
    .bus-pill {
      padding: 5px 14px;
      background: #EFECE6;
      border: 1px solid #D8D5CD;
      color: #111112;
      white-space: nowrap;
    }
    .nvme-bar {
      height: 62px;
      width: 100%;
      border: 1.5px solid #8A8882;
      background: #ECEAE3;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 22px;
    }
    .nvme-left { font-size: 18px; font-weight: 800; color: #111112; }
    .nvme-right { font-size: 14px; font-weight: 700; color: #FF3B1F; }
    .facts-row {
      margin-top: 22px;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }
    .fact {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 18px 20px;
    }
    .fact-val { font-size: 30px; font-weight: 800; color: #111112; letter-spacing: -0.8px; }
    .fact-val.hot { color: #FF3B1F; }
    .fact-lbl { margin-top: 5px; font-size: 13.5px; color: #5C5B57; line-height: 1.32; }
    .cli-box {
      margin-top: 20px;
      background: #111112;
      border: 1px solid #111112;
      padding: 18px 22px;
      color: #F5F4F0;
    }
    .cli-top {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: #8A8882;
      letter-spacing: 0.9px;
      margin-bottom: 8px;
      text-transform: uppercase;
    }
    .cli-cmd {
      font-size: 15.5px;
      line-height: 1.5;
      color: #F5F4F0;
      word-break: break-word;
    }
    .cli-cmd .flag { color: #FF6B53; font-weight: 700; }
    """
    inner = """
      <div class="s6-head">
        <div class="h1">320.6B params.<br/><span class="vermilion">12 GB VRAM.</span></div>
        <div class="lead">Full <strong>128K context</strong> on consumer PCs via tiered GPU/RAM LRU expert caching &amp; async Direct-I/O NVMe streaming.</div>
      </div>

      <div class="arch">
        <!-- Tier 1: GPU VRAM -->
        <div class="tier vram">
          <div class="tier-head">
            <div class="tier-left">
              <span class="tier-tag mono">TIER 01</span>
              <span class="tier-title">GPU VRAM</span>
            </div>
            <span class="tier-cap mono">12 GB MINIMUM</span>
          </div>
          <div class="mem-bar">
            <div class="blk blk-dark" style="width:50%;">
              <span class="blk-sz mono">~6.0 GiB</span>
              <span class="blk-nm mono">Brainstem (Pinned)</span>
            </div>
            <div class="blk blk-red" style="width:12%;">
              <span class="blk-sz mono">1.4</span>
              <span class="blk-nm mono">128K KV</span>
            </div>
            <div class="blk blk-slate" style="width:25%;">
              <span class="blk-sz mono">3.0+ GiB</span>
              <span class="blk-nm mono">GPU LRU Cache</span>
            </div>
            <div class="blk blk-light" style="width:13%;">
              <span class="blk-sz mono" style="font-size:15px;">~1.6</span>
              <span class="blk-nm mono">OS / BUF</span>
            </div>
          </div>
          <div class="tier-legend mono">
            <span class="tl-item"><span class="tl-sq" style="background:#111112;"></span>Dense / Attn / Routers</span>
            <span class="tl-item"><span class="tl-sq" style="background:#FF3B1F;"></span>q8_0 128K KV Cache</span>
            <span class="tl-item"><span class="tl-sq" style="background:#5C5B57;"></span>Hot Routed Experts</span>
          </div>
        </div>

        <div class="link-bus mono">
          <div class="bus-line"></div>
          <span class="bus-pill">⇅ PCIe · HOT EXPERT PROMOTION</span>
          <div class="bus-line"></div>
        </div>

        <!-- Tier 2: System RAM -->
        <div class="tier ram">
          <div class="tier-head">
            <div class="tier-left">
              <span class="tier-tag mono">TIER 02</span>
              <span class="tier-title">System RAM</span>
            </div>
            <span class="tier-cap mono">16 GB MINIMUM</span>
          </div>
          <div class="mem-bar">
            <div class="blk blk-mid" style="width:64%;">
              <span class="blk-sz mono">9–11 GiB</span>
              <span class="blk-nm mono">RAM LRU Expert Cache (Warm Routed Experts)</span>
            </div>
            <div class="blk blk-light" style="width:36%;">
              <span class="blk-sz mono">5–7 GiB</span>
              <span class="blk-nm mono">OS + llama.cpp Runtime</span>
            </div>
          </div>
        </div>

        <div class="link-bus mono">
          <div class="bus-line"></div>
          <span class="bus-pill">⇅ ASYNC DIRECT-I/O · ZERO PAGE-CACHE THRASH</span>
          <div class="bus-line"></div>
        </div>

        <!-- Tier 3: NVMe SSD -->
        <div class="tier nvme">
          <div class="tier-head">
            <div class="tier-left">
              <span class="tier-tag mono">TIER 03</span>
              <span class="tier-title">NVMe SSD Storage</span>
            </div>
            <span class="tier-cap mono">102 GiB GGUF</span>
          </div>
          <div class="nvme-bar mono">
            <span class="nvme-left">YardCat-1-Flash-288E · UD-Q2_K_XL</span>
            <span class="nvme-right">18B ACTIVE / TOKEN</span>
          </div>
        </div>
      </div>

      <div class="facts-row">
        <div class="fact">
          <div class="fact-val mono">18B / 320.6B</div>
          <div class="fact-lbl">Only <strong>5.6%</strong> of parameters activate per token.</div>
        </div>
        <div class="fact">
          <div class="fact-val hot mono">128K</div>
          <div class="fact-lbl">Full context in just <strong>~1.4 GiB</strong> via q8_0 KV cache.</div>
        </div>
        <div class="fact">
          <div class="fact-val mono">288E</div>
          <div class="fact-lbl">Zero experts pruned — all native capacity preserved.</div>
        </div>
      </div>

      <div class="cli-box mono">
        <div class="cli-top">
          <span>● LLAMA.CPP LAUNCH</span>
          <span>AUTO-FIT MEMORY TIERS</span>
        </div>
        <div class="cli-cmd">
          llama-server -m YardCat-1-Flash-288E-UD-Q2_K_XL.gguf <span class="flag">-c 131072</span> <span class="flag">-ctk q8_0 -ctv q8_0</span> <span class="flag">--moe-cache-fit</span>
        </div>
      </div>
    """
    return wrap_slide(6, "FIG. 05 · CONSUMER MEMORY ARCHITECTURE", inner, extra)


def build_slide_7(wordmark_uri: str) -> str:
    extra = """
    .s7-head { margin-top: 26px; }
    .s7-head .h1 { font-size: 50px; }
    .wm-card {
      margin-top: 22px;
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 32px 44px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      position: relative;
    }
    .wm-card img {
      width: 560px;
      max-width: 100%;
      height: auto;
      display: block;
    }
    .lic-row {
      margin-top: 22px;
      display: flex;
      gap: 14px;
    }
    .lic {
      font-size: 13.5px;
      font-weight: 800;
      letter-spacing: 1.2px;
      padding: 6px 15px;
      border: 1.5px solid #111112;
      color: #111112;
      background: #F5F4F0;
    }
    .lic.red {
      background: #FF3B1F;
      border-color: #FF3B1F;
      color: #FFFFFF;
    }
    .links {
      margin-top: 20px;
      display: flex;
      flex-direction: column;
      gap: 13px;
    }
    .link-card {
      background: #FFFFFF;
      border: 1px solid #D8D5CD;
      padding: 18px 24px;
      display: grid;
      grid-template-columns: 58px 1fr;
      gap: 18px;
      align-items: center;
    }
    .lk-num {
      font-size: 26px;
      font-weight: 800;
      color: #FF3B1F;
      border-right: 1px solid #E2E0D8;
      padding-right: 14px;
      text-align: center;
    }
    .lk-label {
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 1.1px;
      color: #8A8882;
      text-transform: uppercase;
    }
    .lk-url {
      margin-top: 3px;
      font-size: 19.5px;
      font-weight: 800;
      color: #111112;
      letter-spacing: -0.3px;
    }
    .lk-desc {
      margin-top: 3px;
      font-size: 15px;
      color: #5C5B57;
    }
    .agent-card {
      margin-top: 18px;
      padding: 20px 24px;
    }
    .agent-tag {
      font-size: 12.5px;
      font-weight: 800;
      letter-spacing: 1.1px;
      color: #FF3B1F;
      text-transform: uppercase;
    }
    .agent-title {
      margin-top: 5px;
      font-size: 22px;
      font-weight: 800;
      color: #111112;
      letter-spacing: -0.4px;
    }
    .agent-desc {
      margin-top: 6px;
      font-size: 16px;
      line-height: 1.38;
      color: #5C5B57;
    }
    .cta-bottom {
      margin-top: auto;
      margin-bottom: 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 16px 24px;
      background: #111112;
      color: #F5F4F0;
    }
    .cta-left { font-size: 14.5px; font-weight: 700; letter-spacing: 0.6px; }
    .cta-right { font-size: 13.5px; font-weight: 700; color: #FF6B53; letter-spacing: 0.9px; }
    """
    inner = f"""
      <div class="s7-head">
        <div class="h1">Open weights. Open code.<br/><span class="vermilion">Raw JSONs.</span></div>
      </div>

      <div class="wm-card">
        <img src="{wordmark_uri}" alt="YardCat AI — Open-Weight Research Lab" />
        <div class="lic-row mono">
          <span class="lic red">MIT WEIGHTS</span>
          <span class="lic">APACHE-2.0 CODE</span>
          <span class="lic">RAW EVAL JSONS</span>
        </div>
      </div>

      <div class="links">
        <div class="link-card">
          <div class="lk-num mono">01</div>
          <div>
            <div class="lk-label mono">GitHub · Code, Merger &amp; Benchmarks</div>
            <div class="lk-url mono">github.com/YoMosa2009/Yardcat-1-Flash</div>
            <div class="lk-desc">Training scripts, C++ streaming merger, eval harness &amp; unedited JSONs.</div>
          </div>
        </div>
        <div class="link-card">
          <div class="lk-num mono">02</div>
          <div>
            <div class="lk-label mono">Hugging Face · Local GGUF Release</div>
            <div class="lk-url mono">huggingface.co/MalxTech/YardCat-1-Flash-GGUF</div>
            <div class="lk-desc">Unpruned 288E UD-Q2_K_XL (102 GiB) — ready for llama.cpp.</div>
          </div>
        </div>
        <div class="link-card">
          <div class="lk-num mono">03</div>
          <div>
            <div class="lk-label mono">Hugging Face · LoRA Adapter</div>
            <div class="lk-url mono">huggingface.co/MalxTech/YardCat-1-Flash-LoRA</div>
            <div class="lk-desc">Trajectory Model-Soup weights (0.65·v4-s6 + 0.35·v3-frontier).</div>
          </div>
        </div>
      </div>

      <div class="card-vermilion agent-card">
        <div class="agent-tag mono">● Quickstart for Coding Agents</div>
        <div class="agent-title mono">SETUP_FOR_AGENTS.md</div>
        <div class="agent-desc">Drop it into Claude Code, Codex, or Antigravity to auto-configure <strong>llama.cpp</strong>, 128K q8_0 KV cache &amp; tiered expert streaming for your exact GPU.</div>
      </div>

      <div class="cta-bottom mono">
        <span class="cta-left">● STAR ON GITHUB · PULL ON HUGGING FACE</span>
        <span class="cta-right">NATIVE GLM-5.3-FLASH</span>
      </div>
    """
    return wrap_slide(
        7,
        "RELEASE 01 · OPEN-SOURCE ARTIFACTS",
        inner,
        extra,
        footer_right="MIT · APACHE-2.0",
        footer_left="YardCat AI · Open-Weight Research Lab",
    )


def render_html_to_png(html_path: Path, raw_png_path: Path, final_png_path: Path) -> None:
    if not EDGE_EXE.exists():
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_EXE}")
    file_url = html_path.resolve().as_uri()
    cmd = [
        str(EDGE_EXE),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--force-device-scale-factor=2",
        f"--window-size={SLIDE_W},{SLIDE_H}",
        f"--screenshot={raw_png_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if not raw_png_path.exists():
        raise RuntimeError(f"Edge failed to render {html_path.name}: {res.stderr}")

    im = Image.open(raw_png_path).convert("RGB")
    target_2x = (SLIDE_W * 2, SLIDE_H * 2)
    if im.size != target_2x:
        # Handle any minor Edge border/height rounding by cropping top-left exact 4:5 or resizing cleanly
        if im.width >= target_2x[0] and im.height >= target_2x[1]:
            im = im.crop((0, 0, target_2x[0], target_2x[1]))
    final_im = im.resize((SLIDE_W, SLIDE_H), Image.Resampling.LANCZOS)
    final_im.save(final_png_path, format="PNG", optimize=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))

    # Tight crops to remove outer duplicate registration ticks from source JPGs
    wordmark_uri = make_transparent_png_data_uri(
        WORDMARK_JPG,
        crop_box=(170, 210, 1185, 548),
        bg_threshold=224,
        feather=28,
        max_width=1000,
    )
    icon_uri = make_transparent_png_data_uri(
        ICON_JPG,
        crop_box=(185, 160, 839, 868),
        bg_threshold=220,
        feather=28,
        max_width=640,
    )

    slides = [
        ("slide_01_cover", build_slide_1(wordmark_uri, icon_uri)),
        ("slide_02_problem", build_slide_2(data)),
        ("slide_03_showdown", build_slide_3(data)),
        ("slide_04_rl_method", build_slide_4()),
        ("slide_05_honest_ablations", build_slide_5()),
        ("slide_06_hardware", build_slide_6()),
        ("slide_07_cta", build_slide_7(wordmark_uri)),
    ]

    for name, html in slides:
        html_path = HTML_DIR / f"{name}.html"
        raw_png = RAW_DIR / f"{name}_2x.png"
        out_png = OUT_DIR / f"{name}.png"
        html_path.write_text(html, encoding="utf-8")
        render_html_to_png(html_path, raw_png, out_png)
        check = Image.open(out_png)
        print(f"Rendered {out_png} ({check.size[0]}x{check.size[1]}, {out_png.stat().st_size:,} bytes)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
