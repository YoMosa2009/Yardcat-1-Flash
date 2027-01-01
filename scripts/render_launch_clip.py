#!/usr/bin/env python3
"""Deterministic 15-second YardCat-1-Flash editorial keynote announcement film.

Aesthetic: Thinking Machines Lab x DeepSeek Whitepaper x Teenage Engineering x Nothing Phone
- Warm editorial paper (#F5F4F0), crisp white cards (#FFFFFF), 1px hairlines (#D8D5CD)
- Primary charcoal ink (#111112), muted secondary ink (#5A5955 / #8A8882)
- Single precision Vermilion accent (#FF3B1F) ONLY for YardCat-1-Flash highlights & LED dots
- Integrates approved Nano Banana brand assets:
    * release/assets/yardcat-wordmark.jpg (Act 1 Ken Burns push-in)
    * release/assets/yardcat-icon.jpg     (Act 5 closing mark)

Supports --showdown-json to swap Act 4 to verified Colab A100 head-to-head bars
(both 72-Task Frontier and 20-Task Unseen OOD General Work).

Examples:
    python render_launch_clip.py
    python render_launch_clip.py --width 1920 --height 1080 --out-mp4 yardcat-1-flash-1080p.mp4
    python render_launch_clip.py --showdown-json ../scripts/benchmark_showdown.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Editorial Palette (Thinking Machines x Teenage Engineering x Nothing Phone)
PAPER = (245, 244, 240)       # #F5F4F0
CARD = (255, 255, 255)        # #FFFFFF
CARD_TINT = (239, 236, 230)   # #EFECE6
CARD_HL = (255, 251, 249)     # #FFFBF9
HAIRLINE = (216, 213, 205)    # #D8D5CD
GRID_SOFT = (226, 223, 215)   # #E2DFD7
TICK = (205, 201, 192)        # #CDC9C0
DOT_COL = (196, 192, 183)     # #C4C0B7
INK = (17, 17, 18)            # #111112
INK_MUTED = (90, 89, 85)      # #5A5955
INK_SUBTLE = (138, 136, 130)  # #8A8882
VERMILION = (255, 59, 31)     # #FF3B1F
VERMILION_SOFT = (224, 99, 79)
BAR_SLATE = (198, 195, 186)   # #C6C3BA
BAR_MID = (90, 89, 85)        # #5A5955
TRACK = (240, 238, 232)       # #F0EEE8


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t)


def blend_with_paper(img: Image.Image, alpha: float) -> Image.Image:
    alpha = clamp(alpha)
    if alpha >= 0.999:
        return img
    bg = Image.new("RGB", img.size, PAPER)
    if alpha <= 0.001:
        return bg
    return Image.blend(bg, img, alpha)


def find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_dirs = [
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts"),
    ]
    for name in candidates:
        for d in font_dirs:
            p = d / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except OSError:
                    continue
    return ImageFont.load_default()


class Fonts:
    def __init__(self, scale: float) -> None:
        s = lambda px: max(10, int(round(px * scale)))
        sans_b = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        sans_sb = ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        sans_r = ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
        mono_b = ["consolab.ttf", "CascadiaMono.ttf", "DejaVuSansMono-Bold.ttf"]
        mono_r = ["CascadiaMono.ttf", "consola.ttf", "DejaVuSansMono.ttf"]

        self.display = find_font(sans_b, s(72))
        self.h1 = find_font(sans_b, s(48))
        self.h2 = find_font(sans_b, s(34))
        self.h2_sm = find_font(sans_b, s(28))
        self.h3 = find_font(sans_sb, s(22))
        self.body = find_font(sans_r, s(21))
        self.body_b = find_font(sans_sb, s(19))
        self.small = find_font(sans_r, s(15))
        self.mono_hero = find_font(mono_b, s(44))
        self.mono_lg = find_font(mono_b, s(23))
        self.mono_md = find_font(mono_b, s(17))
        self.mono_sm = find_font(mono_r, s(14))
        self.mono_xs = find_font(mono_r, s(12))


def make_editorial_paper(w: int, h: int) -> Image.Image:
    """Create warm off-white editorial paper with subtle registration ticks & corner dots."""
    img = Image.new("RGB", (w, h), PAPER)
    draw = ImageDraw.Draw(img)
    sx, sy = w / 1280.0, h / 720.0

    # Hairline outer margin ticks (matching yardcat-wordmark.jpg)
    m = int(round(28 * sx))
    tlen = int(round(18 * sx))
    draw.line([(m, m + tlen), (m, m), (m + tlen, m)], fill=TICK, width=1)
    draw.line([(w - m, m + tlen), (w - m, m), (w - m - tlen, m)], fill=TICK, width=1)
    draw.line([(m, h - m - tlen), (m, h - m), (m + tlen, h - m)], fill=TICK, width=1)
    draw.line([(w - m, h - m - tlen), (w - m, h - m), (w - m - tlen, h - m)], fill=TICK, width=1)

    # Top-center registration crosshair
    cx = w // 2
    draw.line([(cx - int(36 * sx), m), (cx + int(36 * sx), m)], fill=TICK, width=1)
    draw.line([(cx, m - int(10 * sy)), (cx, m + int(10 * sy))], fill=TICK, width=1)

    # Dot-matrix corner L-brackets (top-right & bottom-left)
    step = max(6, int(round(10 * sx)))
    r = max(1, int(round(1.3 * sx)))
    for i in range(5):
        # Top-right L
        x1 = w - int(58 * sx) - i * step
        y1 = int(50 * sy)
        draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=DOT_COL)
        x2 = w - int(58 * sx)
        y2 = int(50 * sy) + i * step
        draw.ellipse([x2 - r, y2 - r, x2 + r, y2 + r], fill=DOT_COL)
        # Bottom-left L
        x3 = int(58 * sx) + i * step
        y3 = h - int(58 * sy)
        draw.ellipse([x3 - r, y3 - r, x3 + r, y3 + r], fill=DOT_COL)
        x4 = int(58 * sx)
        y4 = h - int(58 * sy) - i * step
        draw.ellipse([x4 - r, y4 - r, x4 + r, y4 + r], fill=DOT_COL)

    return img


def draw_footer_bar(draw: ImageDraw.ImageDraw, w: int, h: int, t_norm: float, fonts: Fonts) -> None:
    sx, sy = w / 1280.0, h / 720.0
    fy = h - int(38 * sy)
    draw.line([(int(56 * sx), fy - int(10 * sy)), (w - int(56 * sx), fy - int(10 * sy))], fill=GRID_SOFT, width=1)
    draw.text((int(56 * sx), fy), "YARDCAT AI  ·  YARDCAT-1-FLASH", font=fonts.mono_xs, fill=INK_SUBTLE)
    right_txt = "NATIVE 320.6B / 18B ACTIVE MoE  ·  MIT / APACHE-2.0"
    rb = draw.textbbox((0, 0), right_txt, font=fonts.mono_xs)
    draw.text((w - int(56 * sx) - (rb[2] - rb[0]), fy), right_txt, font=fonts.mono_xs, fill=INK_SUBTLE)

    # Razor-thin 3px Vermilion progress bar at the very bottom
    bh = max(3, int(round(3 * sy)))
    draw.rectangle([0, h - bh, w, h], fill=GRID_SOFT)
    draw.rectangle([0, h - bh, int(w * clamp(t_norm)), h], fill=VERMILION)


def draw_eyebrow(draw: ImageDraw.ImageDraw, x: int, y: int, label: str, fonts: Fonts, scale: float) -> None:
    sq = max(6, int(round(9 * scale)))
    draw.rounded_rectangle([x, y + int(3 * scale), x + sq, y + int(3 * scale) + sq], radius=1, fill=VERMILION)
    draw.text((x + sq + int(11 * scale), y), label, font=fonts.mono_xs, fill=INK_MUTED)


def load_valid_showdown(path: Path | None) -> dict[str, Any] | None:
    if not path or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models") or []
    scored = [m for m in models if (m.get("scores") or {}).get("overall") is not None]
    return data if len(scored) >= 2 else None


def render_act_1(wordmark: Image.Image, w: int, h: int, t: float) -> Image.Image:
    """0.0s -> 3.0s: Approved yardcat-wordmark.jpg with smooth Ken Burns push-in."""
    zoom = lerp(1.00, 1.055, ease_in_out_cubic(t / 3.0))
    wm_w, wm_h = wordmark.size
    crop_w = wm_w / zoom
    crop_h = wm_h / zoom
    left = (wm_w - crop_w) / 2.0
    top = (wm_h - crop_h) / 2.0
    cropped = wordmark.crop((left, top, left + crop_w, top + crop_h))
    frame = cropped.resize((w, h), Image.Resampling.LANCZOS)

    # Smooth fade in from #F5F4F0 paper and smooth fade out to #F5F4F0 paper
    if t < 0.45:
        frame = blend_with_paper(frame, ease_out_cubic(t / 0.45))
    elif t > 2.65:
        frame = blend_with_paper(frame, 1.0 - ease_in_out_cubic((t - 2.65) / 0.35))
    return frame


def render_act_2(base: Image.Image, t: float, fonts: Fonts) -> Image.Image:
    """3.0s -> 6.0s: Editorial Swiss Title Card on warm off-white paper."""
    img = base.copy()
    w, h = img.size
    sx, sy = w / 1280.0, h / 720.0
    draw = ImageDraw.Draw(img)

    p1 = ease_out_cubic(t / 0.75)
    p2 = ease_out_cubic((t - 0.35) / 0.75)
    p3 = ease_out_cubic((t - 0.75) / 0.75)

    left = int(96 * sx)
    y_shift = int((1.0 - p1) * 16 * sy)

    draw_eyebrow(draw, left, int(172 * sy) + y_shift, "RELEASE NOTE 01  ·  OPEN-WEIGHT RESEARCH LAB", fonts, sy)

    # Main Swiss headline
    draw.text((left, int(206 * sy) + y_shift), "Introducing", font=fonts.h1, fill=INK_MUTED)
    title_x = left
    title_y = int(264 * sy) + y_shift
    draw.text((title_x, title_y), "YardCat-1-Flash", font=fonts.display, fill=INK)
    tb = draw.textbbox((title_x, title_y), "YardCat-1-Flash", font=fonts.display)
    # Matching Teenage Engineering / Nothing vermilion period square
    sq = max(10, int(round(15 * sy)))
    draw.rectangle([tb[2] + int(8 * sx), tb[3] - sq - int(4 * sy), tb[2] + int(8 * sx) + sq, tb[3] - int(4 * sy)], fill=VERMILION)

    # Expanding hairline rule
    rule_y = int(374 * sy)
    rule_w = int((w - 2 * left) * p2)
    draw.line([(left, rule_y), (left + rule_w, rule_y)], fill=HAIRLINE, width=1)

    if p2 > 0.05:
        draw.text(
            (left, int(398 * sy)),
            "Native 320.6B MoE  ·  18B Active  ·  Not Distilled  ·  MIT / Apache-2.0",
            font=fonts.mono_md,
            fill=INK,
        )
        draw.text(
            (left, int(434 * sy)),
            "Think less. Think smarter. Run frontier reasoning natively on 12 GB VRAM.",
            font=fonts.body,
            fill=INK_MUTED,
        )

    if p3 > 0.05:
        # Clean 3-cell editorial spec strip
        specs = [
            ("ARCHITECTURE", "zai-org/GLM-5.3-Flash"),
            ("MINIMUM HARDWARE", "12 GB VRAM + 16 GB RAM"),
            ("NATIVE CONTEXT", "128K (KDA + KPool-DSA)"),
        ]
        card_w = int(342 * sx)
        gap = int(22 * sx)
        cy = int(502 * sy + (1.0 - p3) * 14 * sy)
        ch = int(86 * sy)
        for i, (k, v) in enumerate(specs):
            cx = left + i * (card_w + gap)
            draw.rectangle([cx, cy, cx + card_w, cy + ch], fill=CARD, outline=HAIRLINE, width=1)
            if i == 0:
                draw.rectangle([cx, cy, cx + int(3 * sx), cy + ch], fill=VERMILION)
            draw.text((cx + int(18 * sx), cy + int(16 * sy)), k, font=fonts.mono_xs, fill=INK_SUBTLE)
            draw.text((cx + int(18 * sx), cy + int(42 * sy)), v, font=fonts.mono_md, fill=INK)

    if t < 0.25:
        img = blend_with_paper(img, ease_out_cubic(t / 0.25))
    elif t > 2.72:
        img = blend_with_paper(img, 1.0 - ease_in_out_cubic((t - 2.72) / 0.28))
    return img


def render_act_3(base: Image.Image, t: float, fonts: Fonts) -> Image.Image:
    """6.0s -> 9.5s: Crisp animated whitepaper Fig. 1 RL bar reveal (79.2% -> 85.4%)."""
    img = base.copy()
    w, h = img.size
    sx, sy = w / 1280.0, h / 720.0
    draw = ImageDraw.Draw(img)

    p_bar = ease_out_cubic((t - 0.15) / 1.35)
    p_sub = ease_out_cubic((t - 0.75) / 1.25)

    draw_eyebrow(draw, int(56 * sx), int(48 * sy), "FIG. 1  ·  VERIFIED FIREWORKS FRONTIER EVAL (72 HARD HELD-OUT TASKS)", fonts, sy)
    draw.text((int(56 * sx), int(72 * sy)), "Anti-Overthinking RL: Higher Score, Fewer Tokens", font=fonts.h2, fill=INK)
    draw.line([(int(56 * sx), int(124 * sy)), (w - int(56 * sx), int(124 * sy))], fill=HAIRLINE, width=1)

    # Left Card: Checkpoint Progression (Stock 79.2 -> v3 84.0 -> v4-s6 85.4)
    lx, ly, lw, lh = int(56 * sx), int(142 * sy), int(548 * sx), int(508 * sy)
    draw.rectangle([lx, ly, lx + lw, ly + lh], fill=CARD, outline=HAIRLINE, width=1)
    draw.text((lx + int(24 * sx), ly + int(20 * sy)), "A. Checkpoint Trajectory", font=fonts.body_b, fill=INK)
    draw.text((lx + int(24 * sx), ly + int(46 * sy)), "Dr. GRPO + DAPO Clip-Higher + Router Replay + Soup LoRA", font=fonts.mono_xs, fill=INK_SUBTLE)

    # Hero delta readout
    cur_acc = lerp(79.2, 85.4, p_bar)
    draw.text((lx + int(24 * sx), ly + int(76 * sy)), f"{cur_acc:4.1f}%", font=fonts.mono_hero, fill=VERMILION)
    draw.text((lx + int(210 * sx), ly + int(84 * sy)), "+6.2 pts vs. Stock", font=fonts.mono_md, fill=INK)
    draw.text((lx + int(210 * sx), ly + int(110 * sy)), "0.0% loops · 7–9 tok on simple prompts", font=fonts.mono_xs, fill=INK_MUTED)

    # Hairline grid + 3 vertical bars
    base_y = ly + int(406 * sy)
    max_bh = int(204 * sy)
    for pct in (70, 75, 80, 85, 90):
        gy = base_y - int(max_bh * ((pct - 70.0) / 20.0))
        draw.line([(lx + int(64 * sx), gy), (lx + lw - int(26 * sx), gy)], fill=INK if pct == 70 else GRID_SOFT, width=1)
        draw.text((lx + int(24 * sx), gy - int(7 * sy)), f"{pct}%", font=fonts.mono_xs, fill=INK_SUBTLE)

    ckpts = [
        ("Stock Base", 79.2, "848 tok", BAR_SLATE, INK_MUTED),
        ("v3-frontier", 84.0, "767 tok", BAR_MID, INK),
        ("v4-s6 Final", 85.4, "820 tok", VERMILION, VERMILION),
    ]
    for idx, (lbl, acc, tok, col, tcol) in enumerate(ckpts):
        cx = lx + int((96 + idx * 148) * sx)
        bw = int(84 * sx)
        bh = int(max_bh * clamp((acc - 70.0) / 20.0) * p_bar)
        draw.rectangle([cx, base_y - bh, cx + bw, base_y], fill=col)
        val_txt = f"{lerp(70.0, acc, p_bar):.1f}%"
        vb = draw.textbbox((0, 0), val_txt, font=fonts.mono_sm)
        draw.text((cx + (bw - (vb[2] - vb[0])) / 2, base_y - bh - int(24 * sy)), val_txt, font=fonts.mono_sm, fill=tcol)
        lb = draw.textbbox((0, 0), lbl, font=fonts.mono_xs)
        draw.text((cx + (bw - (lb[2] - lb[0])) / 2, base_y + int(14 * sy)), lbl, font=fonts.mono_xs, fill=INK)
        tkb = draw.textbbox((0, 0), tok, font=fonts.mono_xs)
        draw.text((cx + (bw - (tkb[2] - tkb[0])) / 2, base_y + int(34 * sy)), tok, font=fonts.mono_xs, fill=VERMILION if idx == 2 else INK_SUBTLE)

    # Right Card: Benchmark & Effort Breakdown
    rx, ry, rw, rh = int(624 * sx), int(142 * sy), int(600 * sx), int(508 * sy)
    draw.rectangle([rx, ry, rx + rw, ry + rh], fill=CARD, outline=HAIRLINE, width=1)
    draw.text((rx + int(24 * sx), ry + int(20 * sy)), "B. Domain & Effort-Mode Gains", font=fonts.body_b, fill=INK)

    # Restrained legend
    draw.rectangle([rx + int(24 * sx), ry + int(50 * sy), rx + int(36 * sx), ry + int(59 * sy)], fill=BAR_SLATE)
    draw.text((rx + int(44 * sx), ry + int(47 * sy)), "Stock GLM-5.3-Flash", font=fonts.mono_xs, fill=INK_MUTED)
    draw.rectangle([rx + int(214 * sx), ry + int(50 * sy), rx + int(226 * sx), ry + int(59 * sy)], fill=VERMILION)
    draw.text((rx + int(234 * sx), ry + int(47 * sy)), "YardCat-1-Flash RL (v3 + v4-s6)", font=fonts.mono_xs, fill=INK)

    rows = [
        ("AIME 2024 + 2025", 63.9, 72.2, "+8.3%"),
        ("HumanEval+ Code", 88.9, 94.4, "+5.5%"),
        ("GPQA-D + MMLU-Pro", 69.4, 83.3, "+13.9%"),
        ("Effort Mode: HIGH", 79.2, 89.6, "+10.4%"),
        ("Effort Mode: LOW", 75.0, 85.4, "+10.4%"),
    ]
    bx = rx + int(24 * sx)
    bar_max = int(384 * sx)
    for idx, (lbl, s_val, f_val, delta) in enumerate(rows):
        row_y = ry + int((84 + idx * 80) * sy)
        draw.text((bx, row_y), lbl, font=fonts.mono_sm, fill=INK)
        db = draw.textbbox((0, 0), delta, font=fonts.mono_sm)
        draw.text((rx + rw - int(24 * sx) - (db[2] - db[0]), row_y), delta, font=fonts.mono_sm, fill=VERMILION)

        # Stock bar
        y1 = row_y + int(24 * sy)
        draw.rectangle([bx, y1, bx + bar_max, y1 + int(11 * sy)], fill=TRACK)
        sw = int(bar_max * (s_val / 100.0) * p_sub)
        draw.rectangle([bx, y1, bx + max(2, sw), y1 + int(11 * sy)], fill=BAR_SLATE)
        draw.text((bx + bar_max + int(12 * sx), y1 - int(2 * sy)), f"{s_val:.1f}%", font=fonts.mono_xs, fill=INK_SUBTLE)

        # YardCat bar
        y2 = row_y + int(40 * sy)
        draw.rectangle([bx, y2, bx + bar_max, y2 + int(14 * sy)], fill=TRACK)
        fw = int(bar_max * (f_val / 100.0) * p_sub)
        draw.rectangle([bx, y2, bx + max(2, fw), y2 + int(14 * sy)], fill=VERMILION)
        draw.text((bx + bar_max + int(12 * sx), y2 - int(1 * sy)), f"{f_val:.1f}%", font=fonts.mono_sm, fill=INK)

    if t < 0.25:
        img = blend_with_paper(img, ease_out_cubic(t / 0.25))
    elif t > 3.22:
        img = blend_with_paper(img, 1.0 - ease_in_out_cubic((t - 3.22) / 0.28))
    return img


def render_act_4(base: Image.Image, t: float, fonts: Fonts, showdown: dict[str, Any] | None) -> Image.Image:
    """9.5s -> 12.5s: 3-Tier GGUF Ladder & 12GB VRAM Spec (or live Colab Showdown if provided)."""
    img = base.copy()
    w, h = img.size
    sx, sy = w / 1280.0, h / 720.0
    draw = ImageDraw.Draw(img)
    p = ease_out_cubic(t / 0.95)

    if showdown:
        draw_eyebrow(draw, int(56 * sx), int(48 * sy), "FIG. 2  ·  COLAB A100 HEAD-TO-HEAD (72-TASK FRONTIER & 20-TASK UNSEEN OOD)", fonts, sy)
        draw.text((int(56 * sx), int(72 * sy)), "YardCat-1-Flash vs. Local Contenders", font=fonts.h2, fill=INK)
        draw.line([(int(56 * sx), int(124 * sy)), (w - int(56 * sx), int(124 * sy))], fill=HAIRLINE, width=1)

        models = [m for m in showdown.get("models", []) if (m.get("scores") or {}).get("overall") is not None][:6]
        draw.text((int(76 * sx), int(142 * sy)), "MODEL", font=fonts.mono_xs, fill=INK_SUBTLE)
        draw.text((int(440 * sx), int(142 * sy)), "72-TASK FRONTIER", font=fonts.mono_xs, fill=INK_SUBTLE)
        draw.text((int(850 * sx), int(142 * sy)), "20-TASK UNSEEN OOD", font=fonts.mono_xs, fill=INK_SUBTLE)

        for idx, m in enumerate(models):
            ry = int((168 + idx * 78) * sy)
            is_hl = bool(m.get("highlight"))
            sc = m.get("scores") or {}
            ov = float(sc["overall"])
            ood = sc.get("ood_general_work_acc", m.get("ood_general_work_acc"))

            draw.rectangle([int(56 * sx), ry, w - int(56 * sx), ry + int(68 * sy)], fill=CARD_HL if is_hl else CARD, outline=HAIRLINE, width=1)
            if is_hl:
                draw.rectangle([int(56 * sx), ry, int(60 * sx), ry + int(68 * sy)], fill=VERMILION)
            draw.text((int(76 * sx), ry + int(12 * sy)), m["name"], font=fonts.body_b, fill=INK)
            draw.text((int(76 * sx), ry + int(39 * sy)), m.get("subtitle", ""), font=fonts.mono_xs, fill=INK_SUBTLE)

            # Bar 1: Frontier
            b1x, bw = int(440 * sx), int(300 * sx)
            draw.rectangle([b1x, ry + int(24 * sy), b1x + bw, ry + int(42 * sy)], fill=TRACK)
            draw.rectangle([b1x, ry + int(24 * sy), b1x + max(3, int(bw * (ov / 100.0) * p)), ry + int(42 * sy)], fill=VERMILION if is_hl else BAR_SLATE)
            draw.text((b1x + bw + int(12 * sx), ry + int(22 * sy)), f"{ov * p:.1f}%", font=fonts.mono_md, fill=VERMILION if is_hl else INK)

            # Bar 2: OOD
            b2x = int(850 * sx)
            draw.rectangle([b2x, ry + int(24 * sy), b2x + bw, ry + int(42 * sy)], fill=TRACK)
            if ood is not None:
                ood_f = float(ood)
                draw.rectangle([b2x, ry + int(24 * sy), b2x + max(3, int(bw * (ood_f / 100.0) * p)), ry + int(42 * sy)], fill=VERMILION if is_hl else BAR_SLATE)
                draw.text((b2x + bw + int(12 * sx), ry + int(22 * sy)), f"{ood_f * p:.1f}%", font=fonts.mono_md, fill=VERMILION if is_hl else INK)
            else:
                draw.text((b2x + int(12 * sx), ry + int(24 * sy)), "—", font=fonts.mono_sm, fill=INK_SUBTLE)
    else:
        draw_eyebrow(draw, int(56 * sx), int(48 * sy), "HARDWARE ARCHITECTURE  ·  ALL-IN-ONE 3-TIER GGUF FAMILY", fonts, sy)
        draw.text((int(56 * sx), int(72 * sy)), "Native 320.6B MoE on 12 GB VRAM + 16 GB RAM", font=fonts.h2, fill=INK)
        draw.line([(int(56 * sx), int(124 * sy)), (w - int(56 * sx), int(124 * sy))], fill=HAIRLINE, width=1)

        # Top 4-column hardware telemetry strip
        metrics = [
            ("12 GB+", "MINIMUM VRAM", "8.9B non-routed + KV fit in GPU", True),
            ("16 GB+", "SYSTEM RAM", "Direct-I/O MoE cache (no thrash)", False),
            ("128K", "CONTEXT WINDOW", "~0.75 GB KV @ q8_0 (KDA+DSA)", False),
            ("0 B/s", "POCKET DISK I/O", "Runs off USB 2.0 / spinning HDD", True),
        ]
        mw = int(277 * sx)
        mgap = int(20 * sx)
        my = int(146 * sy)
        mh = int(134 * sy)
        for idx, (val, lbl, sub, hl) in enumerate(metrics):
            mx = int(56 * sx) + idx * (mw + mgap)
            draw.rectangle([mx, my, mx + mw, my + mh], fill=CARD, outline=HAIRLINE, width=1)
            if hl:
                draw.rectangle([mx, my, mx + mw, my + int(3 * sy)], fill=VERMILION)
            draw.text((mx + int(18 * sx), my + int(18 * sy)), lbl, font=fonts.mono_xs, fill=INK_SUBTLE)
            draw.text((mx + int(18 * sx), my + int(42 * sy)), val, font=fonts.mono_hero, fill=VERMILION if hl else INK)
            draw.text((mx + int(18 * sx), my + int(102 * sy)), sub, font=fonts.mono_xs, fill=INK_MUTED)

        # Bottom 3-tier GGUF architectural ladder (clean explicit 2-line breaks — zero mid-word wraps)
        tiers = [
            (
                "TIER 01  ·  UNPRUNED",
                "288E-Full",
                "73–93 GB  ·  288 Experts",
                ("Full native GLM-5.3-Flash weights", "+ unified RL soup LoRA baked in."),
                ("Best for NVMe Direct-I/O &", "32–128 GB RAM workstations."),
                False,
            ),
            (
                "TIER 02  ·  NVME SWEET SPOT",
                "152E / 144E-Balanced",
                "~47 GB  ·  Pruned + Healed",
                ("HOPE expert pruning + QLoRA", "healing + unified RL soup."),
                ("High cache hit rate on", "12 GB VRAM + 16 GB RAM."),
                False,
            ),
            (
                "TIER 03  ·  UNIVERSAL RESIDENT",
                "72E-Pocket",
                "~21 GB  ·  72 Experts (IQ1_KT)",
                ("100% RAM+VRAM resident with", "ZERO decode disk reads."),
                ("Works smoothly even from", "USB 2.0 / spinning HDD."),
                True,
            ),
        ]
        tw = int(376 * sx)
        tgap = int(20 * sx)
        ty = int(306 * sy + (1.0 - p) * 18 * sy)
        th = int(340 * sy)
        for idx, (tag, name, spec, (d1, d2), (n1, n2), hl) in enumerate(tiers):
            tx = int(56 * sx) + idx * (tw + tgap)
            draw.rectangle([tx, ty, tx + tw, ty + th], fill=CARD_HL if hl else CARD, outline=VERMILION if hl else HAIRLINE, width=2 if hl else 1)
            if hl:
                draw.rectangle([tx, ty, tx + tw, ty + int(4 * sy)], fill=VERMILION)
            draw.text((tx + int(22 * sx), ty + int(24 * sy)), tag, font=fonts.mono_xs, fill=VERMILION if hl else INK_SUBTLE)
            draw.text((tx + int(22 * sx), ty + int(56 * sy)), name, font=fonts.h2_sm, fill=INK)
            draw.text((tx + int(22 * sx), ty + int(98 * sy)), spec, font=fonts.mono_md, fill=VERMILION if hl else INK_MUTED)
            draw.line([(tx + int(22 * sx), ty + int(136 * sy)), (tx + tw - int(22 * sx), ty + int(136 * sy))], fill=GRID_SOFT, width=1)

            draw.text((tx + int(22 * sx), ty + int(158 * sy)), d1, font=fonts.small, fill=INK)
            draw.text((tx + int(22 * sx), ty + int(184 * sy)), d2, font=fonts.small, fill=INK)

            draw.rectangle([tx + int(22 * sx), ty + int(250 * sy), tx + tw - int(22 * sx), ty + int(312 * sy)], fill=CARD_TINT, outline=GRID_SOFT, width=1)
            draw.text((tx + int(34 * sx), ty + int(265 * sy)), n1, font=fonts.mono_xs, fill=INK if hl else INK_MUTED)
            draw.text((tx + int(34 * sx), ty + int(286 * sy)), n2, font=fonts.mono_xs, fill=VERMILION if hl else INK_MUTED)

    if t < 0.25:
        img = blend_with_paper(img, ease_out_cubic(t / 0.25))
    elif t > 2.72:
        img = blend_with_paper(img, 1.0 - ease_in_out_cubic((t - 2.72) / 0.28))
    return img


def render_act_5(base: Image.Image, icon: Image.Image, t: float, fonts: Fonts) -> Image.Image:
    """12.5s -> 15.0s: Approved yardcat-icon.jpg + Clean Repo/HF End Card."""
    img = base.copy()
    w, h = img.size
    sx, sy = w / 1280.0, h / 720.0
    p = ease_out_cubic(t / 0.65)

    # Approved Nano Banana icon framed cleanly on paper
    icon_sz = int(round(196 * sy * lerp(0.94, 1.0, p)))
    icon_resized = icon.resize((icon_sz, icon_sz), Image.Resampling.LANCZOS)
    ix = (w - icon_sz) // 2
    iy = int(112 * sy)
    img.paste(icon_resized, (ix, iy))

    draw = ImageDraw.Draw(img)
    draw.rectangle([ix, iy, ix + icon_sz, iy + icon_sz], outline=HAIRLINE, width=1)

    title = "YardCat-1-Flash"
    tb0 = draw.textbbox((0, 0), title, font=fonts.h1)
    tx = (w - (tb0[2] - tb0[0])) / 2
    ty = int(334 * sy)
    draw.text((tx, ty), title, font=fonts.h1, fill=INK)
    tb = draw.textbbox((tx, ty), title, font=fonts.h1)
    sq = max(8, int(round(10 * sy)))
    draw.rectangle([tb[2] + int(6 * sx), tb[3] - sq - int(2 * sy), tb[2] + int(6 * sx) + sq, tb[3] - int(2 * sy)], fill=VERMILION)

    sub = "Think Less. Think Smarter. Run Anywhere."
    sb = draw.textbbox((0, 0), sub, font=fonts.body)
    draw.text(((w - (sb[2] - sb[0])) / 2, int(406 * sy)), sub, font=fonts.body, fill=INK_MUTED)

    draw.line([(int(320 * sx), int(456 * sy)), (w - int(320 * sx), int(456 * sy))], fill=HAIRLINE, width=1)

    gh = "github.com/YoMosa2009/yardcat-1"
    gb = draw.textbbox((0, 0), gh, font=fonts.mono_md)
    draw.text(((w - (gb[2] - gb[0])) / 2, int(478 * sy)), gh, font=fonts.mono_md, fill=INK)

    hf = "huggingface.co/MalxTech/YardCat-1-Flash-GGUF"
    hb = draw.textbbox((0, 0), hf, font=fonts.mono_md)
    draw.text(((w - (hb[2] - hb[0])) / 2, int(510 * sy)), hf, font=fonts.mono_md, fill=VERMILION)

    lic = "Open Weights (MIT)  ·  Open Source Code & Tooling (Apache-2.0)  ·  YardCat AI"
    lb = draw.textbbox((0, 0), lic, font=fonts.mono_xs)
    draw.text(((w - (lb[2] - lb[0])) / 2, int(564 * sy)), lic, font=fonts.mono_xs, fill=INK_SUBTLE)

    if t < 0.28:
        img = blend_with_paper(img, ease_out_cubic(t / 0.28))
    return img


def render_frame(
    base: Image.Image,
    wordmark: Image.Image,
    icon: Image.Image,
    t_sec: float,
    duration: float,
    fonts: Fonts,
    showdown: dict[str, Any] | None,
) -> Image.Image:
    if t_sec < 3.0:
        frame = render_act_1(wordmark, base.size[0], base.size[1], t_sec)
        # Subtle razor-thin progress line only on Act 1 so wordmark stays completely pure
        draw = ImageDraw.Draw(frame)
        bh = max(3, int(round(3 * base.size[1] / 720.0)))
        draw.rectangle([0, base.size[1] - bh, int(base.size[0] * clamp(t_sec / duration)), base.size[1]], fill=VERMILION)
        return frame
    if t_sec < 6.0:
        frame = render_act_2(base, t_sec - 3.0, fonts)
    elif t_sec < 9.5:
        frame = render_act_3(base, t_sec - 6.0, fonts)
    elif t_sec < 12.5:
        frame = render_act_4(base, t_sec - 9.5, fonts, showdown)
    else:
        frame = render_act_5(base, icon, t_sec - 12.5, fonts)

    draw = ImageDraw.Draw(frame)
    draw_footer_bar(draw, frame.size[0], frame.size[1], t_sec / duration, fonts)
    return frame


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--wordmark", type=Path, default=root / "assets" / "yardcat-wordmark.jpg")
    p.add_argument("--icon", type=Path, default=root / "assets" / "yardcat-icon.jpg")
    p.add_argument("--showdown-json", type=Path, default=None, help="Optional Colab benchmark_showdown.json")
    p.add_argument("--out-mp4", type=Path, default=root / "video" / "yardcat-1-flash-launch-preview.mp4")
    p.add_argument("--out-gif", type=Path, default=root / "video" / "yardcat-1-flash-launch-preview.gif")
    p.add_argument("--save-keyframes", type=Path, default=None)
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    if not args.wordmark.exists():
        raise FileNotFoundError(f"Approved wordmark asset not found: {args.wordmark}")
    if not args.icon.exists():
        raise FileNotFoundError(f"Approved icon asset not found: {args.icon}")

    wordmark = Image.open(args.wordmark).convert("RGB")
    icon = Image.open(args.icon).convert("RGB")
    showdown = load_valid_showdown(args.showdown_json)
    fonts = Fonts(scale=args.height / 720.0)
    base = make_editorial_paper(args.width, args.height)

    total_frames = int(round(args.duration * args.fps))
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{args.width}x{args.height}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(args.out_mp4),
    ]

    keyframe_secs = {
        1.5: "act1_wordmark.png",
        4.6: "act2_title.png",
        8.2: "act3_rl_fig1.png",
        11.2: "act4_tiers_hw.png",
        14.0: "act5_endcard.png",
    }
    keyframe_indices = {int(round(sec * args.fps)): name for sec, name in keyframe_secs.items()}
    if args.save_keyframes:
        args.save_keyframes.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Rendering {total_frames} frames ({args.width}x{args.height} @ {args.fps}fps) -> {args.out_mp4}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(total_frames):
            t_sec = i / args.fps
            frame = render_frame(base, wordmark, icon, t_sec, args.duration, fonts, showdown)
            if args.save_keyframes and i in keyframe_indices:
                frame.save(args.save_keyframes / keyframe_indices[i])
            proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (code {ret}):\n{stderr}")

    print(f"[OK] Rendered MP4: {args.out_mp4} ({args.out_mp4.stat().st_size / 1024:.1f} KiB)")

    if not args.no_gif:
        gif_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(args.out_mp4),
            "-vf",
            "fps=12,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
            "-loop",
            "0",
            str(args.out_gif),
        ]
        subprocess.run(gif_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[OK] Rendered GIF: {args.out_gif} ({args.out_gif.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
