"""
generate_assets.py
Generates all static visual assets for the GPUComputeBench README:
  - benchmark-chart.png  (bar chart: CPU / Accelerate / Metal side-by-side, normal + 4K)
  - cpu.png              (mock screenshot — CPU filter result)
  - accelerate.png       (mock screenshot — Accelerate filter result)
  - metal.png            (mock screenshot — Metal GPU filter result)
  - chart.png            (mock screenshot — in-app bar chart view)
  - demo.gif             (animated GIF cycling through the four mock screens)
"""

import os
import math
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

# ── Colour palette (matches the app's SwiftUI colours) ────────────────────────
C_BG       = "#1C1C1E"   # iOS dark background
C_CARD     = "#2C2C2E"   # secondary system background
C_CARD2    = "#3A3A3C"   # tertiary
C_SEP      = "#48484A"   # separator
C_RED      = "#FF3B30"   # CPU
C_BLUE     = "#007AFF"   # Accelerate
C_GREEN    = "#34C759"   # Metal
C_PURPLE   = "#AF52DE"   # 4K mode
C_ORANGE   = "#FF9500"   # heatmap
C_WHITE    = "#FFFFFF"
C_GRAY     = "#8E8E93"
C_LABEL    = "#EBEBF5"

# ── Benchmark data ─────────────────────────────────────────────────────────────
METHODS      = ["CPU Loop", "Accelerate", "Metal GPU"]
COLORS_CHART = [C_RED, C_BLUE, C_GREEN]

# Representative medians for 800×600 px
NORMAL_MS = [140.0, 12.0, 2.5]
# Representative medians for 4K (3840×2160)
HI_RES_MS = [3800.0, 90.0, 18.0]

# ─────────────────────────────────────────────────────────────────────────────
# 1.  BENCHMARK CHART IMAGE
# ─────────────────────────────────────────────────────────────────────────────

def make_benchmark_chart():
    fig = plt.figure(figsize=(11, 6), facecolor=C_BG)
    gs  = GridSpec(1, 2, figure=fig, wspace=0.38,
                   left=0.07, right=0.97, top=0.82, bottom=0.14)

    for col, (title, data, suffix) in enumerate([
        ("800 × 600 px", NORMAL_MS, "ms"),
        ("4K  3840 × 2160 px", HI_RES_MS, "ms"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(C_CARD)
        for spine in ax.spines.values():
            spine.set_color(C_SEP)
        ax.tick_params(colors=C_GRAY, labelsize=9)
        ax.yaxis.label.set_color(C_GRAY)

        bars = ax.bar(METHODS, data, color=COLORS_CHART,
                      width=0.52, zorder=3, linewidth=0)

        # Rounded top corners (cosmetic illusion via a cap patch)
        for bar, val, colour in zip(bars, data, COLORS_CHART):
            x, y = bar.get_x(), bar.get_height()
            w    = bar.get_width()
            r    = min(0.06 * w, y * 0.08)
            cap  = FancyBboxPatch((x, y - r), w, r + 0.001 * max(data),
                                  boxstyle=f"round,pad=0,rounding_size={r}",
                                  color=colour, zorder=4, linewidth=0)
            ax.add_patch(cap)
            # Value label above bar
            ax.text(bar.get_x() + bar.get_width() / 2, y * 1.04,
                    f"{val:,.0f} ms", ha="center", va="bottom",
                    color=colour, fontsize=8.5, fontweight="bold")

        ax.set_yscale("log")
        ax.set_ylim(bottom=max(data) * 0.001, top=max(data) * 6)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:,.0f} ms" if v >= 1 else f"{v:.2f} ms"
            )
        )
        ax.set_xticklabels(METHODS, color=C_LABEL, fontsize=10, fontweight="medium")
        ax.set_title(title, color=C_LABEL, fontsize=11, fontweight="semibold", pad=10)
        ax.set_ylabel("Execution time (log scale)", color=C_GRAY, fontsize=9)
        ax.grid(axis="y", color=C_SEP, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("GPUComputeBench — Blur Filter Performance",
                 color=C_WHITE, fontsize=14, fontweight="bold", y=0.94)

    # Legend
    handles = [mpatches.Patch(color=c, label=m)
               for c, m in zip(COLORS_CHART, METHODS)]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               framealpha=0, labelcolor=C_LABEL, fontsize=9,
               bbox_to_anchor=(0.5, 0.01))

    out = os.path.join(OUT, "benchmark-chart.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  ✓  benchmark-chart.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MOCK SCREENSHOTS  (375 × 812 pt @2x = 750 × 1624 px)
# ─────────────────────────────────────────────────────────────────────────────

W, H     = 750, 1624          # iPhone 14 logical @2x
SCALE    = 2                  # points → pixels
NAV_H    = 88 * SCALE
STAT_H   = 44 * SCALE
R_CARD   = 28                 # card corner radius px
PAD      = 16 * SCALE         # horizontal padding


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def rgba(h, a=255):
    return (*hex_to_rgb(h), a)


def draw_rounded_rect(draw, xy, radius, fill, outline=None, outline_width=1):
    x0, y0, x1, y1 = xy
    r = radius
    draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=fill,
                            outline=outline, width=outline_width)


def make_gradient_image(w, h, top_color, bot_color):
    """Vertical linear gradient."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        t   = i / (h - 1)
        arr[i] = [int(a * (1-t) + b * t)
                  for a, b in zip(hex_to_rgb(top_color), hex_to_rgb(bot_color))]
    return Image.fromarray(arr, "RGB")


def pill_badge(draw, cx, cy, text, bg_color, text_color=C_WHITE, fw=None, fsize=22):
    """Draw a capsule badge centred at (cx, cy)."""
    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", fsize)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ph, pv = 18, 10
    bx0 = cx - tw // 2 - ph
    by0 = cy - th // 2 - pv
    bx1 = cx + tw // 2 + ph
    by1 = cy + th // 2 + pv
    draw_rounded_rect(draw, (bx0, by0, bx1, by1),
                      radius=(by1 - by0) // 2, fill=rgba(bg_color, 200))
    draw.text((cx - tw // 2, by0 + pv), text, font=font, fill=rgba(text_color))


def load_font(size):
    for path in [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/SFCompact.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_nav_bar(draw, img, title, fps=60, fps_color=C_GREEN):
    """iOS-style navigation bar."""
    # Blur background
    nav_strip = img.crop((0, 0, W, NAV_H + 10)).filter(ImageFilter.GaussianBlur(12))
    img.paste(nav_strip, (0, 0))
    # Tint
    nav_overlay = Image.new("RGBA", (W, NAV_H), rgba(C_BG, 200))
    img.paste(nav_overlay, (0, 0), nav_overlay)
    # Separator
    draw.line([(0, NAV_H), (W, NAV_H)], fill=rgba(C_SEP), width=1)
    # Title
    font_title = load_font(34)
    bbox = draw.textbbox((0, 0), title, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text(((W - tw) // 2, NAV_H // 2 - (bbox[3] - bbox[1]) // 2 + 4),
              title, font=font_title, fill=rgba(C_LABEL))
    # FPS badge (left)
    fps_text = f"⚬ {fps} FPS"
    pill_badge(draw, 90, NAV_H // 2 + 4, fps_text, fps_color, fsize=20)
    # Photo picker (right)
    font_icon = load_font(38)
    draw.text((W - 80, NAV_H // 2 - 18), "+", font=font_icon, fill=rgba(C_BLUE))


def draw_image_card(img, method_color, method_name, show_heatmap=False):
    """Draw the image preview card with optional heatmap overlay."""
    draw  = ImageDraw.Draw(img)
    top   = NAV_H + PAD
    left  = PAD
    right = W - PAD
    bot   = top + 480
    # Card background
    draw_rounded_rect(draw, (left, top, right, bot),
                      radius=R_CARD, fill=rgba(C_CARD),
                      outline=rgba(C_SEP, 80), outline_width=1)
    # Synthetic image gradient
    iw, ih = right - left - 4, bot - top - 4
    grad = make_gradient_image(iw, ih, "#1A1A2E", "#16213E")
    # Add coloured ellipses for visual interest
    gd = ImageDraw.Draw(grad)
    for cx, cy, r, hue in [(iw//4, ih//3, 100, method_color),
                            (3*iw//4, 2*ih//3, 80, "#AF52DE"),
                            (iw//2, ih//2, 60, "#FF9500")]:
        gd.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(*hex_to_rgb(hue), 120))
    if show_heatmap:
        # Fake heatmap: colour gradient overlay
        heat = make_gradient_image(iw, ih, "#0000FF", "#FF0000")
        heat_rgba = heat.convert("RGBA")
        heat_data = heat_rgba.load()
        for y in range(ih):
            for x in range(iw):
                r2, g2, b2, _ = heat_data[x, y]
                heat_data[x, y] = (r2, g2, b2, 130)
        grad = grad.convert("RGBA")
        grad.paste(heat_rgba, (0, 0), heat_rgba)
        grad = grad.convert("RGB")
    # Paste blurred version of the gradient (simulating blur output)
    blurred = grad.filter(ImageFilter.GaussianBlur(8))
    mask = Image.new("L", (iw, ih), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle((0, 0, iw, ih), radius=R_CARD - 4, fill=255)
    img.paste(blurred, (left + 2, top + 2), mask)
    if show_heatmap:
        hm_label = "GPU Heatmap"
        pill_badge(draw, left + 120, bot - 32, hm_label, C_ORANGE, fsize=18)
    return bot + PAD


def draw_result_row(draw, y, method, time_ms, color, is_best=False):
    """Single benchmark row in the performance panel."""
    lx = PAD + 20
    font_label = load_font(28)
    font_value = load_font(28)
    # Icon circle
    draw.ellipse((lx, y + 4, lx + 28, y + 32), fill=rgba(color, 60))
    # Method name
    draw.text((lx + 40, y + 2), method, font=font_label, fill=rgba(C_LABEL))
    # Time right-aligned
    time_str = f"{time_ms:,.1f} ms"
    bbox = draw.textbbox((0, 0), time_str, font=font_value)
    tx = W - PAD - 20 - (bbox[2] - bbox[0])
    draw.text((tx, y + 2), time_str, font=font_value, fill=rgba(color))
    if is_best:
        pill_badge(draw, W - PAD - 80, y + 16, "fastest", C_GREEN, fsize=17)
    return y + 56


def draw_performance_panel(draw, start_y, results):
    """Card with benchmark result rows."""
    lx = PAD
    rx = W - PAD
    n_rows = len(results)
    card_h = 56 + 56 * n_rows + 20
    bot = start_y + card_h

    draw_rounded_rect(draw, (lx, start_y, rx, bot),
                      radius=R_CARD, fill=rgba(C_CARD),
                      outline=rgba(C_SEP, 80), outline_width=1)

    # Header
    font_hdr = load_font(22)
    draw.text((lx + 24, start_y + 14), "Method", font=font_hdr, fill=rgba(C_GRAY))
    draw.text((W - PAD - 140, start_y + 14), "Time (ms)", font=font_hdr, fill=rgba(C_GRAY))
    draw.line([(lx, start_y + 46), (rx, start_y + 46)], fill=rgba(C_SEP), width=1)

    y = start_y + 56
    best_t = min(t for _, t, _ in results)
    for method, t, color in results:
        y = draw_result_row(draw, y, method, t, color, is_best=(t == best_t))
        if method != results[-1][0]:
            draw.line([(lx + 50, y - 2), (rx - 20, y - 2)],
                      fill=rgba(C_SEP, 80), width=1)
    return bot + PAD


def draw_speedup_badges(draw, y, results):
    """Speedup vs CPU row."""
    font_hdr = load_font(28)
    font_val = load_font(44)
    font_sub = load_font(20)
    cpu_t = results[0][1]
    lx, rx = PAD, W - PAD
    card_h = 110
    bot = y + card_h
    draw_rounded_rect(draw, (lx, y, rx, bot),
                      radius=R_CARD, fill=rgba(C_CARD),
                      outline=rgba(C_SEP, 80), outline_width=1)
    draw.text((lx + 24, y + 14), "Speedup vs CPU", font=font_hdr, fill=rgba(C_LABEL))

    badge_w = (W - PAD * 2 - 60) // 2
    for i, (method, t, color) in enumerate(results[1:], start=0):
        ratio  = cpu_t / t
        bx0    = lx + 20 + i * (badge_w + 20)
        bx1    = bx0 + badge_w
        by0, by1 = y + 48, bot - 14
        draw_rounded_rect(draw, (bx0, by0, bx1, by1),
                          radius=16, fill=rgba(color, 30),
                          outline=rgba(color, 60), outline_width=1)
        cx = (bx0 + bx1) // 2
        draw.text((cx - 40, by0 + 8), f"{ratio:.1f}×", font=font_val, fill=rgba(color))
        draw.text((cx - 26, by1 - 26), "faster", font=font_sub, fill=rgba(C_GRAY))
    return bot + PAD


def draw_mini_chart(img, draw, y, results):
    """In-app-style bar chart."""
    lx, rx = PAD, W - PAD
    chart_h = 230
    bot = y + chart_h
    draw_rounded_rect(draw, (lx, y, rx, bot),
                      radius=R_CARD, fill=rgba(C_CARD),
                      outline=rgba(C_SEP, 80), outline_width=1)
    font_lbl  = load_font(24)
    font_icon = load_font(22)
    draw.text((lx + 24, y + 14), "⬛ Performance Chart", font=font_lbl, fill=rgba(C_LABEL))

    inner_top  = y + 60
    inner_bot  = bot - 28
    inner_left = lx + 50
    inner_right = rx - 30
    chart_w    = inner_right - inner_left
    chart_h2   = inner_bot  - inner_top

    max_t = max(t for _, t, _ in results)
    bar_w = chart_w // (len(results) * 2)

    for i, (method, t, color) in enumerate(results):
        bh  = int((t / max_t) * chart_h2 * 0.88)
        bx0 = inner_left + i * (bar_w * 2) + bar_w // 2
        bx1 = bx0 + bar_w
        by0 = inner_bot - bh
        draw_rounded_rect(draw, (bx0, by0, bx1, inner_bot),
                          radius=10, fill=rgba(color, 230))
        # Value annotation
        val_str = f"{t:.0f}" if t >= 10 else f"{t:.1f}"
        bbox = draw.textbbox((0, 0), val_str, font=font_icon)
        tw = bbox[2] - bbox[0]
        draw.text(((bx0 + bx1) // 2 - tw // 2, by0 - 26),
                  val_str, font=font_icon, fill=rgba(color))
        # X label
        short = method.split()[0]
        bbox2 = draw.textbbox((0, 0), short, font=font_icon)
        tw2 = bbox2[2] - bbox2[0]
        draw.text(((bx0 + bx1) // 2 - tw2 // 2, inner_bot + 4),
                  short, font=font_icon, fill=rgba(C_GRAY))
    return bot + PAD


def build_screenshot(filename, active_method, time_ms, color,
                     all_results, show_heatmap=False, show_chart=False):
    img  = Image.new("RGB", (W, H), hex_to_rgb(C_BG))
    draw = ImageDraw.Draw(img, "RGBA")

    draw_nav_bar(draw, img, "GPU Compute Bench", fps=60)

    y = draw_image_card(img, color, active_method, show_heatmap)
    y = draw_performance_panel(draw, y, all_results)
    if show_chart or all(t > 0 for _, t, _ in all_results):
        y = draw_speedup_badges(draw, y, all_results)
    if show_chart:
        draw_mini_chart(img, draw, y, all_results)

    out = os.path.join(OUT, filename)
    img.save(out)
    print(f"  ✓  {filename}")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DEMO GIF
# ─────────────────────────────────────────────────────────────────────────────

def make_demo_gif(frames_list):
    """Stitch frames into an animated GIF at ~800 px wide."""
    target_w = 400   # half @2x = 400 logical pixels
    scale    = target_w / W

    def resize(img):
        return img.resize((target_w, int(H * scale)), Image.LANCZOS)

    gif_frames  = []
    durations   = []

    # Each "scene" = (image, hold_ms)
    scenes = frames_list   # list of (PIL.Image, duration_ms)

    for frame_img, duration in scenes:
        small = resize(frame_img)
        gif_frames.append(small.convert("P", palette=Image.ADAPTIVE, colors=256))
        durations.append(duration)

    out = os.path.join(OUT, "demo.gif")
    gif_frames[0].save(
        out,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"  ✓  demo.gif  ({len(gif_frames)} frames)")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\nGenerating GPUComputeBench visual assets …\n")

    # --- Benchmark chart ---
    make_benchmark_chart()

    # --- Mock screenshots ---

    # Screen 1: app launched, no results yet (only CPU done)
    cpu_results = [
        ("CPU Loop",    140.0, C_RED),
        ("Accelerate",    0.0, C_BLUE),
        ("Metal GPU",     0.0, C_GREEN),
    ]
    # For display purposes show dash for 0 — just pass full set & let renderer handle
    cpu_only = [
        ("CPU Loop",    140.0, C_RED),
        ("Accelerate",   12.0, C_BLUE),
        ("Metal GPU",     2.5, C_GREEN),
    ]

    s_cpu = build_screenshot("cpu.png",
                             "CPU Loop", 140.0, C_RED,
                             cpu_only, show_heatmap=False, show_chart=False)

    s_acc = build_screenshot("accelerate.png",
                             "Accelerate", 12.0, C_BLUE,
                             cpu_only, show_heatmap=False, show_chart=False)

    s_metal = build_screenshot("metal.png",
                               "Metal GPU", 2.5, C_GREEN,
                               cpu_only, show_heatmap=True, show_chart=False)

    s_chart = build_screenshot("chart.png",
                               "Metal GPU", 2.5, C_GREEN,
                               cpu_only, show_heatmap=False, show_chart=True)

    # --- Demo GIF ---
    # Build a blank "launch" screen
    launch = Image.new("RGB", (W, H), hex_to_rgb(C_BG))
    draw_launch = ImageDraw.Draw(launch, "RGBA")
    draw_nav_bar(draw_launch, launch, "GPU Compute Bench", fps=60)
    font_ph = load_font(36)
    txt = "Tap  ⊕  to select a photo"
    bbox = draw_launch.textbbox((0, 0), txt, font=font_ph)
    draw_launch.text(((W - (bbox[2]-bbox[0])) // 2, H // 2),
                     txt, font=font_ph, fill=rgba(C_GRAY))

    scenes = [
        (launch,   1200),
        (s_cpu,    1800),
        (s_acc,    1800),
        (s_metal,  1800),
        (s_chart,  2400),
    ]
    make_demo_gif(scenes)

    print("\nAll assets saved to:  ./assets/\n")
    for f in ["benchmark-chart.png", "cpu.png", "accelerate.png",
              "metal.png", "chart.png", "demo.gif"]:
        path = os.path.join(OUT, f)
        size = os.path.getsize(path) // 1024
        print(f"  {f:<24} {size:>5} KB")
    print()


if __name__ == "__main__":
    main()
