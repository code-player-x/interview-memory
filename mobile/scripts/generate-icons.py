"""Generate crisp Android launcher icons and monochrome notification icons for 面试八股文.

Uses supersampled cubic Bezier geometry with Pillow LANCZOS downscaling so edges stay
razor-sharp across every Android mipmap and drawable density without relying on OS fonts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

Point = Tuple[float, float]

BRAND_TEAL = (23, 105, 95)        # #17695f
BRAND_TEAL_LIGHT = (31, 128, 116)  # #1f8074 subtle top glow
BRAND_TEAL_DARK = (16, 78, 70)     # #104e46 subtle bottom depth
WARM_IVORY = (247, 245, 240, 255)  # #f7f5f0 primary foreground
PURE_WHITE = (255, 255, 255, 255)
BOOK_ACCENT = (224, 215, 198, 225) # warm parchment secondary accent
SHADOW_COLOR = (8, 43, 39, 85)

MIPMAP_DENSITIES = {
    "mdpi": (48, 108),
    "hdpi": (72, 162),
    "xhdpi": (96, 216),
    "xxhdpi": (144, 324),
    "xxxhdpi": (192, 432),
}

NOTIFICATION_DENSITIES = {
    "drawable": 96,
    "drawable-mdpi": 24,
    "drawable-hdpi": 36,
    "drawable-xhdpi": 48,
    "drawable-xxhdpi": 72,
    "drawable-xxxhdpi": 96,
}


def cubic_bezier(p0: Point, p1: Point, p2: Point, p3: Point, steps: int = 48) -> List[Point]:
    pts: List[Point] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (
            (mt ** 3) * p0[0]
            + 3 * (mt ** 2) * t * p1[0]
            + 3 * mt * (t ** 2) * p2[0]
            + (t ** 3) * p3[0]
        )
        y = (
            (mt ** 3) * p0[1]
            + 3 * (mt ** 2) * t * p1[1]
            + 3 * mt * (t ** 2) * p2[1]
            + (t ** 3) * p3[1]
        )
        pts.append((x, y))
    return pts


def offset_ribbon(
    centerline: Sequence[Point],
    widths: Sequence[float],
) -> List[Point]:
    """Convert a centerline + half-width profile into a smooth closed polygon."""
    n = len(centerline)
    left_pts: List[Point] = []
    right_pts: List[Point] = []
    for i in range(n):
        if i == 0:
            dx = centerline[1][0] - centerline[0][0]
            dy = centerline[1][1] - centerline[0][1]
        elif i == n - 1:
            dx = centerline[n - 1][0] - centerline[n - 2][0]
            dy = centerline[n - 1][1] - centerline[n - 2][1]
        else:
            dx = centerline[i + 1][0] - centerline[i - 1][0]
            dy = centerline[i + 1][1] - centerline[i - 1][1]
        length = math.hypot(dx, dy) or 1.0
        nx = -dy / length
        ny = dx / length
        w = widths[i]
        cx, cy = centerline[i]
        left_pts.append((cx + nx * w, cy + ny * w))
        right_pts.append((cx - nx * w, cy - ny * w))
    return left_pts + list(reversed(right_pts))


def draw_rounded_cap(draw: ImageDraw.ImageDraw, center: Point, radius: float, fill: Tuple[int, int, int, int]) -> None:
    cx, cy = center
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=fill)


def draw_emblem_layer(
    size: int = 1080,
    scale: float = 1.0,
    monochrome: bool = False,
    with_shadow: bool = True,
) -> Image.Image:
    """Render the geometric '八' + open-book emblem on a transparent canvas.

    Coordinates are designed in a 1080x1080 adaptive viewport where the safe zone is
    centered at (540, 540) with diameter 660px (radius 330px).
    """
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    def pt(x: float, y: float) -> Point:
        # Transform from canonical 1080 space around (540, 540)
        cx = 540.0 + (x - 540.0) * scale
        cy = 540.0 + (y - 540.0) * scale
        ratio = size / 1080.0
        return (cx * ratio, cy * ratio)

    def sc(v: float) -> float:
        return v * scale * (size / 1080.0)

    primary = PURE_WHITE if monochrome else WARM_IVORY
    accent = PURE_WHITE if monochrome else BOOK_ACCENT

    def paint_shapes(draw: ImageDraw.ImageDraw, color_primary, color_accent, dx: float = 0.0, dy: float = 0.0) -> None:
        def shift(points: Iterable[Point]) -> List[Point]:
            return [(px + dx, py + dy) for px, py in points]

        stroke_boost = 1.16 if monochrome else 1.0

        # 1. Refined calligraphic-geometric "八" character (upper-center focal mark)
        # Left stroke (撇): graceful curve from upper-mid-left sweeping down-left
        left_curve = cubic_bezier(
            pt(460, 316),
            pt(442, 412),
            pt(398, 496),
            pt(324, 560),
            steps=56,
        )
        left_widths = []
        for i in range(len(left_curve)):
            t = i / (len(left_curve) - 1)
            # Tapered start, bold body, crisp sweeping terminal
            w = sc((32.0 + 9.0 * math.sin(t * math.pi) - 5.0 * t) * stroke_boost)
            left_widths.append(w)
        left_poly = shift(offset_ribbon(left_curve, left_widths))
        draw.polygon(left_poly, fill=color_primary)
        draw_rounded_cap(draw, (left_curve[0][0] + dx, left_curve[0][1] + dy), left_widths[0], color_primary)
        draw_rounded_cap(draw, (left_curve[-1][0] + dx, left_curve[-1][1] + dy), left_widths[-1], color_primary)

        # Right stroke (捺): starts slightly higher/inward, sweeps firmly down-right
        right_curve = cubic_bezier(
            pt(586, 286),
            pt(610, 400),
            pt(662, 494),
            pt(752, 560),
            steps=56,
        )
        right_widths = []
        for i in range(len(right_curve)):
            t = i / (len(right_curve) - 1)
            # Balanced scholarly foot with subtle flare toward lower-right
            w = sc((29.0 + 12.0 * (t ** 0.75)) * stroke_boost)
            right_widths.append(w)
        right_poly = shift(offset_ribbon(right_curve, right_widths))
        draw.polygon(right_poly, fill=color_primary)
        draw_rounded_cap(draw, (right_curve[0][0] + dx, right_curve[0][1] + dy), right_widths[0], color_primary)
        draw_rounded_cap(draw, (right_curve[-1][0] + dx, right_curve[-1][1] + dy), right_widths[-1], color_primary)

        # 2. Open book spread below "八" — generous breathing room underneath both strokes
        # Left page curve (outer-left rising gently to center spine dip)
        book_left = cubic_bezier(
            pt(282, 686),
            pt(372, 650),
            pt(470, 666),
            pt(540, 724),
            steps=48,
        )
        # Right page curve (mirror from center spine dip to outer-right)
        book_right = cubic_bezier(
            pt(540, 724),
            pt(610, 666),
            pt(708, 650),
            pt(798, 686),
            steps=48,
        )
        book_w = sc(21.0 * stroke_boost)
        left_book_poly = shift(offset_ribbon(book_left, [book_w] * len(book_left)))
        right_book_poly = shift(offset_ribbon(book_right, [book_w] * len(book_right)))
        draw.polygon(left_book_poly, fill=color_primary)
        draw.polygon(right_book_poly, fill=color_primary)
        draw_rounded_cap(draw, (book_left[0][0] + dx, book_left[0][1] + dy), book_w, color_primary)
        draw_rounded_cap(draw, (book_right[-1][0] + dx, book_right[-1][1] + dy), book_w, color_primary)
        draw_rounded_cap(draw, (book_left[-1][0] + dx, book_left[-1][1] + dy), book_w, color_primary)

        # Secondary lower page edge (adds layered open-book richness on full color icons)
        if not monochrome:
            sub_left = cubic_bezier(
                pt(324, 744),
                pt(400, 718),
                pt(482, 732),
                pt(540, 778),
                steps=40,
            )
            sub_right = cubic_bezier(
                pt(540, 778),
                pt(598, 732),
                pt(680, 718),
                pt(756, 744),
                steps=40,
            )
            sub_w = sc(12.5)
            draw.polygon(shift(offset_ribbon(sub_left, [sub_w] * len(sub_left))), fill=color_accent)
            draw.polygon(shift(offset_ribbon(sub_right, [sub_w] * len(sub_right))), fill=color_accent)
            draw_rounded_cap(draw, (sub_left[0][0] + dx, sub_left[0][1] + dy), sub_w, color_accent)
            draw_rounded_cap(draw, (sub_right[-1][0] + dx, sub_right[-1][1] + dy), sub_w, color_accent)
            draw_rounded_cap(draw, (sub_left[-1][0] + dx, sub_left[-1][1] + dy), sub_w, color_accent)

    # Soft shadow for full-color launcher icons
    if with_shadow and not monochrome:
        shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow_layer)
        paint_shapes(shadow_draw, SHADOW_COLOR, SHADOW_COLOR, dx=0.0, dy=sc(14.0))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=sc(16.0)))
        canvas.alpha_composite(shadow_layer)

    fg_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)
    paint_shapes(fg_draw, primary, accent)
    canvas.alpha_composite(fg_layer)
    return canvas


def make_teal_background(size: int) -> Image.Image:
    """Create a rich #17695f editorial teal backdrop with subtle radial depth."""
    bg = Image.new("RGBA", (size, size), BRAND_TEAL + (255,))
    # Subtle radial lighting gradient computed at 1/4 res and upscaled smoothly
    grid = 256
    grad = Image.new("RGBA", (grid, grid))
    px = grad.load()
    cx = grid * 0.5
    cy = grid * 0.34
    max_r = grid * 0.85
    for y in range(grid):
        for x in range(grid):
            dist = min(1.0, math.hypot(x - cx, y - cy) / max_r)
            # Blend from subtle highlight near top-center to base teal to subtle deep edge
            if dist < 0.52:
                t = dist / 0.52
                r = int(BRAND_TEAL_LIGHT[0] * (1 - t) + BRAND_TEAL[0] * t)
                g = int(BRAND_TEAL_LIGHT[1] * (1 - t) + BRAND_TEAL[1] * t)
                b = int(BRAND_TEAL_LIGHT[2] * (1 - t) + BRAND_TEAL[2] * t)
            else:
                t = (dist - 0.52) / 0.48
                r = int(BRAND_TEAL[0] * (1 - t) + BRAND_TEAL_DARK[0] * t)
                g = int(BRAND_TEAL[1] * (1 - t) + BRAND_TEAL_DARK[1] * t)
                b = int(BRAND_TEAL[2] * (1 - t) + BRAND_TEAL_DARK[2] * t)
            px[x, y] = (r, g, b, 255)
    bg.paste(grad.resize((size, size), Image.Resampling.BICUBIC))
    return bg


def apply_mask(img: Image.Image, mask: Image.Image) -> Image.Image:
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def create_rounded_rect_mask(size: int, radius: int, padding: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(
        (padding, padding, size - padding - 1, size - padding - 1),
        radius=radius,
        fill=255,
    )
    return mask


def create_circle_mask(size: int, padding: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse(
        (padding, padding, size - padding - 1, size - padding - 1),
        fill=255,
    )
    return mask


def generate_all(res_dir: Path) -> None:
    master_size = 1080

    # 1. Adaptive icon foreground (transparent bg, emblem cleanly inside 66dp safe circle)
    adaptive_fg = draw_emblem_layer(size=master_size, scale=0.96, monochrome=False, with_shadow=True)

    # 2. Full-bleed master for legacy rounded-square & round launcher icons
    legacy_bg = make_teal_background(master_size)
    legacy_emblem = draw_emblem_layer(size=master_size, scale=1.22, monochrome=False, with_shadow=True)
    legacy_full = Image.alpha_composite(legacy_bg, legacy_emblem)

    # Subtle inner border highlight on legacy icons for crispness on light wallpapers
    sq_pad = int(master_size * 0.055)
    sq_radius = int(master_size * 0.21)
    sq_mask = create_rounded_rect_mask(master_size, radius=sq_radius, padding=sq_pad)
    sq_master = apply_mask(legacy_full, sq_mask)

    round_pad = int(master_size * 0.04)
    round_mask = create_circle_mask(master_size, padding=round_pad)
    round_master = apply_mask(legacy_full, round_mask)

    for density, (legacy_px, fg_px) in MIPMAP_DENSITIES.items():
        mipmap_dir = res_dir / f"mipmap-{density}"
        mipmap_dir.mkdir(parents=True, exist_ok=True)

        sq_master.resize((legacy_px, legacy_px), Image.Resampling.LANCZOS).save(
            mipmap_dir / "ic_launcher.png", format="PNG", optimize=True
        )
        round_master.resize((legacy_px, legacy_px), Image.Resampling.LANCZOS).save(
            mipmap_dir / "ic_launcher_round.png", format="PNG", optimize=True
        )
        adaptive_fg.resize((fg_px, fg_px), Image.Resampling.LANCZOS).save(
            mipmap_dir / "ic_launcher_foreground.png", format="PNG", optimize=True
        )

    # 3. Monochrome white-on-transparent notification icon (ic_stat_icon.png)
    # Tighter framing so status-bar 24dp silhouette stays crisp and bold
    stat_master = draw_emblem_layer(size=master_size, scale=1.52, monochrome=True, with_shadow=False)
    for folder, px_size in NOTIFICATION_DENSITIES.items():
        out_dir = res_dir / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        resized = stat_master.resize((px_size, px_size), Image.Resampling.LANCZOS)
        # Guarantee strictly pure white RGB (255,255,255) with preserved antialiased alpha
        alpha = resized.getchannel("A")
        pure_white_img = Image.new("RGBA", (px_size, px_size), (255, 255, 255, 0))
        pure_white_img.putalpha(alpha)
        pure_white_img.save(out_dir / "ic_stat_icon.png", format="PNG", optimize=True)

    print(f"[generate-icons] Generated launcher and notification icons under {res_dir}")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    android_res = script_dir.parent / "android" / "app" / "src" / "main" / "res"
    generate_all(android_res)
