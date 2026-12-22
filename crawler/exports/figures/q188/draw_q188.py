"""Draw Q188 as a single four-panel figure with Matplotlib.

Run with Python 3 and Matplotlib: python draw_q188.py
The SVG and the 300 dpi PNG are written beside this script.
"""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawingPath


WIDTH = 20
HEIGHT = WIDTH * 297 / 420
DPI = 300
LONG = "#E45756"
SHORT = "#4C78A8"
BOUNDARY = "#F58518"
MASK = "#CCCCCC"
TEXT = "#222222"
RULE = "#333333"
DIVIDER = "#D0D5DA"
PALE_BLUE = "#EBF2F8"
PALE_GRAY = "#F5F7F8"
PALE_RED = "#FBECEB"

TOTAL = 10_000
SEGMENT = 1_000
SAMPLES = TOTAL // SEGMENT
LONG_PAIRS = TOTAL**2
SHORT_PAIRS = SAMPLES * SEGMENT**2
CAUSAL_LONG = TOTAL * (TOTAL + 1) // 2
CAUSAL_SHORT = SAMPLES * SEGMENT * (SEGMENT + 1) // 2
LINEAR_WEIGHT = 1 / TOTAL
ATTENTION_WEIGHT = 1 / (LONG_PAIRS / 2)


def cache_noto_weights(font_path):
    """Subset a variable font to the figure's characters and materialize two weights."""
    source = Path(__file__).read_bytes()
    font_stamp = f"{font_path}:{Path(font_path).stat().st_mtime_ns}".encode()
    key = sha256(source + font_stamp).hexdigest()[:16]
    directory = Path(matplotlib.get_cachedir()) / "q188-font"
    directory.mkdir(exist_ok=True)
    font_paths = [directory / f"{key}-{weight}.ttf" for weight in (400, 700)]

    if not all(path.is_file() for path in font_paths):
        options = subset.Options()
        options.drop_tables += ["GSUB", "GPOS"]
        glyphs = subset.Subsetter(options=options)
        glyphs.populate(unicodes=range(32, 127), text=source.decode("utf-8"))
        with TTFont(font_path) as font:
            glyphs.subset(font)
            for weight, output in zip((400, 700), font_paths):
                if output.is_file():
                    continue
                instance = instantiateVariableFont(font, {"wght": weight}, updateFontNames=True)
                with NamedTemporaryFile(dir=directory, suffix=".ttf", delete=False) as temp:
                    temp_path = Path(temp.name)
                    try:
                        instance.save(temp)
                    except Exception:
                        temp.close()
                        temp_path.unlink(missing_ok=True)
                        raise
                try:
                    temp_path.rename(output)
                except FileExistsError:
                    temp_path.unlink()
    return tuple(font_manager.FontProperties(fname=path) for path in font_paths)


def select_fonts():
    """Prefer Simplified Chinese Noto, then other installed Chinese families."""
    for family in (
        "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
        "Microsoft YaHei", "PingFang SC", "SimHei", "WenQuanYi Zen Hei",
    ):
        try:
            regular = font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        if Path(regular).suffix.lower() == ".ttf":
            with TTFont(regular) as probe:
                variable_weight = "fvar" in probe and any(
                    axis.axisTag == "wght" for axis in probe["fvar"].axes
                )
            if variable_weight:
                # An on-disk cache remains valid while FreeType keeps files
                # open on Windows and lets SVG and PNG share the same glyphs.
                return True, *cache_noto_weights(regular)
        return (
            True,
            font_manager.FontProperties(family=family),
            font_manager.FontProperties(family=family, weight="bold"),
        )
    return (
        False,
        font_manager.FontProperties(family="DejaVu Sans"),
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
    )


class FigureLayout:
    """Use physical inches with a top-left origin to keep every square square."""

    def __init__(self, figure, chinese, regular, bold):
        self.axis = figure.add_axes((0, 0, 1, 1))
        self.axis.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.axis.set_axis_off()
        self.chinese = chinese
        self.regular = regular
        self.bold = bold

    def label(self, x, y, zh, en, *, size=13, bold=False, ha="left", va="top", color=TEXT):
        return self.axis.text(
            x, y, zh if self.chinese else en, fontsize=size,
            fontproperties=self.bold if bold else self.regular,
            ha=ha, va=va, color=color, linespacing=1.36, zorder=6,
        )

    def box(self, x, y, width, height, *, fill="none", edge="none", lw=0.8, ls="-"):
        self.axis.add_patch(
            Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge,
                      linewidth=lw, linestyle=ls)
        )

    def line(self, x1, y1, x2, y2, *, color=RULE, lw=0.9, ls="-"):
        self.axis.plot([x1, x2], [y1, y2], color=color, linewidth=lw,
                       linestyle=ls, solid_capstyle="butt", zorder=3)

    def arrow(self, start, end, *, double=False):
        self.axis.add_patch(
            FancyArrowPatch(start, end, arrowstyle="<->" if double else "-|>",
                            color=RULE, mutation_scale=12, linewidth=1, zorder=4)
        )

    def brace(self, x, top, bottom):
        middle = (top + bottom) / 2
        vertices = [
            (x, top), (x + .29, top), (x + .12, middle - .21), (x + .36, middle),
            (x + .12, middle + .21), (x + .29, bottom), (x, bottom),
        ]
        path = DrawingPath(vertices, [DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 6)
        self.axis.add_patch(PathPatch(path, fill=False, edgecolor=RULE, linewidth=1.25))


def draw_tokens(layout, x, y):
    layout.label(x, y, "A. 总 token 相同：逐 token 部分接近",
                 "A. Same token count, similar per-token work", size=17, bold=True)

    width, height = .73, .36
    layout.label(x, y + .53, "一条长序列：10,000 tokens", "One long sequence: 10,000 tokens")
    layout.box(x, y + .88, SAMPLES * width, height, fill=LONG)
    for i in range(SAMPLES):
        start = x + i * width
        if i:
            layout.line(start, y + .88, start, y + .88 + height,
                        color="#FCE5E5", lw=1, ls=(0, (3, 2)))
        layout.label(start + width / 2, y + .88 + height / 2, "1,000", "1,000",
                     ha="center", va="center")

    layout.label(x, y + 1.52, "十条短序列：10 × 1,000 tokens",
                 "Ten short sequences: 10 × 1,000 tokens")
    top, row_step, row_height = y + 1.89, .279, .229
    for row in range(SAMPLES):
        start = top + row * row_step
        layout.box(x, start, width, row_height, fill=SHORT)
        layout.label(x + width / 2, start + row_height / 2, "1,000", "1,000",
                     color="white", ha="center", va="center")

    bottom = top + (SAMPLES - 1) * row_step + row_height
    middle = (top + bottom) / 2
    layout.brace(x + .89, top, bottom)
    layout.line(x + 1.25, middle, x + 1.61, middle)
    layout.box(x + 1.61, middle - .27, 3.34, .54, fill=PALE_BLUE, edge=RULE)
    layout.label(x + 3.28, middle, r"$\Sigma L_i$ 相同 = 10,000",
                 r"Same $\Sigma L_i$ = 10,000", size=15, ha="center", va="center", bold=True)

    layout.label(x, y + 4.76, "同一模型、忽略 padding 时，QKV 投影与 FFN 等逐 token 计算量接近。",
                 "With the same model and no padding, per-token work such as QKV and FFN is similar.",
                 size=12)


def draw_attention(layout, x, y, width):
    layout.label(x, y, "B. Attention 看平方和：约 10:1",
                 "B. Attention scales with squared lengths: about 10:1", size=17, bold=True)

    side, left, top = 2.54, x + .11, y + .94
    layout.box(left, top, side, side, fill=LONG)
    layout.line(left, top - .10, left + side, top - .10)
    for edge in (left, left + side):
        layout.line(edge, top - .15, edge, top - .05)
    layout.label(left + side / 2, top - .20, "10,000", "10,000", ha="center", va="bottom")
    layout.label(left + side / 2, top + side / 2,
                 f"1 × 10,000²\n= {LONG_PAIRS:,}\n位置对",
                 f"1 × 10,000²\n= {LONG_PAIRS:,}\nposition pairs",
                 size=16, bold=True, ha="center", va="center")

    tile = side / SAMPLES
    grid_left, grid_top, pitch = x + 5.89, y + 1.16, tile + .09
    for i in range(SAMPLES):
        row, col = divmod(i, 5)
        layout.box(grid_left + col * pitch, grid_top + row * pitch, tile, tile, fill=SHORT)
    measure_y = grid_top - .08
    layout.line(grid_left, measure_y, grid_left + tile, measure_y)
    for edge in (grid_left, grid_left + tile):
        layout.line(edge, measure_y - .05, edge, measure_y + .05)
    layout.label(grid_left + tile + .12, measure_y - .02, "每边 1,000", "Side: 1,000", va="bottom")

    layout.arrow((x + 2.94, y + 1.66), (x + 5.29, y + 1.66), double=True)
    layout.label(x + 4.12, y + 1.53, "面积比 ≈ 10:1", "Area ratio ≈ 10:1",
                 ha="center", va="bottom", bold=True)
    grid_mid = grid_left + (4 * pitch + tile) / 2
    layout.label(grid_mid, y + 1.93, f"10 × 1,000² = {SHORT_PAIRS:,} 位置对",
                 f"10 × 1,000² = {SHORT_PAIRS:,} position pairs", ha="center", bold=True)

    inset_left, inset_top = x + 4.54, y + 2.38
    layout.box(inset_left, inset_top, width - 4.54, 1.10, edge=DIVIDER)
    px, py, pside = inset_left + .19, inset_top + .20, .70
    layout.box(px, py, pside, pside, edge=DIVIDER)
    layout.axis.add_patch(Polygon([(px, py), (px, py + pside), (px + pside, py + pside)],
                                  closed=True, facecolor=PALE_RED, edgecolor=LONG, linewidth=1))
    layout.label(inset_left + 1.07, inset_top + .17, "因果 Attention 的位置对比例也 ≈ 10:1",
                 "Causal Attention pairs ≈ 10:1", bold=True)
    layout.label(inset_left + 1.07, inset_top + .51,
                 f"约 {CAUSAL_LONG / 10_000:,.0f} 万 vs {CAUSAL_SHORT / 10_000:,.0f} 万（含对角线）",
                 "About 50M vs 5M (with diagonal)")

    layout.box(x, y + 3.56, width, .72, fill=PALE_RED, edge=RULE)
    layout.label(x + .17, y + 3.66, "Attention 部分的计算量约为 10 倍",
                 "Attention work alone is about 10×", bold=True)
    layout.label(x + .17, y + 3.97,
                 "总耗时还受 FFN、通信、GPU 利用率和输入形状影响，倍率需实测。",
                 "End-to-end time also depends on FFN, communication, GPU utilization and input shape.")

    layout.label(x, y + 4.43,
                 r"计算量按 $\Sigma L_i^2$ 估算。显存方面，朴素实现可能显式存储注意力矩阵，"
                 "\nFlashAttention 按块计算，以减少显存中间结果和读写。",
                 r"Compute scales with $\Sigma L_i^2$. For memory, a naïve kernel may materialize the matrix."
                 "\nFlashAttention tiles the calculation to reduce intermediates and memory traffic.", size=12)
    layout.label(x, y + 4.91, "（注：图形面积仅作示意，非严格等比）",
                 "(Note: areas are illustrative and not strictly to scale.)", size=10.5)


def draw_packing(layout, x, y, width):
    layout.label(x, y, "C. Packing 是否省算力，取决于是否利用样本边界",
                 "C. Packing savings depend on exploiting sample boundaries", size=17, bold=True)
    layout.label(x, y + .51, "Packing 后总长度仍为 10,000 tokens",
                 "Packed length is still 10,000 tokens")
    layout.line(x + width - 1.70, y + .64, x + width - 1.29, y + .64,
                color=BOUNDARY, lw=1.9, ls=(0, (3, 2)))
    layout.label(x + width - 1.18, y + .64, "样本边界", "Boundaries", va="center")

    bar_top, bar_height = y + .86, .34
    layout.box(x, bar_top, width, bar_height, fill=PALE_BLUE, edge=SHORT)
    segment_width = width / SAMPLES
    for part in range(SAMPLES):
        start = x + part * segment_width
        if part:
            layout.line(start, bar_top - .03, start, bar_top + bar_height + .03,
                        color=BOUNDARY, lw=1.6, ls=(0, (3, 2)))
        layout.label(start + segment_width / 2, bar_top + bar_height / 2, "1,000", "1,000",
                     ha="center", va="center")

    gap = .22
    card_width = (width - gap) / 2
    card_top = y + 1.52
    matrix_top, side = y + 2.08, 1.85
    cell = side / SAMPLES
    for dense in (False, True):
        card_x = x + (card_width + gap) * dense
        center = card_x + card_width / 2
        matrix_x = center - side / 2
        layout.box(card_x, card_top, card_width, 2.91, edge=DIVIDER)
        if dense:
            layout.label(center, card_top + .14, "Dense + mask：整块密集计算",
                         "Dense + mask: compute entire block", size=14, bold=True, ha="center")
            layout.box(matrix_x, matrix_top, side, side, fill=MASK, edge=RULE)
            for step in range(1, SAMPLES):
                offset = step * cell
                layout.line(matrix_x + offset, matrix_top, matrix_x + offset, matrix_top + side,
                            color="white", lw=.35)
                layout.line(matrix_x, matrix_top + offset, matrix_x + side, matrix_top + offset,
                            color="white", lw=.35)
            for row, col in ((1, 5), (2, 8), (4, 7), (5, 1), (7, 4), (8, 2)):
                cx = matrix_x + (col + .5) * cell
                cy = matrix_top + (row + .5) * cell
                half = cell * .31
                layout.line(cx - half, cy - half, cx + half, cy + half, color="#666666", lw=1)
                layout.line(cx - half, cy + half, cx + half, cy - half, color="#666666", lw=1)
            layout.label(center, y + 4.09, "语义正确，计算成本接近整块",
                         "Correct semantics, near-full-block cost", ha="center")
            layout.label(center + 1.08, matrix_top + .63, "整块边长\n10,000",
                         "Block side\n10,000", size=12)
        else:
            layout.label(center, card_top + .14, "Varlen Attention：保留边界",
                         "Varlen Attention: use boundaries", size=14, bold=True, ha="center")
            layout.box(matrix_x, matrix_top, side, side, edge=DIVIDER, ls=(0, (3, 3)))
            layout.label(center, y + 4.09, r"只算段内，成本 ≈ $\Sigma L_i^2$",
                         r"Within-sample work ≈ $\Sigma L_i^2$", ha="center")
            layout.label(center + 1.08, matrix_top + .63, "每块边长\n1,000",
                         "Tile side\n1,000", size=12)
        for i in range(SAMPLES):
            layout.box(matrix_x + i * cell, matrix_top + i * cell, cell, cell, fill=SHORT)

    layout.label(x, y + 4.62, "语义正确 ≠ 算力相同。算子忽略边界时，成本可能接近一条长序列。",
                 "Correct masking can still cost about as much as one full-length sequence.", bold=True)
    layout.label(x, y + 5.02, "Varlen Attention 可跳过跨样本计算。先做整块密集计算再加 mask 会处理无效位置。",
                 "Varlen skips cross-sample work. Applying a mask after dense computation still processes those pairs.",
                 size=12)


def draw_ranks(layout, x, y):
    layout.label(x, y, "D. 同 token 数也可能负载不同",
                 "D. Equal token counts can yield unequal rank workloads", size=17, bold=True)
    layout.label(x, y + .49, r"工作量 ≈ $a \times \Sigma L_i + b \times \Sigma L_i^2$",
                 r"Work ≈ $a \times \Sigma L_i + b \times \Sigma L_i^2$", bold=True)
    layout.box(x, y + .93, .20, .16, fill=SHORT)
    layout.label(x + .30, y + 1.01, "逐 token 部分", "Per-token work", va="center")
    layout.box(x + 2.05, y + .93, .20, .16, fill=LONG)
    layout.label(x + 2.35, y + 1.01, "Attention 部分", "Attention work", va="center")

    floor, scale, bar_width = y + 3.77, .65, .86
    samples = [(10, 1_000), (2, 5_000), (1, 10_000)]
    layout.line(x + .28, floor, x + 5.93, floor, lw=.9)
    for index, (count, length) in enumerate(samples):
        center = x + 1.20 + 1.90 * index
        tokens, pairs = count * length, count * length**2
        linear = LINEAR_WEIGHT * tokens
        attention = ATTENTION_WEIGHT * pairs
        base_top = floor - linear * scale
        top = base_top - attention * scale
        layout.box(center - bar_width / 2, base_top, bar_width, linear * scale, fill=SHORT)
        layout.box(center - bar_width / 2, top, bar_width, attention * scale, fill=LONG)
        layout.label(center, top - .88, rf"$\Sigma L_i$ = {tokens:,}",
                     rf"$\Sigma L_i$ = {tokens:,}", ha="center")
        layout.label(center, top - .59, rf"$\Sigma L_i^2$ = {pairs // 10_000:,} 万",
                     rf"$\Sigma L_i^2$ = {pairs // 1_000_000:,}M", ha="center", bold=True)
        total = f"{linear + attention:.1f}"
        layout.label(center, top - .07, total, total, size=15, ha="center", va="bottom", bold=True)
        layout.label(center, floor + .12, f"Rank {index}", f"Rank {index}", ha="center", bold=True)
        sample_label = f"{count} × {length:,}"
        layout.label(center, floor + .42, sample_label, sample_label, ha="center")

    layout.arrow((x + 6.17, y + 2.02), (x + 5.50, y + 1.92))
    layout.label(x + 6.27, y + 1.57, "同步训练一步\n要等最慢 rank",
                 "A synchronous step\nwaits for the slowest rank", bold=True)
    layout.label(x + 6.27, y + 2.45,
                 r"示意权重" "\n" r"$a$ = 1 / 10,000" "\n" r"$b$ = 1 / 50,000,000",
                 r"Illustrative weights" "\n" r"$a$ = 1 / 10,000" "\n" r"$b$ = 1 / 50,000,000")

    layout.label(x, y + 4.62, r"三者 $\Sigma L_i$ 相同，$\Sigma L_i^2$ 不同。分别约束有效 token 数和 Attention 成本。",
                 r"Ranks share $\Sigma L_i$ but differ in $\Sigma L_i^2$. Budget tokens and Attention separately.", size=12)
    layout.label(x, y + 5.02, "用实测的每 rank 步时和峰值显存校准工作量估算。",
                 "Calibrate the estimate with measured per-rank step time and peak memory.", size=12)


def create_figure(chinese, regular, bold):
    figure = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    layout = FigureLayout(figure, chinese, regular, bold)

    left, right, outer_right = .56, 10.26, WIDTH - .56
    top, lower = 1.63, 7.02
    layout.label(WIDTH / 2, .43, "一条 1 万 token vs 十条 1 千 token：算力与负载相同吗？",
                 "One 10,000-token sequence vs ten 1,000-token sequences: same compute and workload?",
                 size=22, bold=True, ha="center")
    layout.label(WIDTH / 2, .98,
                 "总 token 相同，逐 token 部分接近；Attention 按平方和估算约 10 倍；Packing 是否省算力取决于是否利用样本边界；同步训练要等最慢 rank。",
                 "Equal tokens, similar per-token work. Attention work differs by about 10×. Packing savings depend on sample boundaries. Synchronous training waits for the slowest rank.",
                 ha="center")
    layout.line(left, 1.38, outer_right, 1.38, color=RULE, lw=1)
    layout.line(10, 1.58, 10, 12.27, color=DIVIDER, lw=.75)
    layout.line(left, 6.78, outer_right, 6.78, color=DIVIDER, lw=.75)

    draw_tokens(layout, left, top)
    draw_attention(layout, right, top, outer_right - right)
    draw_packing(layout, left, lower, 9.18)
    draw_ranks(layout, right, lower)

    footer_top = 12.55
    footer_height = 1.12 if chinese else 1.29
    layout.box(left, footer_top, outer_right - left, footer_height, fill=PALE_GRAY, edge=RULE)
    layout.label(left + .18, footer_top + .11,
                 r"核心结论　总 token 相同，逐 token 部分接近。一条 10,000-token 序列的密集 Attention 位置对约是十条 1,000-token 序列的 10 倍。",
                 "Summary   The same token count gives similar per-token work. Dense Attention on one 10,000-token sequence has about 10× as many position pairs as ten 1,000-token sequences.",
                 size=12, bold=True)
    layout.label(left + .18, footer_top + .38,
                 "Packing 要靠算子利用样本边界来跳过跨样本计算。同步训练一步要等最慢的 rank，因此各卡 token 数相同也可能负载失衡。",
                 "Packing saves work when the kernel skips cross-sample positions. Equal token counts can still create imbalance because synchronous training waits for the slowest rank.",
                 size=12)
    layout.label(left + .18, footer_top + .73,
                 r"工作量 ≈ $a \times \Sigma L_i + b \times \Sigma L_i^2$",
                 r"Work ≈ $a \times \Sigma L_i + b \times \Sigma L_i^2$",
                 size=13, bold=True)
    layout.label(left + 5.17, footer_top + .73,
                 f"一条长序列：10,000² = {LONG_PAIRS:,}　｜　十条短序列：10 × 1,000² = {SHORT_PAIRS:,}",
                 f"One long sequence: 10,000² = {LONG_PAIRS:,}    |    Ten short sequences: 10 × 1,000² = {SHORT_PAIRS:,}",
                 size=13, bold=True)
    if not chinese:
        layout.label(left + .18, footer_top + 1.03, "", "English labels are used because no Chinese font was found.", size=12)
    return figure


def main():
    output = Path(__file__).resolve().parent / "fig_q188_single"
    with matplotlib.rc_context({"svg.fonttype": "path", "mathtext.fontset": "dejavusans"}):
        figure = create_figure(*select_fonts())
        metadata = {
            "Title": "Q188 | One long sequence vs ten short sequences",
            "Description": "Four panels comparing token-linear work, Attention position pairs, "
                           "packing kernels, and rank workload in synchronous training.",
        }
        try:
            figure.savefig(output.with_suffix(".svg"), metadata=metadata)
            figure.savefig(output.with_suffix(".png"), dpi=DPI)
        finally:
            plt.close(figure)
    for suffix in (".svg", ".png"):
        print(output.with_suffix(suffix))


if __name__ == "__main__":
    main()
