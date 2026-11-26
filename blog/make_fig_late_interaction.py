"""Section 1 explainer: single-vector retrieval vs. late interaction at query time.

Schematic animation (illustrative numbers, no model). Run: python make_fig_late_interaction.py
Writes figures/00_single_vs_multi.gif and figures/00_single_vs_multi_final.png.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "font.size": 11})

TOKENS = ["aspirin", "dose", "after", "heart", "attack"]
# token -> (patch col, patch row from top, similarity, what the patch shows)
MATCH = {
    "aspirin": (4, 2, 0.82, "table row: Aspirin"),
    "dose":    (6, 1, 0.77, "table header: Dose"),
    "after":   (2, 3, 0.38, "bullet: within 24 h"),
    "heart":   (6, 4, 0.71, "ECG trace"),
    "attack":  (3, 0, 0.68, "title: infarction"),
}
COLS, ROWS = 8, 6
PW, PH = 30.0, 22.0          # page size in data units
PX = 31.0                    # page left edge
CW, CH = PW / COLS, PH / ROWS
PANELS = {"top": 31.0, "bot": 1.0}   # page bottom edge per panel
CHIP_X, CHIP_W, CHIP_H = 3.0, 12.0, 3.0

FPS = 12
T_POOL0, T_POOL1 = 12, 36
T_COS, T_MULTI0, T_TOK = 40, 62, 11
T_SUM = T_MULTI0 + T_TOK * len(TOKENS) + 4
N_FRAMES = T_SUM + 40


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def cell_center(c, r, py):
    return PX + (c + 0.5) * CW, py + PH - (r + 0.5) * CH


def chip_xy(i, py):
    y = py + PH - 2.2 - i * 4.4
    return CHIP_X, y


def draw_page(ax, py, grid_alpha):
    ax.add_patch(Rectangle((PX, py), PW, PH, fc="white", ec=MUTED, lw=1.2, zorder=1))
    ax.text(PX + 1.2, py + PH - 1.85, "Myocardial infarction: acute care", fontsize=8.5,
            weight="bold", color=INK, va="center", zorder=2)
    for k, y in enumerate([15.5, 12.4, 9.3, 6.2, 3.1]):
        w = [12, 10.5, 12.5, 9, 11][k]
        ax.add_patch(Rectangle((PX + 1.3, py + y - 0.35), w, 0.7, fc=GRID, ec="none", zorder=2))
        ax.plot(PX + 0.8, py + y, "o", ms=2.2, color=MUTED, zorder=2)
    ax.text(PX + 1.3, py + 9.3 + 1.1, "within 24 h after onset", fontsize=6, color=INK2, zorder=2)
    tx, rows = PX + 15.6, [("Drug", "Dose", True), ("Aspirin", "162–325 mg", False), ("Clopidogrel", "300 mg", False)]
    for k, (a, b, hdr) in enumerate(rows):
        y = py + PH - (k + 1.5) * CH
        ax.add_patch(Rectangle((tx, y - 1.3), 13.6, 2.6, fc=GRID if hdr else "white", ec=MUTED, lw=0.6, zorder=2))
        ax.text(tx + 0.5, y, a, fontsize=6.8, weight="bold" if hdr else "normal", va="center", zorder=3)
        ax.text(tx + 7.4, y, b, fontsize=6.8, weight="bold" if hdr else "normal", va="center", zorder=3)
    xs = np.linspace(PX + 16, PX + 29, 60)
    base = py + 4.6
    ys = base + np.where((np.arange(60) % 15) == 7, 2.6, 0) - np.where((np.arange(60) % 15) == 8, 1.3, 0)
    ax.plot(xs, ys, color=RED, lw=1.2, zorder=2)
    if grid_alpha > 0:
        for c in range(1, COLS):
            ax.plot([PX + c * CW] * 2, [py, py + PH], color=MUTED, lw=0.5, alpha=grid_alpha, zorder=4)
        for r in range(1, ROWS):
            ax.plot([PX, PX + PW], [py + r * CH] * 2, color=MUTED, lw=0.5, alpha=grid_alpha, zorder=4)


def draw_chips(ax, py, alpha=1.0):
    for i, t in enumerate(TOKENS):
        x, y = chip_xy(i, py)
        ax.add_patch(FancyBboxPatch((x, y - CHIP_H / 2), CHIP_W, CHIP_H, boxstyle="round,pad=0.1,rounding_size=0.8",
                                    fc="#e3eefb", ec=BLUE, lw=1.0, alpha=alpha, zorder=3))
        ax.text(x + CHIP_W / 2, y, t, ha="center", va="center", fontsize=9.5, color=INK, alpha=alpha, zorder=4)


def frame(f):
    fig = plt.figure(figsize=(10, 6.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-5.5, 58)
    ax.axis("off")
    top, bot = PANELS["top"], PANELS["bot"]
    ax.plot([1, 99], [28.6, 28.6], color=GRID, lw=1)

    # ---- headers ----
    ax.text(1, top + PH + 2.6, "Single-vector retrieval", fontsize=13, weight="bold", va="center")
    ax.text(27.5, top + PH + 2.6, "one embedding per query, one per page", fontsize=10, color=INK2, va="center")
    ax.text(1, bot + PH + 2.4, "Late interaction", fontsize=13, weight="bold", va="center")
    ax.text(20.5, bot + PH + 2.4, "one embedding per query token, one per page patch (ColBERT, ColPali)",
            fontsize=10, color=INK2, va="center")

    # ---- top panel: pooling ----
    p = ease((f - T_POOL0) / (T_POOL1 - T_POOL0))
    draw_chips(ax, top, alpha=1 - 0.65 * p)
    draw_page(ax, top, grid_alpha=0.9 * (1 - 0.6 * p))
    ox, oy, L = 72.0, top + 6.0, 13.0
    aq, ad = np.deg2rad(62), np.deg2rad(-4)       # 66 deg apart -> cos 0.41
    qtip = (ox + L * np.cos(aq), oy + L * np.sin(aq))
    dtip = (ox + L * np.cos(ad), oy + L * np.sin(ad))
    if f >= T_POOL0:
        for i in range(len(TOKENS)):
            sx, sy = chip_xy(i, top)
            sx += CHIP_W
            x, y = sx + (qtip[0] - sx) * p, sy + (qtip[1] - sy) * p
            ax.plot(x, y, "o", ms=5, color=BLUE, alpha=0.85, zorder=6)
        for c in range(COLS):
            for r in range(ROWS):
                sx, sy = cell_center(c, r, top)
                x, y = sx + (dtip[0] - sx) * p, sy + (dtip[1] - sy) * p
                ax.plot(x, y, "o", ms=3.2, color=ORANGE, alpha=0.75, zorder=6)
    if f >= T_POOL1:
        k = ease((f - T_POOL1) / 4)
        ax.annotate("", xy=qtip, xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, alpha=k))
        ax.annotate("", xy=dtip, xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, alpha=k))
        ax.text(qtip[0] + 0.8, qtip[1] + 0.3, "query\nvector", fontsize=9, color=BLUE, alpha=k, va="center")
        ax.text(dtip[0] + 1.0, dtip[1], "page\nvector", fontsize=9, color=ORANGE, alpha=k, va="center")
    if f >= T_COS:
        k = ease((f - T_COS) / 5)
        ax.add_patch(Arc((ox, oy), 9, 9, theta1=-4, theta2=62, color=INK2, lw=1, alpha=k))
        ax.text(ox + 1.2, oy + 2.8, "θ", fontsize=10, color=INK2, alpha=k)
        ax.text(66, top + PH - 0.5, "score = cos θ = 0.41", fontsize=12, weight="bold", alpha=k, va="center")
        ax.text(66, top - 1.2, "the Aspirin row is 1 of 48 patches\naveraged into the page vector",
                fontsize=9, color=INK2, alpha=k, va="center")

    # ---- bottom panel: token-by-token MaxSim ----
    draw_chips(ax, bot)
    draw_page(ax, bot, grid_alpha=0.9)
    ax.text(66, bot + PH - 0.5, "each token keeps its best patch", fontsize=10, color=INK2, va="center")
    total = 0.0
    for i, t in enumerate(TOKENS):
        t0 = T_MULTI0 + i * T_TOK
        if f < t0:
            continue
        c, r, s, what = MATCH[t]
        k = ease((f - t0) / 6)
        sx, sy = chip_xy(i, bot)
        sx += CHIP_W + 0.4
        ex, ey = cell_center(c, r, bot)
        ts = np.linspace(0, k, 40)
        cx, cy = (sx + ex) / 2, max(sy, ey) + 1.5
        bx = (1 - ts) ** 2 * sx + 2 * (1 - ts) * ts * cx + ts ** 2 * ex
        by = (1 - ts) ** 2 * sy + 2 * (1 - ts) * ts * cy + ts ** 2 * ey
        active = f < t0 + T_TOK and f < T_SUM
        ax.plot(bx, by, color=BLUE, lw=2.0 if active else 1.2, alpha=0.95 if active else 0.55, zorder=7)
        if k >= 1:
            ax.add_patch(Rectangle((ex - CW / 2, ey - CH / 2), CW, CH, fc=BLUE, alpha=0.18, ec=BLUE, lw=1.6, zorder=5))
            ax.plot(ex, ey, "o", ms=6, color=BLUE, zorder=8)
            y = bot + PH - 4.0 - i * 3.0
            ax.text(66, y, t, fontsize=9.5, weight="bold", va="center")
            ax.text(74, y, f"→ {what}", fontsize=9, color=INK2, va="center")
            ax.text(98, y, f"{s:.2f}", fontsize=9.5, ha="right", va="center")
            total += s
    if f >= T_SUM:
        k = ease((f - T_SUM) / 5)
        y = bot + PH - 4.0 - len(TOKENS) * 3.0 + 0.6
        ax.plot([66, 98], [y, y], color=MUTED, lw=0.8, alpha=k)
        ax.text(66, y - 2.0, "score = sum of best matches", fontsize=10.5, weight="bold", alpha=k, va="center")
        ax.text(98, y - 2.0, f"{total:.2f}", fontsize=12, weight="bold", ha="right", alpha=k, va="center")

    # ---- caption ----
    if f < T_POOL0:
        cap = "Same query, same slide. Two ways to score it."
    elif f < T_MULTI0:
        cap = "Single vector: every query word and every patch is averaged first, then compared once."
    elif f < T_SUM:
        cap = "Late interaction: each query token looks for its own best patch on the page (MaxSim)."
    else:
        cap = "The small table cell still decides how well the page matches \"aspirin\". Nothing is averaged away."
    ax.text(50, -3.6, cap, ha="center", va="center", fontsize=11, color=INK)
    ax.text(99, -3.6, "illustrative values", ha="right", va="center", fontsize=7.5, color=MUTED)
    return fig


def render(f):
    fig = frame(f)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


if __name__ == "__main__":
    from PIL import Image
    imgs = [Image.fromarray(render(f)) for f in range(N_FRAMES)]
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im in imgs]
    durs = [int(1000 / FPS)] * N_FRAMES
    for hold in (T_POOL0 - 1, T_MULTI0 - 1):
        durs[hold] = 1500
    durs[-1] = 3500
    pal[0].save(os.path.join(OUT, "00_single_vs_multi.gif"), save_all=True, append_images=pal[1:],
                duration=durs, loop=0, optimize=True)
    imgs[-1].save(os.path.join(OUT, "00_single_vs_multi_final.png"))
    print(N_FRAMES, "frames")
