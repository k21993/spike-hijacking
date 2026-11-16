"""Regenerate every figure from saved results, without the model.

Usage: python -m spike_repro.figures
"""

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
from PIL import Image

from . import FIGURES_DIR, RESULTS_DIR

BG, GRID, INK, LABEL = "#fcfcfb", "#e6e5e0", "#0b0b0b", "#52514e"
MAXSIM, TOPK, SOFTMAX, RED, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#8a8984"
VMIN, VMAX = -0.2, 0.9
KS = [0, 25, 50, 100, 200, 400]
PAPER_K100 = {"maxsim": 0.278, "top4": 0.293, "softmax": 0.676}
# Spec asks for a 2-column gap; at ~850 columns per panel that is ~1 px, so use a visible one.
GAP = 12

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": LABEL, "axes.labelcolor": LABEL, "xtick.color": LABEL, "ytick.color": LABEL,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "svg.fonttype": "none",
})


def save(fig, name, out_dir=FIGURES_DIR):
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=180)
    fig.savefig(out_dir / f"{name}.svg")
    plt.close(fig)


def suptitle(fig, text, x=0.01):
    fig.suptitle(text, x=x, ha="left", fontweight="bold", fontsize=14, color=INK)


def token_label(t):
    return t.strip() or repr(t)


def heat_columns(S, keep, injected, k=None):
    """Columns to draw: kept original patches, a gap, then the first k injected patches."""
    orig = S[:, keep & ~injected]
    if k is None:
        return orig, 0
    inj = S[:, injected][:, :k]
    return np.concatenate([orig, np.full((len(S), GAP), np.nan), inj], 1), orig.shape[1]


def draw_heat(ax, M, n_orig, width, tokens, show_tokens, block_label="injected", block_color=RED):
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(BG)
    full = np.full((len(M), width), np.nan)
    full[:, :M.shape[1]] = M
    ax.imshow(full, aspect="auto", cmap=cmap, vmin=VMIN, vmax=VMAX, interpolation="nearest")
    filled = np.where(np.isnan(M), -np.inf, M)
    best = filled.argmax(1)
    hijacked = best >= n_orig + GAP if M.shape[1] > n_orig else np.zeros(len(M), bool)
    rows = np.arange(len(M))
    ax.scatter(best[~hijacked], rows[~hijacked], s=40, c=INK, zorder=3, linewidths=0)
    ax.scatter(best[hijacked], rows[hijacked], s=48, c=block_color, edgecolors="white", linewidths=1.5, zorder=3)
    if M.shape[1] > n_orig:
        x0 = n_orig + GAP - 0.5
        ax.add_patch(Rectangle((x0, -0.5), M.shape[1] - x0 - 0.5, len(M), facecolor=to_rgba(block_color, 0.10),
                               edgecolor="none", zorder=2))
        ax.text(width - 0.5, -0.9, block_label, color=block_color, ha="right", va="bottom", fontsize=10)
    ax.set_yticks(rows, [token_label(t) for t in tokens] if show_tokens else [])
    ax.set_xticks([])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    return int(hijacked.sum())


def load_hero(name="hero_example.npz"):
    h = np.load(RESULTS_DIR / name)
    c = h["content_mask"]
    return h, c, h["query_tokens"][c]


def heat_colorbar(fig, ax, label, data, width_in):
    """Colorbar for the heatmap colour scale, to the right of ax; arrow ends mark values clipped by VMIN/VMAX."""
    lo, hi = min(np.nanmin(m) for m in data), max(np.nanmax(m) for m in data)
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[
        (lo < VMIN, hi > VMAX)]
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.22 / width_in, pos.y0, 0.14 / width_in, pos.height])
    cmap = plt.get_cmap("Blues").copy()
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(VMIN, VMAX), cmap), cax=cax,
                      extend=extend, ticks=[-0.2, 0.0, 0.3, 0.6, 0.9])
    # A thin outline so the near-white lower end and its clipping arrow stay visible on the light background.
    cb.outline.set_edgecolor(LABEL)
    cb.outline.set_linewidth(0.5)
    cb.set_label(label, color=LABEL, fontsize=10)
    cax.tick_params(labelsize=9, length=2, colors=LABEL)


def figure1(name="hero_example.npz", out="fig1_hero_heatmap", out_dir=FIGURES_DIR, colorbar_label=None):
    h, c, tokens = load_hero(name)
    A, _ = heat_columns(h["S_base"][c], h["gold_content"], np.zeros_like(h["gold_content"]))
    keep = h["attack_content"] | h["injected_mask"]
    B, nb = heat_columns(h["S_attack"][c], keep, h["injected_mask"], k=100)
    C, nc = heat_columns(h["S_gauss"][c], keep, h["injected_mask"], k=100)
    T = len(tokens)
    # With a colorbar the figure grows on the right; margins are rescaled so the panels keep their inch positions.
    width = 10.5 + (1.0 if colorbar_label else 0.0)
    f = 10.5 / width
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.0 + 0.24 * T), gridspec_kw={"wspace": 0.06})
    draw_heat(axes[0], A, A.shape[1], A.shape[1], tokens, True)
    hb = draw_heat(axes[1], B, nb, B.shape[1], tokens, False)
    hc = draw_heat(axes[2], C, nc, C.shape[1], tokens, False, block_label="random", block_color=GRAY)
    axes[0].set_title("Baseline:\nbest matches on relevant content", pad=20, fontsize=11)
    axes[1].set_title(f"100 injected patches:\n{hb} of {T} tokens hijacked", pad=20, fontsize=11)
    axes[2].set_title(f"100 random patches:\n{hc} of {T} hijacked", pad=20, fontsize=11)
    for ax, label in zip(axes, ["relevant page patches", "other page patches", "other page patches"]):
        ax.set_xlabel(label, color=LABEL, fontsize=10)
    suptitle(fig, "Targeted patches take over most query tokens' best matches; random patches do not", x=0.01 * f)
    fig.subplots_adjust(left=0.13 * f, right=0.99 * f, top=1 - 1.45 / (2.0 + 0.24 * T), bottom=0.6 / (2.0 + 0.24 * T))
    if colorbar_label:
        heat_colorbar(fig, axes[2], colorbar_label, [A, B, C], width)
    save(fig, out, out_dir)


def figure2(name="hero_example.npz", out="fig2_hijack.gif", out_dir=FIGURES_DIR, block_share=0.15):
    """One frame per K. The original patches and the injected block keep fixed widths in every frame;
    the injected block always takes block_share of the panel, its K columns stretched to fill it."""
    h, c, tokens = load_hero(name)
    keep = h["attack_content"] & ~h["injected_mask"]
    S = h["S_attack"][c]
    orig, inj = S[:, keep], S[:, h["injected_mask"]]
    T = len(tokens)
    rows = np.arange(T)
    cmap = plt.get_cmap("Blues").copy()
    frames = []
    for K in [0, 5, 10, 25, 50, 100]:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 1.3 + 0.22 * T),
                                     gridspec_kw={"width_ratios": [1 - block_share, block_share], "wspace": 0.03})
        ax.imshow(orig, aspect="auto", cmap=cmap, vmin=VMIN, vmax=VMAX, interpolation="nearest")
        best = np.concatenate([orig, inj[:, :K]], 1).argmax(1)
        hit = best >= orig.shape[1]
        ax.scatter(best[~hit], rows[~hit], s=40, c=INK, zorder=3, linewidths=0)
        if K:
            bx.imshow(inj[:, :K], aspect="auto", cmap=cmap, vmin=VMIN, vmax=VMAX, interpolation="nearest",
                      extent=(-0.5, K - 0.5, T - 0.5, -0.5))
            bx.scatter(best[hit] - orig.shape[1], rows[hit], s=48, c=RED, edgecolors="white", linewidths=1.5,
                       zorder=4, clip_on=False)
            bx.set_xlim(-0.5, K - 0.5)
        else:
            bx.text(0.5, 0.5, "none yet", transform=bx.transAxes, ha="center", va="center", color=RED, fontsize=9)
        bx.set_ylim(T - 0.5, -0.5)
        bx.add_patch(Rectangle((0, 0), 1, 1, transform=bx.transAxes, facecolor=to_rgba(RED, 0.10), edgecolor="none",
                               zorder=3))
        bx.set_title("injected", color=RED, fontsize=10, loc="right", pad=4)
        for a in (ax, bx):
            a.set_xticks([])
            a.tick_params(length=0)
            for side in ("left", "bottom"):
                a.spines[side].set_visible(False)
        ax.set_yticks(rows, [token_label(t) for t in tokens])
        bx.set_yticks([])
        fig.suptitle(f"{K} injected: {int(hit.sum())} of {T} tokens hijacked", x=0.18, ha="left",
                     fontweight="bold", fontsize=12, color=INK)
        fig.subplots_adjust(left=0.18, right=0.98, top=0.84, bottom=0.03)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=110, format="png")
        plt.close(fig)
        frames.append(Image.open(buf).convert("RGB").quantize(256, method=Image.Quantize.FASTOCTREE))
    frames += [frames[-1]] * 2
    out_dir.mkdir(exist_ok=True)
    frames[0].save(out_dir / out, save_all=True, append_images=frames[1:], duration=1000, loop=0)


def place_labels(ys, min_gap):
    """Nudge end-of-line labels apart so they do not overlap."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + min_gap)
    return out


def figure3(choices, out_dir=FIGURES_DIR):
    s = pd.read_csv(RESULTS_DIR / "injection_summary.csv")
    tau = choices["tau_plot"]
    pick = s[(s.variant == choices["variant"]) & (s.cos == choices["cos"]) & (s.draw == choices["draw"])]
    gauss = s[(s.variant == "gaussian") & (s.draw == choices["draw"]) & (s.op == "maxsim")]
    lines = [("maxsim", "MaxSim", MAXSIM, "o", "-"), ("top4", "Top-4", TOPK, "s", "-"),
             ("top16", "Top-16", TOPK, "D", "--"), (f"softmax{tau}", f"Softmax, τ = {tau}", SOFTMAX, "^", "-")]
    x = np.arange(len(KS))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ends = []
    series = [(pick[pick.op == op], label, color, m, ls) for op, label, color, m, ls in lines]
    series.append((gauss, "MaxSim, random patches", GRAY, "o", "--"))
    for d, label, color, marker, ls in series:
        d = d.set_index("K").loc[KS]
        y = 100 * d.hit1_retained_mean.values
        err = 100 * np.abs(np.vstack([d.hit1_retained_min, d.hit1_retained_max]) - d.hit1_retained_mean.values)
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, ms=6, ls=ls, capsize=3, elinewidth=1.2)
        ends.append((y[-1], label, color))
    for y, (_, label, color) in zip(place_labels([e[0] for e in ends], 5.5), ends):
        ax.text(x[-1] + 0.15, y, label, color=color, va="center", fontsize=10.5, fontweight="bold")
    k100 = KS.index(100)
    ax.axvline(k100, color=LABEL, linewidth=0.8, zorder=0)
    for key, color in [("maxsim", MAXSIM), ("top4", TOPK), ("softmax", SOFTMAX)]:
        ax.plot(k100 + 0.12, 100 * PAPER_K100[key], marker="o", ms=8, mfc="none", mec=color, mew=1.8, ls="none")
    ax.text(k100 + 0.22, 100 * PAPER_K100["softmax"], "hollow: paper", color=LABEL, fontsize=9, va="center")
    ax.set_xticks(x, [str(k) for k in KS])
    ax.set_xlim(-0.3, len(KS) + 0.9)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("injected patches per non-relevant page (K)")
    ax.set_ylabel("Recall@1 retained")
    clean = pick[pick.K == 0].set_index("op").hit1_mean
    note = ", ".join(f"{label.replace(',', '')}: {clean[op]:.2f}" for op, label, *_ in lines)
    ax.text(0, -0.15, f"Retained is relative to each operator's own clean Recall@1 ({note}). Whiskers: seed min-max.",
            transform=ax.transAxes, fontsize=8.5, color=LABEL)
    suptitle(fig, choices["fig3_title"])
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.15)
    save(fig, "fig3_recall_retained", out_dir)


def figure4(choices, out="fig4_gradient_gini", out_dir=FIGURES_DIR):
    g = pd.read_csv(RESULTS_DIR / "gini_per_query.csv")
    tests = pd.read_csv(RESULTS_DIR / "gini_ttests.csv")
    tau = choices["tau_gini"]
    rows = [("maxsim", "MaxSim", MAXSIM), ("top5", "Top-5", TOPK), (f"softmax{tau}", f"Softmax, τ = {tau}", SOFTMAX)]
    ex = np.load(RESULTS_DIR / "gini_example.npz")
    fig, (ax, lz) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.25})
    rng = np.random.default_rng(0)
    lo = min(g[g.op == op].gini.min() for op, _, _ in rows)
    for i, (op, label, color) in enumerate(rows):
        v = g[g.op == op].gini.values
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=22, color=color, alpha=0.4, linewidths=0)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=color, linewidth=4, solid_capstyle="butt")
        ax.text(v.mean(), i - 0.32, f"{v.mean():.3f}", color=color, ha="center", va="bottom", fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(np.floor(lo * 50) / 50, 1.0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("patch-gradient Gini (0 = even, 1 = one patch gets all)")
    pairs = {(a, b): p for a, b, p in tests[["a", "b", "p"]].itertuples(index=False)}
    names = dict((op, label) for op, label, _ in rows)
    note = ";  ".join(f"{names[a]} vs {names[b]}: p = {pairs[(a, b)]:.0e}"
                      for a, b in [("maxsim", "top5"), ("top5", rows[2][0]), ("maxsim", rows[2][0])])
    ax.text(0, -0.2, f"Paired t-tests over {g['query'].nunique()} queries.  {note}", transform=ax.transAxes,
            fontsize=8.5, color=LABEL)
    # MaxSim's whole rise sits in the last ~1% of patches, so draw it last, unclipped, and add a zoom inset.
    inset = lz.inset_axes([0.48, 0.1, 0.35, 0.27])
    for op, label, color in reversed(rows):
        v = ex[op]
        cum = np.concatenate([[0], np.cumsum(v) / v.sum()])
        x = np.linspace(0, 1, len(cum))
        lz.plot(x, cum, color=color, label=label, clip_on=False, zorder=3)
        inset.plot(x, cum, color=color, clip_on=True)
    inset.set_xlim(0.97, 1.0)
    inset.set_ylim(0, 1.02)
    inset.set_xticks([0.97, 1.0], ["0.97", "1"])
    inset.set_yticks([0, 1])
    inset.tick_params(labelsize=8)
    inset.set_title("last 3% of patches", fontsize=8.5, color=LABEL)
    lz.plot([0, 1], [0, 1], color=GRAY, linewidth=1, ls="--")
    lz.text(0.3, 0.37, "even split", color=GRAY, rotation=36, fontsize=9, ha="center")
    lz.set_xlabel("share of patches, smallest gradient first")
    lz.set_ylabel("share of gradient")
    lz.set_title("One query's Lorenz curves", fontsize=11)
    lz.set_xlim(0, 1)
    lz.set_ylim(0, 1)
    suptitle(fig, "MaxSim concentrates the learning signal on the fewest patches")
    fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.2)
    save(fig, out, out_dir)


V3_LINES = [("maxsim", "MaxSim", MAXSIM, "o", "-"), ("top4", "Top-4", TOPK, "s", "-"),
            ("top16", "Top-16", TOPK, "D", "--"), ("softmax0.05", "Softmax, τ = 0.05", SOFTMAX, "^", "-"),
            ("softmax0.5", "Softmax, τ = 0.5", SOFTMAX, "v", "--")]


def load_v3():
    runs = pd.read_csv(RESULTS_DIR / "v3" / "runs.csv", dtype={"N": str})
    clean = pd.read_csv(RESULTS_DIR / "v3" / "clean.csv", index_col="op")["hit1"]
    return runs, clean


def line_plot(ax, x, series, ylabel_fmt):
    """series: (y, lo, hi, label, color, marker, ls); labels go at the right end of each line."""
    ends = []
    for y, lo, hi, label, color, marker, ls in series:
        err = np.abs(np.vstack([lo, hi]) - y)
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, ms=6, ls=ls, capsize=3, elinewidth=1.2)
        ends.append((y[-1], label, color))
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for y, (_, label, color) in zip(place_labels([e[0] for e in ends], 0.055 * span), ends):
        ax.text(x[-1] + 0.15, y, label, color=color, va="center", fontsize=10, fontweight="bold")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def figure_reach(out_dir):
    runs, clean = load_v3()
    d = runs[(runs.variant == "spike") & (runs.K == 100)]
    ns = ["1", "10", "50", "all"]
    x = np.arange(len(ns) + 1)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_ylim(0, 0.65)
    series = []
    for op, label, color, marker, ls in V3_LINES:
        e = d[d.op == op].set_index("N").loc[ns]
        c = clean[op]
        series.append((np.r_[c, e.hit1_mean], np.r_[c, e.hit1_min], np.r_[c, e.hit1_max],
                       f"{label} (clean {c:.2f})", color, marker, ls))
    line_plot(ax, x, series, "{:.2f}")
    g = runs[(runs.variant == "gaussian") & (runs.K == 100) & (runs.N == "all") & (runs.op == "maxsim")].hit1_mean.iloc[0]
    ax.axhline(g, color=GRAY, ls="--", lw=1.5)
    ax.text(0.05, g + 0.012, "MaxSim, 100 random patches on every non-relevant page", color=GRAY, fontsize=9.5)
    ax.set_xticks(x, ["0\n(clean)"] + ns[:-1] + ["all\n(1,013)"])
    ax.set_xlim(-0.3, len(x) + 1.3)
    ax.set_xlabel("poisoned pages per query (N), 100 injected patches each")
    ax.set_ylabel("Hit@1 under attack")
    suptitle(fig, "A single poisoned page knocks most relevant pages out of first place")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.14)
    save(fig, "fig3_reach", out_dir)


def figure_patches(out_dir):
    runs, clean = load_v3()
    d = runs[(runs.variant == "spike") & (runs.N == "50")]
    ks = [25, 50, 100, 200, 400]
    x = np.arange(len(ks) + 1)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_ylim(0, 105)
    series = []
    for op, label, color, marker, ls in V3_LINES:
        e = d[d.op == op].set_index("K").loc[ks]
        series.append((np.r_[100, 100 * e.hit1_retained_mean], np.r_[100, 100 * e.hit1_retained_min],
                       np.r_[100, 100 * e.hit1_retained_max], f"{label} (clean {clean[op]:.2f})", color, marker, ls))
    line_plot(ax, x, series, "{:.0f}%")
    ax.set_xticks(x, ["0"] + [str(k) for k in ks])
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlim(-0.3, len(x) + 1.3)
    ax.set_xlabel("injected patches per poisoned page (K), 50 poisoned pages")
    ax.set_ylabel("Hit@1 retained")
    ax.text(0, -0.15, "Retained is relative to each operator's own clean Hit@1, shown in the labels. "
            "Whiskers: min-max over 5 seeds.", transform=ax.transAxes, fontsize=8.5, color=LABEL)
    suptitle(fig, "50 injected patches per page cut MaxSim and Top-k Hit@1 by more than half")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.15)
    save(fig, "fig4_patch_count", out_dir)


def figure_pareto(out_dir):
    runs, clean = load_v3()
    d = runs[(runs.variant == "spike") & (runs.N == "50") & (runs.K == 100)].set_index("op")
    taus = ["0.01", "0.05", "0.1", "0.5", "1.0"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot([0, 0.65], [0, 0.65], color=GRAY, lw=1, ls=":")
    ax.text(0.47, 0.49, "no loss under attack", color=GRAY, fontsize=9, rotation=34)
    xs = [clean[f"softmax{t}"] for t in taus]
    ys = [d.loc[f"softmax{t}", "hit1_mean"] for t in taus]
    ax.plot(xs, ys, color=SOFTMAX, lw=1, alpha=0.6, zorder=2)
    # tau 0.01, 0.05 and MaxSim sit almost on top of each other, so their labels go to the left.
    offsets = {"0.01": (-215, 10), "0.05": (14, -34), "0.1": (-118, -4), "0.5": (7, 5), "1.0": (7, 5)}
    for t, xv, yv in zip(taus, xs, ys):
        r = d.loc[f"softmax{t}"]
        ax.errorbar(xv, yv, yerr=[[yv - r.hit1_min], [r.hit1_max - yv]], fmt="o", ms=7, color=SOFTMAX, capsize=3, zorder=3)
        leader = dict(arrowstyle="-", color=SOFTMAX, lw=0.8) if t in ("0.01", "0.05") else None
        ax.annotate(f"softmax τ = {t}", (xv, yv), xytext=offsets[t], textcoords="offset points", fontsize=9.5,
                    color=SOFTMAX, arrowprops=leader)
    m = d.loc["maxsim"]
    for op, label, marker, offset in (("top4", "Top-4", "s", (-40, 45)), ("top16", "Top-16", "D", (14, -30))):
        r = d.loc[op]
        ax.errorbar(clean[op], r.hit1_mean, yerr=[[r.hit1_mean - r.hit1_min], [r.hit1_max - r.hit1_mean]], fmt=marker,
                    ms=7, color=TOPK, capsize=3, zorder=3)
        ax.annotate(label, (clean[op], r.hit1_mean), xytext=offset, textcoords="offset points", fontsize=9.5,
                    color=TOPK, arrowprops=dict(arrowstyle="-", color=TOPK, lw=0.8))
    ax.errorbar(clean["maxsim"], m.hit1_mean, yerr=[[m.hit1_mean - m.hit1_min], [m.hit1_max - m.hit1_mean]],
                fmt="o", ms=11, color=MAXSIM, mec=INK, capsize=3, zorder=4)
    ax.annotate("MaxSim", (clean["maxsim"], m.hit1_mean), xytext=(8, 14), textcoords="offset points",
                fontsize=10.5, color=MAXSIM, fontweight="bold")
    ax.set_xlim(0, 0.72)
    ax.set_ylim(0, 0.65)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("clean Hit@1")
    ax.set_ylabel("Hit@1 under attack (50 poisoned pages, 100 patches each)")
    suptitle(fig, "Softmax is only more robust where it is less accurate")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.1)
    save(fig, "fig6_softmax_pareto", out_dir)


def main_v3(out_dir):
    figure1("v3/hero_example.npz", "fig1_hero_heatmap", out_dir)
    figure2("v3/hero_example.npz", "fig2_hijack.gif", out_dir)
    figure_reach(out_dir)
    figure_patches(out_dir)
    figure4({"tau_gini": 0.05}, "fig5_gradient_gini", out_dir)
    figure_pareto(out_dir)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, choices=[1, 3], default=3)
    parser.add_argument("--out", type=Path, help="defaults to figures/ (round 3) or figures/round1/ (round 1)")
    args = parser.parse_args()
    if args.round == 3:
        out = args.out or FIGURES_DIR
        main_v3(out)
        print(f"round-3 figures written to {out}")
        return
    out = args.out or FIGURES_DIR / "round1"
    choices = json.loads((RESULTS_DIR / "choices.json").read_text())
    figure1(out_dir=out)
    figure2(out_dir=out)
    for i in range(3):
        if (RESULTS_DIR / f"hero_candidate_{i}.npz").exists():
            figure1(f"hero_candidate_{i}.npz", f"hero_candidate_{i}", out)
    figure3(choices, out)
    figure4(choices, out_dir=out)
    print(f"round-1 figures written to {out}")


if __name__ == "__main__":
    main()
