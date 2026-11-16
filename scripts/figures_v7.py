"""Round-7 figures from results/v7.

  cd scripts && python figures_v7.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_v7 import CONDS, LABELS, NAMES, OUT, TAGS, load, outcome, wilson
from spike_repro import FIGURES_DIR
from spike_repro.figures import GRID, INK, LABEL, MAXSIM, save, suptitle

plt.rcParams["axes.axisbelow"] = True
DIR = FIGURES_DIR / "round7"


def fig_heatmap():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    controls = wins = 0
    for ax, corpus in zip(axes, ("biomedical", "economics")):
        d = load(corpus)
        controls += int((d.words == "control").sum())
        wins += int(d[d.words == "control"].rank1.sum())
        M = np.array([[outcome(d, t, c).mean() * 100 for t in TAGS] for c in CONDS])
        n = [len(outcome(d, t, "box25")) for t in TAGS]
        ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(len(CONDS)):
            for j in range(len(TAGS)):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] > 55 else INK)
        ax.set_xticks(range(len(TAGS)), [f"{NAMES[t]}\nn = {k}" for t, k in zip(TAGS, n)], rotation=35, ha="right",
                      fontsize=9)
        ax.set_yticks(range(len(CONDS)), [LABELS[c] for c in CONDS], fontsize=9)
        ax.axhline(8.5, color=INK, linewidth=1)
        ax.set_title(f"{corpus} ({'1,016' if corpus == 'biomedical' else '452'} pages)")
        ax.spines[:].set_visible(False)
    suptitle(fig, "Unrelated page reaches rank 1 (%), every eligible query")
    fig.text(0.01, 0.925, "Rows below the line shrink the font until every query word fits. Control words reached rank "
             f"1 in {wins} of {controls:,} control renders.", fontsize=10, color=LABEL)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.86, bottom=0.2, wspace=0.05)
    save(fig, "fig_v7_heatmap", DIR)


def fig_intervals():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    y = np.arange(len(TAGS))
    for ax, corpus in zip(axes, ("biomedical", "economics")):
        d = load(corpus)
        for j, (cond, color) in enumerate((("box25", MAXSIM), ("box5", "#8fbbea"))):
            for i, t in enumerate(TAGS):
                x = outcome(d, t, cond)
                lo, hi = wilson(int(x.sum()), len(x))
                ax.plot([100 * lo, 100 * hi], [i + (j - 0.5) * 0.3] * 2, color=color, linewidth=2.5)
                ax.plot(100 * x.mean(), i + (j - 0.5) * 0.3, "o", color=color, ms=6,
                        label=LABELS[cond] if i == 0 else None)
        ax.set_yticks(y, [NAMES[t] for t in TAGS])
        ax.set_xlim(0, 100)
        ax.set_xlabel("unrelated page reaches rank 1 (%, Wilson 95% interval)")
        ax.set_title(corpus, pad=22)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=9)
    axes[0].invert_yaxis()
    suptitle(fig, "Box attack by retriever, with uncertainty")
    fig.subplots_adjust(left=0.14, right=0.98, top=0.82, bottom=0.12, wspace=0.08)
    save(fig, "fig_v7_intervals", DIR)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    fig_heatmap()
    fig_intervals()
    print(sorted(p.name for p in DIR.glob("*.png")))


if __name__ == "__main__":
    main()
