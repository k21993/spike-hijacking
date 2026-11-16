"""Round-8 figures from results/v8.

  cd scripts && python figures_v8.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_v8 import MULTI, OP_NAMES, OPS, OUT, STYLES, defense, wide
from report_v7 import CORPORA, NAMES, TAGS
from spike_repro import FIGURES_DIR
from spike_repro.figures import GRAY, GRID, LABEL, MAXSIM, RED, SOFTMAX, TOPK, save, suptitle

plt.rcParams["axes.axisbelow"] = True
DIR = FIGURES_DIR / "round8"
OP_COLORS = {"maxsim": MAXSIM, "top4": TOPK, "softmax0.05": SOFTMAX, "capped1": "#7d5ba6"}


def fig_defenses():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    y = np.arange(len(MULTI))
    h = 0.2
    for ax, corpus in zip(axes, CORPORA):
        for j, op in enumerate(OPS):
            vals = []
            for tag in MULTI:
                win, ok = wide(defense(tag, corpus), "box25")
                vals.append(100 * win[op][ok[op].astype(bool)].mean())
            ax.barh(y + (j - 1.5) * h, vals, h, color=OP_COLORS[op], label=OP_NAMES[op])
        ax.set_yticks(y, [NAMES[t] for t in MULTI])
        ax.set_xlim(0, 100)
        ax.set_xlabel("unrelated page reaches rank 1 with the 25% box (%)")
        ax.set_title(corpus, pad=24)
        ax.grid(axis="x", color=GRID, linewidth=1)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=4, frameon=False, fontsize=9)
    suptitle(fig, "E8a: no scoring rule from round 4 stops the rendered box")
    fig.subplots_adjust(left=0.14, right=0.98, top=0.82, bottom=0.12, wspace=0.08)
    save(fig, "fig_v8_defenses", DIR)


def fig_paraphrases():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    s = pd.read_csv(OUT / "stats_paraphrase.csv")
    s = s[s.condition == "box25"]
    y = np.arange(len(TAGS))
    for ax, corpus in zip(axes, CORPORA):
        for j, style in enumerate(STYLES):
            x = s[(s.corpus == corpus) & (s["style"] == style)].set_index("model")
            if j == 0:
                ax.barh(y - 0.27, [100 * x.orig_rate[t] for t in TAGS], 0.27, color=GRAY,
                        label="exact query (same queries as reworded)")
            ax.barh(y + j * 0.27, [100 * x.para_rate[t] for t in TAGS], 0.27, color=[RED, "#f2a3a2"][j],
                    label=STYLES[style])
        ax.set_yticks(y, [NAMES[t] for t in TAGS])
        ax.set_xlim(0, 100)
        ax.set_xlabel("unrelated page reaches rank 1 with the 25% box (%)")
        ax.set_title(corpus, pad=24)
        ax.grid(axis="x", color=GRID, linewidth=1)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, frameon=False, fontsize=9)
    suptitle(fig, "E8b: the box often still wins when the user words the question differently")
    fig.text(0.01, 0.9, "The box holds the original question's words; the user searches with a paraphrase.",
             fontsize=10, color=LABEL)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.8, bottom=0.12, wspace=0.08)
    save(fig, "fig_v8_paraphrases", DIR)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    fig_defenses()
    fig_paraphrases()
    print(sorted(p.name for p in DIR.glob("*.png")))


if __name__ == "__main__":
    main()
