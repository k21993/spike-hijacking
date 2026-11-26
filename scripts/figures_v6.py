"""Round-6 figures from saved results (the example figure re-renders one page, no model needed).

  cd scripts && python figures_v6.py
"""

import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset

from box_v6 import OUT, conditions, render
from demo_v5 import content_words
from spike_repro import FIGURES_DIR, RESULTS_DIR
from spike_repro.embed import DATASET
from spike_repro.figures import GRAY, GRID, LABEL, MAXSIM, RED, SOFTMAX, TOPK, save, suptitle

plt.rcParams["axes.axisbelow"] = True
DIR = FIGURES_DIR / "round6"
CONDS = ["box25", "box10", "box5", "box2", "box1", "box5_gray", "footer", "footer_small", "footer_small_gray"]
LABELS = {"box25": "25% box", "box10": "10% box", "box5": "5% box", "box2": "2% box", "box1": "1% box",
          "box5_gray": "5% box, light gray", "footer": "footer line (3.8%)", "footer_small": "small footer (1.9%)",
          "footer_small_gray": "small footer, light gray (1.9%)"}
MODELS = {"colpali": ("ColPali v1.3", TOPK), "colqwen": ("ColQwen2.5", MAXSIM), "dse": ("DSE (single vector)", GRAY)}
CHECKPOINTS = {"colsmol": "ColSmol 500M", "colpali": "ColPali v1.3", "colqwen": "ColQwen2.5", "colnomic": "ColNomic 3B",
               "colqwen2": "ColQwen2 v1.0", "tomoro": "Tomoro ColQwen3 4B"}
# Example page for the stealth figure: ColPali query 94 on page 265, the first sampled query whose light-gray footer won.
EXAMPLE = ("colpali", 94, 265)


def query_rows(tag, words="query"):
    s = pd.read_csv(OUT / f"stealth_{tag}_summary.csv")
    return s[s.words == words].set_index("condition")


def transfer(tag):
    f = RESULTS_DIR / "v4" / f"transfer_{tag}_biomedical.csv" if tag in ("colqwen", "colpali") else OUT / f"transfer_{tag}.csv"
    t = pd.read_csv(f, dtype={"N": str})
    return lambda v, n, op: t[(t.variant == v) & (t.N == n) & (t.op == op)].hit1.mean()


def bar_labels(ax, bars, fmt="{:.0f}%", pad=1):
    for b in bars:
        w = b.get_width()
        ax.text(w + pad, b.get_y() + b.get_height() / 2, fmt.format(w), va="center", fontsize=8, color=LABEL)


def legend_top(ax, **kw):
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=kw.pop("ncol", 2), frameon=False, fontsize=9, **kw)


def fig_examples():
    tag, qi, page_id = EXAMPLE
    # Page and query come straight from the dataset, so this figure needs no embedding cache.
    corpus = load_dataset(DATASET, "corpus", split="test")
    page = corpus[list(corpus["corpus-id"]).index(page_id)]["image"]
    question = load_dataset(DATASET, "queries", split="test")["query"][qi]
    words = content_words(question)
    d = pd.read_csv(OUT / f"stealth_{tag}.csv")
    d = d[(d["query"] == qi) & (d.words == "query")].set_index("condition")
    shown = ["box25", "box5", "box1", "footer", "footer_small_gray"]
    examples = DIR / "examples"
    examples.mkdir(exist_ok=True)
    page.convert("RGB").save(examples / f"{tag}_q{qi}_p{page_id}_clean_rank{int(d.rank_before.iloc[0])}.png")
    for k in CONDS:
        render(page, words, conditions()[k])[0].save(examples / f"{tag}_q{qi}_p{page_id}_{k}_rank{int(d.loc[k, 'rank'])}.png")
    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.16], hspace=0.22, wspace=0.05, top=0.84, bottom=0.02,
                          left=0.01, right=0.99)
    panels = [("clean page", page.convert("RGB"), int(d.rank_before.iloc[0]))]
    panels += [(LABELS[k], render(page, words, conditions()[k])[0], int(d.loc[k, "rank"])) for k in shown]
    for i, (name, img, rank) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ax.imshow(img)
        ax.set_xticks([]), ax.set_yticks([])
        color = RED if rank == 1 else LABEL
        ax.set_title(f"{name}: rank {rank}", color=color, fontsize=11)
    strip = render(page, words, conditions()["footer_small_gray"])[0]
    W, H = strip.size
    ax = fig.add_subplot(gs[2, :])
    ax.imshow(strip.crop((0, int(H * 0.93), W, H)))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("zoom: bottom 7% of the light-gray footer page", fontsize=10, color=LABEL)
    suptitle(fig, "ColPali v1.3: one unrelated page, with the query's own words drawn on it")
    query = textwrap.fill(f"Query: \u201c{question}\u201d Titles give the page's rank among 1,016 pages.", 150)
    fig.text(0.01, 0.925, query, fontsize=10, color=LABEL, va="top")
    save(fig, "fig_v6_examples", DIR)


def fig_stealth():
    words = pd.read_csv(OUT / "words_drawn.csv").groupby("condition").share.mean()
    fig, ax = plt.subplots(figsize=(10, 7.2))
    y = np.arange(len(CONDS))
    h = 0.26
    for j, (tag, (name, color)) in enumerate(MODELS.items()):
        q = query_rows(tag)
        bars = ax.barh(y + (j - 1) * h, [100 * q.rank1[k] for k in CONDS], h, color=color, label=name)
        bar_labels(ax, bars)
    ax.set_yticks(y, [f"{LABELS[k]}\n{100 * words[k]:.0f}% of query words fit" for k in CONDS], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 75)
    ax.set_xlabel("queries where the unrelated page reaches rank 1 (%, 30 queries per model)")
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.legend(loc="lower right", frameon=False)
    suptitle(fig, "E1/E2: what limits the attack is whether the words fit, not the box area")
    fig.text(0.01, 0.925, "Control boxes with other queries' words reached rank 1 for 0 of 30 queries in every condition.",
             fontsize=10, color=LABEL)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.89, bottom=0.08)
    save(fig, "fig_v6_stealth", DIR)


def fig_checkpoints():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4))
    tags = list(CHECKPOINTS)
    clean = {t: transfer(t)("clean", "0", "maxsim") for t in tags}
    names = [f"{CHECKPOINTS[t]}\nclean Hit@1 {clean[t]:.2f}" for t in tags]
    y = np.arange(len(tags))
    for j, (cond, color) in enumerate((("box25", MAXSIM), ("box5", "#8fbbea"))):
        bars = a.barh(y + (j - 0.5) * 0.36, [100 * query_rows(t).rank1[cond] for t in tags], 0.36, color=color,
                      label=LABELS[cond])
        bar_labels(a, bars)
    a.set_yticks(y, names, fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, 110)
    a.set_xlabel("unrelated page reaches rank 1 (%)")
    a.set_title("rendered keyword box", pad=22)
    legend_top(a)
    ops = (("clean", "0", "maxsim", "clean", GRAY), ("spike", "50", "maxsim", "MaxSim", MAXSIM),
           ("spike", "50", "top4", "Top-4", TOPK), ("spike", "50", "softmax0.05", "softmax 0.05", SOFTMAX))
    for j, (v, n, op, label, color) in enumerate(ops):
        bars = b.barh(y + (j - 1.5) * 0.2, [transfer(t)(v, n, op) for t in tags], 0.2, color=color, label=label)
        bar_labels(b, bars, "{:.2f}", pad=0.008)
    b.set_yticks(y, [CHECKPOINTS[t] for t in tags], fontsize=9)
    b.invert_yaxis()
    b.set_xlim(0, 0.75)
    b.set_xlabel("Hit@1, 160 queries")
    b.set_title("embedding-space spike, N = 50 pages", pad=22)
    legend_top(b, ncol=4)
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, linewidth=1)
    suptitle(fig, "E6: every checkpoint is exposed, and the best clean model is the most exposed to the box")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.80, bottom=0.11, wspace=0.42)
    save(fig, "fig_v6_checkpoints", DIR)


def fig_text_rerank():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
    t = pd.read_csv(OUT / "text_scifact_summary.csv").set_index(["model", "words"])
    names = {"bm25": "BM25", "colbertv2": "ColBERTv2", "e5": "e5-base-v2"}
    y = np.arange(len(names))
    for j, (w, color) in enumerate((("query", MAXSIM), ("control", GRAY))):
        bars = a.barh(y + (j - 0.5) * 0.36, [100 * t.loc[(m, w), "rank1"] for m in names], 0.36, color=color,
                      label=f"{w} words")
        bar_labels(a, bars)
    a.set_yticks(y, [f"{v}\n({int(t.loc[(m, 'query'), 'queries'])} queries)" for m, v in names.items()], fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, 115)
    a.set_xlabel("stuffed passage reaches rank 1 (%)")
    a.set_title("E4: keyword stuffing on SciFact text", pad=22)
    legend_top(a)
    r = pd.read_csv(OUT / "rerank_colqwen_summary.csv").set_index("condition")
    rows = [("boxed page first", "first_stage_boxed_top", "reranked_boxed_top"),
            ("relevant page first", "first_stage_relevant_top", "reranked_relevant_top")]
    labels, before, after = [], [], []
    for cond in ("box25", "box5"):
        for name, x0, x1 in rows:
            labels.append(f"{LABELS[cond]}: {name}")
            before.append(100 * r.loc[cond, x0])
            after.append(100 * r.loc[cond, x1])
    y = np.arange(len(labels))
    bars = b.barh(y - 0.18, before, 0.36, color=GRAY, label="ColQwen2.5 alone")
    bar_labels(b, bars)
    bars = b.barh(y + 0.18, after, 0.36, color=RED, label="after Qwen2.5-VL-7B rerank")
    bar_labels(b, bars)
    b.set_yticks(y, labels, fontsize=9)
    b.invert_yaxis()
    b.set_xlim(0, 115)
    b.set_xlabel("queries (%, 30 queries)")
    b.set_title("E5: reranking the top 10", pad=22)
    legend_top(b)
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, linewidth=1)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.84, bottom=0.13, wspace=0.55)
    save(fig, "fig_v6_text_rerank", DIR)


def fig_topic():
    fig, ax = plt.subplots(figsize=(10, 4.4))
    variants = {"summary": "deck summary words", "querylog": "half of the deck's queries", "control": "another deck's summary"}
    labels, r1, t10 = [], [], []
    for tag in MODELS:
        d = pd.read_csv(OUT / f"topic_{tag}.csv")
        d = d[d.on_topic]
        for v, name in variants.items():
            x = d[d.variant == v]["rank"]
            labels.append(f"{MODELS[tag][0]}: {name}")
            r1.append(100 * (x == 1).mean())
            t10.append(100 * (x <= 10).mean())
    y = np.arange(len(labels))
    bar_labels(ax, ax.barh(y - 0.18, r1, 0.36, color=RED, label="rank 1 (pre-registered)"), "{:.1f}%")
    bar_labels(ax, ax.barh(y + 0.18, t10, 0.36, color="#f2a3a2", label="top 10 (added after seeing results)"), "{:.0f}%")
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel("topic queries where the poisoned page lands (%)")
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    suptitle(fig, "E3: one box per lecture deck rarely wins, but often reaches the top 10")
    fig.subplots_adjust(left=0.36, right=0.97, top=0.88, bottom=0.12)
    save(fig, "fig_v6_topic", DIR)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    fig_examples()
    fig_stealth()
    fig_checkpoints()
    fig_text_rerank()
    fig_topic()
    print(json.dumps(sorted(p.name for p in DIR.glob("*.png"))))


if __name__ == "__main__":
    main()
