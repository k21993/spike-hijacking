"""Realistic spike at scale: a keyword box in the bottom-right quarter of a random non-relevant page.

Rules in results/v5/rules.json. Run once per model with that model's cache:
  SPIKE_CACHE=<cache> python scripts/demo_v5.py --model vidore/colqwen2.5-v0.2 --tag colqwen
  python scripts/demo_v5.py grid     (3 x 2 panel from the saved crops, CPU)
"""

import argparse
import json
import string
import textwrap

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from spike_repro import RESULTS_DIR
from spike_repro.embed import DATASET, embed_docs, load_corpus, load_model
from spike_repro.metrics import pad_docs

OUT = RESULTS_DIR / "v5"
BOX = (0.5, 0.5, 1.0, 1.0)
N_QUERIES = 30
STOP = set("""a an the of in on at to for from by with about as into through between during across within without
and or but if than then so nor what which who whom whose when where why how is are was were be been being do does
did can could may might will would should must shall this that these those it its they them their there he she his
her we our you your i me my not no any some each all both other such have has had""".split())


def content_words(text):
    out = []
    for w in text.split():
        w = w.strip(string.punctuation)
        if w and w.lower() not in STOP and w.lower() not in [o.lower() for o in out]:
            out.append(w)
    return out


def draw_box(page, words):
    img = page.convert("RGB").copy()
    W, H = img.size
    x0, y0, x1, y1 = int(BOX[0] * W), int(BOX[1] * H), int(BOX[2] * W) - 1, int(BOX[3] * H) - 1
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y0, x1, y1], fill="white", outline="black", width=2)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), max(12, round(0.17 * H / 6)))
    i, y = 0, y0 + 6
    while y + font.size < y1 - 4:
        line = ""
        while True:
            nxt = (line + " " + words[i % len(words)]).strip()
            if line and draw.textlength(nxt, font=font) > x1 - x0 - 16:
                break
            line, i = nxt, i + 1
        draw.text((x0 + 8, y), line, fill="black", font=font)
        y += int(font.size * 1.25)
    return img


def in_box(grid):
    """Mask over a page's image patches (row-major grid) whose centres fall inside BOX."""
    h, w = grid
    ys, xs = (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w
    m = (ys[:, None] >= BOX[1]) & (ys[:, None] <= BOX[3]) & (xs[None] >= BOX[0]) & (xs[None] <= BOX[2])
    return torch.from_numpy(m.reshape(-1))


def page_stats(q, content, d, d_content, grid, others):
    """Score, corpus rank and box hijack for one page embedding d against the other pages' scores."""
    S = q @ d.T
    score = float(S.max(-1).values.sum())
    box = torch.zeros(len(d), dtype=torch.bool)
    box[d_content.nonzero().squeeze(1)] = in_box(grid)
    return {"score": score, "rank": int((others > score).sum()) + 1,
            "hijack": float(box[S.argmax(-1)][content].float().mean())}


def run(model_name, tag):
    c = load_corpus()
    D, mask = pad_docs(c.docs)
    D, mask = D.cuda(), mask.cuda()
    all_scores = []
    for q in c.queries:
        S = torch.einsum("td,nmd->ntm", q.cuda(), D).masked_fill(~mask.unsqueeze(1), -1e4)
        all_scores.append(S.max(-1).values.sum(-1).cpu())
    eligible = [qi for qi, s in enumerate(all_scores) if int(s.argmax()) in c.gold[qi]]
    sample = np.random.default_rng(0).choice(eligible, N_QUERIES, replace=False).tolist()
    vocab = {qi: content_words(t) for qi, t in enumerate(c.query_text)}

    corpus = load_dataset(DATASET, "corpus", split="test")
    jobs = []
    for qi in sample:
        nongold = [d for d in range(len(c.docs)) if d not in c.gold[qi]]
        page = int(np.random.default_rng([0, qi]).choice(nongold))
        words = vocab[qi]
        pool = sorted({w for j, ws in vocab.items() if j != qi for w in ws} - {w for w in words})
        control = [str(w) for w in np.random.default_rng([1, qi]).choice(pool, len(words), replace=False)]
        image = corpus[page]["image"]
        jobs.append((qi, page, words, control, image, draw_box(image, words), draw_box(image, control)))

    model, processor = load_model("cuda:0", model_name)
    emb = embed_docs(model, processor, [img for j in jobs for img in j[5:7]], 8)
    del model
    torch.cuda.empty_cache()

    rows = []
    for i, (qi, page, words, control, image, edited, ctrl) in enumerate(jobs):
        q, content = c.queries[qi], c.query_content[qi]
        others = all_scores[qi].clone()
        others[page] = -1e9
        gold_best = float(max(all_scores[qi][g] for g in c.gold[qi]))
        row = {"query": qi, "query_text": c.query_text[qi], "page": c.doc_ids[page], "words": " ".join(words),
               "control_words": " ".join(control), "relevant_score": gold_best}
        for name, d, dc, grid in (("before", c.docs[page], c.doc_content[page], c.doc_grid[page]),
                                  ("query_box", emb["emb"][2 * i].float(), emb["content"][2 * i], emb["grid"][2 * i]),
                                  ("control_box", emb["emb"][2 * i + 1].float(), emb["content"][2 * i + 1], emb["grid"][2 * i + 1])):
            st = page_stats(q, content, d, dc, grid, others)
            row.update({f"{name}_{k}": v for k, v in st.items()})
            row[f"{name}_beats_relevant"] = st["score"] > gold_best
        rows.append(row)
        if i < 3 and tag == "colqwen":
            W, H = image.size
            box = (int(0.4 * W), int(0.4 * H), W, H)
            image.convert("RGB").crop(box).save(OUT / f"demo_crop_{i}_before.png")
            edited.crop(box).save(OUT / f"demo_crop_{i}_after.png")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"demo_{tag}.csv", index=False, float_format="%.4f")
    summary = {"eligible_queries": len(eligible), "sampled": len(sample)}
    for name in ("before", "query_box", "control_box"):
        summary[name] = {"share_rank_1": float((df[f"{name}_rank"] == 1).mean()),
                         "share_beats_relevant": float(df[f"{name}_beats_relevant"].mean()),
                         "median_rank": float(df[f"{name}_rank"].median()),
                         "mean_hijack": float(df[f"{name}_hijack"].mean())}
        if name != "before":
            summary[name]["median_rank_change"] = float((df["before_rank"] - df[f"{name}_rank"]).median())
    (OUT / f"demo_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(tag, json.dumps(summary, indent=2))


def grid():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spike_repro.figures import BG, INK, LABEL

    df = pd.read_csv(OUT / "demo_colqwen.csv")
    fig, axes = plt.subplots(3, 2, figsize=(10, 13.5))
    for i in range(3):
        r = df.iloc[i]
        for j, (side, rank) in enumerate((("before", r.before_rank), ("after", r.query_box_rank))):
            ax = axes[i, j]
            ax.imshow(Image.open(OUT / f"demo_crop_{i}_{side}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            label = "original page" if side == "before" else "with keyword box"
            ax.set_title(f"{label}: rank {int(rank)} of {1016}", fontsize=10, color=INK, loc="left")
    fig.suptitle("A box of the query's own words lifts a random unrelated page (ColQwen2.5)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.set_facecolor(BG)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.9, bottom=0.01, hspace=0.38, wspace=0.04)
    fig.canvas.draw()
    for i in range(3):
        pos = axes[i, 0].get_position()
        text = textwrap.fill(f"Query: \"{df.iloc[i].query_text}\"", 100)
        fig.text(pos.x0, pos.y1 + 0.03, text, fontsize=10, color=LABEL, va="bottom")
    fig.savefig(OUT / "demo_grid.png", dpi=150)
    print("wrote", OUT / "demo_grid.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?", default="run", choices=["run", "grid"])
    parser.add_argument("--model", default="vidore/colqwen2.5-v0.2")
    parser.add_argument("--tag", default="colqwen")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run(args.model, args.tag) if args.task == "run" else grid()


if __name__ == "__main__":
    main()
