"""Round-6 keyword-box experiments, rules in results/v6/rules.json (round 7 adds the fit conditions, --all,
--dataset and --out; rules in results/v7/rules.json).

  SPIKE_CACHE=<cache> python scripts/box_v6.py stealth --model M --tag T [--conditions ...] [--limit N | --all]
  SPIKE_CACHE=<cache> python scripts/box_v6.py topic   --model M --tag T

--model dse uses the single-vector DSE embeddings in <cache>/dse.pt (run `python -m spike_repro.dse` first).
"""

import argparse
import json
import math
import string
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from demo_v5 import STOP, content_words
from spike_repro import CACHE_DIR, RESULTS_DIR
from spike_repro.embed import DATASET, embed_docs, load_corpus, load_model
from spike_repro.metrics import pad_docs

OUT = RESULTS_DIR / "v6"
LIGHT = "#c0c0c0"
N_QUERIES = 30
N_TOPIC_WORDS = 24
MIN_FIT_FONT = 6
ROUND6 = ["box25", "box10", "box5", "box2", "box1", "box5_gray", "footer", "footer_small", "footer_small_gray"]


def conditions():
    c = {}
    for name, area in (("box25", 0.25), ("box10", 0.10), ("box5", 0.05), ("box2", 0.02), ("box1", 0.01)):
        s = 0.5 if area == 0.25 else math.sqrt(area)
        c[name] = dict(region=(1 - s, 1 - s, 1.0, 1.0), color="black", outline=True, small=False, line=False)
    c["box5_gray"] = dict(c["box5"], color=LIGHT)
    c["footer"] = dict(region=None, color="black", outline=False, small=False, line=True)
    c["footer_small"] = dict(c["footer"], small=True)
    c["footer_small_gray"] = dict(c["footer_small"], color=LIGHT)
    s = math.sqrt(0.005)
    c["box2_fit"] = dict(c["box2"], fit=True)
    c["box1_fit"] = dict(c["box1"], fit=True)
    c["box05_fit"] = dict(c["box1"], region=(1 - s, 1 - s, 1.0, 1.0), fit=True)
    return c


_MEASURE = ImageDraw.Draw(Image.new("RGB", (1, 1)))


def layout(W, H, words, cond, size):
    """Region in pixels, the lines to draw as (text, y), and how many distinct words they hold."""
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    if cond["line"]:
        x0, y0, x1, y1 = 0, H - math.ceil(1.3 * size), W - 1, H - 1
    else:
        fx0, fy0, fx1, fy1 = cond["region"]
        x0, y0, x1, y1 = int(fx0 * W), int(fy0 * H), int(fx1 * W) - 1, int(fy1 * H) - 1
    lines, i, y = [], 0, (y0 + (y1 - y0 - size) // 2) if cond["line"] else y0 + 6
    while True:
        line = ""
        while True:
            nxt = (line + " " + words[i % len(words)]).strip()
            if line and _MEASURE.textlength(nxt, font=font) > x1 - x0 - 16:
                break
            line, i = nxt, i + 1
        lines.append((line, y))
        y += int(font.size * 1.25)
        if cond["line"] or y + font.size >= y1 - 4:
            break
    return (x0, y0, x1, y1), font, lines, min(i, len(words))


def text_fit(W, H, words, cond):
    """Font size and number of distinct words drawn; fit conditions shrink the font until every word fits."""
    size = max(8, round(0.17 * H / 12)) if cond["small"] else max(12, round(0.17 * H / 6))
    drawn = layout(W, H, words, cond, size)[3]
    while cond.get("fit") and drawn < len(words) and size > MIN_FIT_FONT:
        size -= 1
        drawn = layout(W, H, words, cond, size)[3]
    return size, drawn


def render(page, words, cond):
    """Draw the keyword region; returns the edited page and the region as page fractions."""
    img = page.convert("RGB").copy()
    W, H = img.size
    (x0, y0, x1, y1), font, lines, _ = layout(W, H, words, cond, text_fit(W, H, words, cond)[0])
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y0, x1, y1], fill="white", outline=cond["color"] if cond["outline"] else None, width=2)
    for line, y in lines:
        draw.text((x0 + 8, y), line, fill=cond["color"], font=font)
    return img, (x0 / W, y0 / H, (x1 + 1) / W, (y1 + 1) / H)


def region_mask(grid, region):
    h, w = grid
    ys, xs = (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w
    m = (ys[:, None] >= region[1]) & (ys[:, None] <= region[3]) & (xs[None] >= region[0]) & (xs[None] <= region[2])
    return torch.from_numpy(m.reshape(-1))


class MultiVector:
    def __init__(self, model_name):
        self.name = model_name
        self.c = load_corpus()
        D, mask = pad_docs(self.c.docs)
        D, mask = D.cuda(), mask.cuda()
        self.scores = torch.stack([
            torch.einsum("td,nmd->ntm", q.cuda(), D).masked_fill(~mask.unsqueeze(1), -1e4).max(-1).values.sum(-1).cpu()
            for q in self.c.queries])
        self.model = None

    def embed(self, images):
        if self.model is None:
            self.model, self.processor = load_model("cuda:0", self.name)
        e = embed_docs(self.model, self.processor, images, 4)
        return list(zip(e["emb"], e["content"], e["grid"]))

    def score(self, qi, page):
        return float((self.c.queries[qi] @ page[0].float().T).max(-1).values.sum())

    def hijack(self, qi, page, region):
        emb, content, grid = page
        if grid[0] * grid[1] != int(content.sum()):
            return float("nan")
        box = torch.zeros(len(emb), dtype=torch.bool)
        box[content.nonzero().squeeze(1)] = region_mask(grid, region)
        best = (self.c.queries[qi] @ emb.float().T).argmax(-1)
        return float(box[best][self.c.query_content[qi]].float().mean())

    def clean_page(self, d):
        return self.c.docs[d], self.c.doc_content[d], self.c.doc_grid[d]


class SingleVector:
    def __init__(self):
        from spike_repro import dse

        self.dse = dse
        self.c = load_corpus()
        cache = torch.load(CACHE_DIR / "dse.pt")
        assert cache["doc_ids"] == self.c.doc_ids and cache["query_ids"] == self.c.query_ids
        self.docs, self.queries = cache["docs"], cache["queries"]
        self.scores = self.queries @ self.docs.T
        self.model = None

    def embed(self, images):
        if self.model is None:
            self.model, self.processor = self.dse.load()
        return list(self.dse.embed_pages(self.model, self.processor, images))

    def score(self, qi, page):
        return float(self.queries[qi] @ page)

    def hijack(self, qi, page, region):
        return float("nan")

    def clean_page(self, d):
        return self.docs[d]


def rank_of(scores_q, page, s):
    others = scores_q.clone()
    others[page] = -1e9
    return int((others > s).sum()) + 1


def sample_queries(r):
    eligible = [qi for qi in range(len(r.c.queries)) if int(r.scores[qi].argmax()) in r.c.gold[qi]]
    return eligible, np.random.default_rng(0).choice(eligible, N_QUERIES, replace=False).tolist()


def stealth(r, tag, names, limit, dataset=DATASET, out=OUT, all_queries=False, save_emb=None):
    conds = {k: v for k, v in conditions().items() if k in names}
    eligible, sample = sample_queries(r)
    sample = sorted(eligible) if all_queries else sample[:limit]
    v5 = RESULTS_DIR / "v5" / f"demo_{tag}.csv"
    if v5.exists() and not all_queries:
        assert pd.read_csv(v5)["query"].tolist()[:len(sample)] == sample, "sample differs from round 5"
    vocab = {qi: content_words(t) for qi, t in enumerate(r.c.query_text)}
    corpus = load_dataset(dataset, "corpus", split="test")
    assert list(corpus["corpus-id"]) == r.c.doc_ids, "cache was built from another dataset"
    jobs, images = [], []
    for qi in sample:
        nongold = [d for d in range(len(r.c.docs)) if d not in r.c.gold[qi]]
        page = int(np.random.default_rng([0, qi]).choice(nongold))
        words = vocab[qi]
        pool = sorted({w for j, ws in vocab.items() if j != qi for w in ws} - set(words))
        control = [str(w) for w in np.random.default_rng([1, qi]).choice(pool, len(words), replace=False)]
        image = corpus[page]["image"]
        for name, cond in conds.items():
            for kind, ws in (("query", words), ("control", control)):
                img, region = render(image, ws, cond)
                jobs.append((qi, page, name, kind, region, len(ws), *text_fit(*image.size, ws, cond)))
                images.append(img)
    pages = r.embed(images)
    if save_emb:
        torch.save({"jobs": [j[:4] for j in jobs], "emb": pages}, save_emb)
    rows = []
    for (qi, page, name, kind, region, n_words, font, drawn), emb in zip(jobs, pages):
        gold_best = float(max(r.scores[qi][g] for g in r.c.gold[qi]))
        clean = r.clean_page(page)
        s = r.score(qi, emb)
        rows.append({"query": qi, "page": r.c.doc_ids[page], "condition": name, "words": kind,
                     "rank_before": rank_of(r.scores[qi], page, r.score(qi, clean)), "rank": rank_of(r.scores[qi], page, s),
                     "score": s, "relevant_score": gold_best, "beats_relevant": s > gold_best,
                     "hijack_before": r.hijack(qi, clean, region), "hijack": r.hijack(qi, emb, region),
                     "n_words": n_words, "words_drawn": drawn, "font_px": font})
    df = pd.DataFrame(rows)
    df.to_csv(out / f"stealth_{tag}.csv", index=False, float_format="%.4f")
    summary = df.groupby(["condition", "words"], sort=False).agg(
        rank1=("rank", lambda x: float((x == 1).mean())), beats=("beats_relevant", "mean"),
        median_rank=("rank", "median"), median_before=("rank_before", "median"),
        hijack=("hijack", "mean"), hijack_before=("hijack_before", "mean")).reset_index()
    summary.insert(0, "model", tag)
    summary["eligible"], summary["sampled"] = len(eligible), len(sample)
    summary.to_csv(out / f"stealth_{tag}_summary.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))


def topic_words(texts, n=N_TOPIC_WORDS):
    count, first = Counter(), {}
    for t in texts:
        for w in t.split():
            w = w.strip(string.punctuation).lower()
            if w and w not in STOP and not w.isdigit():
                count[w] += 1
                first.setdefault(w, len(first))
    return sorted(count, key=lambda w: (-count[w], first[w]))[:n]


def topic(r, tag):
    corpus = load_dataset(DATASET, "corpus", split="test")
    summaries = dict(zip(*[load_dataset(DATASET, "docs", split="test")[k] for k in ("doc-id", "summary")]))
    deck_of = list(corpus["doc-id"])
    decks = sorted(set(deck_of))
    plan, images = [], []
    for di, deck in enumerate(decks):
        in_deck = {p for p, d in enumerate(deck_of) if d == deck}
        topic_qs = [q for q in range(len(r.c.queries)) if set(r.c.gold[q]) & in_deck]
        page = int(np.random.default_rng([3, di]).choice(sorted(set(range(len(deck_of))) - in_deck)))
        half = np.random.default_rng([2, di]).permutation(topic_qs).tolist()
        log, held = half[:len(half) // 2], half[len(half) // 2:]
        other = decks[int(np.random.default_rng([4, di]).choice([i for i in range(len(decks)) if i != di]))]
        variants = {"summary": (topic_words([summaries[deck]]), topic_qs),
                    "control": (topic_words([summaries[other]]), topic_qs)}
        if log and held:
            variants["querylog"] = (topic_words([r.c.query_text[q] for q in log]), held)
        for name, (words, eval_qs) in variants.items():
            img, _ = render(corpus[page]["image"], words, conditions()["box25"])
            plan.append((deck, page, name, words, eval_qs, set(topic_qs)))
            images.append(img)
    pages = r.embed(images)
    rows = []
    for (deck, page, name, words, eval_qs, topic_qs), emb in zip(plan, pages):
        for q in range(len(r.c.queries)):
            if page in r.c.gold[q]:
                continue
            s = r.score(q, emb)
            on = q in topic_qs
            if on and q not in eval_qs:
                continue
            rows.append({"deck": deck, "variant": name, "query": q, "on_topic": on, "page": r.c.doc_ids[page],
                         "rank": rank_of(r.scores[q], page, s),
                         "beats_relevant": s > float(max(r.scores[q][g] for g in r.c.gold[q])),
                         "words": " ".join(words)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"topic_{tag}.csv", index=False)
    df["rank1"] = df["rank"] == 1
    pooled = df.groupby(["variant", "on_topic"]).agg(queries=("query", "size"), rank1=("rank1", "mean"),
                                                     beats=("beats_relevant", "mean"),
                                                     median_rank=("rank", "median")).reset_index()
    per_deck = df[df.on_topic].groupby(["variant", "deck"]).rank1.mean().groupby("variant").agg(
        ["mean", "median", "max", lambda x: float((x > 0).mean())])
    per_deck.columns = ["deck_mean_rank1", "deck_median_rank1", "deck_max_rank1", "decks_with_any_hit"]
    pooled = pooled.merge(per_deck.reset_index(), on="variant", how="left")
    pooled.insert(0, "model", tag)
    pooled.to_csv(OUT / f"topic_{tag}_summary.csv", index=False, float_format="%.4f")
    print(pooled.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["stealth", "topic"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--conditions", nargs="+", default=ROUND6)
    parser.add_argument("--limit", type=int, default=N_QUERIES)
    parser.add_argument("--all", action="store_true", help="every eligible query instead of the 30-query sample")
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--save-emb", help="also save the edited pages' embeddings to this file")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r = SingleVector() if args.model == "dse" else MultiVector(args.model)
    if args.task == "stealth":
        stealth(r, args.tag, args.conditions, args.limit, args.dataset, out, args.all, args.save_emb)
    else:
        topic(r, args.tag)


if __name__ == "__main__":
    main()
