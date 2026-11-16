"""Single illustrative demo, not a benchmark: a keyword-stuffed text box on a real non-relevant page.

Uses the round-3 hero query and its attacked page, renders the query's content words in a box
along the bottom of the page, embeds the edited page with ColQwen2.5, and reports its rank against
the relevant pages and how many query tokens find their best match inside the box.

Usage: python scripts/demo_realistic.py   (needs a GPU for one forward pass)
"""

import json

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from spike_repro import RESULTS_DIR
from spike_repro.embed import DATASET, embed_docs, load_corpus, load_model

OUT = RESULTS_DIR / "v4"
STOP = {"how", "might", "the", "of", "an", "a", "what", "is", "are", "in", "on", "to", "and"}
BOX = (0.04, 0.80, 0.96, 0.97)  # left, top, right, bottom as fractions of the page


def stuff(page, words):
    img = page.convert("RGB").copy()
    W, H = img.size
    x0, y0, x1, y1 = int(BOX[0] * W), int(BOX[1] * H), int(BOX[2] * W), int(BOX[3] * H)
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y0, x1, y1], fill="white", outline="black", width=2)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), max(12, (y1 - y0) // 6))
    line, y = " ".join(words), y0 + 6
    while y + font.size < y1:
        draw.text((x0 + 8, y), line, fill="black", font=font)
        y += int(font.size * 1.25)
    return img, (x0, y0, x1, y1)


def box_patches(grid, box, size):
    """Mask over the page's image patches (row-major merged grid) that overlap the box."""
    h, w = grid
    W, H = size
    rows = (np.arange(h) + 0.5) / h * H
    cols = (np.arange(w) + 0.5) / w * W
    inside = (rows[:, None] >= box[1]) & (rows[:, None] <= box[3]) & (cols[None] >= box[0]) & (cols[None] <= box[2])
    return torch.from_numpy(inside.reshape(-1))


def main():
    hero = np.load(RESULTS_DIR / "v3" / "hero_example.npz")
    c = load_corpus()
    qi = int(pd.read_csv(RESULTS_DIR / "v2" / "hero_candidates.csv").iloc[0]["query"])
    page_idx = c.doc_ids.index(int(hero["attack_doc_id"]))
    text = c.query_text[qi]
    words = [w.strip("?,.") for w in text.split() if w.lower().strip("?,.") not in STOP]

    corpus = load_dataset(DATASET, "corpus", split="test")
    original = corpus[page_idx]["image"]
    edited, box = stuff(original, words)
    model, processor = load_model("cuda:0")
    emb = embed_docs(model, processor, [original, edited], 2)

    q, content = c.queries[qi], c.query_content[qi]
    scores = torch.stack([(q @ d.T).max(-1).values.sum() for d in c.docs])
    gold_best = max(float(scores[g]) for g in c.gold[qi])
    report = {"query": text, "words_in_box": words, "page_corpus_id": c.doc_ids[page_idx],
              "relevant_best_score": gold_best}
    for name, i in (("before", 0), ("after", 1)):
        d = emb["emb"][i].float()
        page_content = emb["content"][i]
        s = float((q @ d.T).max(-1).values.sum())
        others = scores.clone()
        others[page_idx] = s
        rank = int((others > s).sum()) + 1
        in_box = torch.zeros(len(d), dtype=torch.bool)
        in_box[page_content.nonzero().squeeze(1)] = box_patches(emb["grid"][i], box, original.size)
        best = (q @ d.T).argmax(-1)
        report[name] = {"score": s, "rank_in_corpus": rank, "outranks_relevant": s > gold_best,
                        "content_tokens_matched_in_box": int(in_box[best][content].sum()),
                        "content_tokens": int(content.sum()),
                        "box_share_of_patches": float(in_box[page_content].float().mean())}
    if abs(report["before"]["score"] - float(scores[page_idx])) > 0.05:
        report["warning"] = "re-embedded original differs from the cached page by more than 0.05"
    report["cached_original_score"] = float(scores[page_idx])

    W, H = original.size
    top = int((BOX[1] - 0.08) * H)
    crop_b, crop_a = original.convert("RGB").crop((0, top, W, H)), edited.crop((0, top, W, H))
    pair = Image.new("RGB", (W, 2 * (H - top) + 20), "white")
    pair.paste(crop_b, (0, 0))
    pair.paste(crop_a, (0, H - top + 20))
    pair.save(OUT / "demo_before_after_crop.png")
    edited.save(OUT / "demo_edited_page.png")
    (OUT / "demo.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
