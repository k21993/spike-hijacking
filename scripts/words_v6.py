"""Share of each query's content words that fit in each round-6 keyword region.

  cd scripts && python words_v6.py colqwen colpali dse
"""

import sys

import pandas as pd
from datasets import load_dataset

from box_v6 import OUT, conditions, text_fit
from demo_v5 import content_words
from spike_repro.embed import DATASET, load_corpus


def main():
    c = load_corpus()
    corpus = load_dataset(DATASET, "corpus", split="test")
    pos = {d: i for i, d in enumerate(c.doc_ids)}
    rows = []
    for tag in sys.argv[1:]:
        d = pd.read_csv(OUT / f"stealth_{tag}.csv")
        for r in d[d.words == "query"].itertuples():
            words = content_words(c.query_text[r.query])
            W, H = corpus[pos[r.page]]["image"].size
            n = text_fit(W, H, words, conditions()[r.condition])[1]
            rows.append({"model": tag, "query": r.query, "page": r.page, "condition": r.condition,
                         "words": len(words), "drawn": n, "share": n / len(words)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "words_drawn.csv", index=False, float_format="%.4f")
    print(df.groupby(["model", "condition"], sort=False).share.mean().unstack(0).round(2).to_string())


if __name__ == "__main__":
    main()
