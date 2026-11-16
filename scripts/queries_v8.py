"""Embed the round-8 paraphrased queries with one retriever into its cache folder.

  SPIKE_CACHE=<cache> python scripts/queries_v8.py --model M --corpus biomedical|economics

Writes queries_<style>.pt (multi-vector, same layout as queries.pt) or dse_<style>.pt (DSE).
"""

import argparse

import pandas as pd
import torch

from paraphrase_v8 import OUT, STYLES
from spike_repro import CACHE_DIR
from spike_repro.embed import embed_queries, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", required=True, choices=["biomedical", "economics"])
    args = parser.parse_args()
    df = pd.read_csv(OUT / f"paraphrases_{args.corpus}.csv", keep_default_na=False)
    if args.model == "dse":
        from spike_repro import dse

        model, processor = dse.load()
        for style in STYLES:
            torch.save({"queries": dse.embed_queries(model, processor, list(df[style])),
                        "query_ids": list(df.query_id)}, CACHE_DIR / f"dse_{style}.pt")
    else:
        model, processor = load_model("cuda:0", args.model)
        for style in STYLES:
            q = embed_queries(model, processor, list(df[style]), "")
            q.update(query_ids=list(df.query_id), text=list(df[style]), prefix="")
            torch.save(q, CACHE_DIR / f"queries_{style}.pt")
    print("saved", args.model, args.corpus, list(STYLES))


if __name__ == "__main__":
    main()
