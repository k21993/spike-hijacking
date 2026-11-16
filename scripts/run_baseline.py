"""Clean retrieval baseline over the full corpus for every pooling operator.

Usage: python scripts/run_baseline.py [--queries queries.pt] [--device cuda:0]
"""

import argparse

import pandas as pd
import torch

from spike_repro import RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.metrics import pad_docs, retrieval_metrics
from spike_repro.pooling import OPERATORS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="queries.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", help="CSV path; defaults to results/baseline[_suffix].csv")
    args = parser.parse_args()

    c = load_corpus(args.queries)
    norms = torch.cat([d.norm(dim=-1) for d in c.docs] + [q.norm(dim=-1) for q in c.queries])
    print(f"embedding norms: min {norms.min():.4f} max {norms.max():.4f}")
    D, mask = pad_docs(c.docs)
    D, mask = D.to(args.device), mask.to(args.device)

    rows = []
    for qi, q in enumerate(c.queries):
        S = torch.einsum("td,nmd->ntm", q.to(args.device), D)
        for op, fn in OPERATORS.items():
            scores = fn(S, mask).sum(-1).cpu()
            rows.append({"query": qi, "op": op, **retrieval_metrics(scores, c.gold[qi], c.rel[qi])})
    df = pd.DataFrame(rows)
    summary = df.groupby("op", sort=False)[["hit1", "recall1", "ndcg5"]].mean()
    print(summary.round(4).to_string())
    RESULTS_DIR.mkdir(exist_ok=True)
    name = args.queries.removesuffix(".pt").replace("queries", "baseline")
    summary.to_csv(args.out or RESULTS_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
