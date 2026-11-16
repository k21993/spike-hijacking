"""Patch-gradient Gini of the InfoNCE loss on the gold page, per pooling operator.

Usage: python scripts/run_gini.py
"""

import argparse
import itertools

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel

from spike_repro import RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.metrics import gini
from spike_repro.pooling import OPERATORS, score

TABLE_OPS = ["maxsim", "top5", "softmax1.0", "softmax0.05"]


def gold_doc(c, qi):
    """The query's highest-scoring gold page under clean MaxSim."""
    return max(c.gold[qi], key=lambda d: float(score(c.queries[qi], c.docs[d])))


def patch_grad_norms(q, docs, op):
    """Gradient norms of InfoNCE w.r.t. each patch of docs[0], the positive."""
    gold = docs[0].clone().requires_grad_(True)
    Z = torch.stack([score(q, d, op) for d in [gold, *docs[1:]]])
    loss = torch.nn.functional.cross_entropy(Z.unsqueeze(0), torch.tensor([0]))
    loss.backward()
    return gold.grad.norm(dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    c = load_corpus()
    rng = np.random.default_rng(args.seed)
    rows, norms = [], {}
    for qi, q in enumerate(c.queries):
        g = gold_doc(c, qi)
        others = rng.choice([d for d in range(len(c.docs)) if d not in c.gold[qi]], args.batch - 1, replace=False)
        batch = [c.docs[g]] + [c.docs[d] for d in others]
        for op in OPERATORS:
            gn = patch_grad_norms(q, batch, op)[c.doc_content[g]].numpy()
            rows.append({"query": qi, "gold_doc": c.doc_ids[g], "op": op, "gini": gini(gn)})
            norms[(qi, op)] = gn
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "gini_per_query.csv", index=False)

    summary = df.groupby("op", sort=False)["gini"].agg(["mean", "std", "min", "max"])
    print(summary.round(4).to_string())
    summary.to_csv(RESULTS_DIR / "gini_summary.csv")

    wide = df.pivot(index="query", columns="op", values="gini")
    tests = [{"a": a, "b": b, "mean_diff": (wide[a] - wide[b]).mean(), "t": t, "p": p}
             for a, b in itertools.combinations(TABLE_OPS, 2)
             for t, p in [ttest_rel(wide[a], wide[b])]]
    print(pd.DataFrame(tests).to_string())
    pd.DataFrame(tests).to_csv(RESULTS_DIR / "gini_ttests.csv", index=False)

    # Lorenz example: the query whose MaxSim Gini is the median.
    qi = int((wide["maxsim"] - wide["maxsim"].median()).abs().idxmin())
    np.savez(RESULTS_DIR / "gini_example.npz", query=qi,
             **{op: np.sort(norms[(qi, op)]) for op in TABLE_OPS})


if __name__ == "__main__":
    main()
