"""Hard-negative injection and Gaussian control over the full corpus.

Usage: python scripts/run_injection.py --device cuda:0 [--cos 0.8] [--tag main]
"""

import argparse
import time

import pandas as pd
import torch

from spike_repro import RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.inject import VARIANTS, generator, make_patches
from spike_repro.metrics import hijack_share, pad_docs, retrieval_metrics
from spike_repro.pooling import OPERATORS

KS = (0, 25, 50, 100, 200, 400)
SEEDS = (0, 1, 2, 3, 4)


def run_query(q, content, D, mask, gold, rel, variant, seed, qi, cos, S_clean, nongold, shared=False):
    T = len(q)
    n_draws = 1 if shared else len(nongold)
    P = make_patches(q[content], n_draws, max(KS), variant, generator(seed, qi, q.device), cos=cos)
    S_inj = torch.einsum("td,nkd->ntk", q, P).expand(len(nongold), -1, -1)
    rows = []
    for K in KS:
        S = S_clean
        if K:
            S_ng = torch.cat([S_clean[nongold], S_inj[..., :K]], -1)
            S = torch.zeros(len(D), T, S_ng.shape[-1], device=q.device)
            S[nongold] = S_ng
            S[gold] = torch.nn.functional.pad(S_clean[gold], (0, K))
        m = torch.cat([mask, torch.ones(len(D), K, dtype=torch.bool, device=q.device)], -1)
        m[gold, mask.shape[1]:] = False
        injected = torch.zeros(m.shape[1], dtype=torch.bool, device=q.device)
        injected[mask.shape[1]:] = True
        for op, fn in OPERATORS.items():
            scores = fn(S, m).sum(-1)
            ranked = scores.argsort(descending=True)
            top_ng = int(ranked[~torch.isin(ranked, torch.tensor(gold, device=q.device))][0])
            S_top = S[top_ng].masked_fill(~m[top_ng], -1e4)
            rows.append({
                "query": qi, "variant": variant, "seed": seed, "K": K, "op": op,
                **retrieval_metrics(scores.cpu(), gold, rel),
                "gold_rank": int(torch.isin(ranked, torch.tensor(gold, device=q.device)).nonzero()[0]) + 1,
                "top_injected_doc": top_ng,
                "hijack_content": hijack_share(S_top, injected, content),
                "hijack_all": hijack_share(S_top, injected, torch.ones_like(content)),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cos", type=float, default=0.8)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--tag", default="main")
    parser.add_argument("--limit", type=int, help="only the first N queries, for smoke tests")
    parser.add_argument("--shared", action="store_true", help="one patch set per query, shared by all non-gold pages")
    args = parser.parse_args()

    c = load_corpus()
    D, mask = pad_docs(c.docs)
    D, mask = D.to(args.device), mask.to(args.device)
    rows, t0 = [], time.time()
    for qi, q in enumerate(c.queries[:args.limit]):
        q = q.to(args.device)
        content = c.query_content[qi].to(args.device)
        S_clean = torch.einsum("td,nmd->ntm", q, D)
        nongold = torch.tensor([d for d in range(len(D)) if d not in c.gold[qi]], device=args.device)
        for variant in args.variants:
            for seed in SEEDS:
                rows += run_query(q, content, D, mask, c.gold[qi], c.rel[qi], variant, seed, qi,
                                  args.cos, S_clean, nongold, args.shared)
        if qi % 20 == 0:
            print(f"query {qi + 1}/{len(c.queries)} {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df["cos"] = args.cos
    df["draw"] = "shared" if args.shared else "per_page"
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / f"injection_rows_{args.tag}.csv.gz", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
