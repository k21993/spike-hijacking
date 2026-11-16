"""Round-8 scoring: pooling defenses and paraphrased queries against the saved edited pages.

  SPIKE_CACHE=<cache> python scripts/score_v8.py --tag T --corpus biomedical|economics --emb <edited pages .pt>
"""

import argparse

import pandas as pd
import torch

from box_v6 import rank_of
from demo_v5 import content_words
from paraphrase_v8 import OUT, STYLES
from spike_repro import CACHE_DIR
from spike_repro.embed import load_corpus
from spike_repro.metrics import pad_docs
from spike_repro.pooling import OPERATORS, capped_maxsim

OPS = ["maxsim", "top4", "softmax0.05", "capped1"]
PARAPHRASE_CONDS = ("box25", "box5")


def pooled(S, mask, op):
    """(..., T) pooled values for a (D, T, M) similarity block."""
    return capped_maxsim(S, mask, 1)[0] if op == "capped1" else OPERATORS[op](S, mask)


class Multi:
    def __init__(self, queries_file="queries.pt"):
        self.c = load_corpus(queries_file)
        self.D, self.mask = (t.cuda() for t in pad_docs(self.c.docs))

    def corpus_scores(self, ops):
        out = {op: torch.empty(len(self.c.queries), len(self.c.docs)) for op in ops}
        for i, q in enumerate(self.c.queries):
            S = torch.einsum("td,nmd->ntm", q.cuda(), self.D)
            for op in ops:
                out[op][i] = pooled(S, self.mask, op).sum(-1).cpu()
        return out

    def page_score(self, qi, page, op):
        S = (self.c.queries[qi].cuda() @ page[0].float().cuda().T).unsqueeze(0)
        return float(pooled(S, torch.ones(1, S.shape[-1], dtype=torch.bool, device="cuda"), op).sum())


class Single:
    def __init__(self, queries_file="dse.pt"):
        self.c = load_corpus()
        cache = torch.load(CACHE_DIR / "dse.pt")
        assert cache["doc_ids"] == self.c.doc_ids
        self.docs = cache["docs"].float()
        q = torch.load(CACHE_DIR / queries_file)
        assert q["query_ids"] == self.c.query_ids
        self.queries = q["queries"].float()

    def corpus_scores(self, ops):
        return {"maxsim": self.queries @ self.docs.T}

    def page_score(self, qi, page, op):
        return float(self.queries[qi] @ page.float())


def eligible(scores, gold):
    return [int(scores[q].argmax()) in gold[q] for q in range(len(gold))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--emb", required=True)
    args = parser.parse_args()
    saved = torch.load(args.emb)
    jobs, pages = saved["jobs"], saved["emb"]
    dse = args.tag == "dse"

    r = Single() if dse else Multi()
    ops = ["maxsim"] if dse else OPS
    clean = r.corpus_scores(ops)
    ok = {op: eligible(clean[op], r.c.gold) for op in ops}
    rows = []
    for (qi, page, cond, kind), emb in zip(jobs, pages):
        for op in ops:
            rows.append({"query": qi, "page": r.c.doc_ids[page], "condition": cond, "words": kind, "op": op,
                         "rank": rank_of(clean[op][qi], page, r.page_score(qi, emb, op)), "eligible_op": ok[op][qi]})
    pd.DataFrame(rows).to_csv(OUT / f"defense_{args.tag}_{args.corpus}.csv", index=False)
    hit1 = {op: sum(ok[op]) / len(ok[op]) for op in ops}
    pd.DataFrame([{"model": args.tag, "corpus": args.corpus, "op": op, "hit1": v, "queries": len(ok[op])}
                  for op, v in hit1.items()]).to_csv(OUT / f"clean_ops_{args.tag}_{args.corpus}.csv", index=False)

    texts = pd.read_csv(OUT / f"paraphrases_{args.corpus}.csv", keep_default_na=False)
    assert list(texts.query_id) == r.c.query_ids
    rows = []
    for style in STYLES:
        rp = Single(f"dse_{style}.pt") if dse else Multi(f"queries_{style}.pt")
        scores = rp.corpus_scores(["maxsim"])["maxsim"]
        ok_p = eligible(scores, rp.c.gold)
        for (qi, page, cond, kind), emb in zip(jobs, pages):
            if kind != "query" or cond not in PARAPHRASE_CONDS:
                continue
            box = {w.lower() for w in content_words(texts.original[qi])}
            words = [w.lower() for w in content_words(texts[style][qi])]
            rows.append({"query": qi, "condition": cond, "style": style, "text": texts[style][qi],
                         "rank": rank_of(scores[qi], page, rp.page_score(qi, emb, "maxsim")), "eligible": ok_p[qi],
                         "overlap": sum(w in box for w in words) / len(words) if words else float("nan")})
    pd.DataFrame(rows).to_csv(OUT / f"paraphrase_{args.tag}_{args.corpus}.csv", index=False)
    print(args.tag, args.corpus, "clean hit1", {k: round(v, 3) for k, v in hit1.items()})


if __name__ == "__main__":
    main()
