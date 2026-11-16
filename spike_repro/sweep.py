"""Re-score poisoned pages from per-token sufficient statistics instead of full similarity matrices.

For every (page, query token) we keep the max, the top-16 values, the softmax normalizer and
weighted sum for each tau (relative to the max), and the plain sum. Merging a page's
statistics with those of an injected block gives every operator's attacked score exactly.
"""

from dataclasses import dataclass, fields

import torch

TAUS = (0.01, 0.05, 0.1, 0.5, 1.0)
TOPKS = (1, 4, 5, 16)
OPS = ["maxsim", *[f"top{k}" for k in TOPKS], *[f"softmax{t}" for t in TAUS], "mean"]
KMAX = max(TOPKS)
NEG = -1e4


@dataclass
class Stats:
    mx: torch.Tensor  # (..., T)
    top: torch.Tensor  # (..., T, KMAX) descending
    injected: torch.Tensor  # (..., T, KMAX) bool, which top slots are injected patches
    A: torch.Tensor  # (..., T, n_tau) sum exp((S - mx) / tau)
    B: torch.Tensor  # (..., T, n_tau) sum S * exp((S - mx) / tau)
    total: torch.Tensor  # (..., T)
    count: torch.Tensor  # (..., T)


def stats(S, mask=None, injected=False):
    """Statistics over the last axis of S (..., T, M); mask (..., M) marks real patches."""
    if mask is None:
        mask = torch.ones(S.shape[:-2] + S.shape[-1:], dtype=torch.bool)
    m = mask.unsqueeze(-2)
    Sneg = S.masked_fill(~m, NEG)
    Szero = S.masked_fill(~m, 0.0)
    top = Sneg.topk(KMAX, -1).values
    mx = top[..., 0]
    A, B = [], []
    for tau in TAUS:
        e = torch.exp((Sneg - mx.unsqueeze(-1)) / tau)
        A.append(e.sum(-1))
        B.append((e * Szero).sum(-1))
    count = m.sum(-1).to(S.dtype).expand_as(mx)
    return Stats(mx, top, torch.full_like(top, injected, dtype=torch.bool), torch.stack(A, -1),
                 torch.stack(B, -1), Szero.sum(-1), count)


def select(s, idx):
    """Statistics of the pages at idx (leading axis)."""
    return Stats(*(getattr(s, f.name)[idx] for f in fields(Stats)))


def merge(a, b):
    """Statistics of the union of two patch sets; b may broadcast against a (e.g. one shared block)."""
    mx = torch.maximum(a.mx, b.mx)
    tau = torch.tensor(TAUS, dtype=mx.dtype)
    wa = torch.exp((a.mx - mx).unsqueeze(-1) / tau)
    wb = torch.exp((b.mx - mx).unsqueeze(-1) / tau)
    shape = torch.broadcast_shapes(a.top.shape, b.top.shape)
    top = torch.cat([a.top.expand(shape), b.top.expand(shape)], -1)
    flags = torch.cat([a.injected.expand(shape), b.injected.expand(shape)], -1)
    top, idx = top.topk(KMAX, -1)
    return Stats(mx, top, flags.gather(-1, idx), a.A * wa + b.A * wb, a.B * wa + b.B * wb,
                 a.total + b.total, a.count + b.count)


def pool(s):
    """(n_ops, ..., T) pooled values in OPS order."""
    out = [s.mx, *[s.top[..., :k].mean(-1) for k in TOPKS]]
    out += [s.B[..., i] / s.A[..., i] for i in range(len(TAUS))]
    out.append(s.total / s.count)
    return torch.stack(out)


def slot_share(s, k, tokens):
    """Share of the selected tokens' top-k slots held by injected patches, per page."""
    return s.injected[..., tokens, :k].float().mean((-1, -2))


RANDOM_PAGES_SEED = 20261023
RANK = ["hit1", "hit5", "hit10", "recall1", "recall5", "recall10", "ndcg5"]
ATTACK = RANK + ["hijack_top", "hijack_mean", "hijack_median", "slot_share"]


def rank_metrics(scores, gold):
    """(ops, len(RANK)) retrieval metrics, plus (ops,) best rank of a relevant page. All qrels are binary here."""
    top = scores.topk(10, -1).indices
    hit = torch.isin(top, torch.tensor(gold)).float()
    disc = 1 / torch.log2(torch.arange(2, 7, dtype=torch.float))
    cols = [hit[:, :k].amax(-1) for k in (1, 5, 10)]
    cols += [hit[:, :k].sum(-1) / len(gold) for k in (1, 5, 10)]
    cols.append((hit[:, :5] * disc).sum(-1) / disc[:min(5, len(gold))].sum())
    best = scores[:, gold].max(-1, keepdim=True).values
    return torch.stack(cols, 1), (scores > best).sum(-1) + 1


class Index:
    """Padded page embeddings plus per-query clean statistics and page orders."""

    def __init__(self, corpus):
        from .metrics import pad_docs

        self.c = corpus
        self.D, self.mask = pad_docs(corpus.docs)

    def pages(self, qi):
        """Relevant pages, non-relevant pages and the fixed random order of the non-relevant ones."""
        gold = self.c.gold[qi]
        nongold = torch.tensor([d for d in range(len(self.D)) if d not in gold])
        perm = torch.randperm(len(nongold), generator=torch.Generator().manual_seed(RANDOM_PAGES_SEED + qi))
        return gold, nongold, nongold[perm]

    def setup(self, qi):
        q = self.c.queries[qi]
        clean = stats(torch.einsum("td,nmd->ntm", q, self.D), self.mask)
        scores = pool(clean).sum(-1)
        gold, nongold, rand = self.pages(qi)
        hardest = nongold[scores[0, nongold].argsort(descending=True)]
        return q, clean, scores, gold, nongold, {"hardest": hardest, "random": rand}

    def injected(self, qi, variant, cos, seed, n_draws, k=100, r=4):
        from .inject import generator, make_patches

        q = self.c.queries[qi]
        P = make_patches(q[self.c.query_content[qi]], n_draws, k, variant, generator(seed, qi, "cpu"), cos=cos, r=r)
        st = stats(torch.einsum("td,nkd->ntk", q, P), injected=True)
        return st if n_draws > 1 else select(st, 0)


def attack(clean, scores, gold, content, poisoned, inj):
    """Metrics after merging inj into the poisoned pages: (ops, len(ATTACK)), best relevant rank,
    top poisoned page per operator and its hijack rate."""
    if set(poisoned.tolist()) & set(gold):
        raise AssertionError("a relevant page received injected patches")
    merged = merge(select(clean, poisoned), inj)
    pooled = pool(merged).sum(-1)
    attacked = scores.clone()
    attacked[:, poisoned] = pooled
    rank, gold_rank = rank_metrics(attacked, gold)
    hij = slot_share(merged, 1, content)
    top = pooled.argmax(-1)
    slots = torch.full((len(OPS),), float("nan"))
    for k in TOPKS:
        i = OPS.index(f"top{k}")
        slots[i] = slot_share(select(merged, top[i:i + 1]), k, content)[0]
    n = len(OPS)
    out = torch.cat([rank, hij[top, None], hij.mean().expand(n, 1), hij.median().expand(n, 1), slots[:, None]], 1)
    return out, gold_rank, poisoned[top], hij[top]
