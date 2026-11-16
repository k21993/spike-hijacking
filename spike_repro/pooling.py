"""Per-row pooling operators phi over a query-by-patch similarity matrix.

Every function takes S with shape (..., T, M), plus an optional boolean patch mask (..., M)
for padded documents, and returns the per-query-token pooled values (..., T).
The document score is the sum of these values over all query tokens.
"""

import torch

NEG = -1e4


def maxsim(S, mask=None):
    if mask is not None:
        S = S.masked_fill(~mask.unsqueeze(-2), NEG)
    return S.max(-1).values


def topk(S, k, mask=None):
    if mask is not None:
        S = S.masked_fill(~mask.unsqueeze(-2), NEG)
    return S.topk(k, dim=-1).values.mean(-1)


def softmax(S, tau, mask=None):
    logits = S / tau
    if mask is not None:
        logits = logits.masked_fill(~mask.unsqueeze(-2), float("-inf"))
    return (torch.softmax(logits, dim=-1) * S).sum(-1)


def mean(S, mask=None):
    if mask is None:
        return S.mean(-1)
    m = mask.unsqueeze(-2).to(S.dtype)
    return (S * m).sum(-1) / m.sum(-1)


def capped_maxsim(S, mask, cap):
    """Greedy exclusive matching: pairs in descending similarity, each patch serves at most `cap` tokens.

    S is (D, T, M) and mask (D, M). Returns the assigned similarity and patch index per token, both (D, T).
    Each round accepts a token's proposal only when it is among the patch's top remaining-capacity
    unassigned tokens, which the sequential greedy would also accept, so the result is identical.
    """
    D, T, M = S.shape
    Sm = S.masked_fill(~mask.unsqueeze(1), NEG)
    capacity = mask.long() * cap
    assigned = torch.zeros(D, T, dtype=torch.bool, device=S.device)
    value = torch.zeros(D, T, dtype=S.dtype, device=S.device)
    patch = torch.zeros(D, T, dtype=torch.long, device=S.device)
    while not assigned.all():
        best_val, best_p = Sm.masked_fill((capacity <= 0).unsqueeze(1), NEG).max(-1)
        col = Sm.gather(2, best_p.unsqueeze(1).expand(D, T, T))
        rank = ((col > best_val.unsqueeze(1)) & ~assigned.unsqueeze(2)).sum(1)
        accept = ~assigned & (rank < capacity.gather(1, best_p))
        value = torch.where(accept, best_val, value)
        patch = torch.where(accept, best_p, patch)
        assigned |= accept
        capacity -= torch.zeros_like(capacity).scatter_add_(1, best_p, accept.long())
    return value, patch


OPERATORS = {
    "maxsim": lambda S, m=None: maxsim(S, m),
    **{f"top{k}": (lambda k: lambda S, m=None: topk(S, k, m))(k) for k in (1, 4, 5, 16)},
    **{f"softmax{t}": (lambda t: lambda S, m=None: softmax(S, t, m))(t) for t in (0.01, 0.05, 0.1, 0.5, 1.0)},
}


def score(q, d, op="maxsim"):
    """Late-interaction score of one query (T, D) against one document (M, D)."""
    return OPERATORS[op](q @ d.T).sum()
