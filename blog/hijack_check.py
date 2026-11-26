"""Pooling operators and hijack-rate check for late-interaction retrievers.

Works on any multi-vector embeddings (ColBERT, ColPali, ColQwen, PyLate...):
a query is a (T, d) tensor and a document a (M, d) tensor, both L2-normalized.
From: Spike Hijacking in Late-Interaction Retrieval (arXiv:2604.05253).
"""
import torch


def maxsim(q, d):
    return (q @ d.T).max(dim=-1).values.sum()


def topk_pool(q, d, k=4):
    S = q @ d.T
    return S.topk(min(k, S.shape[-1]), dim=-1).values.mean(dim=-1).sum()


def softmax_pool(q, d, tau=0.1):
    S = q @ d.T
    return (torch.softmax(S / tau, dim=-1) * S).sum()


def make_spikes(q, n, tokens_per_spike=4, generator=None):
    """n adversarial patches, each the normalized mean of random query tokens."""
    idx = torch.randint(0, q.shape[0], (n, tokens_per_spike), generator=generator)
    return torch.nn.functional.normalize(q[idx].mean(dim=1), dim=-1)


def hijack_rate(q, d, injected):
    """Share of query tokens whose MaxSim argmax lands on an injected patch.

    injected: bool tensor of shape (M,), True where a patch was injected.
    """
    return injected[(q @ d.T).argmax(dim=-1)].float().mean().item()


def inject(q, d, n, **kw):
    """Append n spike patches to document d; returns (new_doc, injected_mask)."""
    spikes = make_spikes(q, n, **kw)
    mask = torch.cat([torch.zeros(d.shape[0], dtype=torch.bool),
                      torch.ones(n, dtype=torch.bool)])
    return torch.cat([d, spikes]), mask


if __name__ == "__main__":
    # Smoke test on random embeddings (swap in real ones from your model).
    g = torch.Generator().manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    q = norm(torch.randn(16, 128, generator=g))
    gold = torch.cat([norm(q[:8] + 0.1 * torch.randn(8, 128, generator=g)),
                      norm(torch.randn(56, 128, generator=g))])
    neg = norm(torch.randn(64, 128, generator=g))
    for n in [0, 5, 25, 100]:
        neg_i, mask = inject(q, neg, n, generator=g)
        wins = {f.__name__: bool(f(q, gold) > f(q, neg_i))
                for f in (maxsim, topk_pool, softmax_pool)}
        print(f"K={n:>3}  hijack={hijack_rate(q, neg_i, mask):.2f}  gold still wins: {wins}")
