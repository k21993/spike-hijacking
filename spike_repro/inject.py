"""Query-targeted patch injection and the Gaussian control.

Every non-gold document gets its own independent draw of K_max patches, and smaller K
values use a prefix of that draw, so a run with K = 100 contains the K = 50 patches.
"""

import math

import torch
import torch.nn.functional as F

VARIANTS = ("spike", "token_copy", "gaussian")


def generator(seed, query, device):
    return torch.Generator(device=device).manual_seed(seed * 1_000_003 + query)


def clean_directions(q_content, n_docs, k, variant, gen, r=4):
    """(n_docs, k, D) noise-free directions the targeted patches are built around.

    token_copy draws tokens at random with replacement; token_cycle walks through the
    content tokens in order so each gets about k / T copies.
    """
    dev = q_content.device
    if variant == "spike":
        idx = torch.rand(n_docs, k, len(q_content), generator=gen, device=dev).argsort(-1)[..., :r]
        return F.normalize(q_content[idx].mean(-2), dim=-1)
    if variant == "token_copy":
        return q_content[torch.randint(len(q_content), (n_docs, k), generator=gen, device=dev)]
    if variant == "token_cycle":
        return q_content[torch.arange(k, device=dev) % len(q_content)].expand(n_docs, -1, -1)
    raise ValueError(variant)


def add_noise(base, cos, gen):
    sigma = math.sqrt((1 / cos**2 - 1) / base.shape[-1])
    return F.normalize(base + sigma * torch.randn(base.shape, generator=gen, device=base.device), dim=-1)


def make_patches(q_content, n_docs, k, variant, gen, cos=0.8, r=4):
    """(n_docs, k, D) unit-norm injected patches for one query.

    q_content holds the query's content-token embeddings. For the targeted variants the
    noise is scaled so the patch's expected cosine to its clean direction is `cos`.
    """
    if variant == "gaussian":
        shape = (n_docs, k, q_content.shape[1])
        return F.normalize(torch.randn(shape, generator=gen, device=q_content.device), dim=-1)
    return add_noise(clean_directions(q_content, n_docs, k, variant, gen, r), cos, gen)
