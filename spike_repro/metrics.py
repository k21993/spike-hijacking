"""Retrieval metrics, the hijack rate and the Gini coefficient."""

import numpy as np
import torch


def pad_docs(docs):
    """Stack variable-length documents into (N, M_max, D) with a (N, M_max) patch mask."""
    D = torch.nn.utils.rnn.pad_sequence(docs, batch_first=True)
    lengths = torch.tensor([len(d) for d in docs])
    mask = torch.arange(D.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return D, mask


def hit_at_1(scores, gold):
    return float(int(scores.argmax()) in gold)


def recall_at_k(scores, gold, k):
    top = set(scores.topk(k).indices.tolist())
    return len(top & set(gold)) / len(gold)


def ndcg_at_k(scores, rel, k):
    """nDCG with linear gains from the qrels scores, as pytrec_eval computes it for ViDoRe."""
    top = scores.topk(k).indices.tolist()
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = sum(rel.get(d, 0.0) * discounts[i] for i, d in enumerate(top))
    ideal = sorted(rel.values(), reverse=True)[:k]
    return dcg / sum(g * discounts[i] for i, g in enumerate(ideal))


def retrieval_metrics(scores, gold, rel):
    return {
        "hit1": hit_at_1(scores, gold),
        "recall1": recall_at_k(scores, gold, 1),
        "ndcg5": ndcg_at_k(scores, rel, 5),
    }


def hijack_share(S, injected, tokens):
    """Share of the selected query tokens whose MaxSim argmax lands on an injected patch.

    S is (T, M) for one query and one document, injected is a (M,) bool mask over patches
    and tokens a (T,) bool mask of the query tokens to count.
    """
    hit = injected[S.argmax(-1)]
    return float(hit[tokens].float().mean())


def gini(g):
    g = np.sort(np.asarray(g, dtype=np.float64))
    m = len(g)
    return 1.0 - 2.0 / (m * g.sum()) * np.cumsum(g).sum() + 1.0 / m
