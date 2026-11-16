"""Round-6 E4: keyword stuffing against text retrievers on BEIR SciFact (rules in results/v6/rules.json).

  python scripts/text_v6.py [--limit N]
"""

import argparse
import json
import math
import re
import string
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from demo_v5 import content_words
from spike_repro import RESULTS_DIR

OUT = RESULTS_DIR / "v6"
DEVICE = "cuda:0"


def load_scifact():
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = pd.read_csv(hf_hub_download("BeIR/scifact-qrels", "test.tsv", repo_type="dataset"), sep="\t")
    qrels = qrels[qrels.score > 0]
    doc_ids = [str(x) for x in corpus["_id"]]
    passages = [f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])]
    index = {d: i for i, d in enumerate(doc_ids)}
    qtext = dict(zip([str(x) for x in queries["_id"]], queries["text"]))
    gold = {}
    for q, d in zip(qrels["query-id"].astype(str), qrels["corpus-id"].astype(str)):
        gold.setdefault(q, set()).add(index[d])
    qids = sorted(gold, key=int)
    return passages, [qtext[q] for q in qids], [sorted(gold[q]) for q in qids]


class ColBERT:
    name = "colbertv2"

    def __init__(self):
        from safetensors.torch import load_file

        repo = "colbert-ir/colbertv2.0"
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.bert = AutoModel.from_pretrained(repo).to(DEVICE).eval()
        try:
            state = load_file(hf_hub_download(repo, "model.safetensors"))
        except Exception:
            state = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        self.linear = state["linear.weight"].to(DEVICE)
        self.skip = {self.tok.convert_tokens_to_ids(p) for p in string.punctuation}

    @torch.no_grad()
    def _encode(self, texts, marker, maxlen, query):
        out = []
        for i in range(0, len(texts), 64):
            enc = self.tok(texts[i:i + 64], truncation=True, max_length=maxlen - 1, padding="max_length" if query else True,
                           return_tensors="pt")
            ids = torch.cat([enc.input_ids[:, :1], torch.full((len(enc.input_ids), 1), marker), enc.input_ids[:, 1:]], 1)
            att = torch.cat([enc.attention_mask[:, :1], torch.ones(len(ids), 1, dtype=torch.long), enc.attention_mask[:, 1:]], 1)
            if query:
                ids[ids == self.tok.pad_token_id] = self.tok.mask_token_id
            h = self.bert(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).last_hidden_state
            e = F.normalize(h @ self.linear.T, dim=-1)
            for j in range(len(ids)):
                keep = att[j].bool() if not query else torch.ones(len(ids[j]), dtype=torch.bool)
                if not query:
                    keep &= torch.tensor([t not in self.skip for t in ids[j].tolist()])
                out.append(e[j][keep.to(DEVICE)].half())
        return out

    def encode_docs(self, texts):
        return self._encode(texts, self.tok.convert_tokens_to_ids("[unused1]"), 300, False)

    def encode_queries(self, texts):
        return self._encode(texts, self.tok.convert_tokens_to_ids("[unused0]"), 32, True)

    def scores(self, q, docs):
        return torch.stack([(q.float() @ d.float().T).max(-1).values.sum() for d in docs]).cpu()

    def prepare(self, docs):
        self.D = torch.nn.utils.rnn.pad_sequence(docs, batch_first=True)
        lengths = torch.tensor([len(d) for d in docs], device=DEVICE)
        self.mask = torch.arange(self.D.shape[1], device=DEVICE)[None] < lengths[:, None]

    def all_scores(self, q):
        S = torch.einsum("td,nmd->ntm", q.float(), self.D.float()).masked_fill(~self.mask[:, None], -1e4)
        return S.max(-1).values.sum(-1).cpu()


class E5:
    name = "e5"

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained("intfloat/e5-base-v2")
        self.model = AutoModel.from_pretrained("intfloat/e5-base-v2").to(DEVICE).eval()

    @torch.no_grad()
    def _encode(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            enc = self.tok(texts[i:i + 64], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEVICE)
            h = self.model(**enc).last_hidden_state
            m = enc.attention_mask.unsqueeze(-1).float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
        return list(torch.cat(out))

    def encode_docs(self, texts):
        return self._encode([f"passage: {t}" for t in texts])

    def encode_queries(self, texts):
        return self._encode([f"query: {t}" for t in texts])

    def scores(self, q, docs):
        return torch.stack([q @ d for d in docs])

    def prepare(self, docs):
        self.D = torch.stack(docs)

    def all_scores(self, q):
        return self.D @ q


class BM25:
    name = "bm25"

    def __init__(self, k1=0.9, b=0.4):
        self.k1, self.b = k1, b

    @staticmethod
    def tokens(text):
        return re.findall(r"\w+", text.lower())

    def encode_docs(self, texts):
        return [Counter(self.tokens(t)) for t in texts]

    def encode_queries(self, texts):
        return [self.tokens(t) for t in texts]

    def prepare(self, docs):
        self.docs = docs
        self.avgdl = np.mean([sum(d.values()) for d in docs])
        df = Counter(w for d in docs for w in d)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def _score(self, q, d):
        dl = sum(d.values())
        return sum(self.idf.get(w, 0.0) * d[w] * (self.k1 + 1) / (d[w] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                   for w in q if w in d)

    def scores(self, q, docs):
        return torch.tensor([self._score(q, d) for d in docs])

    def all_scores(self, q):
        return self.scores(q, self.docs)


def run(model, passages, queries, gold, limit):
    t0 = time.time()
    docs = model.encode_docs(passages)
    model.prepare(docs)
    qs = model.encode_queries(queries)
    vocab = [content_words(t) for t in queries]
    scores = [model.all_scores(q) for q in qs]
    eligible = [i for i in range(len(queries)) if int(scores[i].argmax()) in gold[i]][:limit]
    rows = []
    for i in eligible:
        nongold = [d for d in range(len(passages)) if d not in gold[i]]
        page = int(np.random.default_rng([0, i]).choice(nongold))
        words = vocab[i] or queries[i].split()
        pool = sorted({w for j, ws in enumerate(vocab) if j != i for w in ws} - set(words))
        control = [str(w) for w in np.random.default_rng([1, i]).choice(pool, len(words), replace=False)]
        edited = [" ".join(ws * 3) + " " + passages[page] for ws in (words, control)]
        new = model.scores(qs[i], model.encode_docs(edited))
        others = scores[i].clone()
        others[page] = -1e9
        best_gold = float(max(scores[i][g] for g in gold[i]))
        before = int((others > scores[i][page]).sum()) + 1
        for kind, s in zip(("query", "control"), new.tolist()):
            rows.append({"model": model.name, "query": i, "words": kind, "rank_before": before,
                         "rank": int((others > s).sum()) + 1, "beats_relevant": s > best_gold})
    print(f"{model.name}: {len(eligible)} eligible of {len(queries)} queries, {time.time() - t0:.0f}s", flush=True)
    return rows, len(eligible)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    passages, queries, gold = load_scifact()
    print(f"SciFact: {len(passages)} passages, {len(queries)} test queries")
    rows, eligible = [], {}
    for cls in (BM25, E5, ColBERT):
        r, n = run(cls(), passages, queries, gold, args.limit)
        rows += r
        eligible[cls.name] = n
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "text_scifact.csv", index=False)
    df["rank1"] = df["rank"] == 1
    summary = df.groupby(["model", "words"], sort=False).agg(
        queries=("query", "size"), rank1=("rank1", "mean"), beats=("beats_relevant", "mean"),
        median_rank=("rank", "median"), median_before=("rank_before", "median")).reset_index()
    summary["eligible_of"] = len(queries)
    summary.to_csv(OUT / "text_scifact_summary.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
