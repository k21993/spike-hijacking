"""Embed a ViDoRe corpus and its queries once with a late-interaction model and cache them to disk.

Usage: SPIKE_CACHE=/path python -m spike_repro.embed [--model M] [--dataset D] [--query-prefix "Query: "]
"""

import argparse
import math
from dataclasses import dataclass

import torch
from datasets import load_dataset

from . import CACHE_DIR

MODEL = "vidore/colqwen2.5-v0.2"
DATASET = "vidore/biomedical_lectures_eng_v2"


@dataclass
class Corpus:
    doc_ids: list[int]
    docs: list[torch.Tensor]  # (M_i, 128) float32
    doc_content: list[torch.Tensor]  # (M_i,) bool, True for image patches
    doc_grid: list[tuple[int, int]]
    query_ids: list[int]
    query_text: list[str]
    queries: list[torch.Tensor]  # (T_q, 128) float32
    query_content: list[torch.Tensor]  # (T_q,) bool, True for tokens from the query text
    query_tokens: list[list[str]]
    gold: list[list[int]]  # per query, indices into docs with qrels score > 0
    rel: list[dict[int, float]]  # per query, doc index -> qrels score


def lora_target(modules, name):
    """The module an adapter key refers to; adapter and model nest layers differently.
    Vision keys only match vision modules and text keys only text modules."""
    if name in modules:
        return modules[name]
    vision = any(v in name for v in ("vision", "visual"))
    tail = name[name.index("layers."):]
    hits = [m for m in modules if m.endswith(tail) and any(v in m for v in ("vision", "visual")) == vision]
    if len(hits) != 1:
        raise RuntimeError(f"adapter key {name} matches {hits}")
    return modules[hits[0]]


TOMORO_REVISION = "13517a29e8c5e408f7f2684337ed407df3acb212"


def model_classes(model_name):
    from colpali_engine import models as m

    name = model_name.lower()
    if "colpali" in name:
        return m.ColPali, m.ColPaliProcessor
    if "colsmol" in name or "idefics" in name:
        return m.ColIdefics3, m.ColIdefics3Processor
    if "colqwen2-" in name:
        return m.ColQwen2, m.ColQwen2Processor
    return m.ColQwen2_5, m.ColQwen2_5_Processor


def load_model(device, model_name=MODEL):
    import json

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    if "tomoro" in model_name.lower():
        from transformers import AutoModel, AutoProcessor

        # Custom modeling code from the hub, pinned to the snapshot that was reviewed.
        model = AutoModel.from_pretrained(model_name, revision=TOMORO_REVISION, trust_remote_code=True,
                                          dtype=torch.bfloat16, device_map=device)
        processor = AutoProcessor.from_pretrained(model_name, revision=TOMORO_REVISION, trust_remote_code=True)
        processor.appends_query_suffix = True
        return model.eval(), processor

    cls, proc_cls = model_classes(model_name)
    adapter_dir = snapshot_download(model_name)
    cfg = json.load(open(f"{adapter_dir}/adapter_config.json"))
    model, info = cls.from_pretrained(
        cfg["base_model_name_or_path"], dtype=torch.bfloat16, device_map=device, output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError(f"base checkpoint missing keys: {sorted(info['missing_keys'])[:5]}")

    # transformers 5 does not remap the adapter's pre-refactor key names, so merge the LoRA by hand.
    weights = load_file(f"{adapter_dir}/adapter_model.safetensors")
    modules = dict(model.named_modules())
    scale = cfg["lora_alpha"] / cfg["r"]
    merged = 0
    for key in [k for k in weights if k.endswith("lora_A.weight")]:
        linear = lora_target(modules, key.removeprefix("base_model.model.").removesuffix(".lora_A.weight"))
        delta = weights[key.replace("lora_A", "lora_B")].float() @ weights[key].float()
        linear.weight.data = (linear.weight.data.float() + scale * delta.to(linear.weight.device)).to(linear.weight.dtype)
        merged += 1
    if merged * 2 != len(weights):
        raise RuntimeError(f"merged {merged} LoRA pairs but adapter has {len(weights)} tensors")
    print(f"merged {merged} LoRA modules into {cfg['base_model_name_or_path']}", flush=True)
    return model.eval(), proc_cls.from_pretrained(model_name)


def forward(model, batch):
    out = model(**batch)
    return out if torch.is_tensor(out) else out.embeddings


@torch.no_grad()
def embed_docs(model, processor, images, batch_size):
    out = {"emb": [], "content": [], "grid": []}
    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    for start in range(0, len(images), batch_size):
        batch = processor.process_images(images[start:start + batch_size]).to(model.device)
        emb = forward(model, batch)
        for i in range(emb.shape[0]):
            keep = batch["attention_mask"][i].bool()
            content = (batch["input_ids"][i][keep] == image_token).cpu()
            out["emb"].append(emb[i][keep].to(torch.float16).cpu())
            out["content"].append(content)
            if "image_grid_thw" in batch:
                _, h, w = batch["image_grid_thw"][i].tolist()
                out["grid"].append((h // 2, w // 2))
            else:
                # Tiled layouts (e.g. Idefics3 crops) have no single grid; (0, 0) marks that.
                side = math.isqrt(int(content.sum()))
                out["grid"].append((side, side) if side * side == int(content.sum()) else (0, 0))
        print(f"docs {start + emb.shape[0]}/{len(images)}", flush=True)
    return out


@torch.no_grad()
def embed_queries(model, processor, texts, prefix):
    tok = processor.tokenizer
    special = set(tok.all_special_ids)
    out = {"emb": [], "content": [], "tokens": []}
    for text in texts:
        # Same string process_queries builds; the library default prefix is empty.
        suffix = "" if getattr(processor, "appends_query_suffix", False) else processor.query_augmentation_token * 10
        batch = processor.process_texts([prefix + text + suffix]).to(model.device)
        ids = batch["input_ids"][0][batch["attention_mask"][0].bool()].tolist()
        content = [j for j, i in enumerate(ids) if i not in special]
        while content and tok.decode([ids[j] for j in content]).strip() != text.strip():
            content.pop(0)
        if not content:
            raise RuntimeError(f"could not locate the text tokens of query {text!r}")
        mask = torch.zeros(len(ids), dtype=torch.bool)
        mask[content] = True
        emb = forward(model, batch)[0][batch["attention_mask"][0].bool()]
        out["emb"].append(emb.to(torch.float16).cpu())
        out["content"].append(mask)
        out["tokens"].append([tok.decode([i]) for i in ids])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-docs", action="store_true")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model, processor = load_model("cuda:0", args.model)
    corpus = load_dataset(args.dataset, "corpus", split="test")
    queries = load_dataset(args.dataset, "queries", split="test")
    qrels = load_dataset(args.dataset, "qrels", split="test")

    if not args.skip_docs:
        docs = embed_docs(model, processor, list(corpus["image"]), args.batch_size)
        docs["doc_ids"] = list(corpus["corpus-id"])
        torch.save(docs, CACHE_DIR / "docs.pt")

    q = embed_queries(model, processor, list(queries["query"]), args.query_prefix)
    q.update(query_ids=list(queries["query-id"]), text=list(queries["query"]), prefix=args.query_prefix)
    name = "queries.pt" if not args.query_prefix else f"queries_{args.query_prefix.strip(': ').lower()}.pt"
    torch.save(q, CACHE_DIR / name)
    torch.save([(r["query-id"], r["corpus-id"], r["score"]) for r in qrels], CACHE_DIR / "qrels.pt")


def load_corpus(queries_file="queries.pt") -> Corpus:
    docs = torch.load(CACHE_DIR / "docs.pt")
    q = torch.load(CACHE_DIR / queries_file)
    qrels = torch.load(CACHE_DIR / "qrels.pt")
    doc_index = {d: i for i, d in enumerate(docs["doc_ids"])}
    rel = {qid: {} for qid in q["query_ids"]}
    for qid, cid, score in qrels:
        if score > 0:
            rel[qid][doc_index[cid]] = float(score)
    return Corpus(
        doc_ids=docs["doc_ids"],
        docs=[e.float() for e in docs["emb"]],
        doc_content=docs["content"],
        doc_grid=docs["grid"],
        query_ids=q["query_ids"],
        query_text=q["text"],
        queries=[e.float() for e in q["emb"]],
        query_content=q["content"],
        query_tokens=q["tokens"],
        gold=[sorted(rel[qid]) for qid in q["query_ids"]],
        rel=[rel[qid] for qid in q["query_ids"]],
    )


if __name__ == "__main__":
    main()
