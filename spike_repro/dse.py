"""Single-vector baseline: DSE (MrLight/dse-qwen2-2b-mrl-v1), following its model card.

Usage: SPIKE_CACHE=/path python -m spike_repro.dse   (writes dse.pt with page and query embeddings)
"""

import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image

from . import CACHE_DIR
from .embed import DATASET

MODEL = "MrLight/dse-qwen2-2b-mrl-v1"
DIM = 1536
PAGE_SIDE = 672  # the card's 680 x 680, rounded to Qwen2-VL's 28-pixel grid


def load(device="cuda:0"):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL, min_pixels=28 * 28, max_pixels=2560 * 28 * 28)
    processor.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device).eval()
    return model, processor


def _prompt(processor, text):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) + "<|endoftext|>"


@torch.no_grad()
def _embed(model, processor, texts, images, batch_size):
    out = []
    for i in range(0, len(texts), batch_size):
        batch = processor(text=texts[i:i + batch_size], images=images[i:i + batch_size], padding="longest",
                          return_tensors="pt").to(model.device)
        hidden = model(**batch, output_hidden_states=True, return_dict=True).hidden_states[-1]
        out.append(F.normalize(hidden[:, -1, :DIM].float(), dim=-1).cpu())
    return torch.cat(out)


def embed_pages(model, processor, images, batch_size=8):
    images = [im.convert("RGB").resize((PAGE_SIDE, PAGE_SIDE)) for im in images]
    return _embed(model, processor, [_prompt(processor, "What is shown in this image?")] * len(images), images, batch_size)


def embed_queries(model, processor, texts, batch_size=16):
    blank = Image.new("RGB", (28, 28))
    return _embed(model, processor, [_prompt(processor, f"Query: {t}") for t in texts], [blank] * len(texts), batch_size)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET)
    args = parser.parse_args()
    model, processor = load()
    corpus = load_dataset(args.dataset, "corpus", split="test")
    queries = load_dataset(args.dataset, "queries", split="test")
    docs = embed_pages(model, processor, list(corpus["image"]))
    qs = embed_queries(model, processor, list(queries["query"]))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"docs": docs, "queries": qs, "doc_ids": list(corpus["corpus-id"]),
                "query_ids": list(queries["query-id"])}, CACHE_DIR / "dse.pt")
    print("saved", docs.shape, qs.shape)


if __name__ == "__main__":
    main()
