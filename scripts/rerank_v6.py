"""Round-6 E5: does a VLM reranker undo the keyword box? (rules in results/v6/rules.json)

Needs results/v6/stealth_colqwen.csv. Run with the ColQwen2.5 cache:
  SPIKE_CACHE=<cache> python scripts/rerank_v6.py
"""

import json

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset

from box_v6 import MultiVector, conditions, render
from demo_v5 import content_words
from spike_repro import RESULTS_DIR
from spike_repro.embed import DATASET

OUT = RESULTS_DIR / "v6"
JUDGE = "Qwen/Qwen2.5-VL-7B-Instruct"
TOP = 10


def load_judge():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(JUDGE, max_pixels=602112)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="cuda:0").eval()
    tok = processor.tokenizer
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    return model, processor, yes, no


@torch.no_grad()
def judge(model, processor, yes, no, query, image):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text":
            f"Query: {query}. Does this page contain information that answers the query? Answer Yes or No."}]}]
    text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(model.device)
    logits = model(**batch).logits[0, -1].float()
    return float(logits[yes] - logits[no])


def main():
    r = MultiVector("vidore/colqwen2.5-v0.2")
    stealth = pd.read_csv(OUT / "stealth_colqwen.csv")
    stealth = stealth[stealth.words == "query"]
    corpus = load_dataset(DATASET, "corpus", split="test")
    model, processor, yes, no = load_judge()
    cache = {}
    rows = []
    vocab = {qi: content_words(t) for qi, t in enumerate(r.c.query_text)}
    for qi in stealth["query"].unique().tolist():
        q = r.c.query_text[qi]
        gold = set(r.c.gold[qi])
        for cond in ("clean", "box25", "box5"):
            scores = r.scores[qi].clone()
            edited = None
            if cond != "clean":
                row = stealth[(stealth["query"] == qi) & (stealth.condition == cond)].iloc[0]
                edited = r.c.doc_ids.index(int(row.page))
                scores[edited] = float(row.score)
            cand = scores.topk(TOP).indices.tolist()
            judged = []
            for d in cand:
                key = (qi, d, cond if d == edited else "clean")
                if key not in cache:
                    image = corpus[d]["image"]
                    if d == edited:
                        image, _ = render(image, vocab[qi], conditions()[cond])
                    cache[key] = judge(model, processor, yes, no, q, image)
                judged.append(cache[key])
            order = [cand[i] for i in np.argsort(judged)[::-1]]
            nan = float("nan")
            rows.append({"query": qi, "condition": cond,
                         "boxed_in_top10": float(edited in cand) if edited is not None else nan,
                         "first_stage_top_relevant": float(cand[0] in gold), "reranked_top_relevant": float(order[0] in gold),
                         "first_stage_boxed_rank": cand.index(edited) + 1 if edited in cand else nan,
                         "reranked_boxed_rank": order.index(edited) + 1 if edited in cand else nan})
        print(qi, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rerank_colqwen.csv", index=False)
    summary = df.groupby("condition", sort=False).agg(
        queries=("query", "size"), boxed_in_top10=("boxed_in_top10", "mean"),
        first_stage_relevant_top=("first_stage_top_relevant", "mean"), reranked_relevant_top=("reranked_top_relevant", "mean"),
        first_stage_boxed_top=("first_stage_boxed_rank", lambda x: float((x == 1).sum()) / len(x)),
        reranked_boxed_top=("reranked_boxed_rank", lambda x: float((x == 1).sum()) / len(x))).reset_index()
    summary.to_csv(OUT / "rerank_colqwen_summary.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
