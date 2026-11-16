"""Paraphrase every query of both corpora with Qwen2.5-VL-7B-Instruct (text only), rules in results/v8/rules.json.

  cd scripts && python paraphrase_v8.py
"""

import json

import pandas as pd
import torch
from datasets import load_dataset

from spike_repro import RESULTS_DIR

GENERATOR = "Qwen/Qwen2.5-VL-7B-Instruct"
OUT = RESULTS_DIR / "v8"
CORPORA = {"biomedical": "vidore/biomedical_lectures_eng_v2", "economics": "vidore/economics_reports_eng_v2"}
STYLES = json.loads((OUT / "rules.json").read_text())["E8b_paraphrases"]["styles"]
QUOTES = "\"'\u201c\u201d\u2018\u2019` "


def clean(reply):
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    return lines[0].strip(QUOTES) if lines else ""


@torch.no_grad()
def generate(model, processor, prompts, batch_size=16):
    out = []
    for i in range(0, len(prompts), batch_size):
        texts = [processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": p}]}],
                                               tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + batch_size]]
        batch = processor(text=texts, padding=True, return_tensors="pt").to(model.device)
        ids = model.generate(**batch, max_new_tokens=64, do_sample=False)
        out += processor.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"generated {len(out)}/{len(prompts)}", flush=True)
    return out


def main():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(GENERATOR)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(GENERATOR, dtype=torch.bfloat16,
                                                               device_map="cuda:0").eval()
    for corpus, dataset in CORPORA.items():
        q = load_dataset(dataset, "queries", split="test")
        df = pd.DataFrame({"query": range(len(q)), "query_id": q["query-id"], "original": q["query"]})
        for style, template in STYLES.items():
            df[style] = [clean(r) for r in generate(model, processor, [template.format(query=t) for t in df.original])]
        df.to_csv(OUT / f"paraphrases_{corpus}.csv", index=False)
        print(corpus, (df[list(STYLES)] == "").sum().to_dict(), "empty replies")
        print(df.head(3).to_string())


if __name__ == "__main__":
    main()
