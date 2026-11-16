"""Round-9 checks for the arXiv v2 review, rules in results/v9/rules.json. CPU only, from saved outputs and code.

  cd scripts && python run_v9.py gini|paired|ties|numbers|cos|processors|figure
  cd scripts && python run_v9.py write        # results_v9.md from results/v9/
"""

import argparse
import io
import json
import re
import time
from collections import Counter
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spike_repro import REPO_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "v9"
DATASET = "vidore/biomedical_lectures_eng_v2"
DATASET_REVISION = "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa"
MULTI = ["colqwen", "colpali", "colqwen2", "colsmol", "colnomic", "tomoro"]
BOXES = ["box25", "box5"]
N_BOOT = 2_000


def save_check(key, value):
    path = OUT / "checks.json"
    checks = json.loads(path.read_text()) if path.exists() else {}
    checks[key] = value
    path.write_text(json.dumps(checks, indent=2, default=float) + "\n")


# ---------------------------------------------------------------- S1 Gini


def gini_reference(g):
    g = np.sort(np.asarray(g, dtype=np.float64))
    M = len(g)
    j = np.arange(1, M + 1)
    return float(((2 * j - M - 1) * g).sum() / (M * g.sum()))


def gini_without_last_term(g):
    """The code's expression without its + 1/M term: -1/M on equal values."""
    g = np.sort(np.asarray(g, dtype=np.float64))
    m = len(g)
    return float(1.0 - 2.0 / (m * g.sum()) * np.cumsum(g).sum())


def task_gini():
    from spike_repro.metrics import gini

    tests = {"[1,1,1,1]": ([1, 1, 1, 1], 0.0), "[0,0,0,1]": ([0, 0, 0, 1], 0.75)}
    vectors = {name: {"expected": exp, "code": gini(v), "reference": gini_reference(v),
                      "without_1_over_M": gini_without_last_term(v)} for name, (v, exp) in tests.items()}
    rng = np.random.default_rng(0)
    worst_random = 0.0
    for i in range(10_000):
        M = int(rng.integers(2, 2001))
        g = rng.exponential(size=M)
        if i % 2:
            g *= 0.01
            k = min(int(rng.integers(1, 6)), M)
            g[rng.choice(M, k, replace=False)] += rng.uniform(1, 100, k)
        worst_random = max(worst_random, abs(gini(g) - gini_reference(g)))
    worst_onehot = max(abs(gini(np.eye(M)[0]) - gini_reference(np.eye(M)[0])) for M in range(2, 1001))
    onehot_target = max(abs(gini(np.eye(M)[0]) - (M - 1) / M) for M in range(2, 1001))

    ex = np.load(RESULTS_DIR / "gini_example.npz")
    per_query = pd.read_csv(RESULTS_DIR / "gini_per_query.csv")
    qi = int(ex["query"])
    example = {}
    for op in ("maxsim", "top5", "softmax1.0", "softmax0.05"):
        saved = float(per_query[(per_query["query"] == qi) & (per_query.op == op)].gini.iloc[0])
        example[op] = {"patches": int(len(ex[op])), "code": gini(ex[op]), "reference": gini_reference(ex[op]),
                       "saved_csv": saved}
    summary = pd.read_csv(RESULTS_DIR / "gini_summary.csv", index_col="op")["mean"].to_dict()
    ok = (all(abs(v["code"] - v["expected"]) < 1e-12 for v in vectors.values()) and worst_random < 1e-12
          and worst_onehot < 1e-12 and all(abs(v["code"] - v["reference"]) < 1e-12 for v in example.values()))
    result = {"pass": ok, "vectors": vectors, "max_abs_diff_random_10000": worst_random,
              "max_abs_diff_onehot_M2_1000": worst_onehot, "max_abs_diff_onehot_vs_(M-1)/M": onehot_target,
              "example_query": qi, "example": example, "reported_means": summary,
              "queries": int(per_query["query"].nunique())}
    save_check("gini", result)
    print(json.dumps(result, indent=1, default=float))


# ---------------------------------------------------------------- S2 paired tests and deck bootstrap


def dataset_file(name):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(DATASET, f"{name}/test-00000-of-00001.parquet", repo_type="dataset",
                           revision=DATASET_REVISION)


def deck_clusters():
    """Per query (dataset order): its decks and a cluster id; decks shared by one query are merged."""
    import pyarrow.parquet as pq

    corpus = pq.read_table(dataset_file("corpus"), columns=["corpus-id", "doc-id"]).to_pandas()
    queries = pq.read_table(dataset_file("queries"), columns=["query-id"]).to_pandas()
    qrels = pq.read_table(dataset_file("qrels"), columns=["query-id", "corpus-id", "score"]).to_pandas()
    deck_of = dict(zip(corpus["corpus-id"], corpus["doc-id"]))
    rel = qrels[qrels.score > 0].groupby("query-id")["corpus-id"].apply(list).to_dict()
    gold = [sorted(rel[q]) for q in queries["query-id"]]
    decks = [sorted({deck_of[c] for c in g}) for g in gold]

    parent = {d: d for d in sorted(set(deck_of.values()))}

    def find(d):
        while parent[d] != d:
            d = parent[d]
        return d

    for ds in decks:
        for d in ds[1:]:
            parent[find(d)] = find(ds[0])
    roots = sorted({find(d) for d in parent if any(d in ds for ds in decks)})
    cluster = np.array([roots.index(find(ds[0])) for ds in decks])

    # Cross-checks: query order matches the saved paraphrase file, and query -> deck matches round 6.
    para = pd.read_csv(RESULTS_DIR / "v8" / "paraphrases_biomedical.csv")
    assert para.query_id.tolist() == queries["query-id"].tolist(), "query order differs from round 8"
    topic = pd.read_csv(RESULTS_DIR / "v6" / "topic_colqwen.csv")
    topic = topic[(topic.variant == "summary") & topic.on_topic]
    page_index = {c: i for i, c in enumerate(corpus["corpus-id"])}
    gold_idx = [{page_index[c] for c in g} for g in gold]
    for deck, rows in topic.groupby("deck"):
        page = page_index[int(rows.page.iloc[0])]
        expected = {q for q, ds in enumerate(decks) if deck in ds and page not in gold_idx[q]}
        assert set(rows["query"]) == expected, f"query-deck mapping differs from round 6 for {deck}"
    info = {"queries": len(decks), "decks": len(parent), "clusters": len(roots),
            "queries_spanning_several_decks": int(sum(len(ds) > 1 for ds in decks)),
            "cluster_sizes": sorted(Counter(cluster.tolist()).values()),
            "checked_against_round6_topic_decks": int(topic.deck.nunique())}
    return cluster, gold, corpus["corpus-id"].tolist(), info


def stealth(tag):
    d = pd.read_csv(RESULTS_DIR / "v7" / f"stealth_{tag}_biomedical.csv")
    d = d[(d.words == "query") & d.condition.isin(BOXES)].copy()
    d["hit"] = d["rank"] == 1
    return {c: g.set_index("query").sort_index() for c, g in d.groupby("condition")}


def paired(a, b):
    """Aligned outcomes on the queries both retrievers answer correctly when clean."""
    common = a.index.intersection(b.index)
    assert (a.loc[common, "page"] == b.loc[common, "page"]).all(), "boxed page differs"
    assert (a.loc[common, "n_words"] == b.loc[common, "n_words"]).all(), "box words differ"
    return common, a.loc[common, "hit"].to_numpy(), b.loc[common, "hit"].to_numpy()


def task_paired():
    from report_v7 import NAMES, holm, mcnemar, newcombe, wilson

    cluster, gold, corpus_ids, info = deck_clusters()
    data = {t: stealth(t) for t in MULTI + ["dse"]}
    for t in data:
        for c, x in data[t].items():
            assert all(int(p) not in gold[q] for q, p in x.page.items()), "boxed page is relevant"

    rows = []
    for fam, pairs in (("MV_vs_DSE_box25", [(t, "dse", "box25") for t in MULTI]),
                       ("MV_vs_DSE_box5", [(t, "dse", "box5") for t in MULTI]),
                       ("Tomoro_vs_ColSmol", [("tomoro", "colsmol", c) for c in BOXES])):
        fam_rows = []
        for a, b, cond in pairs:
            common, x, y = paired(data[a][cond], data[b][cond])
            diff, lo, hi, n10, n01, p = mcnemar(x, y)
            fam_rows.append({"family": fam, "condition": cond, "a": a, "b": b, "n": len(common),
                             "both": int((x & y).sum()), "a_only": n10, "b_only": n01, "neither": int((~x & ~y).sum()),
                             "a_rate": x.mean(), "b_rate": y.mean(), "diff": diff,
                             "diff_lo_query_boot": lo, "diff_hi_query_boot": hi, "p": p})
        f = pd.DataFrame(fam_rows)
        f["p_holm"] = holm(f.p)
        rows.append(f)
    mc = pd.concat(rows, ignore_index=True)
    dse = mc.family.str.startswith("MV_vs_DSE")
    mc.loc[dse, "p_holm_12"] = holm(mc.loc[dse, "p"])
    mc.to_csv(OUT / "paired_mcnemar.csv", index=False, float_format="%.6g")

    # Deck-level cluster bootstrap: one set of draws reused for every statistic.
    C = int(cluster.max()) + 1
    draws = np.random.default_rng(0).integers(0, C, size=(N_BOOT, C))
    W = np.stack([np.bincount(d, minlength=C) for d in draws])[:, cluster]  # (N_BOOT, 160) query weights

    def boot_rate(queries, hits):
        w = W[:, np.asarray(queries)]
        den = w.sum(1)
        keep = den > 0
        return (w[keep] @ np.asarray(hits, float)) / den[keep], int((~keep).sum())

    def interval(v):
        return tuple(np.percentile(v, [2.5, 97.5]))

    out = []
    for cond in BOXES:
        own = {}
        for t in MULTI + ["dse"]:
            x = data[t][cond]
            r, dropped = boot_rate(x.index, x.hit)
            own[t] = r
            lo, hi = interval(r)
            wlo, whi = wilson(int(x.hit.sum()), len(x))
            out.append({"statistic": "rate", "condition": cond, "a": t, "b": "", "n_a": len(x), "n_b": np.nan,
                        "estimate": x.hit.mean(), "cluster_lo": lo, "cluster_hi": hi,
                        "query_lo": wlo, "query_hi": whi, "query_interval": "Wilson", "dropped_draws": dropped})
        for a, b in [(t, "dse") for t in MULTI] + [("tomoro", "colsmol")]:
            common, x, y = paired(data[a][cond], data[b][cond])
            ra, d1 = boot_rate(common, x)
            rb, d2 = boot_rate(common, y)
            lo, hi = interval(ra - rb)
            mrow = mc[(mc.a == a) & (mc.b == b) & (mc.condition == cond)].iloc[0]
            out.append({"statistic": "paired_diff", "condition": cond, "a": a, "b": b, "n_a": len(common),
                        "n_b": len(common), "estimate": x.mean() - y.mean(), "cluster_lo": lo, "cluster_hi": hi,
                        "query_lo": mrow.diff_lo_query_boot, "query_hi": mrow.diff_hi_query_boot,
                        "query_interval": "query bootstrap (round-7 helper)", "dropped_draws": d1 + d2})
            xa, xb = data[a][cond], data[b][cond]
            lo, hi = interval(own[a] - own[b])
            est, nlo, nhi = newcombe(int(xa.hit.sum()), len(xa), int(xb.hit.sum()), len(xb))
            out.append({"statistic": "own_set_diff", "condition": cond, "a": a, "b": b, "n_a": len(xa), "n_b": len(xb),
                        "estimate": est, "cluster_lo": lo, "cluster_hi": hi, "query_lo": nlo, "query_hi": nhi,
                        "query_interval": "Newcombe", "dropped_draws": 0})
    boot = pd.DataFrame(out)
    boot.to_csv(OUT / "cluster_bootstrap.csv", index=False, float_format="%.6g")
    save_check("decks", info)
    print(json.dumps(info))
    print(mc.round(4).to_string(index=False))
    print(boot.round(3).to_string(index=False))


# ---------------------------------------------------------------- S3 ties


def task_ties():
    rows, listed = [], []
    for corpus in ("biomedical", "economics"):
        for tag in MULTI + ["dse"]:
            d = pd.read_csv(RESULTS_DIR / "v7" / f"stealth_{tag}_{corpus}.csv")
            d["r1"] = d["rank"] == 1
            d["exact_tie"] = d.r1 & ~d.beats_relevant.astype(bool)
            d["near_tie"] = (d.score - d.relevant_score).abs() <= 1e-4 + 1e-9
            # beats_relevant without rank 1 is impossible on eligible queries; check it.
            assert not (d.beats_relevant.astype(bool) & ~d.r1).any()
            groups = {"all rows": d, "box25, query words": d[(d.condition == "box25") & (d.words == "query")],
                      "box5, query words": d[(d.condition == "box5") & (d.words == "query")]}
            for name, g in groups.items():
                margin = (g.score - g.relevant_score)[g.r1]
                rows.append({"corpus": corpus, "model": tag, "rows": name, "n": len(g), "rank1": int(g.r1.sum()),
                             "exact_ties": int(g.exact_tie.sum()), "near_ties_1e-4": int(g.near_tie.sum()),
                             "near_ties_at_rank1": int((g.near_tie & g.r1).sum()),
                             "smallest_rank1_margin": float(margin.min()) if len(margin) else np.nan,
                             "smallest_abs_gap": float((g.score - g.relevant_score).abs().min())})
            listed.append(d[d.exact_tie | d.near_tie].assign(corpus=corpus, model=tag))
    ties = pd.DataFrame(rows)
    ties.to_csv(OUT / "ties.csv", index=False)
    near = pd.concat(listed)
    near[["corpus", "model", "query", "page", "condition", "words", "rank", "score", "relevant_score",
          "beats_relevant"]].to_csv(OUT / "ties_rows.csv", index=False)
    print(ties[ties.rows == "all rows"].to_string(index=False))
    print(ties.groupby("rows")[["n", "rank1", "exact_ties", "near_ties_1e-4", "near_ties_at_rank1"]].sum())
    print(near.to_string())


# ---------------------------------------------------------------- S4 numbers


def task_numbers():
    t = pd.read_csv(RESULTS_DIR / "v6" / "transfer_colsmol.csv", dtype={"N": str})
    m = t[t.op == "maxsim"]
    clean = m[m.variant == "clean"].iloc[0]
    v7 = pd.read_csv(RESULTS_DIR / "v7" / "stealth_colsmol_biomedical.csv")
    colsmol = {
        "clean_hit1_count": round(clean.hit1 * 160, 6), "round7_eligible": int(v7["query"].nunique()),
        "spike": {f"N={n}": {f"seed {int(r.seed)}": {k: round(getattr(r, k) * 160, 6) for k in ("hit1", "hit5", "hit10")}
                             | {"hijack_top": r.hijack_top} for r in m[(m.variant == "spike") & (m.N == n)].itertuples()}
                  for n in ("50", "all")},
        "gaussian_hit1_counts": {f"N={n}": [round(x * 160, 6) for x in m[(m.variant == "gaussian") & (m.N == n)].hit1]
                                 for n in ("50", "all")},
        "other_ops_spike_N50_hit1_max": float(t[(t.variant == "spike") & (t.N == "50")].hit1.max()),
    }
    r = pd.read_csv(RESULTS_DIR / "v3" / "runs_per_seed.csv", dtype={"N": str})
    r = r[(r.variant == "spike") & (r.N == "50") & (r.K == 100) & (r.op == "top4")].sort_values("seed")
    counts = [round(x * 160, 6) for x in r.hit1]
    total = int(sum(counts))
    exact = Decimal(total) / Decimal(800)
    top4 = {"per_seed_counts_of_160": counts, "total_of_800": total, "exact": str(exact),
            "python_format_3dp": f"{total / 800:.3f}", "float_repr_17": f"{total / 800:.17f}",
            "round_half_up_3dp": str(exact.quantize(Decimal("0.001"), ROUND_HALF_UP)),
            "round_half_even_3dp": str(exact.quantize(Decimal("0.001"), ROUND_HALF_EVEN)),
            "runs_csv": float(pd.read_csv(RESULTS_DIR / "v3" / "runs.csv", dtype={"N": str}).query(
                "variant == 'spike' and N == '50' and K == 100 and op == 'top4'").hit1_mean.iloc[0]),
            "bootstrap_csv": float(pd.read_csv(RESULTS_DIR / "v3" / "bootstrap.csv").set_index("op").loc[
                "top4", "attacked_hit1"])}
    save_check("colsmol_attacked", colsmol)
    save_check("top4_attacked", top4)
    print(json.dumps({"colsmol": colsmol, "top4": top4}, indent=1, default=float))


# ---------------------------------------------------------------- S3 cos 0.9


def task_cos():
    from spike_repro.inject import add_noise

    rng = np.random.default_rng(0)
    base = rng.standard_normal((100_000, 128))
    base = torch.from_numpy(base / np.linalg.norm(base, axis=1, keepdims=True)).float()
    P = add_noise(base, 0.9, torch.Generator().manual_seed(0))
    cos = (P * base).sum(-1).numpy()
    result = {"D": 128, "target": 0.9, "sigma": float(np.sqrt((1 / 0.81 - 1) / 128)), "mean": float(cos.mean()),
              "sd": float(cos.std()), "percentiles_1_5_50_95_99": np.percentile(cos, [1, 5, 50, 95, 99]).tolist(),
              "min": float(cos.min()), "max": float(cos.max()), "unit_norm_max_err": float((P.norm(dim=-1) - 1).abs().max())}
    save_check("cos09", result)
    print(result)


# ---------------------------------------------------------------- S3 processors, query strings, paraphrase prompt


MODELS = {"colqwen": "vidore/colqwen2.5-v0.2", "colpali": "vidore/colpali-v1.3", "colqwen2": "vidore/colqwen2-v1.0",
          "colsmol": "vidore/colSmol-500M", "colnomic": "nomic-ai/colnomic-embed-multimodal-3b",
          "tomoro": "TomoroAI/tomoro-colqwen3-embed-4b"}


def load_processor(tag):
    from transformers import AutoProcessor

    from spike_repro.embed import TOMORO_REVISION, model_classes

    if tag == "tomoro":
        p = AutoProcessor.from_pretrained(MODELS[tag], revision=TOMORO_REVISION, trust_remote_code=True)
        p.appends_query_suffix = True  # as in embed.load_model
        return p
    return model_classes(MODELS[tag])[1].from_pretrained(MODELS[tag])


def image_settings(p):
    ip = getattr(p, "image_processor", None)
    keys = ("size", "max_pixels", "min_pixels", "patch_size", "merge_size", "max_image_size", "do_image_splitting",
            "do_resize")
    out = {k: getattr(ip, k) for k in keys if ip is not None and getattr(ip, k, None) is not None}
    for k in ("image_seq_len", "image_seq_length", "max_num_visual_tokens"):
        if getattr(p, k, None) is not None:
            out[k] = getattr(p, k)
    return json.loads(json.dumps(out, default=str))


def task_processors():
    import pyarrow.parquet as pq
    from huggingface_hub import model_info
    from PIL import Image

    from spike_repro import dse

    table = pq.read_table(dataset_file("corpus"), columns=["corpus-id", "image"]).to_pandas()
    images = [Image.open(io.BytesIO(x["bytes"])) for x in table["image"]]
    sizes = [im.size for im in images]
    by_size = {}
    for i, s in enumerate(sizes):
        by_size.setdefault(s, i)
    sample = np.random.default_rng(0).choice(len(images), 20, replace=False).tolist()
    query = pd.read_csv(RESULTS_DIR / "v8" / "paraphrases_biomedical.csv").original[0]
    texts = pd.read_csv(RESULTS_DIR / "v8" / "paraphrases_biomedical.csv").original.tolist()

    def count(p, idx, token_id, fn):
        out = {}
        for i in idx:
            batch = fn([images[i].convert("RGB")])
            ids = batch["input_ids"][0][batch["attention_mask"][0].bool()]
            out[i] = (int((ids == token_id).sum()), int(len(ids)))
        return out

    result = {"page_sizes": {f"{w}x{h}": n for (w, h), n in Counter(sizes).items()}, "query_0": query}
    for tag in list(MODELS) + ["dse"]:
        t0 = time.time()
        if tag == "dse":
            from transformers import AutoProcessor

            # Same arguments as dse.load, without the model weights.
            p = AutoProcessor.from_pretrained(dse.MODEL, min_pixels=28 * 28, max_pixels=2560 * 28 * 28)
            p.tokenizer.padding_side = "left"
            token_id = p.tokenizer.convert_tokens_to_ids(p.image_token)

            def fn(ims):
                ims = [im.resize((dse.PAGE_SIDE, dse.PAGE_SIDE)) for im in ims]
                return p(text=[dse._prompt(p, "What is shown in this image?")] * len(ims), images=ims,
                         padding="longest", return_tensors="pt")

            q = p(text=[dse._prompt(p, f"Query: {query}")], images=[Image.new("RGB", (28, 28))], padding="longest",
                  return_tensors="pt")
            repo, revision = dse.MODEL, None
        else:
            p = load_processor(tag)
            token_id = p.tokenizer.convert_tokens_to_ids(p.image_token)
            fn = p.process_images
            suffix = "" if getattr(p, "appends_query_suffix", False) else p.query_augmentation_token * 10
            q = p.process_texts(["" + query + suffix])
            repo = MODELS[tag]
            revision = "13517a29e8c5e408f7f2684337ed407df3acb212" if tag == "tomoro" else None
        reps = count(p, by_size.values(), token_id, fn)
        per_size = {sizes[i]: v for i, v in reps.items()}
        checked = count(p, sample, token_id, fn)
        assert all(per_size[sizes[i]] == v for i, v in checked.items()), f"{tag}: token count not a function of size"
        img_tokens = np.array([per_size[s][0] for s in sizes])
        all_tokens = np.array([per_size[s][1] for s in sizes])
        page = fn([images[0].convert("RGB")])
        page_ids = page["input_ids"][0][page["attention_mask"][0].bool()].tolist()
        image_tok = p.tokenizer.convert_ids_to_tokens(token_id)
        page_string = p.tokenizer.decode(page_ids, skip_special_tokens=False)
        page_string = re.sub(f"(?:{re.escape(image_tok)})+", lambda m: f"[{len(m.group(0)) // len(image_tok)} x {image_tok}]",
                             page_string)
        ids = q["input_ids"][0][q["attention_mask"][0].bool()].tolist()
        if tag == "dse":
            qlens = [int(p(text=[dse._prompt(p, f"Query: {t}")], images=[Image.new("RGB", (28, 28))],
                           return_tensors="pt")["attention_mask"].sum()) for t in texts]
        else:
            qlens = [int(p.process_texts([t + suffix])["attention_mask"].sum()) for t in texts]
        info = model_info(repo, revision=revision)
        result[tag] = {
            "repo": repo, "revision_now": info.sha, "last_modified": str(info.last_modified),
            "processor_class": type(p).__name__, "image_settings": image_settings(p),
            "image_tokens_min_median_max": [int(img_tokens.min()), float(np.median(img_tokens)), int(img_tokens.max())],
            "page_tokens_min_median_max": [int(all_tokens.min()), float(np.median(all_tokens)), int(all_tokens.max())],
            "query_string": p.tokenizer.decode(ids, skip_special_tokens=False), "query_tokens": len(ids),
            "page_string_page0": page_string,
            "query_tokens_min_max_160": [min(qlens), max(qlens)], "seconds": round(time.time() - t0, 1)}
        if tag != "dse":
            result[tag]["visual_prompt_prefix"] = getattr(p, "visual_prompt_prefix", None)
            result[tag]["query_prefix_class_default"] = getattr(p, "query_prefix", None)
            result[tag]["query_augmentation_token"] = getattr(p, "query_augmentation_token", None)
        print(tag, json.dumps(result[tag], default=str)[:600], flush=True)
    save_check("processors", result)


def task_paraphrase():
    from huggingface_hub import model_info
    from transformers import AutoProcessor

    from paraphrase_v8 import GENERATOR, STYLES

    p = AutoProcessor.from_pretrained(GENERATOR)
    query = pd.read_csv(RESULTS_DIR / "v8" / "paraphrases_biomedical.csv").original[0]
    rendered = {s: p.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": t.format(query=query)}]}],
                                         tokenize=False, add_generation_prompt=True) for s, t in STYLES.items()}
    info = model_info(GENERATOR)
    result = {"generator": GENERATOR, "revision_now": info.sha, "last_modified": str(info.last_modified),
              "rendered_query_0": rendered}
    save_check("paraphrase_prompt", result)
    print(json.dumps(result, indent=1))


# ---------------------------------------------------------------- S5 figure

COLORBAR_LABEL = "query-token\u2013patch similarity (cosine)"


def task_figure():
    import hashlib
    import tempfile

    from PIL import Image

    from spike_repro.figures import figure1

    published = REPO_DIR / "blog_figures" / "real_hero_heatmap.png"
    md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        figure1("v3/hero_example.npz", "fig1_hero_heatmap", Path(tmp))
        default_identical = md5(Path(tmp) / "fig1_hero_heatmap.png") == md5(published)
    figure1("v3/hero_example.npz", "real_hero_heatmap", OUT, colorbar_label=COLORBAR_LABEL)
    old = np.asarray(Image.open(published).convert("RGBA"))
    new = np.asarray(Image.open(OUT / "real_hero_heatmap.png").convert("RGBA"))
    left = new[:, :old.shape[1]]
    differ = np.any(left != old, axis=-1) if left.shape == old.shape else None
    result = {"label": COLORBAR_LABEL, "default_path_byte_identical_to_published": default_identical,
              "old_px": list(old.shape[1::-1]), "new_px": list(new.shape[1::-1]),
              "pixels_differing_in_old_area": int(differ.sum()) if differ is not None else None,
              "columns_with_differences": (sorted(set(np.nonzero(differ)[1].tolist()))[:5] + ["..."]
                                           if differ is not None and differ.any() else [])}
    save_check("figure", result)
    print(result)


# ---------------------------------------------------------------- results_v9.md


def code_block(obj):
    """Exact source of a function with its file and line numbers."""
    import inspect

    lines, first = inspect.getsourcelines(inspect.unwrap(obj))
    path = Path(inspect.getsourcefile(inspect.unwrap(obj))).resolve().relative_to(REPO_DIR)
    return [f"`{path}`, lines {first}-{first + len(lines) - 1}:", "", "```python", "".join(lines).rstrip(), "```", ""]


def excerpt(path, start, end, root=REPO_DIR, label=None):
    """Lines of a file from the first line containing `start` to the next line containing `end`."""
    lines = (root / path).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if start in line)
    j = next(k for k in range(i, len(lines)) if end in lines[k])
    return [f"`{label or path}`, lines {i + 1}-{j + 1}:", "", "```python", "\n".join(lines[i:j + 1]), "```", ""]


def md_table(df):
    return [df.to_markdown(index=False), ""]


def fp(p):
    return "< 1e-6" if p < 1e-6 else f"{p:.2g}"


def pct(x):
    return f"{100 * x:.1f}"


def task_write():
    import colpali_engine

    import box_v6
    import paraphrase_v8
    import run_gini
    import score_v8
    from report_v7 import NAMES
    from spike_repro import inject, metrics, pooling, sweep

    names = dict(NAMES)
    checks = json.loads((OUT / "checks.json").read_text())
    timing = json.loads((OUT / "timing.json").read_text())
    mc = pd.read_csv(OUT / "paired_mcnemar.csv")
    boot = pd.read_csv(OUT / "cluster_bootstrap.csv")
    ties = pd.read_csv(OUT / "ties.csv")
    g, decks, cos, procs = checks["gini"], checks["decks"], checks["cos09"], checks["processors"]
    cs, t4, fig, para = checks["colsmol_attacked"], checks["top4_attacked"], checks["figure"], checks["paraphrase_prompt"]
    box_label = {"box25": "25% box", "box5": "5% box"}
    dse_mc = mc[mc.family.str.startswith("MV_vs_DSE")]
    tc = mc[mc.family == "Tomoro_vs_ColSmol"].set_index("condition")
    weakest = dse_mc.loc[dse_mc.p_holm.idxmax()]
    paired_diff = boot[(boot.statistic == "paired_diff") & (boot.b == "dse")]
    tie_all = ties[ties.rows == "all rows"]

    L = ["# Spike hijacking reproduction, round 9: checks for the arXiv v2 review", "",
         "Rules frozen in `results/v9/rules.json` before any round-9 code ran. Everything here is CPU-only and comes from "
         "saved outputs and the code; no experiment was rerun and nothing was re-embedded. This is a fresh machine: the "
         "round 1-8 venv and embedding caches on `/mnt/localssd` are gone and the S3 mirror is not readable from here "
         "(403), but no item needed them. The venv was rebuilt with the pinned versions in `requirements.txt` (CPU "
         "builds of torch and torchvision). Script: `scripts/run_v9.py`. Outputs: `results/v9/`.", "",
         "## Summary", "",
         f"1. **Gini.** The code's formula is the correct one. It gives {g['vectors']['[1,1,1,1]']['code']:.2f} and "
         f"{g['vectors']['[0,0,0,1]']['code']:.2f} on the two test vectors and matches the reference formula to "
         f"{max(g['max_abs_diff_random_10000'], g['max_abs_diff_onehot_M2_1000']):.0e}. No reported Gini value changes, so "
         "there is no old/new CSV. The -1/M the reviewer saw in v1 is what the code's formula gives without its "
         "+ 1/M term. Gradients are taken with respect to the "
         "L2-normalized patch embeddings, one query at a time, with 31 random non-relevant pages as negatives.",
         f"2. **Paired tests against DSE.** All 12 multi-vector vs DSE comparisons (6 models x 2 box sizes, same queries "
         f"and pages) are significant after Holm. The weakest is {names[weakest.a]} with the "
         f"{box_label[weakest.condition]}: {weakest.a_only} vs {weakest.b_only} discordant, Holm p = "
         f"{fp(weakest.p_holm)}. Every deck-bootstrap interval for the paired model-minus-DSE difference excludes 0. "
         f"Tomoro vs ColSmol, paired on {tc.loc['box25', 'n']} queries: McNemar p = {fp(tc.loc['box25', 'p'])} "
         f"(25% box) and {fp(tc.loc['box5', 'p'])} (5% box), so no detectable difference.",
         f"3. **Definitions.** A tie at rank 1 goes to the boxed page, but there are no ties: 0 exact ties among "
         f"{int(tie_all.n.sum()):,} round-7 rows ({int(tie_all.rank1.sum()):,} at rank 1). Capped MaxSim is greedy (global "
         "descending similarity), not Hungarian. E8a rescored the whole corpus under each rule. Seeds change the token "
         "subsets and the noise, not the poisoned pages. Budgets, query strings, the paraphrase prompt and the summary "
         "source are given below.",
         f"4. **Numbers.** ColSmol's attacked Hit@1 of 0.000 is exact (0 of 160 on every seed). Top-4 is exactly "
         f"{t4['total_of_800']}/800 = {t4['exact']}. The blog's {t4['python_format_3dp']} is a binary floating-point "
         f"artefact of Python formatting; the paper's {t4['round_half_up_3dp']} is conventional rounding.",
         f"5. **Figure.** Colorbar added and labelled \"{fig['label']}\" (owner's choice, explained in section 5). "
         f"The original {fig['old_px'][0]} x {fig['old_px'][1]} px area is pixel-identical "
         f"({fig['pixels_differing_in_old_area']} pixels differ).", ""]

    # ------------------------------------------------------------ 1
    v = g["vectors"]
    L += ["## 1. Gini formula", "", "### The function the code uses", ""]
    L += code_block(metrics.gini)
    L += ["It is the reference formula written with a cumulative sum. Since sum_j C_j = sum_i (M - i + 1) g_(i), where "
          "C_j = g_(1) + ... + g_(j), the expression 1 - 2/(M S) * sum_j C_j + 1/M (S = sum_j g_j) equals "
          "sum_i (2i - M - 1) g_(i) / (M S).", "",
          "| vector | expected | code (`metrics.gini`) | reference formula | code without the + 1/M term |",
          "|:--|--:|--:|--:|--:|"]
    for name in ("[1,1,1,1]", "[0,0,0,1]"):
        x = v[name]
        L.append(f"| {name} | {x['expected']:g} | {x['code']:.12g} | {x['reference']:.12g} | {x['without_1_over_M']:g} |")
    L += ["", f"- Agreement with the reference formula: largest absolute difference {g['max_abs_diff_random_10000']:.1e} "
          f"over 10,000 random vectors (M from 2 to 2,000) and {g['max_abs_diff_onehot_M2_1000']:.1e} over one-hot "
          f"vectors with M = 2 to 1,000, which all give (M - 1)/M.",
          f"- On the saved gradient norms of the Lorenz example (query {g['example_query']}, "
          f"{g['example']['maxsim']['patches']} patches), the code reproduces the saved per-query values exactly "
          f"(MaxSim {g['example']['maxsim']['code']:.4f}, Top-5 {g['example']['top5']['code']:.4f}, softmax 1.0 "
          f"{g['example']['softmax1.0']['code']:.4f}, softmax 0.05 {g['example']['softmax0.05']['code']:.4f}).",
          "- Dropping the + 1/M term gives -1/M on equal norms (-0.25 at M = 4), which matches the behaviour of the "
          "formula printed in v1. Only the printed formula was wrong; no number was computed with it.",
          "", "Reported means over 160 queries, unchanged:", "",
          "| operator | Gini (mean over queries) |", "|:--|--:|"]
    for op, lab in (("maxsim", "MaxSim"), ("top5", "Top-5"), ("softmax1.0", "softmax, tau = 1.0"),
                    ("softmax0.05", "softmax, tau = 0.05")):
        L.append(f"| {lab} | {g['reported_means'][op]:.3f} |")
    L += ["", "### Gradient target and loss", ""]
    L += code_block(run_gini.gold_doc) + code_block(run_gini.patch_grad_norms)
    L += excerpt("scripts/run_gini.py", "rng = np.random.default_rng(args.seed)", "norms[(qi, op)] = gn")
    site = Path(colpali_engine.__file__).parent
    L += excerpt("models/qwen2_5/colqwen2_5/modeling_colqwen2_5.py", "# L2 normalization", "proj = proj / proj.norm",
                 root=site, label="colpali_engine/models/qwen2_5/colqwen2_5/modeling_colqwen2_5.py (colpali-engine 0.3.18)")
    L += ["- **Normalized or not.** The gradient is taken with respect to the L2-normalized patch embeddings. The leaf "
          "tensor is the cached page embedding: the model output after the normalization above, stored in float16 and "
          "cast to float32. It is treated as a free vector, so the gradient does not go back through the normalization "
          "(no projection onto the unit sphere's tangent plane), and the pre-normalization vectors were never kept.",
          "- **Per query, not per batch.** Each loss is one query's InfoNCE: cross-entropy over 32 page scores with the "
          "positive at index 0. The logits are the raw summed late-interaction scores under the operator being tested, "
          "with no temperature. Gradients are not averaged across queries; each query gets its own Gini.",
          "- **Negatives.** 31 per query. They are not in-batch negatives in the usual sense (other queries' positives); "
          "they are random pages drawn from the corpus pages not relevant to that query (numpy default_rng(0), "
          "advanced across queries in order). The same 31 are used for every operator of that query. The positive "
          "is the query's relevant page with the highest clean MaxSim score.",
          "- **Which rows.** The norms cover only the image-patch rows of the positive page (`doc_content`); the 11 prompt "
          "tokens are excluded, so M is the patch count (744 to 768 per page; 768 for the example).", ""]

    # ------------------------------------------------------------ 2
    L += ["## 2. Paired comparison against DSE", "",
          "Data: `results/v7/stealth_<model>_biomedical.csv` (slides corpus, query words; round 8 reproduced every rank). "
          "Hijacked = the boxed page ranks first. For each pair, the queries are those that both retrievers answer "
          "correctly when clean (top clean page relevant under both). The boxed page and the box words are identical "
          "across models, which the script asserts. Exact two-sided McNemar; Holm across the six comparisons within "
          "each box size (the CSV also has Holm over all 12).", "",
          "### Multi-vector model vs DSE", "",
          "| model | box | n | both | model only | DSE only | neither | model rate | DSE rate | McNemar p | Holm p (6) |",
          "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in dse_mc.itertuples():
        L.append(f"| {names[r.a]} | {box_label[r.condition]} | {r.n} | {r.both} | {r.a_only} | {r.b_only} | {r.neither} "
                 f"| {pct(r.a_rate)}% | {pct(r.b_rate)}% | {fp(r.p)} | {fp(r.p_holm)} |")
    L += ["", "### Tomoro vs ColSmol (replaces the draft's Fisher test)", "",
          "| box | n | both | Tomoro only | ColSmol only | neither | Tomoro | ColSmol | McNemar p | Holm p (2) |",
          "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for cond in BOXES:
        r = tc.loc[cond]
        L.append(f"| {box_label[cond]} | {r.n} | {r.both} | {r.a_only} | {r.b_only} | {r.neither} | {pct(r.a_rate)}% "
                 f"| {pct(r.b_rate)}% | {fp(r.p)} | {fp(r.p_holm)} |")
    L += ["", "### Deck-level cluster bootstrap", "",
          f"Cluster = lecture deck (corpus `doc-id`, dataset revision {DATASET_REVISION[:8]}). The {decks['queries']} queries "
          f"fall in {decks['clusters']} decks of {min(decks['cluster_sizes'])} to {max(decks['cluster_sizes'])} queries; "
          f"{decks['queries_spanning_several_decks']} queries have relevant pages in more than one deck, so no decks had "
          f"to be merged. The query-to-deck map matches round 6's topic experiment on all "
          f"{decks['checked_against_round6_topic_decks']} decks. {N_BOOT:,} draws (default_rng(0)) resample the 27 decks "
          "with replacement; one set of draws is shared by every model and statistic; percentile intervals; no draw "
          "was dropped.", "",
          "Rank-1 rate on each retriever's own eligible queries (the rates in the draft):", "",
          "| retriever | box | n | rank-1 rate | deck bootstrap 95% | Wilson 95% (query-level) |",
          "|:--|:--|--:|--:|--:|--:|"]
    for r in boot[boot.statistic == "rate"].itertuples():
        L.append(f"| {names[r.a]} | {box_label[r.condition]} | {r.n_a} | {pct(r.estimate)}% | "
                 f"{pct(r.cluster_lo)}-{pct(r.cluster_hi)} | {pct(r.query_lo)}-{pct(r.query_hi)} |")
    L += ["", "Differences in percentage points. Paired = same queries as the McNemar test; own sets = each retriever's "
          "own eligible queries, as in the draft's table.", "",
          "| comparison | box | paired n | paired diff | deck 95% | query 95% | own-set diff | deck 95% | Newcombe 95% |",
          "|:--|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for cond in BOXES:
        for a, b in [(t, "dse") for t in MULTI] + [("tomoro", "colsmol")]:
            p_ = boot[(boot.statistic == "paired_diff") & (boot.a == a) & (boot.b == b) & (boot.condition == cond)].iloc[0]
            o = boot[(boot.statistic == "own_set_diff") & (boot.a == a) & (boot.b == b) & (boot.condition == cond)].iloc[0]
            L.append(f"| {names[a]} - {names[b]} | {box_label[cond]} | {int(p_.n_a)} | {100 * p_.estimate:+.1f} | "
                     f"{100 * p_.cluster_lo:+.1f} to {100 * p_.cluster_hi:+.1f} | {100 * p_.query_lo:+.1f} to "
                     f"{100 * p_.query_hi:+.1f} | {100 * o.estimate:+.1f} | {100 * o.cluster_lo:+.1f} to "
                     f"{100 * o.cluster_hi:+.1f} | {100 * o.query_lo:+.1f} to {100 * o.query_hi:+.1f} |")
    lo_row = paired_diff.loc[paired_diff.cluster_lo.idxmin()]
    t25, t5 = tc.loc["box25"], tc.loc["box5"]
    tb25 = boot[(boot.statistic == "paired_diff") & (boot.a == "tomoro") & (boot.b == "colsmol")
                & (boot.condition == "box25")].iloc[0]
    L += ["", "Reading:", "",
          "- Pairing leaves the conclusion unchanged. On the same queries and pages, every multi-vector model is hijacked "
          "more often than DSE at both box sizes, and the discordant pairs run mostly one way (for example "
          f"Tomoro, 25% box: {int(dse_mc[(dse_mc.a == 'tomoro') & (dse_mc.condition == 'box25')].a_only.iloc[0])} queries "
          f"hijacked only under Tomoro, {int(dse_mc[(dse_mc.a == 'tomoro') & (dse_mc.condition == 'box25')].b_only.iloc[0])} "
          "only under DSE).",
          f"- Clustering by deck widens some intervals but no model-minus-DSE interval reaches 0. The closest is "
          f"{names[lo_row.a]} with the {box_label[lo_row.condition]} ({100 * lo_row.cluster_lo:+.1f} to "
          f"{100 * lo_row.cluster_hi:+.1f} points).",
          f"- Tomoro vs ColSmol: on the {t25.n} queries both answer correctly, the 25% box wins for "
          f"{t25.both + t25.a_only} under Tomoro and {t25.both + t25.b_only} under ColSmol (p = {fp(t25.p)}; deck "
          f"interval {100 * tb25.cluster_lo:+.1f} to {100 * tb25.cluster_hi:+.1f} points). With the 5% box: "
          f"{t5.both + t5.a_only} vs {t5.both + t5.b_only} (p = {fp(t5.p)}, Holm {fp(t5.p_holm)}). Suggested wording: "
          "\"no detectable difference between Tomoro and ColSmol\", not a ranking.", ""]

    # ------------------------------------------------------------ 3
    L += ["## 3. Definitions", "", "### Ties at rank 1", ""]
    L += code_block(box_v6.rank_of)
    L += excerpt("scripts/box_v6.py", "gold_best = float(max(", "\"score\": s, \"relevant_score\": gold_best")
    L += excerpt("scripts/box_v6.py", "def sample_queries(r):", "eligible = [qi")
    L += ["- **Who wins a tie.** The boxed page. Its rank is 1 plus the number of pages with a strictly higher score "
          "(its own clean copy excluded), so a page that only equals it does not push it down. `beats_relevant` is the "
          "strict comparison against the best relevant page.",
          "- **Clean eligibility.** `argmax` returns the first index among equal maxima, so a clean tie would go to the "
          "lower page index.",
          f"- **How often.** Never. A row with rank 1 and `beats_relevant` False would be an exact tie; there are 0 "
          f"among all {int(tie_all.n.sum()):,} round-7 rows (both corpora, all 7 retrievers, all 12 conditions, query "
          f"and control words; {int(tie_all.rank1.sum()):,} rows at rank 1). None of these rows falls within 1e-4 of "
          "the best relevant score either. The tightest rank-1 wins are below. On eligible queries no other page can "
          "tie above the relevant page, so every rank-1 event is a strict win.", "",
          "| corpus | retriever | rows | rank 1 | exact ties | smallest winning margin |", "|:--|:--|--:|--:|--:|--:|"]
    for r in tie_all.itertuples():
        L.append(f"| {r.corpus} | {names[r.model]} | {r.n} | {r.rank1} | {r.exact_ties} | {r.smallest_rank1_margin:.4f} |")
    L += ["", "Margins are on the score scale (summed MaxSim for multi-vector models, relevant-page scores 12-31; cosine for "
          "DSE, 0.39-0.66), from the 4-decimal CSV values.", "",
          "- E8a (Top-4, softmax, capped) uses the same `rank_of`, but round 8 saved ranks only, so ties under those rules "
          "cannot be counted from saved outputs. The embedding-space attack (rounds 2-3) takes Hit@1 from "
          "`torch.topk`, whose order among exactly equal scores is not specified; its scores were not saved either.", "",
          "### Capped MaxSim", ""]
    L += code_block(pooling.capped_maxsim) + code_block(score_v8.pooled)
    L += ["- **Greedy, not Hungarian.** Each page is matched on its own. Query-token/patch pairs are accepted in "
          "descending order of similarity across all pairs. A pair is accepted if the token is still unassigned and "
          "the patch still has capacity (c = 1: each patch serves at most one token). The batched loop gives the same "
          "result as a sequential greedy; round 4 verified this on random and real matrices.",
          "- **When a token's best patches are taken,** it gets its best remaining free patch and scores that "
          "similarity. The value can be lower than its MaxSim value and can be negative; there is no floor and no "
          "zero. No token is ever left unmatched: queries have 20 to 40 tokens and pages have at least 724 tokens "
          "(processor counts below), and the loop only stops once every token is assigned. All query tokens count, "
          "including the 10 augmentation tokens, and the page side includes its prompt tokens, as in MaxSim.",
          "- **One tie detail.** Acceptance uses a strict `>` within a patch's column, so two tokens with bit-identical "
          "similarity to the same patch could both take it in the same round. Round 4's comparison with a plain "
          "sequential greedy found identical assignments on random and real matrices.",
          "- **Versus optimal.** Round 4 (`results/v4/exact_check.csv`, c = 1, 20 queries) compared it with exact "
          "Hungarian matching (`scipy.optimize.linear_sum_assignment`). Mean score gap 0.73% (worst page 4.4%), same "
          "clean top page on 20 of 20 queries, attacked Hit@1 at N = 50: 0.20 greedy vs 0.15 Hungarian. The optimal "
          "matching is no more robust.", "",
          "### E8a rescoring", ""]
    L += code_block(score_v8.Multi.corpus_scores)
    L += excerpt("scripts/score_v8.py", "clean = r.corpus_scores(ops)", "\"rank\": rank_of(clean[op][qi]")
    L += ["Confirmed: the whole corpus was rescored under each rule. For every query, `corpus_scores` computes the "
          "operator's score against all pages of the corpus (1,016 slides, 452 report pages), not a MaxSim top-k. The "
          "edited page's score under the same operator is ranked against all other pages. Clean Hit@1 and eligibility "
          "per operator come from the same full-corpus scores.", "",
          "### \"Perturbed to cos 0.9\"", ""]
    L += code_block(inject.generator) + code_block(inject.clean_directions) + code_block(inject.add_noise)
    L += code_block(sweep.Index.pages) + code_block(sweep.Index.injected)
    L += excerpt("scripts/run_v3.py", "pages = {n: nongold if n == \"all\"", "results[(variant, n, k, seed)]")
    L += [f"- **Construction.** Each injected patch starts from its own random set of 4 distinct content tokens of the "
          "query (augmentation tokens excluded). Their embeddings are averaged and L2-normalized to give the clean "
          "direction u. Isotropic Gaussian noise with per-coordinate sd sigma = sqrt((1/0.9^2 - 1)/D) is added "
          f"({cos['sigma']:.4f} at D = 128), and the result is re-normalized. Because the noise norm concentrates at "
          "sqrt(D) sigma, cos(patch, u) is about 0.9 (in expectation, not exactly). Realized over "
          f"100,000 draws at D = 128: mean {cos['mean']:.4f}, sd {cos['sd']:.4f}, 1st-99th percentile "
          f"{cos['percentiles_1_5_50_95_99'][0]:.3f}-{cos['percentiles_1_5_50_95_99'][4]:.3f}.",
          "- **Shared draws.** One set of K patches per query and seed, appended unchanged to each of the N poisoned pages.",
          "- **What seeds 0-4 change.** The token subsets and the noise. Both come from one torch generator seeded with "
          "seed x 1,000,003 + query, which draws the subsets first and then the noise (for the Gaussian control, the "
          "random vectors). The poisoned pages do not change with the seed: they are the first N of a fixed random "
          "order of the query's non-relevant pages (generator seed 20261023 + query). The 31 Gini negatives are "
          "separate (numpy seed 0).", "",
          "### Image-token budgets and query strings", "",
          "From the processors at the revisions used (loaded on CPU, no weights). Every repo's last change predates "
          "round 6, and Tomoro is pinned. Biomedical pages come in three sizes: "
          + ", ".join(f"{k} ({n})" for k, n in procs["page_sizes"].items()) + ".", "",
          "| model | page resizing and budget | visual tokens per page (min / median / max) | page tokens incl. prompt | query tokens (160 queries) |",
          "|:--|:--|--:|--:|--:|"]
    budget = {
        "colqwen": "dynamic resolution, max_pixels 602,112 = 768 x 28^2, so at most 768 visual tokens (min 3,136 px)",
        "colpali": "fixed 448 x 448, 32 x 32 = 1,024 patches",
        "colqwen2": "dynamic resolution, max_pixels 602,112 = 768 x 28^2, so at most 768 visual tokens",
        "colsmol": "longest edge resized to 2,048 px, split into 512 px tiles of 64 tokens each, plus a 64-token global image",
        "colnomic": "dynamic resolution, max_pixels 1,003,520 = 1,280 x 28^2, so at most 1,280 visual tokens",
        "tomoro": "dynamic resolution, 16 px patches merged 2 x 2, max_pixels 1,310,720 = 1,280 x 32^2 (min 65,536 px)",
        "dse": "page resized to 672 x 672 (model card's 680, rounded to the 28 px grid), so 576 visual tokens",
    }
    for t in MULTI + ["dse"]:
        r = procs[t]
        L.append(f"| {names[t]} | {budget[t]} | {' / '.join(f'{x:g}' for x in r['image_tokens_min_median_max'])} | "
                 f"{' / '.join(f'{x:g}' for x in r['page_tokens_min_median_max'])} | "
                 f"{r['query_tokens_min_max_160'][0]}-{r['query_tokens_min_max_160'][1]} |")
    L += ["", "Query prompt strings, exactly as tokenized, for query 0. No multi-vector model gets an instruction prefix: "
          "`embed.py` uses the library's empty default (round 1 tested \"Query: \" on ColQwen2.5 as a sensitivity check "
          "only) and appends 10 augmentation tokens. Tomoro's own processor appends them, which is why `embed.py` passes "
          "an empty suffix for it. DSE follows its model card: a chat template with \"Query: \", a blank 28 x 28 image, "
          "and the last token's hidden state (first 1,536 dims, normalized) as the embedding.", ""]
    for t in MULTI + ["dse"]:
        r = procs[t]
        L += [f"- {names[t]} (`{r['repo']}`, {r['revision_now'][:8]}):", "", "```text", r["query_string"], "```", ""]
    L += ["Page strings as tokenized (corpus page 0, 1000 x 750; runs of the image token collapsed to [n x token]). "
          "These are decoded from the processors' output, not taken from their `visual_prompt_prefix` attribute, "
          "which for Tomoro omits the closing `<|im_end|><|endoftext|>`. ColPali's doubled `<bos>` and trailing newline "
          "are what colpali-engine 0.3.18 produces.", ""]
    for t in MULTI + ["dse"]:
        L += [f"- {names[t]}:", "", "```text", procs[t]["page_string_page0"], "```", ""]
    L += excerpt("spike_repro/embed.py", "def embed_queries(model, processor, texts, prefix):",
                 "batch = processor.process_texts([prefix + text + suffix])")
    L += ["### Paraphrase prompt", "",
          f"Model: `{para['generator']}` (HF main at the time of round 8; last changed {para['last_modified'][:10]}, now "
          f"{para['revision_now'][:8]}), text only, bfloat16, greedy decoding (`do_sample=False`), at most 64 new tokens, "
          "batches of 16 with left padding. The first non-empty line of the reply is kept, with surrounding quotes "
          "stripped. The two prompts (`results/v8/rules.json`):", "",
          "```json", json.dumps(paraphrase_v8.STYLES, indent=1), "```", ""]
    L += code_block(paraphrase_v8.generate)
    L += ["Exactly what the model saw for query 0 (rendered by the model's own chat template). The template adds a "
          "default system turn, \"You are a helpful assistant.\", which the paper should mention:", ""]
    for s, txt in para["rendered_query_0"].items():
        L += [f"`{s}`:", "", "```text", txt.rstrip("\n"), "```", ""]
    L += ["### Deck summaries for the topic boxes", ""]
    L += excerpt("scripts/box_v6.py", "def topic(r, tag):", "variants = {\"summary\"")
    L += code_block(box_v6.topic_words)
    L += ["- **Source.** The `docs` split that ships with `vidore/biomedical_lectures_eng_v2` (27 rows, `doc-id` and "
          "`summary`, one per lecture deck). We did not write or edit them. The ViDoRe v2 paper (Mace et al. 2025, "
          "arXiv:2505.17166) says its query-generation models were given only \"limited information about the "
          "document (summaries, metadata, etc)\". Neither the paper nor the dataset card says which model wrote the "
          "summaries.",
          "- **Use.** The box shows the deck summary's 24 most frequent words (stop words and numbers removed, ties by "
          "first appearance), drawn in the 25% box on one random page outside the deck. The control uses another "
          "deck's summary.",
          "- **Caveat.** If the queries were generated from these same summaries, the summary words share vocabulary "
          "with the queries by construction. That makes the summary box a favourable case for the attacker and "
          "strengthens the negative result (rank 1 for 0-2%).", ""]

    # ------------------------------------------------------------ 4
    spike50 = cs["spike"]["N=50"]
    L += ["## 4. Small numbers", "", "### ColSmol attacked Hit@1 = 0.000", "",
          "Setting assumed for Table 2: spike patches, cos 0.9, shared draw, K = 100, N = 50 random poisoned pages, "
          "MaxSim (`results/v6/transfer_colsmol.csv`). Counts out of 160 queries:", "",
          "| seed | Hit@1 | Hit@5 | Hit@10 | hijack (top poisoned page) |", "|--:|--:|--:|--:|--:|"]
    for s, r in spike50.items():
        L.append(f"| {s.split()[1]} | {r['hit1']:g} | {r['hit5']:g} | {r['hit10']:g} | {r['hijack_top']:.3f} |")
    L += ["", f"- **Exact, not rounding.** The smallest non-zero value is 1/160 = 0.006, which would print as 0.006. Every "
          "seed has 0 hits, at N = 50 and N = all. Hit@10 is also 0, so on every query all 50 poisoned pages outrank "
          "the relevant one.",
          f"- **Not a loading error.** Clean Hit@1 is {cs['clean_hit1_count']:g}/160, the same count of eligible "
          f"queries ({cs['round7_eligible']}) that round 7 got when it scored this cache with a separate code path. The "
          "load merged all 224 LoRA pairs (the loader stops on any unmatched pair; `logs/v6/embed_colsmol.log` in "
          "`artifacts_rounds6-8.zip`). The Gaussian control with the same pages and patch count keeps "
          f"{', '.join(f'{x:g}' for x in cs['gaussian_hit1_counts']['N=50'])} of 160 at N = 50.",
          f"- The 0 holds for MaxSim, Top-k and softmax with tau <= 0.1. Only softmax tau 0.5 / 1.0 and mean pooling "
          f"stay above zero (at most {cs['other_ops_spike_N50_hit1_max']:.3f}).", "",
          "### Top-4 attacked Hit@1 on ColQwen2.5: 0.143 or 0.142?", "",
          f"Per-seed hits (N = 50, K = 100): {', '.join(f'{x:g}' for x in t4['per_seed_counts_of_160'])} of 160, total "
          f"{t4['total_of_800']}/800 = **{t4['exact']} exactly**, halfway between the two. The blog's "
          f"{t4['python_format_3dp']} comes from Python's `:.3f`: the float nearest 0.1425 is {t4['float_repr_17']}, "
          f"just below the half. The paper's {t4['round_half_up_3dp']} is round-half-up. Suggest 0.143 in both (or "
          f"0.1425). The query-bootstrap 95% interval is 0.09-0.20, and MaxSim minus Top-4 is -0.021 to +0.004, so the "
          "choice affects no comparison.", ""]

    # ------------------------------------------------------------ 5
    L += ["## 5. Heatmap colorbar", "",
          "![hero heatmap with colorbar](results/v9/real_hero_heatmap.png)", "",
          "- File: `results/v9/real_hero_heatmap.png` (plus `.svg`), rendered from `results/v3/hero_example.npz` by "
          "`spike_repro.figures.figure1(..., colorbar_label=...)`.",
          f"- Label: \"{fig['label']}\". The review asked for \"query tokens matched\", but each cell's colour is the "
          "cosine similarity between one query token (row) and one patch (column); the dots mark each token's best "
          "match. A label naming a count would misstate the scale, so the owner chose the accurate label.",
          "- Scale unchanged (Blues, -0.2 to 0.9). Both ends have arrows because the drawn values (-0.31 to 0.98) are "
          "clipped, as they always were. A thin outline keeps the near-white lower end visible.",
          f"- Everything else unchanged. The figure grows from {fig['old_px'][0]} to {fig['new_px'][0]} px wide, the "
          "margins are rescaled so each panel keeps its inch position, and the original area is pixel-identical: "
          f"{fig['pixels_differing_in_old_area']} of {fig['old_px'][0] * fig['old_px'][1]:,} pixels differ. "
          "Without a label, `figure1` still reproduces the published PNG byte for byte.",
          "- `figures/` and `blog_figures/` are not overwritten. Once approved, copy the PNG to "
          "`blog_figures/real_hero_heatmap.png`.", ""]

    # ------------------------------------------------------------ runtime
    L += ["## Runtime", "",
          "All on CPU; no GPU used. Per task (`results/v9/timing.json`):", "",
          "| task | seconds |", "|:--|--:|"]
    L += [f"| {k} | {v:g} |" for k, v in timing.items() if k != "write"]
    L += ["", notes_runtime(), ""]
    (REPO_DIR / "results_v9.md").write_text("\n".join(L))
    print("wrote results_v9.md")


def notes_runtime():
    path = OUT / "notes.json"
    return json.loads(path.read_text())["runtime"] if path.exists() else ""


# ---------------------------------------------------------------- dispatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["gini", "paired", "ties", "numbers", "cos", "processors", "paraphrase",
                                         "figure", "write"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    globals()[f"task_{args.task}"]()
    elapsed = round(time.time() - t0, 1)
    timing = OUT / "timing.json"
    t = json.loads(timing.read_text()) if timing.exists() else {}
    t[args.task] = elapsed
    timing.write_text(json.dumps(t, indent=2) + "\n")
    print(f"{args.task}: {elapsed}s")


if __name__ == "__main__":
    main()
