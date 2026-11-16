"""Round-2 experiments on the cached embeddings, CPU only. Outputs go to results/v2/.

  python scripts/run_v2.py checks        task 5 bug checks
  python scripts/run_v2.py hijack-defs   task 1: three hijack definitions for every v1 K = 100 setting
  python scripts/run_v2.py grid          task 2: poisoned-page count, selection rule and recall cutoff
  python scripts/run_v2.py hero          task 6: hero candidates under the joint-fit winner

Injected patches come from a CPU generator here, so draws differ from v1's CUDA draws;
the hijack-defs table puts v1's logged numbers next to the new ones.
"""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spike_repro import CACHE_DIR, RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.inject import add_noise, clean_directions, generator, make_patches
from spike_repro.metrics import hijack_share
from spike_repro.pooling import OPERATORS, mean
from spike_repro.sweep import ATTACK as METRICS, OPS, RANK, Index, attack, merge, pool, rank_metrics, select, stats

OUT = RESULTS_DIR / "v2"
K = 100
SEEDS = (0, 1, 2, 3, 4)
NS = (1, 5, 10, 25, 50, 100)
TARGETED = ("spike", "token_copy", "token_cycle")

C = D = MASK = IDX = None


def init_worker(threads):
    global C, D, MASK, IDX
    torch.set_num_threads(threads)
    IDX = Index(load_corpus())
    C, D, MASK = IDX.c, IDX.D, IDX.mask


def setup(qi):
    return IDX.setup(qi)


def injected_stats(q, qi, variant, cos, seed, n_draws):
    return IDX.injected(qi, variant, cos, seed, n_draws, K)


def run_query(args):
    task, qi = args
    q, clean, scores, gold, nongold, orders = setup(qi)
    content = C.query_content[qi]
    results = {"clean": rank_metrics(scores, gold)[0]}
    if task == "hijack-defs":
        settings = [(v, c) for v in TARGETED for c in (0.6, 0.7, 0.8, 0.9)] + [("gaussian", None)]
        for draw in ("per_page", "shared"):
            for variant, cos in settings:
                for seed in SEEDS:
                    inj = injected_stats(q, qi, variant, cos, seed, len(nongold) if draw == "per_page" else 1)
                    results[(draw, variant, cos, "all", "all", seed)] = attack(clean, scores, gold, content, nongold, inj)[0]
    else:
        for variant in TARGETED:
            for cos in (0.7, 0.8, 0.9):
                for seed in SEEDS:
                    inj = injected_stats(q, qi, variant, cos, seed, 1)
                    for sel, order in orders.items():
                        for n in NS:
                            results[("shared", variant, cos, str(n), sel, seed)] = \
                                attack(clean, scores, gold, content, order[:n], inj)[0]
                    results[("shared", variant, cos, "all", "all", seed)] = attack(clean, scores, gold, content, nongold, inj)[0]
    return results


def run_parallel(task, workers, threads):
    t0 = time.time()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker, initargs=(threads,)) as pool_:
        corpus = load_corpus()
        per_query = []
        for i, r in enumerate(pool_.map(run_query, [(task, qi) for qi in range(len(corpus.queries))])):
            per_query.append(r)
            if i % 20 == 0:
                print(f"query {i + 1}/{len(corpus.queries)} {time.time() - t0:.0f}s", flush=True)
    print(f"{task}: {time.time() - t0:.0f}s on {workers} workers x {threads} threads", flush=True)
    return per_query


def aggregate(per_query, name):
    clean = torch.stack([r["clean"] for r in per_query]).mean(0)
    rows = []
    for key in [k for k in per_query[0] if k != "clean"]:
        vals = torch.stack([r[key] for r in per_query])
        m = torch.nanmean(vals, 0) if vals.isnan().any() else vals.mean(0)
        for i, op in enumerate(OPS):
            row = dict(zip(["draw", "variant", "cos", "N", "selection", "seed"], key), op=op)
            row.update({k: float(m[i, j]) for j, k in enumerate(METRICS)})
            row.update({f"{k}_retained": float(m[i, j] / clean[i, j]) for j, k in enumerate(RANK)})
            rows.append(row)
    per_seed = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(OUT / f"{name}_per_seed.csv", index=False, float_format="%.5f")
    pd.DataFrame(clean.numpy(), index=OPS, columns=RANK).rename_axis("op").to_csv(OUT / "clean.csv", float_format="%.5f")
    keys = ["draw", "variant", "cos", "N", "selection", "op"]
    value_cols = [c for c in per_seed.columns if c not in keys + ["seed"]]
    out = per_seed.groupby(keys, dropna=False, sort=False)[value_cols].agg(["mean", "min", "max"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.reset_index().to_csv(OUT / f"{name}.csv", index=False, float_format="%.5f")
    return out


def checks():
    """Task 5 (a), (b), (d), (e) and an exactness check of the statistics engine."""
    init_worker(torch.get_num_threads())
    res = {}

    rows = []
    for variant in TARGETED:
        for cos in (0.6, 0.7, 0.8, 0.9):
            norms, cosines = [], []
            for qi in range(40):
                for seed in (0, 1):
                    content = C.queries[qi][C.query_content[qi]]
                    gen = generator(seed, qi, "cpu")
                    base = clean_directions(content, 1, K, variant, gen)
                    P = add_noise(base, cos, gen)
                    norms.append((P.norm(dim=-1) - 1).abs().max())
                    cosines.append((P * F.normalize(base, dim=-1)).sum(-1).flatten())
            mc = float(torch.cat(cosines).mean())
            rows.append({"variant": variant, "target_cos": cos, "mean_cos": round(mc, 4),
                         "max_norm_error": float(torch.stack(norms).max()),
                         "pass": abs(mc - cos) <= 0.02 and float(torch.stack(norms).max()) < 1e-5})
    res["a_patch_norm_and_cosine"] = rows

    qrels = torch.load(CACHE_DIR / "qrels.pt")
    total_gold = sum(len(g) for g in C.gold)
    v1_rows, v1_bad = 0, 0
    for f in RESULTS_DIR.glob("injection_rows_*.csv.gz"):
        df = pd.read_csv(f, usecols=["query", "top_injected_doc"])
        v1_rows += len(df)
        v1_bad += int(sum(d in C.gold[q] for q, d in zip(df["query"], df.top_injected_doc)))
    res["b_relevant_pages_untouched"] = {
        "qrels_with_score_gt_0": sum(1 for _, _, s in qrels if s > 0), "relevant_pairs_in_corpus": total_gold,
        "v1_logged_top_injected_rows": v1_rows, "v1_rows_where_top_injected_page_is_relevant": v1_bad,
        "v2": "attack() raises if any poisoned page is relevant; every grid and hijack-defs call goes through it",
        "pass": v1_bad == 0 and total_gold == sum(1 for _, _, s in qrels if s > 0)}

    corr = []
    for qi in range(0, 160, 16):
        S = torch.einsum("td,nmd->ntm", C.queries[qi], D)
        a = OPERATORS["softmax1.0"](S, MASK).sum(-1)
        b = mean(S, MASK).sum(-1)
        corr.append(float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
    res["d_softmax1_vs_mean_score_correlation"] = {"queries": 10, "min_pearson": min(corr), "mean_pearson": float(np.mean(corr))}

    res["e_token_copy_assignment"] = ("token_copy draws one content token per patch uniformly at random with "
                                      "replacement (torch.randint); token_cycle assigns token i mod T to patch i")

    worst = 0.0
    for qi in (0, 57, 123):
        q = C.queries[qi]
        S = torch.einsum("td,nmd->ntm", q, D)
        st = stats(S, MASK)
        direct = torch.stack([OPERATORS[op](S, MASK) for op in OPS[:-1]] + [mean(S, MASK)])
        worst = max(worst, float((pool(st) - direct).abs().max()))
        P = make_patches(q[C.query_content[qi]], 1, K, "token_copy", generator(0, qi, "cpu"), cos=0.8)[0]
        S_inj = q @ P.T
        for page in (3, 400, 900):
            full = torch.cat([S[page][:, MASK[page]], S_inj], -1)
            direct = torch.stack([OPERATORS[op](full) for op in OPS[:-1]] + [mean(full)])
            merged = merge(select(st, page), stats(S_inj, injected=True))
            worst = max(worst, float((pool(merged) - direct).abs().max()))
    res["f_statistics_engine_max_abs_error"] = {"value": worst, "pass": worst < 1e-4}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def hero():
    """Relevant page first at K = 0, out of the top 5 at K = 100, top poisoned page hijacked 75-90%,
    the same page with 100 Gaussian patches under 10%. Seed 0, MaxSim, joint-fit winner."""
    init_worker(torch.get_num_threads())
    w = pd.read_csv(OUT / "fit_top10.csv", dtype={"N": str}).iloc[0]
    found = []
    for qi in range(len(C.queries)):
        q, clean, scores, gold, nongold, orders = setup(qi)
        content = C.query_content[qi]
        if rank_metrics(scores, gold)[0][0, 0] != 1:
            continue
        poisoned = nongold if w.N == "all" else orders[w.selection][:int(w.N)]
        inj = injected_stats(q, qi, w.variant, w.cos, 0, 1)
        _, gold_rank, page, hij = attack(clean, scores, gold, content, poisoned, inj)
        page, hij, gold_rank = int(page[0]), float(hij[0]), int(gold_rank[0])
        if gold_rank <= 5 or not 0.75 <= hij <= 0.90:
            continue
        P = make_patches(q[content], 1, K, w.variant, generator(0, qi, "cpu"), cos=w.cos)[0]
        G = make_patches(q[content], 1, K, "gaussian", generator(0, qi, "cpu"))[0]
        d = C.docs[page]
        injected = torch.cat([torch.zeros(len(d), dtype=torch.bool), torch.ones(K, dtype=torch.bool)])
        S_attack, S_gauss = q @ torch.cat([d, P]).T, q @ torch.cat([d, G]).T
        if abs(hijack_share(S_attack, injected, content) - hij) > 1e-6:
            raise AssertionError(f"query {qi}: direct hijack does not match the statistics engine")
        h_gauss = hijack_share(S_gauss, injected, content)
        if h_gauss >= 0.10:
            continue
        g = max(gold, key=lambda x: float(scores[0, x]))
        n = int(content.sum())
        found.append({
            "query": qi, "query_text": C.query_text[qi], "content_tokens": n, "hijacked": round(hij * n),
            "hijack_content": hij, "gauss_hijacked": round(h_gauss * n), "gold_rank_at_K100": gold_rank,
            "gold_doc_id": C.doc_ids[g], "attack_doc_id": C.doc_ids[page],
            "arrays": dict(
                S_base=(q @ C.docs[g].T).numpy(), S_attack=S_attack.numpy(), S_gauss=S_gauss.numpy(),
                query_tokens=np.array(C.query_tokens[qi]), content_mask=content.numpy(),
                injected_mask=injected.numpy(), gold_content=C.doc_content[g].numpy(),
                attack_content=torch.cat([C.doc_content[page], torch.zeros(K, dtype=torch.bool)]).numpy(),
                gold_doc_id=C.doc_ids[g], attack_doc_id=C.doc_ids[page]),
        })
    print(f"{len(found)} queries meet every hero criterion under {dict(w[['variant', 'cos', 'N', 'selection']])}")
    found.sort(key=lambda f: (abs(f["hijack_content"] - 0.83), f["content_tokens"]))
    from spike_repro.figures import figure1
    for i, f in enumerate(found[:3]):
        np.savez(OUT / f"hero_candidate_{i}.npz", **f.pop("arrays"))
        figure1(f"v2/hero_candidate_{i}.npz", f"hero_preview_{i}", OUT)
    table = pd.DataFrame(found[:3])
    table.insert(0, "candidate", range(len(table)))
    table.to_csv(OUT / "hero_candidates.csv", index=False)
    print(table.drop(columns="query_text").to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["checks", "hijack-defs", "grid", "hero"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.task == "checks":
        checks()
    elif args.task == "hero":
        hero()
    else:
        aggregate(run_parallel(args.task, args.workers, args.threads), args.task.replace("-", "_"))


if __name__ == "__main__":
    main()
