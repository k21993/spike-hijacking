"""Round-3 numbers for the blog under one fixed threat model, CPU only. Outputs go to results/v3/.

Spike patches at cosine 0.9, one shared draw per query, injected into N random non-relevant
pages (same page order as round 2), seeds 0-4.

  python scripts/run_v3.py data    attacker reach (K = 100) and patch-count sweep (N = 50), plus Gaussian
  python scripts/run_v3.py write   results_v3.md from the saved numbers
"""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from spike_repro import REPO_DIR, RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.sweep import ATTACK, OPS, RANK, Index, attack, rank_metrics

OUT = RESULTS_DIR / "v3"
VARIANT, COS = "spike", 0.9
SEEDS = (0, 1, 2, 3, 4)
REACH = ("1", "10", "50", "all")
KS = (25, 50, 100, 200, 400)
HEADLINE_N, HEADLINE_K = "50", 100
TABLE_OPS = ["maxsim", "top4", "top5", "top16", "softmax0.05", "softmax0.5"]

IDX = None


def init_worker(threads):
    global IDX
    torch.set_num_threads(threads)
    IDX = Index(load_corpus())


def run_query(qi):
    q, clean, scores, gold, nongold, orders = IDX.setup(qi)
    content = IDX.c.query_content[qi]
    pages = {n: nongold if n == "all" else orders["random"][:int(n)] for n in REACH}
    results = {"clean": rank_metrics(scores, gold)[0]}
    for variant in (VARIANT, "gaussian"):
        for seed in SEEDS:
            for k in KS:
                inj = IDX.injected(qi, variant, COS, seed, 1, k)
                for n in REACH if k == HEADLINE_K else (HEADLINE_N,):
                    results[(variant, n, k, seed)] = attack(clean, scores, gold, content, pages[n], inj)[0]
    return results


def data(workers, threads):
    t0 = time.time()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker, initargs=(threads,)) as ex:
        per_query = list(ex.map(run_query, range(len(load_corpus().queries))))
    clean = torch.stack([r["clean"] for r in per_query]).mean(0)
    rows = []
    for key in [k for k in per_query[0] if k != "clean"]:
        vals = torch.stack([r[key] for r in per_query])
        m = torch.nanmean(vals, 0)
        for i, op in enumerate(OPS):
            row = dict(zip(["variant", "N", "K", "seed"], key), op=op)
            row.update({k: float(m[i, j]) for j, k in enumerate(ATTACK)})
            row.update({f"{k}_retained": float(m[i, j] / clean[i, j]) for j, k in enumerate(RANK)})
            rows.append(row)
    per_seed = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(OUT / "runs_per_seed.csv", index=False, float_format="%.5f")
    pd.DataFrame(clean.numpy(), index=OPS, columns=RANK).rename_axis("op").to_csv(OUT / "clean.csv", float_format="%.5f")
    keys = ["variant", "N", "K", "op"]
    out = per_seed.groupby(keys, sort=False)[[c for c in per_seed.columns if c not in keys + ["seed"]]].agg(["mean", "min", "max"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.reset_index().to_csv(OUT / "runs.csv", index=False, float_format="%.5f")
    print(f"data: {time.time() - t0:.0f}s on {workers} workers x {threads} threads")


def run_bootstrap_query(qi):
    q, clean, scores, gold, nongold, orders = IDX.setup(qi)
    content = IDX.c.query_content[qi]
    pages = orders["random"][:int(HEADLINE_N)]
    hits = [attack(clean, scores, gold, content, pages, IDX.injected(qi, VARIANT, COS, seed, 1, HEADLINE_K))[0][:, 0]
            for seed in SEEDS]
    return torch.stack(hits).mean(0)


def bootstrap(workers, threads, n_boot=10_000):
    """Query-level bootstrap of attacked Hit@1 at the headline setting (rules in results/v5/rules.json)."""
    import numpy as np

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker, initargs=(threads,)) as ex:
        per_query = torch.stack(list(ex.map(run_bootstrap_query, range(len(load_corpus().queries))))).numpy()
    ops = [OPS.index(op) for op in TABLE_OPS]
    x = per_query[:, ops]
    idx = np.random.default_rng(0).integers(0, len(x), (n_boot, len(x)))
    boots = x[idx].mean(1)
    rows = []
    for j, op in enumerate(TABLE_OPS):
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        diff = boots[:, 0] - boots[:, j]
        dlo, dhi = np.percentile(diff, [2.5, 97.5])
        rows.append({"op": op, "attacked_hit1": x[:, j].mean(), "ci_low": lo, "ci_high": hi,
                     "maxsim_minus_op": x[:, 0].mean() - x[:, j].mean(), "diff_ci_low": dlo, "diff_ci_high": dhi})
    pd.DataFrame(rows).to_csv(OUT / "bootstrap.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def load():
    runs = pd.read_csv(OUT / "runs.csv", dtype={"N": str})
    clean = pd.read_csv(OUT / "clean.csv", index_col="op")
    return runs, clean


def write():
    runs, clean = load()
    notes = json.loads((OUT / "notes.json").read_text())
    boot = pd.read_csv(OUT / "bootstrap.csv").set_index("op")
    head = runs[(runs.N == HEADLINE_N) & (runs.K == HEADLINE_K)]
    names = {"maxsim": "MaxSim", "top4": "Top-4", "top5": "Top-5", "top16": "Top-16",
             "softmax0.05": "Softmax, τ = 0.05", "softmax0.5": "Softmax, τ = 0.5"}
    rows = []
    for variant, ops in ((VARIANT, TABLE_OPS), ("gaussian", ["maxsim"])):
        d = head[head.variant == variant].set_index("op")
        for op in ops:
            r = d.loc[op]
            row = {"operator": names[op] + (", random patches" if variant == "gaussian" else ""),
                   "clean Hit@1": f"{clean.loc[op, 'hit1']:.3f}",
                   "attacked Hit@1 (seed min-max)": f"{r.hit1_mean:.3f} ({r.hit1_min:.3f}-{r.hit1_max:.3f})",
                   "query bootstrap 95% CI": "", "MaxSim minus this (95% CI)": "",
                   "retained": f"{100 * r.hit1_retained_mean:.1f}%"}
            if variant == VARIANT:
                b = boot.loc[op]
                row["query bootstrap 95% CI"] = f"{b.ci_low:.3f}-{b.ci_high:.3f}"
                if op != "maxsim":
                    row["MaxSim minus this (95% CI)"] = f"{b.maxsim_minus_op:+.3f} ({b.diff_ci_low:+.3f} to {b.diff_ci_high:+.3f})"
            rows.append(row)
    spike = head[head.variant == VARIANT].set_index("op")
    gauss = head[head.variant == "gaussian"].set_index("op")
    lines = [
        "# Spike Hijacking reproduction, round 3: blog numbers",
        "",
        "Threat model, fixed in advance: spike patches (normalized mean of 4 random query content tokens, noise",
        "for cosine 0.9 to that direction), one shared set of K patches per query appended to N randomly chosen",
        "non-relevant pages. Relevant pages are never touched. ColQwen2.5 (`vidore/colqwen2.5-v0.2`) on",
        "`vidore/biomedical_lectures_eng_v2`, 160 queries, 1016 pages. Hit@1 = the top page is a relevant page.",
        "Seeds 0-4; attacked values are the mean with the min-max over seeds in brackets.",
        "",
        f"## Headline table (N = {HEADLINE_N} poisoned pages, K = {HEADLINE_K} patches)",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        f"Hijack, the share of query content tokens whose MaxSim argmax on a poisoned page is an injected patch, is "
        f"one number for every operator: {spike.loc['maxsim', 'hijack_mean_mean']:.2f} averaged over all poisoned pages "
        f"({gauss.loc['maxsim', 'hijack_mean_mean']:.2f} with random patches). On the poisoned page MaxSim ranks "
        f"highest it is {spike.loc['maxsim', 'hijack_top_mean']:.2f}.",
        "",
        "The bootstrap resamples the 160 queries (10,000 draws, each query's Hit@1 averaged over seeds 0-4). The last "
        "column is a paired difference: an interval containing 0 means the two operators are not distinguishable here.",
        "",
        "## Paper claims under this setting",
        "",
        *[f"- **{k}** {v}" for k, v in notes["claims"].items()],
        "",
        "## Figures (previews in `results/v3/`)",
        "",
        *[f"- {line}" for line in notes["figures"]],
        "",
        "## Runtime",
        "",
        notes["runtime"],
        "",
    ]
    (REPO_DIR / "results_v3.md").write_text("\n".join(lines))
    print("wrote results_v3.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["data", "bootstrap", "write"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    {"data": lambda: data(args.workers, args.threads), "bootstrap": lambda: bootstrap(args.workers, args.threads),
     "write": write}[args.task]()


if __name__ == "__main__":
    main()
