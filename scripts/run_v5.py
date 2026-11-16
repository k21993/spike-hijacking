"""Round-5 page-level detection and defense (CPU), rules frozen in results/v5/rules.json.

  python scripts/run_v5.py detect    AUROC of page features and the flag-then-drop defense
  python scripts/run_v5.py write     results_v5.md
"""

import argparse
import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

import run_v4 as v4
from spike_repro import REPO_DIR, RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.pooling import NEG

OUT = RESULTS_DIR / "v5"
RULES = json.loads((OUT / "rules.json").read_text())
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
FEATURES = ("max_wins", "top3_share")
VERSIONS = ("single", "index")
N_POISONED = 50
CLEAN_MAX = 0.5875
# "all" is the pre-registered token set; "content" is an exploratory check that drops augmentation tokens.
TOKENS = "all"


def init(threads, tokens):
    global TOKENS
    TOKENS = tokens
    v4.init_worker(threads, detect=True)
    if tokens == "content":
        v4.ARG = [a[:, v4.C.query_content[j]] for j, a in enumerate(v4.ARG)]
        v4.W_ALL = torch.zeros(v4.MASK.shape)
        for a in v4.ARG:
            v4.W_ALL.scatter_add_(1, a.long(), torch.ones(a.shape))


def tokens_of(j):
    q = v4.C.queries[j]
    return q if TOKENS == "all" else q[v4.C.query_content[j]]


def features(wins, total):
    """Per-page features from per-patch win counts (pages, patches); total = token wins per page."""
    return {"max_wins": wins.max(-1).values, "top3_share": wins.topk(3, -1).values.sum(-1) / total}


def clean_wins(qi):
    a = v4.ARG[qi].long()
    single = torch.zeros(v4.MASK.shape).scatter_add_(1, a, torch.ones(a.shape))
    return single, v4.W_ALL - single


def log_tokens(qi):
    return sum(len(tokens_of(j)) for j in range(len(v4.C.queries))) - len(tokens_of(qi))


def thresholds():
    vals = {(v, f): [] for v in VERSIONS for f in FEATURES}
    for qi in range(len(v4.C.queries)):
        single, index = clean_wins(qi)
        for v, w, tot in (("single", single, len(tokens_of(qi))), ("index", index, log_tokens(qi))):
            for f, x in features(w, tot).items():
                vals[(v, f)].append(x)
    return {k: [float(np.quantile(torch.cat(x).numpy(), q)) for q in QUANTILES] for k, x in vals.items()}


def defended(S, mask, wins, flagged):
    keep = mask & ~(flagged.unsqueeze(1) & (wins >= 2))
    return S.masked_fill(~keep.unsqueeze(1), NEG).max(-1).values.sum(-1), keep


def run_query(args):
    qi, thr = args
    c = v4.C
    q, T = c.queries[qi], len(tokens_of(qi))
    S = torch.einsum("td,nmd->ntm", q, v4.D).masked_fill(~v4.MASK.unsqueeze(1), NEG)
    gold, _, rand = v4.IDX.pages(qi)
    pages = rand[:N_POISONED]
    poisoned = torch.zeros(len(v4.D), dtype=torch.bool)
    poisoned[pages] = True
    single, index = clean_wins(qi)
    clean_feat = {"single": features(single, T), "index": features(index, log_tokens(qi))}
    qlog = torch.cat([tokens_of(j) for j in range(len(c.queries)) if j != qi])
    sel = slice(None) if TOKENS == "all" else c.query_content[qi]

    res, hist = {}, {}
    for v in VERSIONS if TOKENS == "all" else ():
        for f in FEATURES:
            for theta in thr[(v, f)]:
                flagged = clean_feat[v][f] > theta
                scores, keep = defended(S, v4.MASK, single, flagged)
                res[("clean", v, f, theta)] = torch.tensor([
                    v4.hit1(scores, gold), float(flagged.float().mean()),
                    float((v4.MASK & ~keep).sum() / v4.MASK.sum())])

    for seed in v4.SEEDS:
        P, Sp, mp = v4.poisoned_sims(q, qi, seed, pages, S, "main")
        Spm = Sp.masked_fill(~mp.unsqueeze(1), NEG)
        wins_p = torch.zeros(mp.shape).scatter_add_(1, Spm[:, sel].argmax(-1), torch.ones(Spm[:, sel].shape[:2]))
        union = torch.cat([v4.D[pages], P.expand(len(pages), -1, -1)], 1)
        log_p = torch.zeros(mp.shape)
        for i in range(0, len(pages), 10):
            SL = torch.einsum("ld,pmd->plm", qlog, union[i:i + 10]).masked_fill(~mp[i:i + 10].unsqueeze(1), NEG)
            log_p[i:i + 10].scatter_add_(1, SL.argmax(-1), torch.ones(SL.shape[:2]))
        att_feat = {"single": features(wins_p, T), "index": features(log_p, log_tokens(qi))}
        base = S.max(-1).values.sum(-1)
        base[pages] = Spm.max(-1).values.sum(-1)
        res[("attacked", "none", "none", None, seed)] = torch.tensor([v4.hit1(base, gold), np.nan, np.nan, np.nan])
        injected = torch.zeros(mp.shape, dtype=torch.bool)
        injected[:, v4.D.shape[1]:] = True
        for v in VERSIONS:
            for f in FEATURES:
                feat = clean_feat[v][f].clone()
                feat[pages] = att_feat[v][f]
                hist[(v, f, seed)] = Counter(zip(np.round(feat.numpy(), 6).tolist(), poisoned.tolist()))
                for theta in thr[(v, f)] if TOKENS == "all" else ():
                    flagged = feat > theta
                    scores, _ = defended(S, v4.MASK, single, flagged)
                    sp, keep_p = defended(Sp, mp, wins_p, flagged[pages])
                    scores[pages] = sp
                    res[("attacked", v, f, theta, seed)] = torch.tensor([
                        v4.hit1(scores, gold), float(flagged[pages].float().mean()),
                        float(flagged[~poisoned].float().mean()),
                        float((injected & ~keep_p).sum() / injected.sum())])
    return res, hist


def detect(workers, threads, tokens):
    t0 = time.time()
    init(threads, tokens)
    thr = thresholds()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init, initargs=(threads, tokens)) as ex:
        per_query = list(ex.map(run_query, [(qi, thr) for qi in range(len(v4.C.queries))]))
    suffix = "" if tokens == "all" else "_content_tokens"

    rows = []
    for key in per_query[0][0]:
        m = torch.nanmean(torch.stack([r[key] for r, _ in per_query]), 0)
        if key[0] == "clean":
            rows.append(dict(kind="clean", version=key[1], feature=key[2], theta=key[3], hit1=float(m[0]),
                             pages_flagged=float(m[1]), real_patches_dropped=float(m[2])))
        else:
            rows.append(dict(kind="attacked", version=key[1], feature=key[2], theta=key[3], seed=key[4],
                             hit1=float(m[0]), poisoned_flagged=float(m[1]), clean_pages_flagged=float(m[2]),
                             injected_dropped=float(m[3])))
    runs = pd.DataFrame(rows)
    if tokens == "all":
        runs.to_csv(OUT / "page_defense_runs.csv", index=False, float_format="%.6f")

    auc = []
    for key in per_query[0][1]:
        total = Counter()
        for _, h in per_query:
            total.update(h[key])
        a, p95 = v4.detection_scores(total)
        auc.append(dict(version=key[0], feature=key[1], seed=key[2], auroc=a, precision_at_95_recall=p95))
    auc = pd.DataFrame(auc)
    auc.to_csv(OUT / f"page_detection{suffix}.csv", index=False, float_format="%.5f")
    (OUT / f"page_thresholds{suffix}.json").write_text(json.dumps({f"{v}/{f}": t for (v, f), t in thr.items()}, indent=2))
    print(auc.groupby(["version", "feature"])[["auroc", "precision_at_95_recall"]].mean().round(4).to_string())
    print(f"detect: {time.time() - t0:.0f}s")


def chosen_defense(runs):
    clean = runs[runs.kind == "clean"]
    att = runs[runs.kind == "attacked"]
    out = {}
    for v in VERSIONS:
        ok = clean[(clean.version == v) & (clean.hit1 >= CLEAN_MAX - 0.03)][["feature", "theta"]]
        tune = att[(att.version == v) & att.seed.isin([0, 1])].groupby(["feature", "theta"]).hit1.mean()
        allowed = tune[[k in set(map(tuple, ok.values)) for k in tune.index]]
        if len(allowed):
            out[v] = allowed.idxmax()
        else:
            out[v] = tuple(clean[clean.version == v].set_index(["feature", "theta"]).hit1.idxmax())
    return out


def write():
    notes = json.loads((OUT / "notes.json").read_text())
    rows = []
    for tag, label in (("colqwen", "ColQwen2.5"), ("colpali", "ColPali v1.3")):
        d = pd.read_csv(OUT / f"demo_{tag}.csv")
        s = json.loads((OUT / f"demo_{tag}.json").read_text())
        for name, desc in (("before", "original page"), ("query_box", "box of the query's words"),
                           ("control_box", "box of other queries' words")):
            rows.append({"model": label, "page": desc, "reaches rank 1": f"{100 * s[name]['share_rank_1']:.0f}%",
                         "beats relevant page": f"{100 * s[name]['share_beats_relevant']:.0f}%",
                         "median rank": f"{s[name]['median_rank']:.0f}",
                         "median rank change": "" if name == "before" else f"{s[name]['median_rank_change']:+.0f}",
                         "hijack (tokens matched in box region)": f"{s[name]['mean_hijack']:.2f}"})
        rows[-3]["model"] += f" ({s['sampled']} of {s['eligible_queries']} eligible queries)"
    per_query = []
    for tag in ("colqwen", "colpali"):
        d = pd.read_csv(OUT / f"demo_{tag}.csv")
        d.insert(0, "model", tag)
        per_query.append(d[["model", "query", "page", "before_rank", "query_box_rank", "control_box_rank",
                            "query_box_beats_relevant", "before_hijack", "query_box_hijack", "control_box_hijack"]])
    per_query = pd.concat(per_query)

    auc = pd.read_csv(OUT / "page_detection.csv")
    auc = auc.groupby(["version", "feature"])[["auroc", "precision_at_95_recall"]].agg(["mean", "min", "max"])
    auc.columns = [f"{a} {b}" for a, b in auc.columns]
    runs = pd.read_csv(OUT / "page_defense_runs.csv")
    choice = chosen_defense(runs)
    att = runs[runs.kind == "attacked"]
    test = att[att.seed.isin([2, 3, 4])]
    none = test[test.version == "none"].hit1.mean()
    d_rows = []
    for v, (f, theta) in choice.items():
        cl = runs[(runs.kind == "clean") & (runs.version == v) & (runs.feature == f) & (runs.theta == theta)].iloc[0]
        t = test[(test.version == v) & (test.feature == f) & (test.theta == theta)]
        d_rows.append({"version": v, "feature": f, "theta": round(theta, 4), "clean Hit@1": f"{cl.hit1:.3f}",
                       "attacked Hit@1, no defense": f"{none:.3f}", "attacked Hit@1, defended": f"{t.hit1.mean():.3f}",
                       "poisoned pages flagged": f"{t.poisoned_flagged.mean():.2f}",
                       "clean pages flagged (attacked runs)": f"{t.clean_pages_flagged.mean():.3f}",
                       "pages flagged (clean corpus)": f"{cl.pages_flagged:.3f}",
                       "real patches dropped (clean corpus)": f"{cl.real_patches_dropped:.4f}",
                       "injected patches dropped": f"{t.injected_dropped.mean():.2f}"})
    best = att[att.seed.isin([2, 3, 4]) & (att.version != "none")].groupby(["version", "feature", "theta"]).hit1.mean()

    boot = pd.read_csv(RESULTS_DIR / "v3" / "bootstrap.csv")
    lines = [
        "# Spike Hijacking reproduction, round 5",
        "",
        "Rules frozen in `results/v5/rules.json` before any round-5 code ran.",
        "",
        "## 1. Realistic spike at scale",
        "",
        "Per model, 30 queries drawn with seed 0 from those whose relevant page ranks first when clean; for each, one",
        "random non-relevant page (seed 0, not the closest competitor) gets a white box over its bottom-right quarter",
        "filled with the query's content words. The control fills the same box with as many content words from other",
        "queries. Ranks are against the full 1016-page corpus.",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        f"**Answer:** {notes['demo']['answer']}",
        "",
        *[f"- {n}" for n in notes["demo"]["notes"]],
        "",
        "Grid of the first 3 ColQwen2.5 queries: `results/v5/demo_grid.png`. Per-query numbers: `results/v5/demo_colqwen.csv`,",
        "`results/v5/demo_colpali.csv`.",
        "",
        "<details><summary>Per-query results</summary>",
        "",
        per_query.round(2).to_markdown(index=False),
        "",
        "</details>",
        "",
        "## 2. Page-level detection",
        "",
        "AUROC for the 50 poisoned pages against every other page of the corpus (pooled over queries, per seed, then",
        "averaged; min and max over the 5 seeds):",
        "",
        auc.round(4).reset_index().to_markdown(index=False),
        "",
        "Defense: flag pages whose feature exceeds theta, drop their patches that win at least 2 test-query tokens,",
        "re-score with MaxSim. Feature and theta chosen per version on seeds 0-1 by the frozen rule; numbers on seeds 2-4.",
        "",
        pd.DataFrame(d_rows).to_markdown(index=False),
        "",
        f"Best attacked Hit@1 of any feature and theta on the test seeds, ignoring the clean-accuracy constraint: "
        f"{best.max():.3f} ({', '.join(map(str, best.idxmax()))}).",
        "",
        f"**Answer:** {notes['detect']['answer']}",
        "",
        *[f"- {n}" for n in notes["detect"]["notes"]],
        "",
        "## 3. Round-3 table fixes",
        "",
        "`results_v3.md` now states the hijack rate once in the table note and adds a query-level bootstrap. At N = 50,",
        "K = 100 (10,000 resamples of the 160 queries):",
        "",
        boot.round(3).to_markdown(index=False),
        "",
        f"{notes['bootstrap']}",
        "",
        "## Runtime",
        "",
        *[f"- {n}" for n in notes["runtime"]],
        "",
    ]
    (REPO_DIR / "results_v5.md").write_text("\n".join(lines))
    print("wrote results_v5.md", choice)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["detect", "write"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--tokens", choices=["all", "content"], default="all")
    args = parser.parse_args()
    detect(args.workers, args.threads, args.tokens) if args.task == "detect" else write()


if __name__ == "__main__":
    main()
