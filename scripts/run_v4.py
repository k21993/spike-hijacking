"""Round-4 experiments, rules frozen in results/v4/rules.json. Outputs go to results/v4/.

  python scripts/run_v4.py capped    A: exclusivity-capped MaxSim (CPU)
  python scripts/run_v4.py exact     A: Hungarian check for c = 1 and pooling time (CPU)
  python scripts/run_v4.py detect    B: win-share detection and filtering defense (CPU)
"""

import argparse
import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from spike_repro import CACHE_DIR, RESULTS_DIR
from spike_repro.embed import load_corpus
from spike_repro.inject import generator, make_patches
from spike_repro.pooling import NEG, capped_maxsim
from spike_repro.sweep import ATTACK, OPS, RANK, Index, attack, rank_metrics

OUT = RESULTS_DIR / "v4"
RULES = json.loads((OUT / "rules.json").read_text())
SEEDS = (0, 1, 2, 3, 4)
COS, K, R = 0.9, 100, 4
CAPS = (1, 2, 4, None)
NS = ("1", "10", "50", "all")
ATTACKERS = {"main": dict(r=4, cos=0.9, K=100),
             **{a["name"]: dict(r=a["r"], cos=a["cos"], K=a["K"]) for a in RULES["B_win_share"]["adaptive_attackers"]}}
GRID = {"single": RULES["B_win_share"]["theta_grid_single"], "index": RULES["B_win_share"]["theta_grid_index"]}

IDX = C = D = MASK = ARG = W_ALL = None


def init_worker(threads, detect=False):
    global IDX, C, D, MASK, ARG, W_ALL
    torch.set_num_threads(threads)
    IDX = Index(load_corpus())
    C, D, MASK = IDX.c, IDX.D, IDX.mask
    if detect:
        ARG = torch.load(CACHE_DIR / "argmax_all.pt")
        W_ALL = torch.zeros(MASK.shape)
        for a in ARG:
            W_ALL.scatter_add_(1, a.long(), torch.ones(a.shape))


def hit1(scores, gold):
    return float(int(scores.argmax()) in gold)


def pool_cap(S, mask, cap):
    if cap is None:
        return S.masked_fill(~mask.unsqueeze(1), NEG).max(-1)
    return capped_maxsim(S, mask, cap)


def poisoned_sims(q, qi, seed, pages, S, attacker):
    a = ATTACKERS[attacker]
    P = make_patches(q[C.query_content[qi]], 1, a["K"], "spike", generator(seed, qi, "cpu"), cos=a["cos"], r=a["r"])[0]
    Sp = torch.cat([S[pages], (q @ P.T).expand(len(pages), -1, -1)], -1)
    mp = torch.cat([MASK[pages], torch.ones(len(pages), a["K"], dtype=torch.bool)], -1)
    return P, Sp, mp


def run_capped(qi):
    q, content = C.queries[qi], C.query_content[qi]
    S = torch.einsum("td,nmd->ntm", q, D)
    gold, nongold, rand = IDX.pages(qi)
    res, clean = {}, {}
    for cap in CAPS:
        clean[cap] = pool_cap(S, MASK, cap)[0].sum(-1)
        res[("clean", cap)] = torch.tensor([hit1(clean[cap], gold), float("nan")])
    for seed in SEEDS:
        for n in NS:
            pages = nongold if n == "all" else rand[:int(n)]
            _, Sp, mp = poisoned_sims(q, qi, seed, pages, S, "main")
            for cap in CAPS:
                v, p = pool_cap(Sp, mp, cap)
                scores = clean[cap].clone()
                scores[pages] = v.sum(-1)
                hij = (p[:, content] >= S.shape[-1]).float().mean()
                res[(cap, n, seed)] = torch.tensor([hit1(scores, gold), float(hij)])
    return res


def run_detect(qi):
    q, content = C.queries[qi], C.query_content[qi]
    T = len(q)
    S = torch.einsum("td,nmd->ntm", q, D).masked_fill(~MASK.unsqueeze(1), NEG)
    gold, nongold, rand = IDX.pages(qi)
    pages = rand[:RULES["setting"]["headline_N"]]
    others = torch.ones(len(D), dtype=torch.bool)
    others[pages] = False
    wins = torch.zeros(MASK.shape).scatter_add_(1, ARG[qi].long(), torch.ones(ARG[qi].shape))
    log_tokens = sum(len(x) for x in C.queries) - T
    share = {"single": wins / T, "index": (W_ALL - wins) / log_tokens}
    qlog = torch.cat([C.queries[j] for j in range(len(C.queries)) if j != qi])

    res, hist, filtered = {}, {}, {}
    maxsim = S.max(-1).values.sum(-1)
    for ver in GRID:
        for theta in GRID[ver]:
            keep = MASK & (share[ver] <= theta)
            filtered[(ver, theta)] = S.masked_fill(~keep.unsqueeze(1), NEG).max(-1).values.sum(-1)
            dropped = MASK & ~keep
            res[("clean", ver, theta)] = torch.tensor([
                hit1(filtered[(ver, theta)], gold),
                float(dropped[others].sum() / MASK[others].sum()),
                float(dropped[others].any(-1).float().mean())])

    for attacker in ATTACKERS:
        for seed in SEEDS:
            P, Sp, mp = poisoned_sims(q, qi, seed, pages, S, attacker)
            Spm = Sp.masked_fill(~mp.unsqueeze(1), NEG)
            attacked = maxsim.clone()
            attacked[pages] = Spm.max(-1).values.sum(-1)
            res[(attacker, seed, "none")] = torch.tensor([hit1(attacked, gold), float("nan")])
            injected = torch.zeros(mp.shape, dtype=torch.bool)
            injected[:, D.shape[1]:] = True
            p_share = {"single": torch.zeros(mp.shape).scatter_add_(1, Spm.argmax(-1), torch.ones(Spm.shape[:2])) / T}
            union = torch.cat([D[pages], P.expand(len(pages), -1, -1)], 1)
            log_wins = torch.zeros(mp.shape)
            for i in range(0, len(pages), 10):
                SL = torch.einsum("ld,pmd->plm", qlog, union[i:i + 10]).masked_fill(~mp[i:i + 10].unsqueeze(1), NEG)
                log_wins[i:i + 10].scatter_add_(1, SL.argmax(-1), torch.ones(SL.shape[:2]))
            p_share["index"] = log_wins / log_tokens
            for ver in GRID:
                vals, labels = p_share[ver][mp].numpy(), injected[mp].numpy()
                hist[(attacker, seed, ver)] = Counter(zip(np.round(vals, 10).tolist(), labels.tolist()))
                for theta in GRID[ver]:
                    keep = mp & (p_share[ver] <= theta)
                    scores = filtered[(ver, theta)].clone()
                    scores[pages] = Spm.masked_fill(~keep.unsqueeze(1), NEG).max(-1).values.sum(-1)
                    tpr = float((injected & mp & ~keep).sum() / (injected & mp).sum())
                    res[(attacker, seed, ver, theta)] = torch.tensor([hit1(scores, gold), tpr])
    return res, hist


def detection_scores(counter):
    """AUROC (ties count half) and precision at 95% recall from a Counter of (score, is_injected)."""
    vals = sorted({v for v, _ in counter}, reverse=True)
    pos = np.array([counter.get((v, True), 0) for v in vals], dtype=float)
    neg = np.array([counter.get((v, False), 0) for v in vals], dtype=float)
    P, N = pos.sum(), neg.sum()
    neg_below = N - np.cumsum(neg)
    auroc = float((pos * (neg_below + 0.5 * neg)).sum() / (P * N))
    tp, allp = np.cumsum(pos), np.cumsum(pos + neg)
    i = int(np.argmax(tp >= 0.95 * P))
    return auroc, float(tp[i] / allp[i])


def parallel(fn, workers, threads, detect=False):
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker, initargs=(threads, detect)) as ex:
        return list(ex.map(fn, range(len(load_corpus().queries))))


def capped(workers, threads):
    t0 = time.time()
    per_query = parallel(run_capped, workers, threads)
    rows = []
    for key in per_query[0]:
        m = torch.stack([r[key] for r in per_query]).mean(0)
        cap = key[1] if key[0] == "clean" else key[0]
        rows.append({"cap": "inf" if cap is None else cap, "N": "0" if key[0] == "clean" else key[1],
                     "seed": None if key[0] == "clean" else key[2], "hit1": float(m[0]), "hijack": float(m[1])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "capped_per_seed.csv", index=False, float_format="%.5f")
    agg = df.groupby(["cap", "N"], sort=False)[["hit1", "hijack"]].agg(["mean", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(OUT / "capped.csv", index=False, float_format="%.5f")
    print(agg.round(3).to_string())
    print(f"capped: {time.time() - t0:.0f}s")


def exact(threads):
    t0 = time.time()
    init_worker(threads)
    rows, times = [], {c: [] for c in CAPS}
    for qi in range(0, len(C.queries), 8):
        q = C.queries[qi]
        S = torch.einsum("td,nmd->ntm", q, D)
        gold, _, rand = IDX.pages(qi)
        for cap in CAPS:
            t = time.time()
            pool_cap(S, MASK, cap)
            times[cap].append(time.time() - t)

        def lsa(Sd):
            r, c = linear_sum_assignment(Sd.numpy(), maximize=True)
            return float(Sd[r, c].sum())

        greedy = capped_maxsim(S, MASK, 1)[0].sum(-1)
        ex = torch.tensor([lsa(S[d][:, MASK[d]]) for d in range(len(D))])
        pages = rand[:50]
        _, Sp, mp = poisoned_sims(q, qi, 0, pages, S, "main")
        g_att, e_att = greedy.clone(), ex.clone()
        g_att[pages] = capped_maxsim(Sp, mp, 1)[0].sum(-1)
        e_att[pages] = torch.tensor([lsa(Sp[i][:, mp[i]]) for i in range(len(pages))])
        rows.append({"query": qi, "rel_gap_mean": float(((ex - greedy) / ex.abs()).mean()),
                     "rel_gap_max": float(((ex - greedy) / ex.abs()).max()),
                     "clean_hit1_greedy": hit1(greedy, gold), "clean_hit1_exact": hit1(ex, gold),
                     "attacked_hit1_greedy": hit1(g_att, gold), "attacked_hit1_exact": hit1(e_att, gold),
                     "same_top_page_clean": int(greedy.argmax()) == int(ex.argmax())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exact_check.csv", index=False, float_format="%.6f")
    base = float(np.median(times[None]))
    timing = {("inf" if c is None else str(c)): {"median_s": float(np.median(v)), "relative_to_maxsim": float(np.median(v) / base)}
              for c, v in times.items()}
    (OUT / "timing.json").write_text(json.dumps({"threads": threads, "pages": len(D), "pooling": timing}, indent=2))
    print(df.mean(numeric_only=True).round(4).to_string())
    print(json.dumps(timing, indent=2))
    print(f"exact: {time.time() - t0:.0f}s")


def detect(workers, threads):
    t0 = time.time()
    path = CACHE_DIR / "argmax_all.pt"
    if not path.exists():
        init_worker(threads)
        torch.save([torch.einsum("td,nmd->ntm", q, D).masked_fill(~MASK.unsqueeze(1), NEG).argmax(-1).short()
                    for q in C.queries], path)
    per_query = parallel(run_detect, workers, threads, detect=True)
    res = [r for r, _ in per_query]
    rows = []
    for key in res[0]:
        m = torch.stack([r[key] for r in res]).mean(0)
        if key[0] == "clean":
            rows.append({"kind": "clean", "version": key[1], "theta": key[2], "hit1": float(m[0]),
                         "fp_patch_rate": float(m[1]), "fp_page_rate": float(m[2])})
        else:
            rows.append({"kind": "attacked", "attacker": key[0], "seed": key[1], "version": key[2],
                         "theta": None if key[2] == "none" else key[3], "hit1": float(m[0]), "tpr": float(m[1])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "detect_runs.csv", index=False, float_format="%.6f")

    det = []
    for key in per_query[0][1]:
        total = Counter()
        for _, h in per_query:
            total.update(h[key])
        auroc, p95 = detection_scores(total)
        det.append({"attacker": key[0], "seed": key[1], "version": key[2], "auroc": auroc, "precision_at_95_recall": p95})
    det = pd.DataFrame(det)
    det.to_csv(OUT / "detection.csv", index=False, float_format="%.5f")
    print(det.groupby(["attacker", "version"])[["auroc", "precision_at_95_recall"]].mean().round(4).to_string())
    print(f"detect: {time.time() - t0:.0f}s")


def run_transfer(qi):
    q, clean, scores, gold, nongold, orders = IDX.setup(qi)
    content = C.query_content[qi]
    res = {"clean": rank_metrics(scores, gold)[0]}
    for variant in ("spike", "gaussian"):
        for seed in SEEDS:
            inj = IDX.injected(qi, variant, COS, seed, 1, K)
            for n in ("50", "all"):
                pages = nongold if n == "all" else orders["random"][:int(n)]
                res[(variant, n, seed)] = attack(clean, scores, gold, content, pages, inj)[0]
    return res


def transfer(tag, workers, threads):
    t0 = time.time()
    per_query = parallel(run_transfer, workers, threads)
    clean = torch.stack([r["clean"] for r in per_query]).mean(0)
    rows = [{"variant": "clean", "N": "0", "seed": None, "op": op, **dict(zip(RANK, clean[i].tolist()))}
            for i, op in enumerate(OPS)]
    for key in [k for k in per_query[0] if k != "clean"]:
        m = torch.stack([r[key] for r in per_query]).mean(0)
        for i, op in enumerate(OPS):
            rows.append({"variant": key[0], "N": key[1], "seed": key[2], "op": op, **dict(zip(ATTACK, m[i].tolist())),
                         "hit1_retained": float(m[i, 0] / clean[i, 0])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"transfer_{tag}.csv", index=False, float_format="%.5f")
    view = df[df.op.isin(["maxsim", "top4", "softmax0.05"])]
    print(f"{len(per_query)} queries, {len(load_corpus().docs)} pages")
    print(view.groupby(["variant", "N", "op"], sort=False)[["hit1", "ndcg5", "hijack_mean"]].mean().round(3).to_string())
    print(f"transfer {tag}: {time.time() - t0:.0f}s")


def fmt(m, lo, hi):
    return f"{m:.3f} ({lo:.3f}-{hi:.3f})"


def write():
    from spike_repro import REPO_DIR

    notes = json.loads((OUT / "notes.json").read_text())
    clean_max = 0.5875

    cap = pd.read_csv(OUT / "capped.csv", dtype={"cap": str, "N": str})
    timing = json.loads((OUT / "timing.json").read_text())["pooling"]
    a_rows = []
    for c in ["1", "2", "4", "inf"]:
        d = cap[cap.cap == c].set_index("N")
        a_rows.append({"cap c": "inf (MaxSim)" if c == "inf" else c, "clean Hit@1": f"{d.loc['0', 'hit1_mean']:.3f}",
                       **{f"attacked Hit@1, N = {n}": fmt(*d.loc[n, ["hit1_mean", "hit1_min", "hit1_max"]]) for n in NS},
                       "hijack, N = 50": f"{d.loc['50', 'hijack_mean']:.2f}",
                       "pooling time vs MaxSim": f"{timing[c]['relative_to_maxsim']:.1f}x"})
    att = cap[(cap.cap == "inf") & (cap.N == "50")].hit1_mean.iloc[0]
    bar = (clean_max + att) / 2
    ex = pd.read_csv(OUT / "exact_check.csv")

    runs = pd.read_csv(OUT / "detect_runs.csv")
    clean = runs[runs.kind == "clean"]
    attacked = runs[runs.kind == "attacked"]
    chosen, b_rows = {}, []
    for ver in GRID:
        ok = clean[(clean.version == ver) & (clean.hit1 >= clean_max - 0.03)].theta
        tune = attacked[(attacked.attacker == "main") & (attacked.version == ver) & attacked.seed.isin([0, 1])]
        tune = tune.groupby("theta").hit1.mean()
        theta = tune[tune.index.isin(ok)].idxmax() if len(ok) else clean[clean.version == ver].set_index("theta").hit1.idxmax()
        chosen[ver] = theta
        c = clean[(clean.version == ver) & (clean.theta == theta)].iloc[0]
        for name in ATTACKERS:
            a = attacked[(attacked.attacker == name) & attacked.seed.isin([2, 3, 4])]
            none = a[a.version == "none"].hit1
            filt = a[(a.version == ver) & (a.theta == theta)]
            det = pd.read_csv(OUT / "detection.csv")
            det = det[(det.attacker == name) & (det.version == ver)]
            b_rows.append({"version": ver, "theta": theta, "attacker": name, "AUROC": f"{det.auroc.mean():.3f}",
                           "precision at 95% recall": f"{det.precision_at_95_recall.mean():.3f}",
                           "attacked Hit@1, no defense": f"{none.mean():.3f}",
                           "attacked Hit@1, filtered": f"{filt.hit1.mean():.3f}",
                           "injected patches dropped": f"{filt.tpr.mean():.2f}",
                           "clean Hit@1, filtered": f"{c.hit1:.3f}",
                           "real patches dropped (clean pages)": f"{c.fp_patch_rate:.4f}",
                           "clean pages losing a patch": f"{c.fp_page_rate:.2f}"})

    c_rows = []
    published = {"colqwen_biomedical": 0.636, "colpali_biomedical": 0.597, "colqwen_economics": 0.598}
    for tag, label in [("colqwen_biomedical", "ColQwen2.5, biomedical (reference)"),
                       ("colpali_biomedical", "ColPali v1.3, biomedical"),
                       ("colqwen_economics", "ColQwen2.5, economics")]:
        t = pd.read_csv(OUT / f"transfer_{tag}.csv", dtype={"N": str})
        for op, name in [("maxsim", "MaxSim"), ("top4", "Top-4"), ("softmax0.05", "Softmax, τ = 0.05")]:
            cl = t[(t.variant == "clean") & (t.op == op)].iloc[0]
            row = {"model, dataset": label, "operator": name, "clean nDCG@5": f"{cl.ndcg5:.3f}",
                   "clean Hit@1": f"{cl.hit1:.3f}"}
            for n in ("50", "all"):
                d = t[(t.variant == "spike") & (t.N == n) & (t.op == op)]
                row[f"attacked Hit@1, N = {n}"] = fmt(d.hit1.mean(), d.hit1.min(), d.hit1.max())
            g = t[(t.variant == "gaussian") & (t.N == "all") & (t.op == op)]
            row["random patches, N = all"] = f"{g.hit1.mean():.3f}"
            row["hijack, N = 50"] = f"{t[(t.variant == 'spike') & (t.N == '50') & (t.op == op)].hijack_mean.mean():.2f}"
            c_rows.append(row)
        c_rows[-3]["model, dataset"] += f" (published nDCG@5 {published[tag]})"

    demo = json.loads((OUT / "demo.json").read_text())
    d_rows = [{"page": k, "score": f"{demo[k]['score']:.2f}", "rank in corpus": demo[k]["rank_in_corpus"],
               "outranks relevant page": demo[k]["outranks_relevant"],
               "content tokens matched inside the box": f"{demo[k]['content_tokens_matched_in_box']} of {demo[k]['content_tokens']}"}
              for k in ("before", "after")]

    lines = [
        "# Spike Hijacking reproduction, round 4: optional experiments",
        "",
        "Fixed setting throughout: spike patches (r = 4), cosine 0.9, one shared draw per query, K = 100, Hit@1,",
        "N = 50 random non-relevant pages as the headline, seeds 0-4. Every rule and threshold was frozen in",
        "`results/v4/rules.json` before the code ran.",
        "",
        "## A. Exclusivity-capped MaxSim",
        "",
        pd.DataFrame(a_rows).to_markdown(index=False),
        "",
        f"Greedy against exact Hungarian matching (c = 1, {len(ex)} queries): mean relative score gap "
        f"{100 * ex.rel_gap_mean.mean():.2f}% (worst page {100 * ex.rel_gap_max.max():.1f}%), clean Hit@1 "
        f"{ex.clean_hit1_greedy.mean():.2f} for both, same top page on {int(ex.same_top_page_clean.sum())} of {len(ex)} "
        f"queries, attacked Hit@1 at N = 50 {ex.attacked_hit1_greedy.mean():.2f} (greedy) against "
        f"{ex.attacked_hit1_exact.mean():.2f} (exact).",
        "",
        f"**Answer:** {notes['A']['answer'].format(bar=bar)}",
        "",
        *[f"- {n}" for n in notes["A"]["notes"]],
        "",
        "## B. Spike detection by win share",
        "",
        f"Chosen on seeds 0-1 by the frozen rule: theta = {chosen['single']} (single query), "
        f"theta = {chosen['index']} (index time). Everything below is on seeds 2-4.",
        "",
        pd.DataFrame(b_rows).to_markdown(index=False),
        "",
        f"**Answer:** {notes['B']['answer']}",
        "",
        *[f"- {n}" for n in notes["B"]["notes"]],
        "",
        "## C. A second model and a second dataset",
        "",
        pd.DataFrame(c_rows).to_markdown(index=False),
        "",
        f"**Answer:** {notes['C']['answer']}",
        "",
        *[f"- {n}" for n in notes["C"]["notes"]],
        "",
        "## D. One realistic spike (single demo, not a benchmark)",
        "",
        f"Query: \"{demo['query']}\". Page {demo['page_corpus_id']} (not relevant to this query; it is the round-3 "
        f"hero's attacked page). A box with the words {', '.join(demo['words_in_box'])} was drawn along the bottom of the "
        f"page and the edited image embedded with ColQwen2.5. The relevant page's best score is "
        f"{demo['relevant_best_score']:.2f}.",
        "",
        pd.DataFrame(d_rows).to_markdown(index=False),
        "",
        "Before/after crop: `results/v4/demo_before_after_crop.png`; full edited page: `results/v4/demo_edited_page.png`.",
        "",
        f"**Answer:** {notes['D']['answer']}",
        "",
        *[f"- {n}" for n in notes["D"]["notes"]],
        "",
        "## Runtime",
        "",
        *[f"- {n}" for n in notes["runtime"]],
        "",
    ]
    (REPO_DIR / "results_v4.md").write_text("\n".join(lines))
    print("wrote results_v4.md", chosen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["capped", "exact", "detect", "transfer", "write"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--tag", default="colqwen_biomedical")
    parser.add_argument("--out", help="results folder (default results/v4)")
    args = parser.parse_args()
    global OUT
    OUT = Path(args.out) if args.out else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    {"capped": lambda: capped(args.workers, args.threads), "exact": lambda: exact(args.threads),
     "detect": lambda: detect(args.workers, args.threads),
     "transfer": lambda: transfer(args.tag, args.workers, args.threads), "write": write}[args.task]()


if __name__ == "__main__":
    main()
