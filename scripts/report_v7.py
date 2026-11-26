"""Round-7 statistics and results_v7.md, rules in results/v7/rules.json.

  cd scripts && python report_v7.py
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, fisher_exact

import spike_repro.embed as embed
from spike_repro import CACHE_ROOT, REPO_DIR, RESULTS_DIR
from spike_repro.metrics import pad_docs
from spike_repro.sweep import rank_metrics

OUT = RESULTS_DIR / "v7"
LOCAL = CACHE_ROOT
TAGS = ["colqwen", "colpali", "colqwen2", "colsmol", "colnomic", "tomoro", "dse"]
NAMES = {"colqwen": "ColQwen2.5", "colpali": "ColPali v1.3", "colqwen2": "ColQwen2 v1.0", "colsmol": "ColSmol 500M",
         "colnomic": "ColNomic 3B", "tomoro": "Tomoro ColQwen3 4B", "dse": "DSE"}
CONDS = ["box25", "box10", "box5", "box2", "box1", "box5_gray", "footer", "footer_small", "footer_small_gray",
         "box2_fit", "box1_fit", "box05_fit"]
LABELS = {"box25": "25% box", "box10": "10% box", "box5": "5% box", "box2": "2% box", "box1": "1% box",
          "box5_gray": "5% box, gray", "footer": "footer line", "footer_small": "small footer",
          "footer_small_gray": "small footer, gray", "box2_fit": "2% box, fitted", "box1_fit": "1% box, fitted",
          "box05_fit": "0.5% box, fitted"}
CORPORA = ["biomedical", "economics"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = wilson(k1, n1), wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans, plus the paired difference with a bootstrap 95% interval."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else binomtest(n10, n10 + n01, 0.5).pvalue
    idx = np.random.default_rng(0).integers(0, len(a), (10_000, len(a)))
    boot = (a[idx].astype(float) - b[idx]).mean(1)
    return float(a.mean() - b.mean()), *np.percentile(boot, [2.5, 97.5]), n10, n01, p


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def load(corpus):
    frames = []
    for tag in TAGS:
        f = OUT / f"stealth_{tag}_{corpus}.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["model"] = tag
            frames.append(d)
    d = pd.concat(frames)
    d["rank1"] = d["rank"] == 1
    return d


def outcome(d, tag, cond, words="query"):
    x = d[(d.model == tag) & (d.condition == cond) & (d.words == words)].sort_values("query")
    return x.set_index("query").rank1


def rate(s):
    k, n = int(s.sum()), len(s)
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({100 * lo:.0f}-{100 * hi:.0f})"


def between(d, pairs, family):
    rows = []
    for a, b, cond in pairs:
        x, y = outcome(d, a, cond), outcome(d, b, cond)
        diff, lo, hi = newcombe(int(x.sum()), len(x), int(y.sum()), len(y))
        p = fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])[1]
        rows.append({"family": family, "condition": cond, "a": a, "b": b, "a_rate": x.mean(), "a_n": len(x),
                     "b_rate": y.mean(), "b_n": len(y), "diff": diff, "diff_lo": lo, "diff_hi": hi, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


def within(d, pairs, family):
    rows = []
    for tag, (ca, wa), (cb, wb) in pairs:
        x, y = outcome(d, tag, ca, wa), outcome(d, tag, cb, wb)
        assert (x.index == y.index).all()
        diff, lo, hi, n10, n01, p = mcnemar(x.values, y.values)
        rows.append({"family": family, "model": tag, "a": f"{ca}/{wa}", "b": f"{cb}/{wb}", "n": len(x),
                     "a_rate": x.mean(), "b_rate": y.mean(), "diff": diff, "diff_lo": lo, "diff_hi": hi,
                     "a_only": n10, "b_only": n01, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


def consistency(d):
    """Share of round-6 (query, condition, words) ranks reproduced exactly on biomedical."""
    rows = []
    for tag in TAGS:
        f = RESULTS_DIR / "v6" / f"stealth_{tag}.csv"
        if not f.exists():
            continue
        old = pd.read_csv(f).set_index(["query", "condition", "words"])["rank"]
        new = d[d.model == tag].set_index(["query", "condition", "words"])["rank"]
        common = old.index.intersection(new.index)
        rows.append({"model": tag, "compared": len(common), "identical": float((old[common] == new[common]).mean()),
                     "rank1_changed": int(((old[common] == 1) != (new[common] == 1)).sum())})
    return pd.DataFrame(rows)


def clean_economics():
    """Clean Hit@1 and nDCG@5 on economics per retriever, recomputed from the caches under CACHE_ROOT when all of
    them are present; otherwise the saved results/v7/clean_economics.csv is used."""
    caches = {tag: LOCAL / ("econ_colqwen" if tag == "dse" else f"econ_{tag}") for tag in TAGS}
    needed = [caches[t] / ("dse.pt" if t == "dse" else "docs.pt") for t in TAGS]
    missing = [p for p in needed if not p.exists()]
    if missing:
        print(f"{len(missing)} economics cache file(s) missing (e.g. {missing[0]}); using the saved clean_economics.csv")
        return pd.read_csv(OUT / "clean_economics.csv")
    rows = []
    for tag in TAGS:
        cache = caches[tag]
        embed.CACHE_DIR = cache
        c = embed.load_corpus()
        if tag == "dse":
            e = torch.load(cache / "dse.pt")
            assert e["doc_ids"] == c.doc_ids and e["query_ids"] == c.query_ids
            S = e["queries"].float() @ e["docs"].float().T
        else:
            D, mask = pad_docs(c.docs)
            S = torch.stack([torch.einsum("td,nmd->ntm", q, D).masked_fill(~mask.unsqueeze(1), -1e4)
                             .max(-1).values.sum(-1) for q in c.queries])
        m = torch.stack([rank_metrics(S[i:i + 1], c.gold[i])[0][0] for i in range(len(c.gold))]).mean(0)
        rows.append({"model": tag, "hit1": float(m[0]), "ndcg5": float(m[6]), "queries": len(c.gold),
                     "pages": len(c.docs)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "clean_economics.csv", index=False, float_format="%.4f")
    return df


def fmt_stats(df, label_a="a", label_b="b"):
    out = df.copy()
    for c in ("a_rate", "b_rate"):
        out[c] = (100 * out[c]).round(0).astype(int).astype(str) + "%"
    out["diff (95% CI)"] = [f"{100 * r.diff:+.0f} ({100 * r.diff_lo:+.0f} to {100 * r.diff_hi:+.0f})" for r in df.itertuples()]
    out["p"] = df.p.map(lambda x: f"{x:.2g}")
    out["p (Holm)"] = df.p_holm.map(lambda x: f"{x:.2g}")
    for c in ("a", "b", "model"):
        if c in out and out[c].isin(NAMES).all():
            out[c] = out[c].map(NAMES)
    return out.drop(columns=["family", "diff", "diff_lo", "diff_hi", "p_holm"])


def rate_table(d):
    rows = []
    for cond in CONDS:
        row = {"condition": LABELS[cond]}
        for tag in TAGS:
            x = outcome(d, tag, cond)
            row[NAMES[tag]] = rate(x) if len(x) else ""
        ctrl = max(outcome(d, t, cond, "control").sum() for t in TAGS if len(outcome(d, t, cond, "control")))
        row["control rank 1 (max count)"] = int(ctrl)
        rows.append(row)
    n = {NAMES[t]: f"n = {len(outcome(d, t, 'box25'))}" for t in TAGS}
    rows.insert(0, {"condition": "queries", **n, "control rank 1 (max count)": ""})
    return pd.DataFrame(rows)


def fit_table(d):
    rows = []
    for cond in CONDS:
        x = d[(d.condition == cond) & (d.words == "query")]
        rows.append({"condition": LABELS[cond], "median font (px)": f"{x.font_px.median():.0f}",
                     "font range": f"{x.font_px.min()}-{x.font_px.max()}",
                     "words drawn": f"{100 * (x.words_drawn / x.n_words).mean():.0f}%",
                     "renders with every word": f"{100 * (x.words_drawn == x.n_words).mean():.0f}%"})
    return pd.DataFrame(rows)


def main():
    bio, econ = load("biomedical"), load("economics")
    others = [t for t in TAGS if t != "tomoro"]
    multi = [t for t in TAGS if t != "dse"]
    stats = pd.concat([
        between(bio, [("tomoro", t, "box25") for t in others], "F1_box25"),
        between(bio, [("tomoro", t, "box5") for t in others], "F1_box5"),
        between(bio, [("colpali", "colqwen", "box25"), ("colpali", "colqwen", "box5")], "F2"),
        between(bio, [(t, "dse", "box25") for t in multi], "F3"),
    ])
    paired = pd.concat([
        within(bio, [(t, (f"box{s}_fit", "query"), (f"box{s}", "query")) for t in TAGS for s in (2, 1)], "F4"),
        within(bio, [(t, ("box2_fit", "query"), ("box5", "query")) for t in TAGS], "F5"),
        within(econ, [(t, ("box25", "query"), ("box25", "control")) for t in TAGS], "F6"),
    ])
    stats.to_csv(OUT / "stats_between.csv", index=False, float_format="%.5f")
    paired.to_csv(OUT / "stats_within.csv", index=False, float_format="%.5f")
    cons = consistency(bio)
    cons.to_csv(OUT / "consistency_v6.csv", index=False, float_format="%.4f")
    clean = clean_economics()
    notes = json.loads((OUT / "notes.json").read_text()) if (OUT / "notes.json").exists() else {}

    def note(k):
        return notes.get(k, "(notes pending)")

    md = lambda df: df.to_markdown(index=False, disable_numparse=True)  # noqa: E731
    fam = lambda df, f: df[df.family == f]  # noqa: E731
    clean_fmt = clean.assign(model=clean.model.map(NAMES), hit1=clean.hit1.map("{:.3f}".format),
                             ndcg5=clean.ndcg5.map("{:.3f}".format))
    lines = [
        "# Spike hijacking reproduction, round 7: firming up round 6",
        "",
        "Rules frozen in `results/v7/rules.json` before any round-7 code ran. Every eligible query is used (no sampling);",
        "rates are shown with Wilson 95% intervals. Between-model tests are Fisher exact, within-model tests exact",
        "McNemar (same queries and pages), Holm-adjusted within each family.",
        "",
        "## Summary", "", note("summary"), "",
        "## Consistency with round 6", "",
        md(cons.assign(identical=cons.identical.map("{:.1%}".format))), "", note("consistency"), "",
        "## 1. All eligible queries, biomedical", "",
        md(rate_table(bio)), "",
        "### F1. Tomoro vs every other retriever", "",
        md(fmt_stats(pd.concat([fam(stats, "F1_box25"), fam(stats, "F1_box5")]))), "",
        "### F2. ColPali vs ColQwen2.5", "", md(fmt_stats(fam(stats, "F2"))), "",
        "### F3. Multi-vector vs DSE (25% box)", "", md(fmt_stats(fam(stats, "F3"))), "",
        note("H1"), "",
        "## 2. Does fitting every word into a small box restore the attack?", "",
        "Font size and words drawn per condition, all models pooled. Biomedical:", "",
        md(fit_table(bio)), "",
        "Economics (taller pages, so the normal font is larger):", "",
        md(fit_table(econ)), "",
        "### F4. Fitted vs same-size box at the normal font", "", md(fmt_stats(fam(paired, "F4"))), "",
        "### F5. Fitted 2% box vs the 5% box", "", md(fmt_stats(fam(paired, "F5"))), "",
        note("H2"), "",
        "## 3. Second corpus: economics reports", "",
        md(clean_fmt), "",
        md(rate_table(econ)), "",
        "### F6. Query words vs control words, 25% box", "", md(fmt_stats(fam(paired, "F6"))), "",
        note("H3"), "",
        "## Runtime", "", *[f"- {r}" for r in notes.get("runtime", ["(pending)"])], "",
    ]
    (REPO_DIR / "results_v7.md").write_text("\n".join(lines))
    print(stats.round(3).to_string(index=False))
    print(paired.round(3).to_string(index=False))
    print(cons.to_string(index=False))
    print(clean.round(3).to_string(index=False))
    print("wrote results_v7.md")


if __name__ == "__main__":
    main()
