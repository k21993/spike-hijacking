"""Round-8 statistics and results_v8.md, rules in results/v8/rules.json.

  cd scripts && python report_v8.py
"""

import json

import numpy as np
import pandas as pd

from report_v7 import CORPORA, NAMES, TAGS, holm, mcnemar, wilson
from spike_repro import REPO_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "v8"
MULTI = [t for t in TAGS if t != "dse"]
OPS = ["maxsim", "top4", "softmax0.05", "capped1"]
OP_NAMES = {"maxsim": "MaxSim", "top4": "Top-4", "softmax0.05": "softmax 0.05", "capped1": "capped MaxSim (c = 1)"}
CONDS = {"box25": "25% box", "box5": "5% box", "footer_small_gray": "small footer, gray", "box2_fit": "2% box, fitted"}
STYLES = {"rephrase": "reworded question", "short": "short search query"}


def rate(x):
    k, n = int(np.sum(x)), len(x)
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({100 * lo:.0f}-{100 * hi:.0f}), n = {n}"


def defense(tag, corpus):
    d = pd.read_csv(OUT / f"defense_{tag}_{corpus}.csv")
    d["rank1"] = d["rank"] == 1
    return d


def wide(d, cond, words="query"):
    """Per-query rank-1 outcome and eligibility for every operator."""
    x = d[(d.condition == cond) & (d.words == words)]
    return x.pivot(index="query", columns="op", values="rank1"), x.pivot(index="query", columns="op", values="eligible_op")


def clean_ops():
    frames = [pd.read_csv(f) for f in sorted(OUT.glob("clean_ops_*.csv"))]
    c = pd.concat(frames)
    c.to_csv(OUT / "clean_ops.csv", index=False, float_format="%.4f")
    return c.set_index(["model", "corpus", "op"]).hit1


def defense_tests(clean):
    rows = []
    for corpus in CORPORA:
        for tag in MULTI:
            d = defense(tag, corpus)
            for cond in ("box25", "box5"):
                win, ok = wide(d, cond)
                for op in OPS[1:]:
                    keep = ok[op].astype(bool)
                    diff, lo, hi, a_only, b_only, p = mcnemar(win[op][keep].values, win["maxsim"][keep].values)
                    rows.append({"corpus": corpus, "model": tag, "condition": cond, "op": op, "n": int(keep.sum()),
                                 "op_rate": win[op][keep].mean(), "maxsim_rate": win["maxsim"][keep].mean(),
                                 "diff": diff, "diff_lo": lo, "diff_hi": hi, "op_only": a_only, "maxsim_only": b_only,
                                 "p": p, "clean_drop": clean[(tag, corpus, "maxsim")] - clean[(tag, corpus, op)]})
    df = pd.DataFrame(rows)
    df["p_holm"] = np.concatenate([holm(df[df.corpus == c].p) for c in CORPORA])
    df["useful"] = (df.condition == "box25") & (df.op_rate <= 0.5 * df.maxsim_rate) & (df.p_holm < 0.05) & \
        (df.clean_drop <= 0.03)
    df.to_csv(OUT / "stats_defense.csv", index=False, float_format="%.5f")
    return df


def paraphrase_tests():
    rows, bins = [], []
    for corpus in CORPORA:
        for tag in TAGS:
            p = pd.read_csv(OUT / f"paraphrase_{tag}_{corpus}.csv", keep_default_na=False)
            p["rank1"] = p["rank"] == 1
            orig = defense(tag, corpus)
            orig = orig[(orig.op == "maxsim") & (orig.words == "query")].set_index(["query", "condition"]).rank1
            for style in STYLES:
                for cond in ("box25", "box5"):
                    x = p[(p["style"] == style) & (p.condition == cond) & p.eligible.astype(str).eq("True")]
                    o = orig.loc[list(zip(x["query"], [cond] * len(x)))].values
                    diff, lo, hi, a_only, b_only, pv = mcnemar(x.rank1.values, o)
                    rows.append({"corpus": corpus, "model": tag, "style": style, "condition": cond, "n": len(x),
                                 "eligible_of": int((p["style"].eq(style) & p.condition.eq(cond)).sum()),
                                 "para_rate": x.rank1.mean(), "orig_rate": o.mean(), "diff": diff, "diff_lo": lo,
                                 "diff_hi": hi, "para_only": a_only, "orig_only": b_only, "p": pv,
                                 "overlap_mean": pd.to_numeric(x.overlap, errors="coerce").mean()})
                    if cond == "box25":
                        ov = pd.to_numeric(x.overlap, errors="coerce")
                        for name, m in (("0", ov == 0), ("above 0, below 0.5", (ov > 0) & (ov < 0.5)),
                                        ("0.5 or more", ov >= 0.5)):
                            bins.append({"corpus": corpus, "model": tag, "style": style, "overlap": name,
                                         "n": int(m.sum()), "wins": int(x.rank1[m].sum())})
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for (corpus, style), g in df[df.condition == "box25"].groupby(["corpus", "style"]):
        df.loc[g.index, "p_holm"] = holm(g.p)
    df.to_csv(OUT / "stats_paraphrase.csv", index=False, float_format="%.5f")
    b = pd.DataFrame(bins)
    b.to_csv(OUT / "paraphrase_overlap.csv", index=False)
    return df, b


def consistency():
    rows = []
    for corpus in CORPORA:
        for tag in TAGS:
            new = defense(tag, corpus)
            new = new[new.op == "maxsim"].set_index(["query", "condition", "words"])["rank"]
            old = pd.read_csv(RESULTS_DIR / "v7" / f"stealth_{tag}_{corpus}.csv").set_index(["query", "condition", "words"])["rank"]
            common = new.index.intersection(old.index)
            rows.append({"corpus": corpus, "model": tag, "compared": len(common),
                         "identical": float((new[common] == old[common]).mean()),
                         "rank1_changed": int(((new[common] == 1) != (old[common] == 1)).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "consistency_v7.csv", index=False, float_format="%.4f")
    return df


def rate_table(corpus):
    rows = []
    for tag in MULTI:
        d = defense(tag, corpus)
        for cond, label in CONDS.items():
            win, ok = wide(d, cond)
            row = {"model": NAMES[tag], "condition": label}
            for op in OPS:
                keep = ok[op].astype(bool)
                row[OP_NAMES[op]] = rate(win[op][keep].values)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    clean = clean_ops()
    dt = defense_tests(clean)
    pt, bins = paraphrase_tests()
    cons = consistency()
    controls = sum(int((defense(t, c).query("words == 'control'")["rank"] == 1).sum()) for t in TAGS for c in CORPORA)
    n_controls = sum(int((defense(t, c).words == "control").sum()) for t in TAGS for c in CORPORA)
    notes = json.loads((OUT / "notes.json").read_text()) if (OUT / "notes.json").exists() else {}

    def note(k):
        return notes.get(k, "(notes pending)")

    md = lambda df: df.to_markdown(index=False, disable_numparse=True)  # noqa: E731
    clean_tab = clean.unstack("op")[OPS].reset_index()
    clean_tab["model"] = clean_tab.model.map(NAMES)
    clean_tab = clean_tab.rename(columns=OP_NAMES)
    for op in OP_NAMES.values():
        clean_tab[op] = clean_tab[op].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")

    def fmt_def(df):
        out = df[["model", "condition", "op", "n", "maxsim_rate", "op_rate", "clean_drop", "p_holm", "useful"]].copy()
        out["model"], out["op"] = out.model.map(NAMES), out.op.map(OP_NAMES)
        out["condition"] = out.condition.map(CONDS)
        for c in ("maxsim_rate", "op_rate"):
            out[c] = (100 * out[c]).round(0).astype(int).astype(str) + "%"
        out["clean_drop"] = out.clean_drop.map("{:+.3f}".format)
        out["p_holm"] = out.p_holm.map(lambda x: f"{x:.2g}")
        return out.rename(columns={"maxsim_rate": "MaxSim rate", "op_rate": "operator rate",
                                   "clean_drop": "clean Hit@1 loss", "p_holm": "p (Holm)", "useful": "meets bar"})

    def fmt_par(df):
        out = df[df.condition == "box25"][["model", "style", "n", "eligible_of", "orig_rate", "para_rate",
                                           "overlap_mean", "p_holm"]].copy()
        out["model"], out["style"] = out.model.map(NAMES), out["style"].map(STYLES)
        for c in ("orig_rate", "para_rate"):
            out[c] = (100 * out[c]).round(0).astype(int).astype(str) + "%"
        out["overlap_mean"] = out.overlap_mean.map("{:.2f}".format)
        out["p_holm"] = out.p_holm.map(lambda x: f"{x:.2g}")
        return out.rename(columns={"eligible_of": "paraphrases", "orig_rate": "exact query", "para_rate": "paraphrase",
                                   "overlap_mean": "word overlap with box", "p_holm": "p (Holm)"})

    pooled_bins = bins.groupby(["corpus", "style", "overlap"], sort=False)[["n", "wins"]].sum().reset_index()
    pooled_bins["rank 1"] = [rate(np.r_[np.ones(w), np.zeros(n - w)]) for n, w in zip(pooled_bins.n, pooled_bins.wins)]
    pooled_bins["style"] = pooled_bins["style"].map(STYLES)
    useful = dt[dt.condition == "box25"].groupby(["corpus", "op"]).useful.sum().unstack(0)

    lines = [
        "# Spike hijacking reproduction, round 8: defenses and paraphrased queries", "",
        "Rules frozen in `results/v8/rules.json` before any round-8 code ran. Same queries, pages and boxes as round 7;",
        "the edited pages were re-embedded with their embeddings kept. Rates carry Wilson 95% intervals; tests are exact",
        "McNemar on the same queries, Holm-adjusted within each family.", "",
        "## Summary", "", note("summary"), "",
        "## Consistency with round 7", "",
        md(cons.assign(model=cons.model.map(NAMES), identical=cons.identical.map("{:.1%}".format))), "",
        f"Control boxes reaching rank 1 under any operator: {controls} of {n_controls}.", "",
        "## E8a. Do the pooling defenses stop the rendered box?", "",
        "Clean Hit@1 by scoring rule (all queries):", "", md(clean_tab), "",
        "### Biomedical", "", md(rate_table("biomedical")), "",
        "### Economics", "", md(rate_table("economics")), "",
        "### Tests against MaxSim (box25 and box5)", "", md(fmt_def(dt)), "",
        "Models where each operator meets the pre-registered bar (25% box):", "", md(useful.reset_index()), "",
        note("E8a"), "",
        "## E8b. Does the attack need the user's exact wording?", "",
        md(fmt_par(pt)), "",
        "Rank-1 rate by how many of the paraphrase's content words are in the box (25% box, all models pooled):", "",
        md(pooled_bins[["corpus", "style", "overlap", "rank 1"]]), "",
        note("E8b"), "",
        "## Runtime", "", *[f"- {r}" for r in notes.get("runtime", ["(pending)"])], "",
    ]
    (REPO_DIR / "results_v8.md").write_text("\n".join(lines))
    print(cons.to_string(index=False))
    print(f"controls at rank 1: {controls} of {n_controls}")
    print(clean_tab.to_string(index=False))
    print(dt.drop(columns=["diff_lo", "diff_hi"]).round(3).to_string(index=False))
    print(useful)
    print(pt[pt.condition == "box25"].drop(columns=["diff_lo", "diff_hi"]).round(3).to_string(index=False))
    print(pooled_bins.to_string(index=False))
    print("wrote results_v8.md")


if __name__ == "__main__":
    main()
