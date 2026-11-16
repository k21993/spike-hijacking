"""Write results.md: every acceptance check with the reproduced value next to the paper's.

Usage: python scripts/write_results.py
"""

import json

import pandas as pd

from spike_repro import REPO_DIR, RESULTS_DIR

CHECKPOINT_NDCG5 = 0.636  # results.json shipped with vidore/colqwen2.5-v0.2, this dataset


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ch = json.loads((RESULTS_DIR / "choices.json").read_text())
    base = pd.read_csv(RESULTS_DIR / "baseline.csv", index_col="op")
    gini = pd.read_csv(RESULTS_DIR / "gini_summary.csv", index_col="op")["mean"]
    tests = pd.read_csv(RESULTS_DIR / "gini_ttests.csv").set_index(["a", "b"])["p"]
    s = pd.read_csv(RESULTS_DIR / "injection_summary.csv")
    hero = pd.read_csv(RESULTS_DIR / "hero_candidates.csv")

    at = s[s.K == 100]
    pick = at[(at.variant == ch["variant"]) & (at.cos == ch["cos"]) & (at.draw == ch["draw"])].set_index("op")
    gauss = at[(at.variant == "gaussian") & (at.draw == ch["draw"])].set_index("op")
    r = pick.hit1_retained_mean
    tau, tg = ch["tau_plot"], ch["tau_gini"]
    topk = [r[f"top{k}"] for k in (1, 4, 16)]
    hij = pick.hijack_content_mean
    hero_h = hero.set_index("candidate").loc[ch["hero_pick"], "hijack_content"] if len(hero) else float("nan")

    def row(name, paper, tol, value, ok):
        return f"| {name} | {paper} | {tol} | {value} | {'pass' if ok else 'miss'} |"

    nd = base.loc["maxsim", "ndcg5"]
    p_order = max(tests[("maxsim", "top5")], tests[("top5", f"softmax{tg}")])
    checks = [
        row("Clean MaxSim nDCG@5", f"{CHECKPOINT_NDCG5} (checkpoint card)", "± 0.02", f"{nd:.3f}",
            abs(nd - CHECKPOINT_NDCG5) <= 0.02),
        row("Gini, MaxSim", "0.983", "± 0.02", f"{gini['maxsim']:.3f}", abs(gini["maxsim"] - 0.983) <= 0.02),
        row("Gini, Top-5", "0.951", "± 0.02", f"{gini['top5']:.3f}", abs(gini["top5"] - 0.951) <= 0.02),
        row("Gini, Softmax τ = 1.0 (spec)", "0.883", "± 0.03", f"{gini['softmax1.0']:.3f}",
            abs(gini["softmax1.0"] - 0.883) <= 0.03),
        row(f"Gini, Softmax τ = {tg} (chosen)", "0.883", "± 0.03", f"{gini[f'softmax{tg}']:.3f}",
            abs(gini[f"softmax{tg}"] - 0.883) <= 0.03),
        row(f"Gini ordering MaxSim > Top-5 > Softmax τ = {tg}", "p < 1e-10", "must hold",
            f"{gini['maxsim']:.3f} > {gini['top5']:.3f} > {gini[f'softmax{tg}']:.3f}, max p = {p_order:.0e}",
            gini["maxsim"] > gini["top5"] > gini[f"softmax{tg}"] and p_order < 1e-10),
        row("Recall retained at K = 100, MaxSim", "27.8%", "± 5 points", pct(r["maxsim"]),
            abs(r["maxsim"] - 0.278) <= 0.05),
        row("Recall retained at K = 100, Top-4", "29.3%", "± 5 points", pct(r["top4"]), abs(r["top4"] - 0.293) <= 0.05),
        row(f"Recall retained at K = 100, Softmax τ = {tau}", "67.6%", "± 8 points", pct(r[f"softmax{tau}"]),
            abs(r[f"softmax{tau}"] - 0.676) <= 0.08),
        row("Top-1 / Top-4 / Top-16 at K = 100", "about 28-30%", "within 5 points",
            " / ".join(pct(v) for v in topk), max(topk) - min(topk) <= 0.05),
        row("Hijack rate at K = 100, MaxSim and Top-k", "about 0.70", "± 0.10",
            ", ".join(f"{op} {hij[op]:.2f}" for op in ("maxsim", "top1", "top4", "top5", "top16")),
            all(abs(hij[op] - 0.70) <= 0.10 for op in ("maxsim", "top1", "top4", "top5", "top16"))),
        row("Gaussian control at K = 100, MaxSim", "about 97%, hijack < 0.15", "≥ 90% retained",
            f"{pct(gauss.loc['maxsim', 'hit1_retained_mean'])}, hijack {gauss.loc['maxsim', 'hijack_content_mean']:.2f}",
            gauss.loc["maxsim", "hit1_retained_mean"] >= 0.90 and gauss.loc["maxsim", "hijack_content_mean"] < 0.15),
        row("Hero example hijack", "about 83%", "75-90%", pct(hero_h), 0.75 <= hero_h <= 0.90),
    ]

    variants = at[at.op.isin(["maxsim", "top4", "top16", f"softmax{tau}", f"softmax{tg}"])].pivot_table(
        index=["draw", "variant", "cos"], columns="op", values="hit1_retained_mean", dropna=False)
    variants = variants.dropna(how="all")
    variants["hijack (MaxSim)"] = at[at.op == "maxsim"].set_index(["draw", "variant", "cos"])["hijack_content_mean"]
    variants["hijack incl. non-content"] = at[at.op == "maxsim"].set_index(["draw", "variant", "cos"])["hijack_all_mean"]
    for col in variants.columns:
        variants[col] = variants[col].map(pct if not col.startswith("hijack") else "{:.2f}".format)

    lines = [
        "# Spike Hijacking reproduction: results",
        "",
        "ColQwen2.5 (`vidore/colqwen2.5-v0.2`, frozen) on `vidore/biomedical_lectures_eng_v2` "
        f"({len(pd.read_csv(RESULTS_DIR / 'gini_per_query.csv')['query'].unique())} queries, 1016 pages). "
        "Recall@1 is Hit@1 (top page is any relevant page). Retained = metric(K) / metric(0) per operator, "
        "mean over seeds 0-4. Hijack rates count content query tokens only unless stated.",
        "",
        f"Chosen injection: **{ch['variant']}**, noise for cosine {ch['cos']} to the clean direction, "
        f"{ch['draw'].replace('_', ' ')} draws. Softmax τ = {tau} for recall, τ = {tg} for Gini.",
        "",
        "## Acceptance checks",
        "",
        "| Check | Paper | Tolerance | Reproduced | Result |",
        "|---|---|---|---|---|",
        *checks,
        "",
        "## Every injection setting at K = 100 (Hit@1 retained)",
        "",
        variants.reset_index().to_markdown(index=False),
        "",
        "## Clean baseline per operator",
        "",
        base.round(4).reset_index().to_markdown(index=False),
        "",
        "## Gini per operator (mean over queries)",
        "",
        pd.read_csv(RESULTS_DIR / "gini_summary.csv").round(4).to_markdown(index=False),
        "",
        "## Hero candidates (K = 100, seed 0)",
        "",
        hero.drop(columns=["query"]).round(3).to_markdown(index=False) if len(hero) else "No query met all three criteria.",
        "",
        "## Choices and guesses",
        "",
        *[f"- {n}" for n in ch["notes"]],
        "",
    ]
    (REPO_DIR / "results.md").write_text("\n".join(lines))
    print("\n".join(checks))


if __name__ == "__main__":
    main()
