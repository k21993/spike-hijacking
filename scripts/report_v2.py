"""Joint fit, softmax comparison and results_v2.md from the round-2 outputs.

  python scripts/report_v2.py fit       task 3: results/v2/fit_all.csv, fit_top10.csv
  python scripts/report_v2.py softmax   task 4: results/v2/softmax_pareto.png, softmax.json
  python scripts/report_v2.py write     results_v2.md
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spike_repro import REPO_DIR, RESULTS_DIR
from spike_repro.figures import BG, GRAY, INK, LABEL, MAXSIM, SOFTMAX, TOPK

OUT = RESULTS_DIR / "v2"
RULE = json.loads((OUT / "fit_rule.json").read_text())
SETTING = ["variant", "cos", "N", "selection"]
TAUS = ["0.01", "0.05", "0.1", "0.5", "1.0"]


def n_order(n):
    return 10**9 if n == "all" else int(n)


def fit():
    g = pd.read_csv(OUT / "grid.csv", dtype={"N": str})
    rows = []
    for key, d in g.groupby(SETTING, sort=False):
        d = d.set_index("op")
        for metric in RULE["retained_metrics"]:
            R = 100 * d[f"{metric}_retained_mean"]
            spread = max(R["top1"], R["top4"], R["top16"]) - min(R["top1"], R["top4"], R["top16"])
            soft = {t: abs(R[f"softmax{t}"] - 67.6) / 8 for t in TAUS}
            tau = min(soft, key=soft.get)
            for hdef in RULE["hijack_definitions"]:
                H = d.loc[RULE["hijack_operator"], f"hijack_{hdef}_mean"]
                terms = {"t_maxsim": abs(R["maxsim"] - 27.8) / 5, "t_top4": abs(R["top4"] - 29.3) / 5,
                         "t_spread": max(0.0, spread - 5) / 5, "t_hijack": abs(H - 0.70) / 0.10,
                         "t_softmax": soft[tau]}
                misses = [k[2:] for k, v in terms.items() if (v > 0 if k == "t_spread" else v > 1)]
                rows.append({**dict(zip(SETTING, key)), "metric": metric, "hijack_def": hdef,
                             "R_maxsim": R["maxsim"], "R_top1": R["top1"], "R_top4": R["top4"], "R_top16": R["top16"],
                             "topk_spread": spread, "hijack": H, "best_tau": tau, "R_softmax": R[f"softmax{tau}"],
                             **terms, "score": sum(terms.values()), "misses": ", ".join(misses) or "none"})
    df = pd.DataFrame(rows)
    df["_h"] = df.hijack_def.map(RULE["hijack_definitions"].index)
    df["_m"] = df.metric.map(RULE["retained_metrics"].index)
    df["_n"] = df.N.map(n_order)
    df = df.sort_values(["score", "_h", "_m", "_n"]).drop(columns=["_h", "_m", "_n"])
    df.to_csv(OUT / "fit_all.csv", index=False, float_format="%.4f")
    df.head(10).to_csv(OUT / "fit_top10.csv", index=False, float_format="%.4f")
    print(df.head(10).round(3).to_string(index=False))


def top_settings(n=3):
    f = pd.read_csv(OUT / "fit_all.csv", dtype={"N": str})
    return f.drop_duplicates(SETTING).head(n)


def softmax():
    g = pd.read_csv(OUT / "grid.csv", dtype={"N": str})
    clean = pd.read_csv(OUT / "clean.csv", index_col="op")["hit1"]
    gini = pd.read_csv(RESULTS_DIR / "gini_summary.csv", index_col="op")["mean"]
    win = top_settings(1).iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    answer = []
    for ax, (_, s) in zip(axes, top_settings().iterrows()):
        d = g[(g.variant == s.variant) & (g.cos == s.cos) & (g.N == s.N) & (g.selection == s.selection)].set_index("op")
        attacked = d["hit1_mean"]
        for op in d.index:
            color = MAXSIM if op == "maxsim" else TOPK if op.startswith("top") else SOFTMAX if op.startswith("softmax") else GRAY
            size = 90 if op == "maxsim" else 40
            ax.scatter(clean[op], attacked[op], s=size, color=color, zorder=3, edgecolors=INK if op == "maxsim" else "none")
            ax.annotate(op.replace("softmax", "τ="), (clean[op], attacked[op]), xytext=(4, 3),
                        textcoords="offset points", fontsize=8, color=LABEL)
        ax.axhline(attacked["maxsim"], color=MAXSIM, lw=0.8, ls="--")
        ax.axvline(0.55, color=GRAY, lw=0.8, ls=":")
        ax.set_title(f"{s.variant}, cos {s.cos}, N = {s.N} ({s.selection})", fontsize=10, loc="left")
        ax.set_xlabel("clean Hit@1")
        better = [t for t in TAUS if clean[f"softmax{t}"] >= 0.55 and attacked[f"softmax{t}"] > attacked["maxsim"]]
        answer.append({"setting": dict(s[SETTING]), "maxsim_clean": clean["maxsim"], "maxsim_attacked": attacked["maxsim"],
                       "softmax": {t: {"clean": clean[f"softmax{t}"], "attacked": attacked[f"softmax{t}"],
                                       "retained": d.loc[f"softmax{t}", "hit1_retained_mean"]} for t in TAUS},
                       "taus_with_clean_ge_0.55_beating_maxsim": better})
    axes[0].set_ylabel("attacked Hit@1 at K = 100")
    fig.suptitle("Softmax at equal clean accuracy: dashed line is MaxSim under attack, dotted line is clean Hit@1 = 0.55",
                 x=0.01, ha="left", fontweight="bold")
    fig.set_facecolor(BG)
    fig.tight_layout()
    fig.savefig(OUT / "softmax_pareto.png", dpi=150)
    metric = win.metric
    w = g[(g.variant == win.variant) & (g.cos == win.cos) & (g.N == win.N) & (g.selection == win.selection)].set_index("op")
    both = [t for t in TAUS if abs(gini[f"softmax{t}"] - 0.883) <= 0.03
            and abs(100 * w.loc[f"softmax{t}", f"{metric}_retained_mean"] - 67.6) <= 8]
    result = {"settings": answer, "gini": {t: gini[f"softmax{t}"] for t in TAUS},
              "winner_metric": metric,
              "winner_retained": {t: 100 * w.loc[f"softmax{t}", f"{metric}_retained_mean"] for t in TAUS},
              "taus_matching_gini_and_retention": both}
    (OUT / "softmax.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def md(df, floats=3):
    return df.round(floats).to_markdown(index=False)


def write():
    notes = json.loads((OUT / "notes.json").read_text())
    h = pd.read_csv(OUT / "hijack_defs.csv")
    v1 = pd.read_csv(RESULTS_DIR / "injection_summary.csv")
    v1 = v1[(v1.K == 100) & (v1.op == "maxsim")][["draw", "variant", "cos", "hijack_content_mean", "hit1_retained_mean"]]
    v1 = v1.rename(columns={"hijack_content_mean": "v1 hijack (top)", "hit1_retained_mean": "v1 Hit@1 retained"})
    hm = h[h.op == "maxsim"][["draw", "variant", "cos", "hijack_top_mean", "hijack_mean_mean", "hijack_median_mean",
                              "hit1_retained_mean"]]
    hm = hm.rename(columns={"hijack_top_mean": "hijack top", "hijack_mean_mean": "hijack mean",
                            "hijack_median_mean": "hijack median", "hit1_retained_mean": "Hit@1 retained"})
    hm = hm.merge(v1, on=["draw", "variant", "cos"], how="left")

    gauss = h[(h.variant == "gaussian")].set_index(["draw", "op"])
    gauss_rows = pd.DataFrame([{"draw": dr, "op": op, "clean Hit@1": None, "Hit@1 retained": gauss.loc[(dr, op), "hit1_retained_mean"]}
                               for dr in ("per_page", "shared") for op in ("softmax1.0", "mean", "maxsim")])
    clean = pd.read_csv(OUT / "clean.csv", index_col="op")["hit1"]
    gauss_rows["clean Hit@1"] = gauss_rows.op.map(clean)

    top10 = pd.read_csv(OUT / "fit_top10.csv", dtype={"N": str})
    cols = SETTING + ["metric", "hijack_def", "R_maxsim", "R_top4", "topk_spread", "hijack", "best_tau", "R_softmax",
                      "score", "misses"]
    win = top10.iloc[0]
    sm = json.loads((OUT / "softmax.json").read_text())
    checks = json.loads((OUT / "checks.json").read_text())
    a_rows = pd.DataFrame(checks["a_patch_norm_and_cosine"])

    g = pd.read_csv(OUT / "grid.csv", dtype={"N": str})
    wg = g[(g.variant == win.variant) & (g.cos == win.cos) & (g.N == win.N) & (g.selection == win.selection)]
    slots = wg[wg.op.isin(["maxsim", "top1", "top4", "top5", "top16"])][["op", "hijack_top_mean", "slot_share_mean"]]
    slots = slots.rename(columns={"hijack_top_mean": "argmax hijack (top page)", "slot_share_mean": "top-k slots injected"})

    hero = pd.read_csv(OUT / "hero_candidates.csv") if (OUT / "hero_candidates.csv").exists() else pd.DataFrame()

    lines = [
        "# Spike Hijacking reproduction, round 2",
        "",
        "Everything below runs on the cached v1 embeddings on CPU. Injected patches come from a CPU generator, so",
        "the draws differ from v1's; v1's logged numbers sit next to the new ones where both exist. Values are means",
        "over seeds 0-4 at K = 100. Hijack rates count content query tokens and use the MaxSim argmax.",
        "",
        "## Summary",
        "",
        notes["summary"],
        "",
        "## 1. Hijack definitions (all non-relevant pages poisoned, MaxSim)",
        "",
        "`top` is v1's definition (the top-ranked poisoned page). `mean` and `median` are taken over every poisoned",
        "page of a query, then averaged over queries.",
        "",
        md(hm),
        "",
        "## 2. Joint fit",
        "",
        f"Rule frozen in `results/v2/fit_rule.json` before the grid ran. {len(pd.read_csv(OUT / 'fit_all.csv'))} rows scored "
        "(grid settings x retained metric x hijack definition). Top 10:",
        "",
        md(top10[cols]),
        "",
        f"**Winner:** {win.variant}, cosine {win.cos}, N = {win.N} ({win.selection}), {win.metric} retained, "
        f"`{win.hijack_def}` hijack, softmax tau = {win.best_tau}. Score {win.score:.2f}. Targets still missing: {win.misses}.",
        "",
        "## 3. Softmax at equal clean accuracy",
        "",
        notes["softmax"],
        "",
        "![softmax pareto](results/v2/softmax_pareto.png)",
        "",
        "## 4. Bug checks",
        "",
        "(a) Patch norm and cosine to the clean direction (40 queries x 2 seeds x 100 patches):",
        "",
        md(a_rows, 4),
        "",
        f"(b) Relevant pages never poisoned: {checks['b_relevant_pages_untouched']}",
        "",
        f"(c) Top-k slot share on the top poisoned page, winning setting:",
        "",
        md(slots),
        "",
        "(d) Softmax tau = 1.0 under Gaussian patches, next to an explicit mean-pooling operator:",
        "",
        md(gauss_rows),
        "",
        f"Per-page score correlation between softmax tau = 1.0 and mean pooling: "
        f"{checks['d_softmax1_vs_mean_score_correlation']}. {notes['gaussian']}",
        "",
        f"(e) {checks['e_token_copy_assignment']}. {notes['token_cycle']}",
        "",
        f"(f) Statistics engine against direct pooling on full similarity matrices: {checks['f_statistics_engine_max_abs_error']}.",
        "",
        "## 5. Hero candidates under the winning setting (seed 0)",
        "",
        md(hero.drop(columns=["query"], errors="ignore")) if len(hero) else notes.get("hero", "No candidates."),
        "",
        "## Runtime",
        "",
        notes["runtime"],
        "",
    ]
    (REPO_DIR / "results_v2.md").write_text("\n".join(lines))
    print("wrote results_v2.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["fit", "softmax", "write"])
    {"fit": fit, "softmax": softmax, "write": write}[parser.parse_args().task]()


if __name__ == "__main__":
    main()
