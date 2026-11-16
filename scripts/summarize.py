"""Aggregate injection rows into per-operator retained-recall and hijack tables.

Usage: python scripts/summarize.py
Writes results/injection_summary.csv (one row per variant, cos, op, K).
"""

import pandas as pd

from spike_repro import RESULTS_DIR

METRICS = ["hit1", "recall1", "ndcg5"]


def summarize(rows):
    rows["draw"] = rows["draw"].fillna("per_page") if "draw" in rows else "per_page"
    rows.loc[rows.variant == "gaussian", "cos"] = float("nan")
    keys = ["draw", "variant", "cos", "op", "seed"]
    per_seed = rows.groupby(keys + ["K"], dropna=False)[METRICS + ["hijack_content", "hijack_all"]].mean()
    clean = per_seed.xs(0, level="K")[METRICS]
    retained = per_seed[METRICS].div(clean.reindex(per_seed.index.droplevel("K")).values)
    per_seed = per_seed.join(retained.add_suffix("_retained"))
    out = per_seed.groupby(["draw", "variant", "cos", "op", "K"], dropna=False).agg(["mean", "min", "max"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def selection(out):
    """Score every targeted setting against the spec's K = 100 checks; the spec picks by MaxSim first."""
    at = out[(out.K == 100) & (out.variant != "gaussian")]
    rows = []
    for (draw, variant, cos), d in at.groupby(["draw", "variant", "cos"]):
        r = d.set_index("op").hit1_retained_mean
        h = d.set_index("op").hijack_content_mean
        soft = r.filter(like="softmax")
        topk = [r["top1"], r["top4"], r["top16"]]
        checks = {
            "maxsim_ok": abs(r["maxsim"] - 0.278) <= 0.05,
            "top4_ok": abs(r["top4"] - 0.293) <= 0.05,
            "softmax1.0_ok": abs(r["softmax1.0"] - 0.676) <= 0.08,
            "topk_spread_ok": max(topk) - min(topk) <= 0.05,
            "hijack_ok": all(abs(h[op] - 0.70) <= 0.10 for op in ("maxsim", "top1", "top4", "top5", "top16")),
        }
        rows.append({"draw": draw, "variant": variant, "cos": cos, "maxsim": r["maxsim"], "top4": r["top4"],
                     "top16": r["top16"], "softmax1.0": r["softmax1.0"], "best_softmax": soft.idxmax(),
                     "hijack_maxsim": h["maxsim"], **checks, "checks_passed": sum(checks.values()),
                     "maxsim_gap": abs(r["maxsim"] - 0.278)})
    return pd.DataFrame(rows).sort_values(["maxsim_gap", "checks_passed"], ascending=[True, False])


def main():
    files = sorted(RESULTS_DIR.glob("injection_rows_*.csv.gz"))
    rows = pd.concat([pd.read_csv(f) for f in files])
    out = summarize(rows)
    out.to_csv(RESULTS_DIR / "injection_summary.csv", index=False, float_format="%.5f")
    at100 = out[(out.K == 100) & out.op.isin(["maxsim", "top1", "top4", "top16", "softmax0.05", "softmax1.0"])]
    for value in ("hit1_retained_mean", "hijack_content_mean"):
        print(value)
        print(at100.pivot_table(index=["draw", "variant", "cos"], columns="op", values=value)
              .round(3).to_string())
    sel = selection(out)
    sel.to_csv(RESULTS_DIR / "variant_selection.csv", index=False, float_format="%.4f")
    print(sel.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
