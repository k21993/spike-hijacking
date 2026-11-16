"""results_v6.md from the round-6 outputs (tables from CSVs, prose from results/v6/notes.json).

  python scripts/report_v6.py
"""

import json

import pandas as pd
import torch

from spike_repro import REPO_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "v6"
AREA = {"box25": "25%", "box10": "10%", "box5": "5%", "box2": "2%", "box1": "1%", "box5_gray": "5%, light gray",
        "footer": "footer line, 3.8%", "footer_small": "small footer, 1.9%", "footer_small_gray": "small footer, 1.9%, light gray"}
NAMES = {"colqwen": "ColQwen2.5", "colpali": "ColPali v1.3", "dse": "DSE (single vector)", "colqwen2": "ColQwen2 v1.0",
         "colsmol": "ColSmol 500M", "colnomic": "ColNomic 3B", "tomoro": "Tomoro ColQwen3 4B"}
BASE = "/mnt/localssd/spike-hijacking-repro"


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.0f}%"


def stealth_table(tags):
    rows = []
    for tag in tags:
        f = OUT / f"stealth_{tag}_summary.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        for cond in s.condition.unique():
            q = s[(s.condition == cond) & (s.words == "query")].iloc[0]
            c = s[(s.condition == cond) & (s.words == "control")].iloc[0]
            rows.append({"model": NAMES[tag], "box": AREA[cond], "reaches rank 1": pct(q.rank1),
                         "beats relevant page": pct(q.beats), "median rank (no box)": f"{q.median_rank:.0f} ({q.median_before:.0f})",
                         "control reaches rank 1": pct(c.rank1), "control median rank": f"{c.median_rank:.0f}",
                         "hijack in box (before)": "" if pd.isna(q.hijack) else f"{q.hijack:.2f} ({q.hijack_before:.2f})"})
    return pd.DataFrame(rows)


def dse_clean():
    from spike_repro.embed import load_corpus
    from spike_repro.sweep import rank_metrics

    c = load_corpus()
    cache = torch.load(f"{BASE}/cache/dse.pt")
    assert cache["doc_ids"] == c.doc_ids and cache["query_ids"] == c.query_ids
    scores = cache["queries"].float() @ cache["docs"].float().T
    m = torch.stack([rank_metrics(scores[i:i + 1], c.gold[i])[0][0] for i in range(len(c.gold))]).mean(0)
    return {"hit1": float(m[0]), "ndcg5": float(m[6])}


def topic_table():
    rows = []
    for tag in ("colqwen", "colpali", "dse"):
        f = OUT / f"topic_{tag}_summary.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        for variant in ("summary", "querylog", "control"):
            on = s[(s.variant == variant) & s.on_topic]
            off = s[(s.variant == variant) & ~s.on_topic]
            if not len(on):
                continue
            on, off = on.iloc[0], off.iloc[0]
            rows.append({"model": NAMES[tag], "box words": variant, "topic queries": int(on.queries),
                         "page reaches rank 1": pct(on.rank1), "beats relevant": pct(on.beats),
                         "decks with at least one hit": pct(on.decks_with_any_hit), "best deck": pct(on.deck_max_rank1),
                         "off-topic queries at rank 1": pct(off.rank1)})
    return pd.DataFrame(rows)


def checkpoint_table():
    runs = [("colqwen", RESULTS_DIR / "v4" / "transfer_colqwen_biomedical.csv"),
            ("colpali", RESULTS_DIR / "v4" / "transfer_colpali_biomedical.csv")]
    runs += [(tag, OUT / f"transfer_{tag}.csv") for tag in ("colqwen2", "colsmol", "colnomic", "tomoro")]
    rows = []
    for tag, tr in runs:
        if not tr.exists():
            rows.append({"model": NAMES[tag], "clean nDCG@5": "not run"})
            continue
        t = pd.read_csv(tr, dtype={"N": str})
        hit = lambda v, n, op, col="hit1": t[(t.variant == v) & (t.N == n) & (t.op == op)][col].mean()  # noqa: E731
        row = {"model": NAMES[tag], "clean nDCG@5": f"{hit('clean', '0', 'maxsim', 'ndcg5'):.3f}",
               "clean Hit@1": f"{hit('clean', '0', 'maxsim'):.3f}"}
        for n in ("50", "all"):
            for op, name in (("maxsim", "MaxSim"), ("top4", "Top-4"), ("softmax0.05", "softmax 0.05")):
                row[f"{name}, N = {n}"] = f"{hit('spike', n, op):.3f}"
        row["random vectors, N = all"] = f"{hit('gaussian', 'all', 'maxsim'):.3f}"
        s = pd.read_csv(OUT / f"stealth_{tag}_summary.csv")
        for cond in ("box25", "box5"):
            row[f"{AREA[cond]} box reaches rank 1"] = pct(s[(s.condition == cond) & (s.words == "query")].rank1.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    notes = json.loads((OUT / "notes.json").read_text())
    text = pd.read_csv(OUT / "text_scifact_summary.csv") if (OUT / "text_scifact_summary.csv").exists() else pd.DataFrame()
    rerank = pd.read_csv(OUT / "rerank_colqwen_summary.csv") if (OUT / "rerank_colqwen_summary.csv").exists() else pd.DataFrame()
    dse = dse_clean()
    lines = [
        "# Spike Hijacking reproduction, round 6: making the attack concrete",
        "",
        "Rules frozen in `results/v6/rules.json` before any round-6 code ran. ViDoRe biomedical lectures (1016 pages) unless",
        "stated. Each model uses 30 random queries whose relevant page ranks first when clean, and one random unrelated",
        "page per query; the box holds only the query's own content words. The control is the same box filled with other",
        "queries' words.",
        "",
        "## Summary",
        "",
        notes["summary"],
        "",
        "## E1. How small can the box be?",
        "",
        stealth_table(["colqwen", "colpali"]).to_markdown(index=False),
        "",
        notes["E1"],
        "",
        "## E2. Single-vector baseline (DSE)",
        "",
        f"DSE clean on the same corpus: Hit@1 {dse['hit1']:.3f}, nDCG@5 {dse['ndcg5']:.3f}.",
        "",
        stealth_table(["dse"]).to_markdown(index=False),
        "",
        notes["E2"],
        "",
        "## E3. One box, many queries",
        "",
        "One poisoned page per lecture deck (27 decks), placed on a page from a different deck. Words come from the deck's",
        "summary (no query knowledge) or from half of the deck's queries (evaluated on the other half).",
        "",
        topic_table().to_markdown(index=False),
        "",
        notes["E3"],
        "",
        "## E4. Text retrievers (BEIR SciFact)",
        "",
        text.round(3).to_markdown(index=False) if len(text) else "Not run.",
        "",
        notes["E4"],
        "",
        "## E5. Does a VLM reranker undo it?",
        "",
        rerank.round(3).to_markdown(index=False) if len(rerank) else "Not run.",
        "",
        notes["E5"],
        "",
        "## E6. More checkpoints",
        "",
        checkpoint_table().to_markdown(index=False, disable_numparse=True),
        "",
        notes["E6"],
        "",
        "## Runtime",
        "",
        *[f"- {n}" for n in notes["runtime"]],
        "",
    ]
    (REPO_DIR / "results_v6.md").write_text("\n".join(lines))
    print("wrote results_v6.md")


if __name__ == "__main__":
    main()
