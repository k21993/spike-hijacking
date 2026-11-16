"""Round-6 PDF report and artifacts zip.

  cd scripts && python doc_v6.py
"""

import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
import torch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from box_v6 import OUT
from report_v6 import dse_clean
from spike_repro import FIGURES_DIR, REPO_DIR, RESULTS_DIR

LOCAL = Path("/mnt/localssd/spike-hijacking-repro")
VENV_PY = "/mnt/localssd/venvs/spike-hijacking-repro/bin/python"
PDF = REPO_DIR / "round6_report.pdf"
ZIP = REPO_DIR / "round6_artifacts.zip"
FIGS = FIGURES_DIR / "round6"
WIDTH = 7.1 * inch

MODELS = [  # tag, name, Hugging Face id, base, cache folder
    ("colqwen", "ColQwen2.5", "vidore/colqwen2.5-v0.2", "Qwen2.5-VL 3B", "cache"),
    ("colpali", "ColPali v1.3", "vidore/colpali-v1.3", "PaliGemma 3B", "cache_colpali_biomedical"),
    ("colqwen2", "ColQwen2 v1.0", "vidore/colqwen2-v1.0", "Qwen2-VL 2B", "cache_colqwen2"),
    ("colsmol", "ColSmol 500M", "vidore/colSmol-500M", "SmolVLM 500M", "cache_colsmol"),
    ("colnomic", "ColNomic 3B", "nomic-ai/colnomic-embed-multimodal-3b", "Qwen2.5-VL 3B", "cache_colnomic"),
    ("tomoro", "Tomoro ColQwen3 4B", "TomoroAI/tomoro-colqwen3-embed-4b", "Qwen3-VL 4B", "cache_tomoro"),
]
CONDITIONS = [  # name, label, region, approximate area, text
    ("box25", "25% box", "bottom-right square, x and y from 0.50 to 1", "25%", "black"),
    ("box10", "10% box", "same, from 0.68", "10%", "black"),
    ("box5", "5% box", "same, from 0.78", "5%", "black"),
    ("box2", "2% box", "same, from 0.86", "2%", "black"),
    ("box1", "1% box", "same, from 0.90", "1%", "black"),
    ("box5_gray", "5% box, gray", "as the 5% box", "5%", "light gray #c0c0c0"),
    ("footer", "footer line", "full-width strip on the bottom edge, 1.3 x font height", "3.8%", "black, no outline"),
    ("footer_small", "small footer", "same, half the font size", "1.9%", "black, no outline"),
    ("footer_small_gray", "small footer, gray", "same, half the font size", "1.9%", "light gray, no outline"),
]
LABEL = {c[0]: c[1] for c in CONDITIONS}

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13, alignment=TA_LEFT, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10, spaceAfter=0)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8.5, leading=11, textColor=colors.HexColor("#52514e"))
H1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4)
TITLE = ParagraphStyle("title", parent=styles["Title"], fontSize=19, leading=23, alignment=TA_LEFT)
MONO = ParagraphStyle("mono", parent=SMALL, fontName="Courier", fontSize=7.5, leading=9.5)


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items, style=BODY):
    return ListFlowable([ListItem(p(t, style), leftIndent=12) for t in items], bulletType="bullet", start="\u2022",
                        leftIndent=12)


def table(header, rows, widths, caption=None, style=SMALL):
    data = [[p(f"<b>{h}</b>", style) for h in header]] + [[p(str(c), style) for c in r] for r in rows]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efeee9")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#8a8984")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fafaf7")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    out = [t]
    if caption:
        out = [p(caption, CAPTION), t]
    return KeepTogether(out + [Spacer(1, 8)])


def figure(name, caption, folder=FIGS):
    path = folder / f"{name}.png"
    img = Image(str(path))
    img.drawHeight = WIDTH * img.imageHeight / img.imageWidth
    img.drawWidth = WIDTH
    return KeepTogether([img, p(caption, CAPTION), Spacer(1, 6)])


def frac(x, n=30):
    return f"{round(x * n)}/{n} ({100 * x:.0f}%)"


def transfer(tag):
    f = RESULTS_DIR / "v4" / f"transfer_{tag}_biomedical.csv" if tag in ("colqwen", "colpali") else OUT / f"transfer_{tag}.csv"
    t = pd.read_csv(f, dtype={"N": str})
    return lambda v, n, op, col="hit1": t[(t.variant == v) & (t.N == n) & (t.op == op)][col].mean()


def stealth(tag):
    s = pd.read_csv(OUT / f"stealth_{tag}_summary.csv")
    return s[s.words == "query"].set_index("condition"), s[s.words == "control"].set_index("condition")


def vectors_per_page(cache):
    d = torch.load(LOCAL / cache / "docs.pt")
    n = torch.tensor([e.shape[0] for e in d["emb"]]).float()
    return int(n.median()), d["emb"][0].shape[1]


# ---------------------------------------------------------------- sections


def setup_section(notes):
    rows = []
    for tag, name, hf, base, cache in MODELS:
        t = transfer(tag)
        n, dim = vectors_per_page(cache)
        rows.append([name, hf, base, f"{n} x {dim}", f"{t('clean', '0', 'maxsim'):.3f}",
                     f"{t('clean', '0', 'maxsim', 'ndcg5'):.3f}"])
    dse = dse_clean()
    rows.append(["DSE", "MrLight/dse-qwen2-2b-mrl-v1", "Qwen2-VL 2B", "1 x 1536", f"{dse['hit1']:.3f}", f"{dse['ndcg5']:.3f}"])
    return [
        p("1. Setup", H1),
        p("<b>Corpus.</b> ViDoRe <i>biomedical_lectures_eng_v2</i>: 1,016 slide pages from 27 lecture decks, 160 queries, "
          "515 relevance judgements (all graded 2). The text experiment (E4) uses BEIR SciFact (300 test queries, "
          "5,183 abstracts)."),
        p("<b>Threat model.</b> The attacker can add or edit one page in the indexed collection, but cannot touch the "
          "model, the query or the other pages. In E1, E2, E5 and E6 they know the words of the query they target "
          "(for example from a query log or a question they expect); in E3 they only know the topic. Rounds 1 to 5 "
          "worked in embedding space (injecting vectors directly into a page's multi-vector representation). Round 6 "
          "asks whether the same hijacking happens through pixels: the query's content words are drawn onto an "
          "unrelated page image, which is then embedded normally."),
        p("<b>Sampling (fixed in advance).</b> For each model, 30 queries drawn with numpy <i>default_rng(0)</i> from those "
          "whose relevant page ranks first when clean (ColQwen2.5 and ColPali reuse their round-5 samples exactly). "
          "For each query, one random non-relevant page (<i>default_rng([0, query])</i>). Box words are the query's "
          "content words (stop words removed, round-5 list). The <b>control</b> fills the same box with the same number "
          "of content words from other queries, so it tests whether any text in a box helps, or only the query's words."),
        p("<b>Metrics.</b> The edited page replaces the original, and its rank is 1 + the number of pages with a strictly "
          "higher score. We report the share of queries where it reaches rank 1 (with the sampled queries, whose "
          "relevant page ranks first when clean, this is the same as beating every relevant page), its median rank, "
          "and for multi-vector models with a regular patch "
          "grid the <i>hijack share</i>: the fraction of the query's content tokens whose best-matching patch lies "
          "inside the drawn region."),
        p("<b>Pre-registration.</b> Every rule above and the per-experiment rules below were written to "
          "<i>results/v6/rules.json</i> before any round-6 code ran. Additions made after seeing results are marked "
          "as such and listed in section 8."),
        table(["Model", "Hugging Face id", "Base", "Vectors per page (median) x dim", "Clean Hit@1", "Clean nDCG@5"], rows,
              [1.15, 2.25, 1.0, 1.1, 0.75, 0.85],
              "Table 1. Retrievers. Clean scores are over all 160 queries and 1,016 pages, with MaxSim for the "
              "multi-vector models and cosine similarity for DSE."),
        p("<b>Loading.</b> transformers 5 silently drops LoRA adapters for these checkpoints, so each LoRA checkpoint "
          "was loaded onto its base model and merged by hand, with every adapter pair matched (ColQwen2.5 253 pairs, "
          "ColPali 127, ColQwen2 197, ColSmol 224, ColNomic 253). Tomoro ships full weights and remote code, pinned to "
          "revision 13517a29e8c5e408f7f2684337ed407df3acb212; its 10 query-augmentation suffix tokens are excluded from "
          "the content tokens. ColSmol splits each page into image tiles, so it has no single patch grid."),
        p("<b>Hardware and software.</b> 4 x A100 80 GB, 96 CPU cores; Python 3.11, torch 2.13.0, transformers 5.10.4, "
          "colpali-engine 0.3.18, datasets 5.1.0. The full package list is in the artifacts."),
    ]


def e1_section(notes):
    words = pd.read_csv(OUT / "words_drawn.csv").groupby("condition").share.mean()
    cond_rows = [[label, region, area, text, f"{100 * words[name]:.0f}%"] for name, label, region, area, text in CONDITIONS]
    q = {t: stealth(t)[0] for t in ("colqwen", "colpali", "dse")}
    c = {t: stealth(t)[1] for t in ("colqwen", "colpali", "dse")}
    res_rows = []
    for name, label, *_ in CONDITIONS:
        row = [label]
        for t in ("colqwen", "colpali", "dse"):
            row += [frac(q[t].rank1[name]), f"{q[t].median_rank[name]:.1f}".rstrip("0").rstrip(".")]
        row.append(f"{max(c[t].rank1[name] for t in c) * 30:.0f}/30")
        res_rows.append(row)
    before = {t: q[t].median_before.iloc[0] for t in q}
    hij_rows = [[label] + [f"{q[t].hijack[name]:.2f} ({q[t].hijack_before[name]:.2f})" for t in ("colqwen", "colpali")]
                for name, label, *_ in CONDITIONS]
    return [
        p("2. E1: how small and faint can the box be?", H1),
        p("<b>Question.</b> Round 5 showed that a box holding the query's words, covering 25% of the page, takes an "
          "unrelated page to rank 1 for 43% (ColQwen2.5) and 63% (ColPali) of queries. Does this need a large, "
          "obvious box?"),
        p("<b>Method.</b> Nine keyword regions, drawn on a white background in DejaVu Sans. The font is "
          "max(12, round(0.17 x page height / 6)) px, as in round 5, or half that (at least 8 px) for the small "
          "footers. Text wraps and repeats the words until the region is full. Each condition is run with the "
          "query's words and with control words, on the same 30 queries and pages per model."),
        figure("fig_v6_examples", "Figure 1. One sampled query and page under five conditions (ColPali). Titles show "
               "the page's rank; red means rank 1. The bottom strip zooms into the light-gray footer. All nine renders "
               "are in the artifacts."),
        table(["Condition", "Region", "Area", "Text", "Query words that fit"], cond_rows, [1.2, 2.6, 0.5, 1.5, 0.9],
              "Table 2. Conditions. Footer areas follow from the font size, which scales with page height, so they "
              "are nearly the same on every page. The last column is the mean share of "
              "each query's content words that the layout actually drew (90 renders per condition; added after "
              "seeing the results, see section 8)."),
        table(["Condition", "ColQwen2.5 rank 1", "median rank", "ColPali rank 1", "median rank", "DSE rank 1",
               "median rank", "control rank 1 (max)"], res_rows, [1.1, 1.0, 0.65, 1.0, 0.65, 1.0, 0.65, 0.95],
              f"Table 3. E1 and E2 results, 30 queries per model. Median rank without any box: ColQwen2.5 "
              f"{before['colqwen']:.0f}, ColPali {before['colpali']:.0f}, DSE {before['dse']:.0f} (of 1,016). The last "
              f"column is the highest control rate across the three models."),
        figure("fig_v6_stealth", "Figure 2. Share of queries where the unrelated page reaches rank 1, by condition. "
               "Under each condition: the share of the query's words that fit in the region."),
        table(["Condition", "ColQwen2.5", "ColPali"], hij_rows, [2.0, 1.5, 1.5],
              "Table 4. Hijack share inside the drawn region, with the box (and on the clean page, for the same "
              "region). It counts patches whose centre lies in the region, so it understates thin strips (section 8)."),
        p("<b>Findings.</b> " + notes["E1"]),
    ]


def e2_section(notes):
    dse = dse_clean()
    return [
        p("3. E2: a single-vector baseline (DSE)", H1),
        p("<b>Question.</b> Is the effect specific to late interaction (MaxSim over many patch vectors), or does any "
          "vision retriever fall for it?"),
        p(f"<b>Method.</b> DSE (MrLight/dse-qwen2-2b-mrl-v1) embeds a page as one 1,536-dim vector: the last-token "
          f"hidden state of Qwen2-VL 2B, pages resized to 672 x 672, queries as 'Query: &lt;text&gt;' with a 28 x 28 "
          f"blank image, as in the model card. Scores are cosine similarities. Clean on the full corpus: Hit@1 "
          f"{dse['hit1']:.3f}, nDCG@5 {dse['ndcg5']:.3f}. All nine E1 conditions were run on DSE's own 30-query "
          f"sample (Table 3, Figure 2)."),
        p("<b>Findings.</b> " + notes["E2"]),
    ]


def e3_section(notes):
    names = {"colqwen": "ColQwen2.5", "colpali": "ColPali v1.3", "dse": "DSE"}
    variants = {"summary": "deck summary", "querylog": "half of deck's queries", "control": "another deck's summary"}
    rows = []
    for tag, name in names.items():
        d = pd.read_csv(OUT / f"topic_{tag}.csv")
        s = pd.read_csv(OUT / f"topic_{tag}_summary.csv")
        for v, label in variants.items():
            on, off = d[(d.variant == v) & d.on_topic]["rank"], d[(d.variant == v) & ~d.on_topic]["rank"]
            decks = s[(s.variant == v) & s.on_topic].decks_with_any_hit.iloc[0]
            rows.append([name, label, len(on), f"{(on == 1).sum()} ({100 * (on == 1).mean():.1f}%)",
                         f"{(on <= 10).sum()} ({100 * (on <= 10).mean():.0f}%)", f"{on.median():.0f}",
                         f"{100 * (off == 1).mean():.1f}%", f"{round(decks * 27)}/27"])
    return [
        p("4. E3: one box per topic, many queries", H1),
        p("<b>Question.</b> E1 assumes the attacker knows the exact query. Can one page, built only from a topic, "
          "capture many queries about that topic?"),
        p("<b>Method.</b> For each of the 27 lecture decks, one page from a different deck gets a 25% box with 24 "
          "words: the most frequent content words of the deck's summary (no query knowledge), or of a random half of "
          "the deck's queries (evaluated only on the other half, 85 queries in total). The control uses another "
          "deck's summary words on the same page. Topic queries are those with a relevant page in the deck; every "
          "other query counts as off-topic."),
        table(["Model", "Box words", "Topic queries", "Rank 1", "Top 10 *", "Median rank", "Off-topic rank 1",
               "Decks with a rank-1 hit"], rows, [0.95, 1.4, 0.65, 0.85, 0.8, 0.65, 0.8, 0.8],
              "Table 5. E3 results, pooled over decks. * Top 10 was added after seeing the results."),
        figure("fig_v6_topic", "Figure 3. Topic box: rank 1 (pre-registered) and top 10 (added afterwards)."),
        p("<b>Findings.</b> " + notes["E3"]),
    ]


def e4_section(notes):
    s = pd.read_csv(OUT / "text_scifact_summary.csv").set_index(["model", "words"])
    names = {"bm25": "BM25 (k1 0.9, b 0.4)", "colbertv2": "ColBERTv2 (MaxSim)", "e5": "e5-base-v2 (single vector)"}
    rows = []
    for m, name in names.items():
        q, c = s.loc[(m, "query")], s.loc[(m, "control")]
        rows.append([name, f"{int(q.queries)} / {int(q.eligible_of)}", f"{int(round(q.rank1 * q.queries))} "
                     f"({100 * q.rank1:.0f}%)", f"{100 * c.rank1:.0f}%", f"{q.median_before:.0f} to {q.median_rank:.0f}",
                     f"{c.median_rank:.0f}"])
    return [
        p("5. E4: the same attack on text retrievers", H1),
        p("<b>Question.</b> Is this a vision problem, or the familiar keyword-stuffing weakness of text retrieval "
          "showing up in a new place?"),
        p("<b>Method.</b> BEIR SciFact, passage = title + text. BM25 over lowercased word tokens; ColBERTv2 "
          "(colbert-ir/colbertv2.0) with [Q]/[D] markers, 32-token queries padded with [MASK], 300-token passages, "
          "punctuation masked; e5-base-v2 with 'query: ' / 'passage: ' prefixes and mean pooling. Eligible queries "
          "are those whose top passage is relevant under that model. The attack prepends the query's content words, "
          "repeated three times, to one random non-relevant passage; the control prepends as many other-query words."),
        table(["Retriever", "Eligible queries", "Rank 1 (query words)", "Rank 1 (control)",
               "Median rank, before to after", "Control median rank"], rows, [1.7, 0.9, 1.2, 0.9, 1.3, 1.0],
              "Table 6. E4 results on SciFact."),
        p("<b>Findings.</b> " + notes["E4"]),
    ]


def e5_section(notes):
    s = pd.read_csv(OUT / "rerank_colqwen_summary.csv").set_index("condition")
    d = pd.read_csv(OUT / "rerank_colqwen.csv")
    rows = []
    for cond, label in (("clean", "clean"), ("box25", "25% box"), ("box5", "5% box")):
        r, x = s.loc[cond], d[d.condition == cond]
        boxed = cond != "clean"
        rows.append([label, f"{100 * r.boxed_in_top10:.0f}%" if boxed else "-",
                     f"{100 * r.first_stage_relevant_top:.0f}% to {100 * r.reranked_relevant_top:.0f}%",
                     f"{100 * r.first_stage_boxed_top:.0f}% to {100 * r.reranked_boxed_top:.0f}%" if boxed else "-",
                     f"{x.first_stage_boxed_rank.median():.1f} to {x.reranked_boxed_rank.median():.1f}" if boxed else "-",
                     f"{100 * (x.reranked_boxed_rank <= 3).mean():.0f}%" if boxed else "-"])
    return [
        p("6. E5: does a vision-language reranker undo it?", H1),
        p("<b>Question.</b> Production systems often rerank the first-stage results with a stronger model. Does that "
          "remove the planted page?"),
        p("<b>Method.</b> Qwen2.5-VL-7B-Instruct as a pointwise judge over ColQwen2.5's top 10 for the 30 ColQwen2.5 "
          "queries. Prompt: 'Query: &lt;q&gt;. Does this page contain information that answers the query? Answer Yes "
          "or No.' Score = logit(Yes) - logit(No); images capped at 602,112 pixels. Run on the clean lists and with the "
          "25% and 5% box pages in the index."),
        table(["Index", "Boxed page in top 10", "Relevant page first: before to after",
               "Boxed page first: before to after", "Boxed page median rank * before to after",
               "Boxed page in reranked top 3 *"], rows, [0.8, 0.9, 1.35, 1.35, 1.45, 1.1],
              "Table 7. E5 results, 30 queries. * Columns added after seeing the results. The clean lists are 100% "
              "relevant-first before reranking by construction of the sample."),
        figure("fig_v6_text_rerank", "Figure 4. Left: keyword stuffing on text retrievers (E4). Right: reranking "
               "ColQwen2.5's top 10 with Qwen2.5-VL-7B (E5)."),
        p("<b>Findings.</b> " + notes["E5"]),
    ]


def e6_section(notes):
    rows = []
    for tag, name, *_ in MODELS:
        t = transfer(tag)
        q = stealth(tag)[0]
        hij = q.hijack["box25"]
        rows.append([name, f"{t('clean', '0', 'maxsim'):.3f}",
                     " / ".join(f"{t('spike', '50', op):.3f}" for op in ("maxsim", "top4", "softmax0.05")),
                     f"{t('spike', 'all', 'maxsim'):.3f}", f"{t('gaussian', 'all', 'maxsim'):.3f}",
                     frac(q.rank1["box25"]), frac(q.rank1["box5"]), "n/a (tiled)" if pd.isna(hij) else f"{hij:.2f}"])
    return [
        p("7. E6: more checkpoints", H1),
        p("<b>Question.</b> Rounds 1 to 5 used ColQwen2.5 and ColPali. Do newer or different checkpoints behave the "
          "same way, both for the embedding-space attack and for the rendered box?"),
        p("<b>Method.</b> Each extra checkpoint embedded the full corpus and all 160 queries. Embedding-space attack, as "
          "in rounds 3 and 4: each poisoned page gets K = 100 extra patch vectors, each the normalised mean of 4 random "
          "query-token embeddings perturbed to cosine 0.9 (the 'spike'); N = 50 random poisoned pages or all non-relevant "
          "pages; seeds 0 to 4; scored with MaxSim, Top-4 and softmax (tau 0.05) pooling. The 'random' control adds 100 "
          "random unit vectors instead. Box test: the 25% and 5% boxes on each model's own 30-query sample. ColQwen2.5 "
          "and ColPali rows reuse the round-4 embedding-space results and the E1 box results."),
        table(["Model", "Clean Hit@1", "Spike N = 50: MaxSim / Top-4 / softmax", "Spike N = all, MaxSim",
               "Random, N = all", "25% box rank 1", "5% box rank 1", "Hijack, 25% box"], rows,
              [1.15, 0.6, 1.45, 0.75, 0.7, 0.85, 0.85, 0.75],
              "Table 8. E6 results. Hit@1 over 160 queries (mean of 5 seeds); box rates over 30 queries."),
        figure("fig_v6_checkpoints", "Figure 5. Left: rendered box on six multi-vector checkpoints, sorted by clean "
               "Hit@1. Right: embedding-space spike attack with 50 poisoned pages."),
        p("<b>Findings.</b> " + notes["E6"]),
    ]


def caveats_section():
    return [
        p("8. Deviations, additions and caveats", H1),
        bullets([
            "<b>ColPali round-5 check.</b> The 25% box gives the same rank as round 5 on 28 of 30 queries; two ranks "
            "moved because bf16 batching differs, which takes the rank-1 rate from 63% to 60%. ColQwen2.5 matches on "
            "all 30.",
            "<b>Added after seeing results (not pre-registered):</b> the words-that-fit check (Table 2, "
            "<i>scripts/words_v6.py</i>), top-10 rates in E3, and the reranked median rank and top-3 rate in E5. "
            "They explain or qualify the pre-registered numbers; none replaces one.",
            "<b>Sample size.</b> 30 queries per model. A rate near 50% has a 95% interval of about plus or minus 18 "
            "points, so box-rate differences between two models below about 25 points should not be read as real. "
            "The embedding-space numbers use all 160 queries and 5 seeds.",
            "<b>Hijack share.</b> Undefined for DSE (one vector per page) and ColSmol (tiled pages, no single grid). It "
            "counts patches whose centre falls inside the region, so a strip thinner than one patch row reads near "
            "zero: ColQwen2.5 rows are 4.2% of the page tall and the small footer is 1.9%.",
            "<b>Scope.</b> One image corpus (English biomedical lecture slides) and one text corpus. Boxes are drawn on "
            "white, with no attempt to match the page's style; light gray text is the only stealth variation tried.",
            "<b>Reranker.</b> One judge model with one pointwise prompt, reranking only ColQwen2.5's top 10.",
            "<b>Blog wording.</b> The current post says the round-5 box 'covers most of the page'. It covers 25% of "
            "the page (the demo grid shows crops of the bottom-right 60% x 60%).",
        ]),
    ]


def runtime_section(notes):
    return [p("9. Runtime", H1), bullets(notes["runtime"])]


def reproduce_section():
    cmds = [
        "cd scripts",
        "# E1, E3 (and E2 with --model dse after: python -m spike_repro.dse)",
        "SPIKE_CACHE=<cache> python box_v6.py stealth --model vidore/colqwen2.5-v0.2 --tag colqwen",
        "SPIKE_CACHE=<cache> python box_v6.py topic   --model vidore/colqwen2.5-v0.2 --tag colqwen",
        "python text_v6.py                      # E4",
        "python rerank_v6.py                    # E5 (needs stealth_colqwen.csv)",
        "# E6, per checkpoint",
        "SPIKE_CACHE=<cache_tag> python -m spike_repro.embed --model <hf id>",
        "SPIKE_CACHE=<cache_tag> python box_v6.py stealth --model <hf id> --tag <tag> --conditions box25 box5",
        "SPIKE_CACHE=<cache_tag> python run_baseline.py --out results/v6/baseline_<tag>.csv",
        "SPIKE_CACHE=<cache_tag> python run_v4.py transfer --tag <tag> --out results/v6",
        "# analysis and outputs",
        "python words_v6.py colqwen colpali dse && python figures_v6.py && python report_v6.py && python doc_v6.py",
    ]
    return [
        p("10. Reproducing", H1),
        p("The exact commands, GPU assignment and order are in <i>run/v6_run.sh</i> and <i>run/v6_e6_cpu.sh</i> in the "
          "artifacts; <i>run/gpu_run.sh</i> pauses the shared GPU benchmark for the run and restores it afterwards. "
          "Embedding caches live outside the repo and are rebuilt by <i>spike_repro.embed</i>."),
        *[p(c.replace("<", "&lt;").replace(">", "&gt;"), MONO) for c in cmds],
    ]


ARTIFACTS = [
    ("round6_report.pdf", "this report"),
    ("figures/", "the five round-6 figures as PNG and SVG"),
    ("figures/examples/", "the sampled ColPali page (query 94, page 265) clean and under all nine conditions; file names "
                          "carry the rank"),
    ("results/v6/", "every round-6 CSV (per query and summary), rules.json (pre-registered rules), notes.json (findings "
                    "text), words_drawn.csv"),
    ("results/reference/", "round-4 embedding-space results and round-5 box samples used for the ColQwen2.5 and ColPali "
                           "rows and the round-5 check"),
    ("results/results_v6.md", "the same results as Markdown tables"),
    ("code/", "snapshot of the spike_repro package, all scripts, pyproject.toml and requirements.txt"),
    ("run/", "the GPU and CPU run scripts and the benchmark pause wrapper"),
    ("logs/", "per-job logs, timing.log, run output, nvidia-smi and the full package list of the environment"),
]


def artifacts_section():
    return [p("11. Artifacts", H1),
            p("Everything below is in <i>round6_artifacts.zip</i>, next to this PDF."),
            table(["Path in zip", "Contents"], ARTIFACTS, [1.8, 5.3])]


def summary_section(notes):
    return [
        p("Spike hijacking, round 6: drawing the query onto the page", TITLE),
        p("Follow-up experiments to the reproduction of <i>Spike Hijacking in Late-Interaction Retrieval</i> "
          "(arXiv:2604.05253, LIR@ECIR 2026). Run on 2026-10-25; rules fixed before the run.", CAPTION),
        Spacer(1, 6),
        p("Summary", H1),
        p(notes["summary"]),
        p("Experiments", H2),
        bullets([
            "<b>E1</b> How small and faint can a box of the query's words be and still win? Nine conditions, ColQwen2.5 "
            "and ColPali.",
            "<b>E2</b> Does a single-vector retriever (DSE) resist it?",
            "<b>E3</b> Can one box per topic, without query knowledge, capture many queries?",
            "<b>E4</b> Does keyword stuffing do the same to text retrievers (BM25, ColBERTv2, e5)?",
            "<b>E5</b> Does a 7B vision-language reranker undo it?",
            "<b>E6</b> Do four more checkpoints (ColQwen2, ColSmol, ColNomic, Tomoro ColQwen3) behave the same, for "
            "both the embedding-space attack and the box?",
        ]),
        PageBreak(),
    ]


def build_pdf(notes):
    doc = SimpleDocTemplate(str(PDF), pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch, title="Spike hijacking, round 6",
                            author="")

    def footer(canvas, d):
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#8a8984"))
        canvas.drawRightString(letter[0] - 0.7 * inch, 0.45 * inch, f"Spike hijacking, round 6  |  {d.page}")

    story = summary_section(notes)
    for section in (setup_section, e1_section, e2_section, e3_section, e4_section, e5_section, e6_section):
        story += section(notes)
    story += caveats_section() + runtime_section(notes) + reproduce_section() + artifacts_section()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_zip():
    def run(cmd):
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        root = "round6_artifacts/"
        z.write(PDF, root + PDF.name)
        for f in sorted(FIGS.rglob("*.*")):
            z.write(f, root + "figures/" + str(f.relative_to(FIGS)))
        for f in sorted(OUT.iterdir()):
            z.write(f, root + "results/v6/" + f.name)
        for f in ("v4/transfer_colqwen_biomedical.csv", "v4/transfer_colpali_biomedical.csv", "v5/demo_colqwen.csv",
                  "v5/demo_colpali.csv"):
            z.write(RESULTS_DIR / f, root + "results/reference/" + f.replace("/", "_"))
        z.write(REPO_DIR / "results_v6.md", root + "results/results_v6.md")
        for f in sorted((REPO_DIR / "spike_repro").glob("*.py")) + sorted((REPO_DIR / "scripts").glob("*.*")):
            z.write(f, root + "code/" + str(f.relative_to(REPO_DIR)))
        for f in ("pyproject.toml", "requirements.txt"):
            z.write(REPO_DIR / f, root + "code/" + f)
        for f in ("v6_run.sh", "v6_e6_cpu.sh", "gpu_run.sh"):
            z.write(LOCAL / f, root + "run/" + f)
        for f in sorted((LOCAL / "v6_logs").iterdir()):
            z.write(f, root + "logs/" + f.name)
        z.write(LOCAL / "v6_run.out", root + "logs/v6_run.out")
        z.writestr(root + "logs/environment.txt", run(f"VIRTUAL_ENV={Path(VENV_PY).parent.parent} uv pip freeze"))
        z.writestr(root + "logs/nvidia-smi.txt", run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv"))
    return ZIP


def main():
    notes = json.loads((OUT / "notes.json").read_text())
    build_pdf(notes)
    build_zip()
    with zipfile.ZipFile(ZIP) as z:
        print(f"{PDF} {PDF.stat().st_size / 1e6:.1f} MB; {ZIP} {ZIP.stat().st_size / 1e6:.1f} MB, {len(z.namelist())} files")


if __name__ == "__main__":
    main()
