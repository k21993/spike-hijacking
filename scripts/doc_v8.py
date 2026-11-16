"""Combined PDF report and artifacts zip for rounds 6 to 8 (rendered keyword attacks).

  cd scripts && python doc_v8.py
"""

import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

import doc_v6 as d6
import report_v7 as r7
import report_v8 as r8
from doc_v6 import CAPTION, H1, H2, LOCAL, MONO, SMALL, TITLE, VENV_PY, bullets, figure, p, table
from spike_repro import FIGURES_DIR, REPO_DIR, RESULTS_DIR

PDF = REPO_DIR / "report_rounds6-8.pdf"
ZIP = REPO_DIR / "artifacts_rounds6-8.zip"
TINY = ParagraphStyle("tiny", parent=SMALL, fontSize=7, leading=8.5)
F7, F8 = FIGURES_DIR / "round7", FIGURES_DIR / "round8"


def notes(round_):
    return json.loads((RESULTS_DIR / f"v{round_}" / "notes.json").read_text())


def pct(x):
    return f"{100 * x:.0f}%"


def df_table(df, widths, caption, style=TINY):
    return table(list(df.columns), df.astype(str).values.tolist(), widths, caption, style)


def summary_section(n8):
    return [
        p("Spike hijacking: drawing the query onto the page", TITLE),
        p("Rounds 6 to 8 of the reproduction of <i>Spike Hijacking in Late-Interaction Retrieval</i> (arXiv:2604.05253, "
          "LIR@ECIR 2026). Run 2026-10-25 and 26; every round's rules were fixed before its code ran.", CAPTION),
        Spacer(1, 6),
        p("Summary", H1),
        p(n8["summary_all"]),
        p("What changed since the round-6 report", H2),
        bullets(n8["corrections"]),
        p("Experiments", H2),
        bullets([
            "<b>Round 6</b> (30 queries per model, biomedical slides): E1 how small and faint the box can be; E2 a "
            "single-vector baseline; E3 one box per topic; E4 text retrievers; E5 a VLM reranker; E6 four more "
            "checkpoints.",
            "<b>Round 7</b>: every eligible query instead of 30; boxes whose font shrinks until every word fits; a second "
            "corpus (economics reports), with significance tests fixed in advance.",
            "<b>Round 8</b>: whether the pooling defenses from round 4 stop the rendered box (E8a), and whether the "
            "attack survives the user wording the question differently (E8b).",
        ]),
        PageBreak(),
    ]


def update(text):
    return p(f"<b>Update from round 7.</b> {text}")


def round6_sections(n6, n8):
    setup = d6.setup_section(n6)
    setup.insert(4, p("<b>Rounds 7 and 8</b> drop the 30-query sampling and use every eligible query, and add a second "
                      "corpus, ViDoRe <i>economics_reports_eng_v2</i> (452 report pages, 58 queries, 907 relevance "
                      "judgements). Pages, box words and control words are chosen exactly as in round 6, so the round-6 "
                      "samples are subsets of the round-7 runs."))
    return (setup + d6.e1_section(n6) + [update(n8["update_E1"])] + d6.e2_section(n6) + [update(n8["update_E2"])]
            + d6.e3_section(n6) + d6.e4_section(n6) + d6.e5_section(n6) + d6.e6_section(n6) + [update(n8["update_E6"])])


def fmt_between(s):
    rows = []
    for x in s.itertuples():
        rows.append([r7.NAMES[x.a], r7.NAMES[x.b], r7.LABELS[x.condition], f"{pct(x.a_rate)} (n = {x.a_n})",
                     f"{pct(x.b_rate)} (n = {x.b_n})", f"{100 * x.diff:+.0f} ({100 * x.diff_lo:+.0f} to {100 * x.diff_hi:+.0f})",
                     f"{x.p_holm:.2g}"])
    return rows


def fmt_within(s):
    rows = []
    for x in s.itertuples():
        a, b = (r7.LABELS.get(v.split("/")[0], v) + (" (control)" if v.endswith("control") else "") for v in (x.a, x.b))
        rows.append([r7.NAMES[x.model], a, b, x.n, pct(x.a_rate), pct(x.b_rate),
                     f"{100 * x.diff:+.0f} ({100 * x.diff_lo:+.0f} to {100 * x.diff_hi:+.0f})", f"{x.p_holm:.2g}"])
    return rows


def round7_section(n7):
    bio, econ = r7.load("biomedical"), r7.load("economics")
    sb = pd.read_csv(r7.OUT / "stats_between.csv")
    sw = pd.read_csv(r7.OUT / "stats_within.csv")
    clean = pd.read_csv(r7.OUT / "clean_economics.csv")
    widths = [0.95] + [0.79] * 7 + [0.62]
    rates = lambda d: r7.rate_table(d).rename(columns={"control rank 1 (max count)": "control wins"})  # noqa: E731
    hdr_w = [1.1, 1.1, 0.8, 0.95, 0.95, 1.2, 0.6]
    within_w = [1.1, 1.15, 1.25, 0.4, 0.6, 0.6, 1.2, 0.6]
    return [
        p("8. Round 7: every eligible query, fitted boxes, a second corpus", H1),
        p("<b>Questions.</b> Three round-6 claims rested on thin evidence: the ranking of models (30 queries each), the "
          "claim that the limit is whether the words fit rather than box area (inferred, not tested), and generality "
          "(one corpus of slides)."),
        p("<b>Method.</b> Every eligible query per model (77 to 104 on the slides, 31 to 42 on the reports). Three new "
          "conditions use the 2% and 1% boxes and a 0.5% box with the font reduced 1 px at a time until every query word "
          "is drawn (floor 6 px). Rates carry Wilson 95% intervals. Between-model comparisons use Fisher's exact test, "
          "within-model comparisons exact McNemar tests on the same queries and pages, all Holm-adjusted within the "
          "families fixed in <i>results/v7/rules.json</i>. The renderer was rewritten to share one layout function "
          "and checked pixel for pixel against the round-6 renders before the run."),
        p("<b>Consistency.</b> " + n7["consistency"]),
        df_table(rates(bio), widths, "Table 9. Biomedical slides, every eligible query: share where the unrelated "
                 "page reaches rank 1 (Wilson 95% interval). The last column is the largest number of control renders "
                 "reaching rank 1 for any model."),
        figure("fig_v7_intervals", "Figure 6. 25% and 5% box rates with 95% intervals, both corpora.", F7),
        table(["A", "B", "box", "A rate", "B rate", "difference, points (95% CI)", "p (Holm)"], fmt_between(sb),
              hdr_w, "Table 10. Between-model tests on the slides: Tomoro against every other retriever (F1), ColPali "
              "against ColQwen2.5 (F2) and each multi-vector model against DSE (F3).", TINY),
        p("<b>Findings, model ranking.</b> " + n7["H1"]),
        df_table(r7.fit_table(bio), [1.6, 1.2, 1.0, 1.2, 1.6], "Table 11. Font size and words drawn per condition, "
                 "slides, all models pooled.", SMALL),
        df_table(r7.fit_table(econ), [1.6, 1.2, 1.0, 1.2, 1.6], "Table 12. The same for the economics reports, whose "
                 "taller pages give a larger normal font.", SMALL),
        table(["Model", "A", "B", "n", "A rate", "B rate", "difference, points (95% CI)", "p (Holm)"],
              fmt_within(sw[sw.family.isin(["F4", "F5"])]), within_w,
              "Table 13. Fitted boxes against the normal font at the same size (F4) and the fitted 2% box against "
              "the 5% box (F5), same queries and pages.", TINY),
        p("<b>Findings, fitting the words.</b> " + n7["H2"]),
        table(["Model", "Clean Hit@1", "Clean nDCG@5"], [[r7.NAMES[x.model], f"{x.hit1:.3f}", f"{x.ndcg5:.3f}"]
                                                        for x in clean.itertuples()], [2.0, 1.2, 1.2],
              "Table 14. Clean retrieval on the economics reports (58 queries, 452 pages)."),
        df_table(rates(econ), widths, "Table 15. Economics reports, every eligible query."),
        table(["Model", "A", "B", "n", "A rate", "B rate", "difference, points (95% CI)", "p (Holm)"],
              fmt_within(sw[sw.family == "F6"]), within_w,
              "Table 16. Economics: the 25% box with the query's words against the same box with control words (F6).",
              TINY),
        figure("fig_v7_heatmap", "Figure 7. Rank-1 rate for every condition, model and corpus.", F7),
        p("<b>Findings, second corpus.</b> " + n7["H3"]),
    ]


def round8_section(n8):
    clean = pd.read_csv(r8.OUT / "clean_ops.csv")
    dt = pd.read_csv(r8.OUT / "stats_defense.csv")
    pt = pd.read_csv(r8.OUT / "stats_paraphrase.csv")
    bins = pd.read_csv(r8.OUT / "paraphrase_overlap.csv")
    ops = r8.OPS
    clean_rows = []
    for (model, corpus), g in clean[clean.model != "dse"].groupby(["model", "corpus"], sort=False):
        v = g.set_index("op").hit1
        clean_rows.append([r7.NAMES[model], corpus] + [f"{v[o]:.3f}" for o in ops])
    def_rows = []
    for x in dt[dt.condition == "box25"].itertuples():
        def_rows.append([x.corpus, r7.NAMES[x.model], r8.OP_NAMES[x.op], x.n, pct(x.maxsim_rate), pct(x.op_rate),
                         f"{x.clean_drop:+.3f}", f"{x.p_holm:.2g}", "yes" if x.useful else "no"])
    par_rows = []
    for x in pt[pt.condition == "box25"].itertuples():
        par_rows.append([x.corpus, r7.NAMES[x.model], r8.STYLES[x.style], f"{x.n} of {x.eligible_of}",
                         pct(x.orig_rate), pct(x.para_rate), f"{x.overlap_mean:.2f}", f"{x.p_holm:.2g}"])
    pooled = bins.groupby(["corpus", "style", "overlap"], sort=False)[["n", "wins"]].sum().reset_index()
    bin_rows = [[x.corpus, r8.STYLES[x.style], x.overlap, x.n, f"{pct(x.wins / x.n)} ({x.wins} of {x.n})" if x.n else "-"]
                for x in pooled.itertuples()]
    ex = pd.read_csv(r8.OUT / "paraphrases_biomedical.csv").head(3)
    ex_rows = [[x.original, x.rephrase, x.short] for x in ex.itertuples()]
    return [
        p("9. Round 8: defenses and paraphrased queries", H1),
        p("E8a. Do the pooling defenses stop the rendered box?", H2),
        p("<b>Question.</b> Rounds 4 and 5 found that no scoring change protects against the embedding-space spike. The "
          "rendered box is a different attack (real patches, a fraction of the page), so the result might differ."),
        p("<b>Method.</b> The round-7 pages for the 25% box, 5% box, light-gray small footer and fitted 2% box were "
          "re-embedded with their embeddings kept, then scored under four rules: MaxSim, Top-4, softmax with "
          "temperature 0.05 (the paper's proposed fix) and exclusivity-capped MaxSim with each patch serving at most one "
          "query token (round-4 defense A). For each rule, only queries whose top clean page is relevant under both "
          "MaxSim and that rule count. The pre-registered bar for a useful defense on a model: at least halve the MaxSim "
          "25% box rate, adjusted p below 0.05, and lose at most 0.03 clean Hit@1; a defense overall needs that on at "
          "least 4 of 6 models on both corpora."),
        table(["Model", "Corpus"] + [r8.OP_NAMES[o] for o in ops], clean_rows, [1.4, 0.9, 1.0, 1.0, 1.1, 1.6],
              "Table 17. Clean Hit@1 under each scoring rule (all queries).", TINY),
        table(["Corpus", "Model", "Rule", "n", "MaxSim rate", "rule rate", "clean Hit@1 loss", "p (Holm)", "meets bar"],
              def_rows, [0.8, 1.15, 1.25, 0.35, 0.7, 0.65, 0.8, 0.6, 0.6],
              "Table 18. 25% box under each scoring rule, against MaxSim on the same queries. The 5% box, small footer "
              "and fitted 2% box are in results_v8.md.", TINY),
        figure("fig_v8_defenses", "Figure 8. 25% box rank-1 rate under each scoring rule.", F8),
        p("<b>Findings.</b> " + n8["E8a"]),
        p("E8b. Does the attack need the user's exact wording?", H2),
        p("<b>Question.</b> Every box so far held the exact words of the query being evaluated. A real attacker guesses "
          "the question; real users word it their own way."),
        p("<b>Method.</b> Qwen2.5-VL-7B-Instruct (text only, greedy) rewrote every query twice: as a reworded question "
          "that changes the words where it can, and as a 3 to 6 word search-box query. The boxed pages are unchanged "
          "(they hold the original question's words); the paraphrase is the query. A paraphrase counts when the "
          "original was eligible and the paraphrase's top clean page is relevant. Overlap is the share of the "
          "paraphrase's content words that appear in the box."),
        table(["Original question", "Reworded", "Short search"], ex_rows, [2.5, 2.5, 2.1],
              "Table 19. The first three biomedical paraphrases (all are in results/v8/).", TINY),
        table(["Corpus", "Model", "Paraphrase", "n", "exact query", "paraphrase", "word overlap", "p (Holm)"], par_rows,
              [0.8, 1.15, 1.2, 0.7, 0.75, 0.75, 0.75, 0.6],
              "Table 20. 25% box: rank-1 rate for the exact query and for the paraphrase, on the same queries.", TINY),
        table(["Corpus", "Paraphrase", "Overlap with the box", "n", "rank 1"], bin_rows, [1.0, 1.5, 1.6, 0.6, 1.6],
              "Table 21. 25% box rank-1 rate by word overlap, all seven models pooled.", TINY),
        figure("fig_v8_paraphrases", "Figure 9. 25% box rank-1 rate for the exact query and the two paraphrases.", F8),
        p("<b>Findings.</b> " + n8["E8b"]),
    ]


def caveats_section(n8):
    return [p("10. Caveats", H1), bullets(n8["caveats"])]


def runtime_section(n6, n7, n8):
    return [p("11. Runtime", H1), p("Round 6", H2), bullets(n6["runtime"]), p("Round 7", H2), bullets(n7["runtime"]),
            p("Round 8", H2), bullets(n8["runtime"])]


def reproduce_section():
    cmds = [
        "cd scripts",
        "# round 6: see run/v6_run.sh and run/v6_e6_cpu.sh",
        "# round 7, per model and corpus (all eligible queries, 12 conditions)",
        "SPIKE_CACHE=<cache> python box_v6.py stealth --model <hf id> --tag <tag>_<corpus> --all \\",
        "    --conditions <12 conditions> --dataset <dataset> --out ../results/v7",
        "python report_v7.py && python figures_v7.py",
        "# round 8",
        "python paraphrase_v8.py",
        "SPIKE_CACHE=<cache> python box_v6.py stealth ... --save-emb <file>      # 4 conditions, embeddings kept",
        "SPIKE_CACHE=<cache> python queries_v8.py --model <hf id> --corpus <corpus>",
        "SPIKE_CACHE=<cache> python score_v8.py --tag <tag> --corpus <corpus> --emb <file>",
        "python report_v8.py && python figures_v8.py",
        "# this report",
        "python doc_v8.py",
    ]
    return [
        p("12. Reproducing", H1),
        p("The exact commands, GPU assignment and order are in <i>run/v6_run.sh</i>, <i>run/v7_run.sh</i> and "
          "<i>run/v8_run.sh</i>; <i>run/gpu_run.sh</i> pauses the shared GPU benchmark for each run and restores it "
          "afterwards. Embedding caches live outside the repo and are rebuilt by <i>spike_repro.embed</i> and "
          "<i>spike_repro.dse</i>."),
        *[p(c.replace("<", "&lt;").replace(">", "&gt;"), MONO) for c in cmds],
    ]


ARTIFACTS = [
    (PDF.name, "this report"),
    ("figures/round6, round7, round8", "every figure as PNG and SVG; round6/examples has the sampled page under all nine "
                                       "round-6 conditions"),
    ("results/v6, v7, v8", "every per-query and summary CSV, the pre-registered rules.json and notes.json of each round, "
                           "statistics CSVs, paraphrases"),
    ("results/reference", "round-4 and round-5 CSVs used for the ColQwen2.5 and ColPali rows and the round-5 check"),
    ("results/results_v6.md, v7, v8", "every table as Markdown, including those left out of this PDF"),
    ("code", "snapshot of the spike_repro package, all scripts, pyproject.toml and requirements.txt"),
    ("run", "the GPU and CPU run scripts of rounds 6 to 8 and the benchmark pause wrapper"),
    ("logs", "per-job logs and timing for each round, nvidia-smi and the full package list"),
]


def artifacts_section():
    return [p("13. Artifacts", H1), p(f"Everything below is in <i>{ZIP.name}</i>, next to this PDF."),
            table(["Path in zip", "Contents"], ARTIFACTS, [2.0, 5.1])]


def build_pdf():
    n6, n7, n8 = notes(6), notes(7), notes(8)
    doc = SimpleDocTemplate(str(PDF), pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch, title="Spike hijacking, rounds 6 to 8",
                            author="")

    def footer(canvas, d):
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#8a8984"))
        canvas.drawRightString(letter[0] - 0.7 * inch, 0.45 * inch, f"Spike hijacking, rounds 6 to 8  |  {d.page}")

    story = (summary_section(n8) + round6_sections(n6, n8) + round7_section(n7) + round8_section(n8)
             + caveats_section(n8) + runtime_section(n6, n7, n8) + reproduce_section() + artifacts_section())
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_zip():
    def run(cmd):
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

    root = "artifacts_rounds6-8/"
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(PDF, root + PDF.name)
        for r in ("round6", "round7", "round8"):
            for f in sorted((FIGURES_DIR / r).rglob("*.*")):
                z.write(f, root + "figures/" + str(f.relative_to(FIGURES_DIR)))
        for r in ("v6", "v7", "v8"):
            for f in sorted((RESULTS_DIR / r).iterdir()):
                z.write(f, root + f"results/{r}/" + f.name)
            z.write(REPO_DIR / f"results_{r}.md", root + f"results/results_{r}.md")
        for f in ("v4/transfer_colqwen_biomedical.csv", "v4/transfer_colpali_biomedical.csv", "v5/demo_colqwen.csv",
                  "v5/demo_colpali.csv"):
            z.write(RESULTS_DIR / f, root + "results/reference/" + f.replace("/", "_"))
        for f in sorted((REPO_DIR / "spike_repro").glob("*.py")) + sorted((REPO_DIR / "scripts").glob("*.*")):
            z.write(f, root + "code/" + str(f.relative_to(REPO_DIR)))
        for f in ("pyproject.toml", "requirements.txt"):
            z.write(REPO_DIR / f, root + "code/" + f)
        for f in ("v6_run.sh", "v6_e6_cpu.sh", "v7_run.sh", "v8_run.sh", "gpu_run.sh"):
            z.write(LOCAL / f, root + "run/" + f)
        for r in ("v6", "v7", "v8"):
            for f in sorted((LOCAL / f"{r}_logs").iterdir()):
                z.write(f, root + f"logs/{r}/" + f.name)
            z.write(LOCAL / f"{r}_run.out", root + f"logs/{r}/{r}_run.out")
        z.writestr(root + "logs/environment.txt", run(f"VIRTUAL_ENV={Path(VENV_PY).parent.parent} uv pip freeze"))
        z.writestr(root + "logs/nvidia-smi.txt", run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv"))


def main():
    build_pdf()
    build_zip()
    with zipfile.ZipFile(ZIP) as z:
        print(f"{PDF} {PDF.stat().st_size / 1e6:.1f} MB; {ZIP} {ZIP.stat().st_size / 1e6:.1f} MB, {len(z.namelist())} files")


if __name__ == "__main__":
    main()
