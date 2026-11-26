# Spike Hijacking in Late-Interaction Retrieval

Code and results for the experiments on pretrained retrievers in
[Spike Hijacking in Late-Interaction Retrieval](https://arxiv.org/abs/2604.05253) (LIR workshop at ECIR 2026, extended version on arXiv).

Late-interaction retrievers such as ColPali and ColQwen score a page with MaxSim: each query token keeps only its best-matching patch on the page. That makes them easy to manipulate. A few "spike" vectors added to unrelated pages take over most query tokens' best matches, and drawing the query's words on an unrelated page image can move that page to rank 1. This repository contains the attacks, the pooling operators we compare (MaxSim, Top-k, softmax, exclusivity-capped MaxSim), the patch-gradient Gini measurement, and every saved result behind the paper's tables and figures on real models.

The synthetic experiments in Sections 3 and 4.1 of the paper are not part of this repository.

## Install

```bash
git clone https://github.com/k21993/spike-hijacking
cd spike-hijacking
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pinned versions used for the paper (Linux x86-64, CUDA 13 builds of torch)
pip install -e .
```

`requirements.txt` only installs on Linux x86-64 because of the CUDA packages. For a CPU-only install, or on another
platform, install torch first and skip the CUDA lines:

```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
grep -vE '^(torch|torchvision|triton|nvidia-|cuda-)' requirements.txt | pip install -r /dev/stdin
pip install -e .
```

Embedding runs need a GPU. Everything that only reads saved results runs on CPU without an embedding cache:
`python -m spike_repro.figures`, the `figures_v*.py` scripts, the `report_v*.py` scripts and the `write` steps of the
`run_v*.py` scripts, and `run_v9.py`. The one exception is `scripts/report_v6.py`, which recomputes the DSE clean
baseline and needs the `cache` folder described below.

## Layout

| path | contents |
|:--|:--|
| `spike_repro/` | the library: embedding and caching (`embed.py`), pooling operators (`pooling.py`), spike construction (`inject.py`), ranking and attack evaluation (`sweep.py`), Gini and other metrics (`metrics.py`), the DSE baseline (`dse.py`), figure code (`figures.py`) |
| `scripts/` | one script per experiment, run from the repository root unless its docstring says `cd scripts` |
| `results/` | saved outputs. `v2` to `v9` are the successive stages of the evaluation. Stages `v4` to `v9` each have a `rules.json` written before they ran, with the conditions, sample sizes and tests fixed in advance. `v2` has `fit_rule.json` for its model selection, and the fixed setting of `v3` is described at the top of `scripts/run_v3.py` |
| `figures/`, `blog_figures/` | rendered figures |
| `blog/` | code from the blog post: `hijack_check.py` (pooling operators and a hijack-rate check for any multi-vector embeddings) and the scripts that draw the post's illustrative figures on toy embeddings |

## Embedding caches

Experiments read page and query embeddings from a cache folder, one per model and corpus. Caches are about 100 to 300 MB each and are not in the repository. Build one with:

```bash
SPIKE_CACHE=$PWD/caches/cache python -m spike_repro.embed --model vidore/colqwen2.5-v0.2 \
    --dataset vidore/biomedical_lectures_eng_v2
```

`SPIKE_CACHE` points at one cache (default `caches/cache` in the repository). Give it as an absolute path: several scripts are run from `scripts/`, and a relative path would be resolved from there. `SPIKE_CACHE_ROOT` (default `caches/`) is the folder that holds all of them. The scripts that compare models look there for `cache` (ColQwen2.5 on the biomedical lectures, plus `dse.pt` from `python -m spike_repro.dse`) and for `econ_<model>` (each model on the economics reports, with the DSE `dse.pt` in `econ_colqwen`).

## Paper results and where they come from

| paper | script | saved output |
|:--|:--|:--|
| Gini by pooling rule on ColQwen2.5 (Section 4.2) | `scripts/run_gini.py` | `results/gini_summary.csv`, `results/gini_per_query.csv` |
| Spike attack on ColQwen2.5, Hit@1 by pooling rule, five seeds | `scripts/run_v3.py data` then `bootstrap` | `results/v3/runs.csv`, `results/v3/bootstrap.csv` |
| Spike attack on six checkpoints | `scripts/run_v4.py transfer --tag <model>` (with `--out results/v6` for ColQwen2, ColSmol, ColNomic and Tomoro), with `SPIKE_CACHE` set to that model's cache | `results/v4/transfer_*.csv`, `results/v6/transfer_*.csv` |
| Exclusivity-capped MaxSim and exact matching | `scripts/run_v4.py capped`, `exact` | `results/v4/` |
| Query words drawn on a page, all layouts, seven retrievers, two corpora (Section 6) | `scripts/box_v6.py stealth --all`, then `scripts/report_v7.py` | `results/v7/stealth_*.csv`, `results/v7/stats_*.csv` |
| Keyword stuffing on text retrievers, BEIR SciFact | `scripts/text_v6.py` | `results/v6/text_scifact*.csv` |
| Topic-only boxes | `scripts/box_v6.py topic` | `results/v6/topic_*.csv` |
| Vision-language reranker | `scripts/rerank_v6.py` | `results/v6/rerank_colqwen*.csv` |
| Pooling defenses and paraphrased queries | `scripts/paraphrase_v8.py`, `scripts/queries_v8.py`, `scripts/score_v8.py`, then `scripts/report_v8.py` | `results/v8/` |
| Paired tests against DSE, deck bootstrap, tie counts | `scripts/run_v9.py paired`, `ties` | `results/v9/paired_mcnemar.csv`, `results/v9/cluster_bootstrap.csv`, `results/v9/ties.csv` |
| Token-to-patch heatmap with colorbar | `scripts/run_v9.py figure` | `results/v9/real_hero_heatmap.png` |
| Main figures: token heatmap, hijack GIF, attacker reach, patch count, Gini, softmax trade-off | `python -m spike_repro.figures` | `figures/fig1_*` to `figures/fig6_*` |
| Other figures | `scripts/figures_v6.py`, `figures_v7.py`, `figures_v8.py` | `figures/round6` to `figures/round8` |

The datasets are [ViDoRe biomedical lectures](https://huggingface.co/datasets/vidore/biomedical_lectures_eng_v2) and [ViDoRe economics reports](https://huggingface.co/datasets/vidore/economics_reports_eng_v2), downloaded from the Hugging Face Hub. Model revisions are listed in Appendix B of the paper.

## Citation

```bibtex
@inproceedings{suresh2026spike,
  title         = {Spike Hijacking in Late-Interaction Retrieval},
  author        = {Suresh, Karthik and Vatsa, Tushar and King, Tracy and Kadav, Asim and Friedrich, Michael},
  booktitle     = {Proceedings of the 1st Late Interaction Workshop (LIR) at ECIR},
  year          = {2026},
  eprint        = {2604.05253},
  archivePrefix = {arXiv}
}
```

## License

Apache 2.0. See `LICENSE`.
