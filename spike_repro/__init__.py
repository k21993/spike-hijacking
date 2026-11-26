"""Code for "Spike Hijacking in Late-Interaction Retrieval": attacks, pooling operators and metrics."""

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
# Folder holding one embedding cache per model and corpus (cache/, econ_colqwen/, ...). Caches are large
# and not in the repo; spike_repro.embed builds them.
CACHE_ROOT = Path(os.environ.get("SPIKE_CACHE_ROOT", REPO_DIR / "caches"))
CACHE_DIR = Path(os.environ.get("SPIKE_CACHE", CACHE_ROOT / "cache"))
RESULTS_DIR = REPO_DIR / "results"
FIGURES_DIR = REPO_DIR / "figures"
