"""Reproduction of "Spike Hijacking in Late-Interaction Retrieval" on ColQwen2.5 + ViDoRe."""

import os
from pathlib import Path

CACHE_DIR = Path(os.environ.get("SPIKE_CACHE", "/mnt/localssd/spike-hijacking-repro/cache"))
REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
FIGURES_DIR = REPO_DIR / "figures"
