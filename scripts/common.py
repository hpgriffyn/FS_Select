"""Shared constants and statistics used by the analysis scripts."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

DATASETS = ["Airlines", "CalorieBurn", "CoverType", "Diabetes", "Diabetes130US", "KDDCup99"]
FS = "Fast Selection"
# Holm family: Fast Selection against each of these seven methods
FAMILY = ["Random", "Budgets+Groups", "Moderate", "k-Center", "EL2N", "CRAIG", "Forgetting"]
# method order used in all tables (GraNd is reported but not part of the Holm family)
ORDER = ["Random", "Budgets+Groups", "Fast Selection", "Moderate", "k-Center",
         "EL2N", "GraNd", "CRAIG", "Forgetting"]
ALPHA = 0.05

# metric column -> (table label, lower is better)
METRICS = {"f1": ("macro-F1", False), "bacc": ("balanced accuracy (%)", False),
           "acc": ("accuracy (%)", False), "ll": ("log-loss", True)}


def load_runs():
    path = DATA / "all_runs.csv"
    if not path.exists():
        raise SystemExit("data/all_runs.csv is missing: run scripts/consolidate.py first")
    return pd.read_csv(path)


def paired_p(a, b):
    """Two-sided paired t-test = one-sample t-test of the per-seed differences against 0.
    If all differences are equal the variance is 0: p = 1 when they are 0, else p = 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.ptp(d) == 0:
        return 1.0 if d[0] == 0 else 0.0
    return float(stats.ttest_1samp(d, 0.0).pvalue)


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
