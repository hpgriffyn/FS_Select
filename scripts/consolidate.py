"""Merge the six per-dataset result files into data/all_runs.csv and check them.

Checks: exact grid (9 methods x 14 ratios x seeds 42-51), no duplicates, no missing values,
valid ranges, identical coreset size for every method at a ratio, and consistent time columns.
Also writes data/manifest.csv with the row count and SHA-256 of every input file.
Exit status is 1 if any check fails.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "csv_in"
OUT = ROOT / "data"

DATASETS = ["Airlines", "CalorieBurn", "CoverType", "Diabetes", "Diabetes130US", "KDDCup99"]
METHODS = ["Random", "Budgets+Groups", "Fast Selection", "Moderate", "k-Center",
           "EL2N", "GraNd", "CRAIG", "Forgetting"]
RATIOS = [1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
SEEDS = list(range(42, 52))
COLS = ["Name", "Ratio", "Seed", "Samples", "pilot", "select", "sel", "tr", "tot",
        "acc", "ll", "f1", "bacc"]
TIME_TOL = 1e-6

errors = []


def check(ok, msg):
    print(("  ok    " if ok else "  FAIL  ") + msg)
    if not ok:
        errors.append(msg)


frames, manifest = [], []
for ds in DATASETS:
    path = IN / f"results_{ds}_runs.csv"
    print(f"\n{ds}")
    if not path.exists():
        check(False, f"{path.name} is missing")
        continue
    df = pd.read_csv(path)
    manifest.append(dict(file=path.name, rows=len(df),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    check(list(df.columns) == COLS, "columns are " + ", ".join(COLS))
    if list(df.columns) != COLS:
        continue
    check(len(df) == len(METHODS) * len(RATIOS) * len(SEEDS), f"{len(df)} rows (expected 1260)")
    check(sorted(df.Name.unique()) == sorted(METHODS), "the 9 expected methods")
    check(sorted(df.Ratio.unique()) == RATIOS, "the 14 expected ratios")
    check(sorted(df.Seed.unique()) == SEEDS, "seeds 42 to 51")
    check(not df.duplicated(["Name", "Ratio", "Seed"]).any(), "no duplicate (method, ratio, seed)")
    cell = df.groupby(["Name", "Ratio"]).size()
    check((cell == len(SEEDS)).all() and len(cell) == len(METHODS) * len(RATIOS),
          "every (method, ratio) cell has exactly 10 seeds")
    check(not df.isna().any().any(), "no missing values")
    check(df.f1.between(0, 1).all(), "macro-F1 within [0, 1]")
    check(df.acc.between(0, 100).all() and df.bacc.between(0, 100).all(),
          "accuracy and balanced accuracy within [0, 100]")
    check((df.ll >= 0).all(), "log-loss is not negative")
    check((df[["pilot", "select", "sel", "tr", "tot"]] >= 0).all().all(), "times are not negative")
    check(((df.pilot + df.select - df.sel).abs() <= TIME_TOL).all(), "sel = pilot + select")
    check(((df.sel + df.tr - df.tot).abs() <= TIME_TOL).all(), "tot = sel + tr")
    check((df.groupby("Ratio").Samples.nunique() == 1).all(),
          "all methods have the same coreset size at each ratio")
    df.insert(0, "dataset", ds)
    frames.append(df)

if errors:
    print(f"\n{len(errors)} check(s) FAILED")
    sys.exit(1)

allr = pd.concat(frames, ignore_index=True)
OUT.mkdir(exist_ok=True)
allr.to_csv(OUT / "all_runs.csv", index=False)
pd.DataFrame(manifest).to_csv(OUT / "manifest.csv", index=False)
print(f"\nSaved data/all_runs.csv ({len(allr)} rows) and data/manifest.csv ({len(manifest)} files)")
print("All checks passed.")
