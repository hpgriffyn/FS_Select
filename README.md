# Fast Selection: results and analysis

This repository holds the six experiment notebooks for **Fast Selection**, the raw per-run results
they produced, and the scripts that rebuild every table and figure from those results.

## Method in one paragraph

Fast Selection picks a training subset of size M = max(100, floor(r N)) in a single pass:
(1) class budgets proportional to N_c^0.9, (2) two cheap pilot models (logistic regression and a
depth-8 decision tree) trained on a stratified 5% sample give margin, loss and difficulty
d = 0.5 (1 - margin) + 0.5 loss, (3) samples are split into easy / medium / difficult groups
(50 / 35 / 15), (4) within each group samples are taken from near, middle and far bands by distance to
the class mean, round-robin, and (5) any remainder is filled. A logistic regression is then trained on
the subset.

## Experimental design

* Six datasets: Airlines, Calorie Burn, CoverType, Diabetes-BRFSS 2015 (binary), Diabetes-130 US
  Hospitals (three classes), KDD Cup 99.
* Stratified 80/20 split (random_state 42), ten seeds (42 to 51), 14 selection ratios
  (1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50 %).
* Nine methods: Random, Budgets+Groups, Fast Selection, Moderate, k-Center, EL2N, GraNd, CRAIG,
  Forgetting (the last six are adapted baselines). 9 methods x 14 ratios x 10 seeds = 1,260 runs per
  dataset.
* Metrics: accuracy (%), log-loss, macro-F1, balanced accuracy (%). Selection time is the pilot time
  plus the scoring time.

## Layout

| Folder | Content |
|---|---|
| `notebooks/` | the six experiment notebooks (one per dataset) |
| `csv_in/` | the six raw result files, one row per run |
| `scripts/` | analysis scripts |
| `data/` | tables and test results written by the scripts |
| `figures/` | figures written by the scripts |
| `expected/` | reference copies of `data/` for verification |

Two datasets are included in `notebooks/` so that the Diabetes-130 and Calorie Burn notebooks run as they are:

* `diabetic_data.csv` and `IDS_mapping.csv` (Diabetes 130-US Hospitals, 1999-2008). Released under
  CC BY 4.0. Strack et al., 2014; UCI Machine Learning Repository, data set 296,
  https://archive.ics.uci.edu/dataset/296
* `calorie_efficiency_dataset.csv` (Calorie Burn Efficiency Dataset). Source: Kaggle, uploader
  `parasharmanu`,
  https://www.kaggle.com/datasets/parasharmanu/close-to-realistic-calorie-efficiency-dataset.
  The dataset page shows no license; the terms of the source apply.

The other datasets (Airlines, CoverType, KDD Cup 99, Diabetes-BRFSS 2015) are not included. The first
three are downloaded automatically on the first run, and the Diabetes-BRFSS 2015 file can be
downloaded from its source (UCI data set 891).

## Reproducing the tables and figures

```
pip install -r requirements.txt
python scripts/run_all.py
```

`run_all.py` runs the steps below and ends by comparing every file in `data/` with `expected/`.

| Script | Output |
|---|---|
| `extract_full_data.py` | `data/full_data.csv`: full-data reference scores, read from the notebook outputs |
| `consolidate.py` | `data/all_runs.csv`, `data/manifest.csv`; checks every result file |
| `build_tables.py` | `data/Table1..4_*.csv` (means over the 14 ratios and better / n.s. / worse counts) and `data/holm_tests.csv` |
| `build_time.py` | `data/Table5_selection_time.csv`, `data/time_tests.csv`, `data/time_vs_ratio.csv`, `figures/fig_time_vs_ratio.png` |
| `build_cd.py` | `data/cd_ranks.csv`, critical-difference diagrams in `figures/` |
| `verify.py` | compares `data/` with `expected/` |

## Statistics

* **Quality tests:** for each dataset, ratio and metric, Fast Selection is compared with Random,
  Budgets+Groups, Moderate, k-Center, EL2N, CRAIG and Forgetting by a two-sided paired t-test over the
  ten seeds. The seven p-values are Holm-adjusted (alpha = 0.05). For log-loss, lower is better.
* **Critical-difference diagrams:** Friedman test with Nemenyi post-hoc comparison of eight methods
  (GraNd excluded) on 84 blocks (dataset x ratio). Critical difference 1.146 (q = 3.031).
  A six-block check (one block per dataset) uses a critical difference of 4.286.
* **Selection time:** paired t-test on the log of each seed's total selection time over the 14
  ratios, Holm-adjusted over the same seven comparisons.

## Licence

MIT, see `LICENSE`.
