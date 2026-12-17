"""Quality tables: means over the 14 ratios and Holm-corrected paired t-tests.

For every dataset, ratio and metric, Fast Selection is compared with the seven methods of the
Holm family (paired t-test over the 10 seeds, Holm adjustment, alpha = 0.05).
Writes data/holm_tests.csv and data/Table1..Table4 CSV files.
"""
import numpy as np
import pandas as pd

from common import (ALPHA, DATA, DATASETS, FAMILY, FS, METRICS, ORDER, holm, load_runs,
                    paired_p)

runs = load_runs()
full = pd.read_csv(DATA / "full_data.csv")
full = full[full.variant == "Full data"].set_index("dataset")

tests = []
for ds in DATASETS:
    d = runs[runs.dataset == ds]
    for met, (_, lower_better) in METRICS.items():
        for ratio in sorted(d.Ratio.unique()):
            wide = d[d.Ratio == ratio].pivot(index="Seed", columns="Name", values=met)
            p = [paired_p(wide[FS].values, wide[m].values) for m in FAMILY]
            adj = holm(p)
            for m, pr, pa in zip(FAMILY, p, adj):
                diff = float((wide[FS] - wide[m]).mean())
                fs_better = diff < 0 if lower_better else diff > 0
                if pa < ALPHA:
                    verdict = "better" if fs_better else "worse"
                else:
                    verdict = "n.s."
                tests.append(dict(dataset=ds, metric=met, ratio=ratio, other=m, mean_diff=diff,
                                  p_t=pr, p_holm=pa, verdict=verdict))
T = pd.DataFrame(tests)
T.to_csv(DATA / "holm_tests.csv", index=False)

names = {"f1": "Table1_macro_f1", "bacc": "Table2_balanced_accuracy",
         "acc": "Table3_accuracy", "ll": "Table4_log_loss"}
for met, (label, _) in METRICS.items():
    rows = []
    for ds in DATASETS:
        d = runs[runs.dataset == ds]
        means = d.groupby("Name")[met].mean()
        cnt = T[(T.dataset == ds) & (T.metric == met)].groupby(["other", "verdict"]).size()
        for m in ORDER:
            r = dict(dataset=ds, method=m, mean=means[m])
            if m in FAMILY:
                r.update(fs_better=int(cnt.get((m, "better"), 0)),
                         fs_ns=int(cnt.get((m, "n.s."), 0)),
                         fs_worse=int(cnt.get((m, "worse"), 0)))
            rows.append(r)
        rows.append(dict(dataset=ds, method="Full data", mean=float(full.loc[ds, met])))
    out = pd.DataFrame(rows)
    out.to_csv(DATA / f"{names[met]}.csv", index=False, float_format="%.6g")
    print(f"\n{names[met]}  ({label}): mean over the 14 ratios; Fast Selection better / n.s. / worse")
    show = out.copy()
    show["vs FS"] = [f"{int(b)}/{int(n)}/{int(w)}" if pd.notna(b) else ""
                     for b, n, w in zip(show.get("fs_better"), show.get("fs_ns"), show.get("fs_worse"))]
    piv = show.pivot(index="method", columns="dataset", values="mean").reindex(ORDER + ["Full data"])
    print(piv[DATASETS].round(4).to_string())

print(f"\nSaved data/holm_tests.csv ({len(T)} tests) and 4 table files")
