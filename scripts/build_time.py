"""Selection-time analysis.

Selection time = pilot-model time + scoring/selection time (column `sel`), in seconds.
Outputs
  data/Table5_selection_time.csv   mean selection time per method and dataset, and ratio to Fast Selection
  data/time_tests.csv              paired t-tests on per-seed log of the total selection time over the 14 ratios
  data/time_vs_ratio.csv           mean selection time per method, dataset and ratio
  figures/fig_time_vs_ratio.png    selection time against the selection ratio (log scale)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ALPHA, DATA, DATASETS, FAMILY, FS, ORDER, ROOT, holm, load_runs, paired_p

runs = load_runs()
(ROOT / "figures").mkdir(exist_ok=True)

# ---- Table 5: mean selection time over all 14 ratios x 10 seeds
mean_t = runs.groupby(["dataset", "Name"])["sel"].mean().unstack("Name")[ORDER]
rows = []
for ds in DATASETS:
    for m in ORDER:
        rows.append(dict(dataset=ds, method=m, sel_time_s=mean_t.loc[ds, m],
                         times_FS=mean_t.loc[ds, m] / mean_t.loc[ds, FS]))
T5 = pd.DataFrame(rows)
T5.to_csv(DATA / "Table5_selection_time.csv", index=False, float_format="%.6g")

# ---- paired tests on log of per-seed total selection time (sum over the 14 ratios)
tot = runs.groupby(["dataset", "Seed", "Name"])["sel"].sum().unstack("Name")
out = []
for ds in DATASETS:
    w = np.log(tot.loc[ds])
    p = [paired_p(w[FS].values, w[m].values) for m in FAMILY]
    adj = holm(p)
    for m, pr, pa in zip(FAMILY, p, adj):
        d = float((w[FS] - w[m]).mean())
        verdict = "n.s." if pa >= ALPHA else ("faster" if d < 0 else "slower")
        out.append(dict(dataset=ds, other=m, fs_over_other=float(np.exp(d)), p_t=pr,
                        p_holm=pa, fs_vs_other=verdict))
TT = pd.DataFrame(out)
TT.to_csv(DATA / "time_tests.csv", index=False, float_format="%.6g")

# ---- time against ratio
tv = runs.groupby(["dataset", "Name", "Ratio"])["sel"].mean().reset_index()
tv.to_csv(DATA / "time_vs_ratio.csv", index=False, float_format="%.6g")

# ---- figure: 2 x 3 panels, log y; Fast Selection thick, others thin; CVD-safe colors + markers
style = {  # color, marker
    "Random": ("#7f7f7f", "o"), "Budgets+Groups": ("#8c6d31", "s"),
    FS: ("#d62728", "D"), "Moderate": ("#1f77b4", "^"), "k-Center": ("#9467bd", "v"),
    "EL2N": ("#2ca02c", "P"), "CRAIG": ("#000000", "X"), "Forgetting": ("#17becf", "h")}
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
ratios = sorted(runs.Ratio.unique())
for ax, ds in zip(axes.ravel(), DATASETS):
    for m, (c, mk) in style.items():
        s = tv[(tv.dataset == ds) & (tv.Name == m)].sort_values("Ratio")
        big = m == FS
        ax.plot(s.Ratio, s.sel, color=c, marker=mk, ms=6 if big else 4,
                lw=2.6 if big else 1.2, label=m, zorder=5 if big else 2)
    ax.set_yscale("log")
    ax.set_title(ds, fontsize=11)
    ax.grid(alpha=0.25, lw=0.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Selection time (s, log scale)")
for ax in axes[1]:
    ax.set_xlabel("Selection ratio (%)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(ROOT / "figures" / "fig_time_vs_ratio.png", dpi=200)

print("Table5: mean selection time (s) over all ratios and seeds")
print(T5.pivot(index="method", columns="dataset", values="sel_time_s").reindex(ORDER)[DATASETS].round(2).to_string())
print("\nTimes slower than Fast Selection (method / FS)")
print(T5.pivot(index="method", columns="dataset", values="times_FS").reindex(ORDER)[DATASETS].round(2).to_string())
print("\nPaired tests on log total selection time (Holm over 7): Fast Selection vs other")
print(TT.pivot(index="other", columns="dataset", values="fs_vs_other").reindex(FAMILY)[DATASETS].to_string())
print("\nFast Selection time at 1% vs 50% ratio (s)")
for ds in DATASETS:
    s = tv[(tv.dataset == ds) & (tv.Name == FS)].set_index("Ratio")["sel"]
    print(f"  {ds:14s} {s.loc[1]:.2f} -> {s.loc[50]:.2f}")
print("\nSaved data/Table5_selection_time.csv, data/time_tests.csv, data/time_vs_ratio.csv, figures/fig_time_vs_ratio.png")
