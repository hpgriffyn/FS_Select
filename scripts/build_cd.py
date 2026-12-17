"""Critical-difference diagrams (Friedman test + Nemenyi post-hoc).

Eight methods (GraNd is left out, as in the Holm family), ranked on every block = dataset x ratio
(6 x 14 = 84 blocks) by mean over the 10 seeds; rank 1 is best, ties get the average rank.
Nemenyi critical difference CD = q * sqrt(k(k+1) / (6N)), q(0.05, k=8) = 3.031.
A robustness check uses 6 blocks (one per dataset: mean over the 14 ratios).
Outputs: data/cd_ranks.csv and figures/fig_cd_<metric>.png (84 blocks), fig_cd_<metric>_6blocks.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, DATASETS, FS, ORDER, ROOT, load_runs

METHODS = [m for m in ORDER if m != "GraNd"]
K = len(METHODS)
Q05 = 3.031  # Nemenyi q at alpha 0.05 for k = 8 (Demsar 2006)
CD_METRICS = {"f1": "macro-F1", "bacc": "balanced accuracy"}

runs = load_runs()
runs = runs[runs.Name.isin(METHODS)]
(ROOT / "figures").mkdir(exist_ok=True)


def ranks_for(blocks):
    """blocks: DataFrame (rows = blocks, columns = methods) of scores; higher is better."""
    r = blocks.rank(axis=1, ascending=False, method="average")
    return r


def cliques(avg, cd):
    """Groups of methods (sorted by rank) whose rank spread is below CD."""
    order = avg.sort_values().index.tolist()
    groups = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and avg[order[j + 1]] - avg[order[i]] < cd:
            j += 1
        if j > i and not any(set(order[i:j + 1]) <= set(g) for g in groups):
            groups.append(order[i:j + 1])
    return groups


def draw(avg, cd, title, path):
    order = avg.sort_values()
    lo, hi = 1, K
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    y0 = 0.62
    ax.plot([lo, hi], [y0, y0], color="black", lw=1.2)
    for v in range(lo, hi + 1):
        ax.plot([v, v], [y0, y0 + 0.025], color="black", lw=1.2)
        ax.text(v, y0 + 0.05, str(v), ha="center", va="bottom", fontsize=10)
    half = len(order) // 2
    for idx, (m, r) in enumerate(order.items()):
        left = idx < half
        x_lab = lo - 0.2 if left else hi + 0.2
        y_lab = y0 - 0.10 - 0.075 * (idx if left else idx - half)
        ax.plot([r, r], [y0, y_lab], color="black", lw=0.8)
        ax.plot([r, x_lab + (0.18 if left else -0.18)], [y_lab, y_lab], color="black", lw=0.8)
        bold = "bold" if m == FS else "normal"
        col = "#d62728" if m == FS else "black"
        ax.text(x_lab, y_lab, f"{m} ({r:.2f})", ha="right" if left else "left", va="center",
                fontsize=10, fontweight=bold, color=col)
    # CD bar
    ax.plot([lo, lo + cd], [0.93, 0.93], color="black", lw=2)
    for x in (lo, lo + cd):
        ax.plot([x, x], [0.91, 0.95], color="black", lw=2)
    ax.text(lo + cd / 2, 0.96, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=10)
    # cliques: thick bars connecting methods that are not significantly different
    for gi, g in enumerate(cliques(avg, cd)):
        y = y0 - 0.025 - 0.03 * gi
        ax.plot([avg[g].min() - 0.03, avg[g].max() + 0.03], [y, y], color="black", lw=3.2,
                solid_capstyle="round")
    ax.set_title(title, fontsize=11, pad=2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


rows, report = [], []
for met, label in CD_METRICS.items():
    cell = runs.groupby(["dataset", "Ratio", "Name"])[met].mean().unstack("Name")[METHODS]
    for tag, blocks in (("84 blocks", cell),
                        ("6 blocks", cell.groupby(level="dataset").mean())):
        N = len(blocks)
        r = ranks_for(blocks)
        avg = r.mean()
        cd = Q05 * np.sqrt(K * (K + 1) / (6 * N))
        chi, p = stats.friedmanchisquare(*[blocks[m].values for m in METHODS])
        for m in METHODS:
            rows.append(dict(metric=label, blocks=N, method=m, avg_rank=avg[m], cd=cd,
                             friedman_chi2=chi, friedman_p=p))
        suffix = "" if N == 84 else "_6blocks"
        draw(avg, cd, f"{label}: average ranks over {N} blocks (CD at 0.05)",
             ROOT / "figures" / f"fig_cd_{met}{suffix}.png")
        report.append((label, N, chi, p, cd, avg.sort_values(), cliques(avg, cd)))

pd.DataFrame(rows).to_csv(DATA / "cd_ranks.csv", index=False, float_format="%.6g")

for label, N, chi, p, cd, avg, groups in report:
    print(f"\n{label}, {N} blocks: Friedman chi2 = {chi:.2f}, p = {p:.3g}, CD = {cd:.3f}")
    print("  " + ", ".join(f"{m} {r:.2f}" for m, r in avg.items()))
    for g in groups:
        print("  not significantly different:", " / ".join(g))
print("\nSaved data/cd_ranks.csv and 4 figures in figures/")
